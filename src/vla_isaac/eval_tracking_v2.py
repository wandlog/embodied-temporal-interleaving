"""
Real-Time Moving-Target Visual-Servoing Tracking Evaluation (v2: Symmetric Front-Overhead + Wide-Angle Wrist Cam + Unimodal LoRA).
Evaluates 3 unseen dynamic trajectories (Figure8_Fast, ZigZag_Sharp, StepJumps_6x) under:
  Regime A (T_inf=120ms, real 2x4090 LoRA latency): M1_Chunk8_Sync, M1_Async, M2_Interleave_Last, M2_Interleave_Bld2
  Regime B (T_inf=240ms, slow GPU 3070/3080 class): M1_Chunk8_Sync, M1_Async, M2_Interleave_Bld2, M4_Interleave_Bld4
"""
import argparse
import concurrent.futures
import json
import os
import time
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--ports", type=int, nargs=2, default=[8010, 8011])
parser.add_argument("--tag", type=str, default="track_eval_v2")
args = parser.parse_args()

t_boot = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 640, "height": 480})
print(f"[TRACK_V2_EVAL] Isaac Sim 6.2 booted in {time.time() - t_boot:.2f}s", flush=True)

import omni.usd
from pxr import UsdLux, UsdGeom, UsdPhysics, Gf
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, VisualCuboid
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from openpi_client import websocket_client_policy

WS = os.environ.get("EMBODIED_WS", "./workspace")
PROJ = f"{WS}/projects/franka_track_v2"
USD_FILE = f"{WS}/projects/franka_interleave/assets/panda_arm_hand/panda_arm_hand/panda_arm_hand.usda"
OUT_DIR = f"{PROJ}/outputs/{args.tag}"
os.makedirs(OUT_DIR, exist_ok=True)

DT_CTRL = 0.02        # 50 Hz servo
PHYSICS_DT = 0.005    # 200 Hz physics
DROID_HZ = 15.0
V_MAX = 0.95
N_STEPS = 500         # 10.0 seconds per rollout
CUBE_Z = 0.0275

Q_MIN = np.array([-2.85, -1.72, -2.85, -3.02, -2.85, -0.01, -2.85], dtype=np.float64)
Q_MAX = np.array([ 2.85,  1.72,  2.85, -0.08,  2.85,  3.70,  2.85], dtype=np.float64)
Q_INIT_ARM = np.array([0.0, -0.25, 0.0, -2.25, 0.0, 2.00, 0.785], dtype=np.float64)
Q_INIT = np.concatenate([Q_INIT_ARM, [0.0, 0.0]]).astype(np.float32)
PROMPT = "hover directly above the red cube"

# Build EXACT same scene & cameras as collect_unimodal_track.py
world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=DT_CTRL)
world.scene.add_default_ground_plane(z_position=-0.75)

stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(350.0)
sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
sun.CreateIntensityAttr(900.0)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 25.0, 0.0))

world.scene.add(FixedCuboid(prim_path="/World/Table", name="table", position=np.array([0.42, 0.0, -0.025]), scale=np.array([1.1, 1.3, 0.05]), color=np.array([0.42, 0.34, 0.26])))
target_cube = world.scene.add(VisualCuboid(prim_path="/World/TargetCube", name="target_cube", position=np.array([0.46, 0.0, CUBE_Z]), scale=np.array([0.055, 0.055, 0.055]), color=np.array([0.92, 0.08, 0.08])))

franka_prim = add_reference_to_stage(usd_path=USD_FILE, prim_path="/World/Franka")
if franka_prim.GetVariantSets().HasVariantSet("Physics"):
    franka_prim.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
link0_path = "/World/Franka/Geometry/panda_link0"
if stage.GetPrimAtPath(link0_path).IsValid():
    UsdPhysics.FixedJoint.Define(stage, "/World/FrankaBaseFixedJoint").CreateBody1Rel().SetTargets([link0_path])

art_root, hand_prim_path = None, None
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if not p.startswith("/World/Franka"): continue
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and art_root is None: art_root = p
    if p.endswith("panda_hand"): hand_prim_path = p
    if prim.IsA(UsdPhysics.RevoluteJoint):
        d = UsdPhysics.DriveAPI.Apply(prim, "angular")
        d.GetStiffnessAttr().Set(1400.0); d.GetDampingAttr().Set(130.0); d.GetMaxForceAttr().Set(87.0)
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        d = UsdPhysics.DriveAPI.Apply(prim, "linear")
        d.GetStiffnessAttr().Set(4000.0); d.GetDampingAttr().Set(200.0); d.GetMaxForceAttr().Set(70.0)

ext_cam_prim = UsdGeom.Camera.Define(stage, "/World/ExteriorCam")
ext_cam_prim.CreateFocalLengthAttr(13.0)
ext_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
view_mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.12, 0.0, 0.80), Gf.Vec3d(0.42, 0.0, 0.08), Gf.Vec3d(0.0, 0.0, 1.0))
UsdGeom.Xformable(ext_cam_prim.GetPrim()).AddTransformOp().Set(view_mat.GetInverse())
ext_cam = Camera(prim_path="/World/ExteriorCam", resolution=(224, 224))
wrist_cam = Camera(prim_path=f"{hand_prim_path}/WristCam", resolution=(224, 224))

franka = world.scene.add(SingleArticulation(prim_path=art_root, name="franka"))
world.reset()
ext_cam.initialize()
wrist_cam.initialize()
w_usd = UsdGeom.Camera(stage.GetPrimAtPath(f"{hand_prim_path}/WristCam"))
w_usd.GetFocalLengthAttr().Set(10.0)
w_usd.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 10.0))
wrist_cam.set_local_pose(
    translation=np.array([0.08, 0.0, 0.05]),
    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
    camera_axes="ros",
)
hand_xform = UsdGeom.Xformable(stage.GetPrimAtPath(hand_prim_path))

clients = [websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=p) for p in args.ports]
dummy_obs = {
    "observation/exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/joint_position": Q_INIT_ARM.astype(np.float32),
    "observation/gripper_position": np.array([1.0], dtype=np.float32),
    "prompt": PROMPT,
}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    [f.result() for f in [pool.submit(c.infer, dummy_obs) for c in clients]]
print("[TRACK_V2_EVAL] Both tracking v2 LoRA servers verified & ready!", flush=True)

def get_tip_pos():
    mat = hand_xform.ComputeLocalToWorldTransform(0)
    tip = mat.Transform(Gf.Vec3d(0.0, 0.0, 0.103))
    return np.array([tip[0], tip[1], tip[2]], dtype=np.float64)

def build_benchmark_trajectories(n_steps):
    ts = np.arange(n_steps) * DT_CTRL
    trajs = {}

    # 1. Fast Figure-8 Lissajous (~0.23 m/s peak)
    f8 = np.zeros((n_steps, 2), dtype=np.float64)
    f8[:, 0] = 0.470 + 0.070 * np.sin(2.0 * ts)
    f8[:, 1] = 0.180 * np.sin(1.0 * ts)
    trajs["Figure8_Fast"] = (f8, None)

    # 2. Sharp-Corner ZigZag (0.24 m/s, 6 abrupt reversals)
    wps = [
        np.array([0.470,  0.00]),
        np.array([0.535,  0.17]),
        np.array([0.400,  0.17]),
        np.array([0.535, -0.17]),
        np.array([0.400, -0.17]),
        np.array([0.535,  0.14]),
        np.array([0.405, -0.12]),
    ]
    zz = np.zeros((n_steps, 2), dtype=np.float64)
    pos = wps[0].copy()
    wi = 1
    speed = 0.24
    for k in range(n_steps):
        zz[k] = pos
        if wi < len(wps):
            diff = wps[wi] - pos
            dist = np.linalg.norm(diff)
            step_d = speed * DT_CTRL
            if dist <= step_d:
                pos = wps[wi].copy()
                wi += 1
            else:
                pos = pos + diff * (step_d / dist)
    trajs["ZigZag_Sharp"] = (zz, None)

    # 3. 6x Step-Jumps (jump 18-24 cm every 1.5s)
    jump_pts = [
        (0.470,  0.00),
        (0.530,  0.18),
        (0.405, -0.17),
        (0.530, -0.15),
        (0.405,  0.17),
        (0.520,  0.02),
        (0.410, -0.16),
    ]
    sj = np.zeros((n_steps, 2), dtype=np.float64)
    jump_steps = [75, 150, 225, 300, 375, 450]
    seg = 0
    for k in range(n_steps):
        if seg < len(jump_steps) and k >= jump_steps[seg]:
            seg += 1
        sj[k] = jump_pts[seg]
    trajs["StepJumps_6x"] = (sj, jump_steps)
    return trajs

def capture_obs():
    ext_rgb = ext_cam.get_rgba()[:, :, :3].astype(np.uint8)
    wrist_rgb = wrist_cam.get_rgba()[:, :, :3].astype(np.uint8)
    q_meas = franka.get_joint_positions()
    return {
        "observation/exterior_image_1_left": ext_rgb,
        "observation/wrist_image_left": wrist_rgb,
        "observation/joint_position": q_meas[:7].astype(np.float32),
        "observation/gripper_position": np.array([1.0], dtype=np.float32),
        "prompt": PROMPT,
    }

def sample_chunk_interp(chunk_entry, t_now):
    t_ref, actions = chunk_entry
    elapsed = max(0.0, t_now - t_ref)
    f = float(np.clip(elapsed * DROID_HZ, 0.0, actions.shape[0] - 1.0))
    i0 = int(np.floor(f))
    i1 = min(i0 + 1, actions.shape[0] - 1)
    alpha = f - i0
    v = (1.0 - alpha) * actions[i0, :7] + alpha * actions[i1, :7]
    return np.clip(v.astype(np.float64), -1.0, 1.0)

def run_track(regime_name, track_name, target_xy, jump_steps, mode_name, t_inf_steps, save_snap=False):
    world.reset()
    franka.set_joint_positions(Q_INIT)
    franka.set_joint_velocities(np.zeros(9, dtype=np.float32))
    franka.apply_action(ArticulationAction(joint_positions=Q_INIT))
    target_cube.set_world_pose(position=np.array([target_xy[0, 0], target_xy[0, 1], CUBE_Z], dtype=np.float32))
    for _ in range(15):
        world.step(render=True)

    q_ref = Q_INIT_ARM.copy()
    v_prev = np.zeros(7, dtype=np.float64)
    gpu_pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(2)]
    in_flight = []
    latest_chunks = {}
    dispatch_count = 0
    ws_lats_ms = []

    CHUNK8_STEPS = 27
    sync_waiting = False
    sync_chunk_remaining = 0

    if mode_name == "M1_Async":
        n_slots, period_steps, use_blend = 1, t_inf_steps, False
    elif mode_name == "M2_Interleave_Last":
        n_slots, period_steps, use_blend = 2, max(1, t_inf_steps // 2), False
    elif mode_name == "M2_Interleave_Bld2":
        n_slots, period_steps, use_blend = 2, max(1, t_inf_steps // 2), True
    elif mode_name == "M4_Interleave_Bld4":
        n_slots, period_steps, use_blend = 4, max(1, t_inf_steps // 4), True
    else:
        n_slots, period_steps, use_blend = 1, t_inf_steps, False

    def submit_gpu(phys_gid, obs):
        ts = time.perf_counter()
        res = clients[phys_gid].infer(obs)
        ws_lats_ms.append((time.perf_counter() - ts) * 1000.0)
        return res["actions"]

    ee_traj = np.zeros((N_STEPS, 3), dtype=np.float64)
    q_traj = np.zeros((N_STEPS, 7), dtype=np.float64)
    replan_jumps = []

    for step in range(N_STEPS):
        t_now = step * DT_CTRL
        target_cube.set_world_pose(position=np.array([target_xy[step, 0], target_xy[step, 1], CUBE_Z], dtype=np.float32))

        if mode_name == "M1_Chunk8_Sync":
            if (not sync_waiting) and (sync_chunk_remaining <= 0):
                obs = capture_obs()
                fut = gpu_pools[0].submit(submit_gpu, 0, obs)
                deliver = step + t_inf_steps
                in_flight.append((deliver, deliver * DT_CTRL, 0, fut))
                sync_waiting = True
        else:
            if step % period_steps == 0:
                obs = capture_obs()
                slot_id = dispatch_count % n_slots
                phys_gid = 0 if n_slots == 1 else (dispatch_count % 2)
                dispatch_count += 1
                fut = gpu_pools[phys_gid].submit(submit_gpu, phys_gid, obs)
                in_flight.append((step + t_inf_steps, t_now, slot_id, fut))

        arrived = False
        still_flying = []
        for deliver_step, t_ref, slot_id, fut in in_flight:
            if step >= deliver_step:
                actions = fut.result()
                latest_chunks[slot_id] = (t_ref, actions)
                arrived = True
                if mode_name == "M1_Chunk8_Sync":
                    sync_waiting = False
                    sync_chunk_remaining = CHUNK8_STEPS
            else:
                still_flying.append((deliver_step, t_ref, slot_id, fut))
        in_flight = still_flying

        if mode_name == "M1_Chunk8_Sync":
            if sync_waiting or len(latest_chunks) == 0:
                v_cmd = np.zeros(7, dtype=np.float64)
            else:
                v_cmd = sample_chunk_interp(latest_chunks[0], t_now)
                sync_chunk_remaining -= 1
        else:
            if len(latest_chunks) == 0:
                v_cmd = np.zeros(7, dtype=np.float64)
            elif use_blend and len(latest_chunks) >= 2:
                v_cmd = np.mean([sample_chunk_interp(ce, t_now) for ce in latest_chunks.values()], axis=0)
            else:
                newest_sid = max(latest_chunks.keys(), key=lambda k: latest_chunks[k][0])
                v_cmd = sample_chunk_interp(latest_chunks[newest_sid], t_now)

        v_cmd = np.clip(v_cmd, -V_MAX, V_MAX)
        if arrived and step > t_inf_steps:
            replan_jumps.append(float(np.linalg.norm(v_cmd - v_prev)))
        v_prev = v_cmd.copy()

        q_ref = np.clip(q_ref + v_cmd * DT_CTRL, Q_MIN, Q_MAX)
        franka.apply_action(ArticulationAction(joint_positions=np.concatenate([q_ref, [0.0, 0.0]]).astype(np.float32)))
        world.step(render=True)

        ee_traj[step] = get_tip_pos()
        q_traj[step] = franka.get_joint_positions()[:7].astype(np.float64)

        if save_snap and step == 220:
            Image.fromarray(ext_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/snap_{regime_name}_{track_name}_{mode_name}_ext.png")
            Image.fromarray(wrist_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/snap_{regime_name}_{track_name}_{mode_name}_wrist.png")

    for _, _, _, fut in in_flight:
        fut.result()
    for p in gpu_pools:
        p.shutdown(wait=True)

    err_xy = np.linalg.norm(ee_traj[:, :2] - target_xy, axis=1)
    err_eval = err_xy[35:]  # after 0.7s initial lock
    ee_vel = np.diff(ee_traj[35:], axis=0) / DT_CTRL
    ee_acc = np.diff(ee_vel, axis=0) / DT_CTRL
    ee_jerk = np.diff(ee_acc, axis=0) / DT_CTRL
    q_vel = np.diff(q_traj[35:], axis=0) / DT_CTRL
    q_acc = np.diff(q_vel, axis=0) / DT_CTRL
    q_jerk = np.diff(q_acc, axis=0) / DT_CTRL

    react_list, settle_list = [], []
    if jump_steps is not None:
        for js in jump_steps:
            p0 = ee_traj[js, :2]
            tgt = target_xy[js]
            d_vec = tgt - p0
            u_dir = d_vec / (np.linalg.norm(d_vec) + 1e-9)
            r_ms, s_ms = None, None
            for k in range(js, min(js + 75, N_STEPS)):
                prog = float(np.dot(ee_traj[k, :2] - p0, u_dir))
                if r_ms is None and prog > 0.015:
                    r_ms = (k - js) * DT_CTRL * 1000.0
                if s_ms is None and err_xy[k] < 0.040:
                    s_ms = (k - js) * DT_CTRL * 1000.0
            if r_ms is not None: react_list.append(r_ms)
            if s_ms is not None: settle_list.append(s_ms)

    rec = {
        "regime": regime_name,
        "track": track_name,
        "mode": mode_name,
        "t_inf_ms": int(t_inf_steps * DT_CTRL * 1000),
        "err_mean_cm": round(float(np.mean(err_eval) * 100.0), 2),
        "err_p95_cm": round(float(np.percentile(err_eval, 95) * 100.0), 2),
        "lock_5cm_pct": round(float(np.mean(err_eval < 0.05) * 100.0), 1),
        "lock_8cm_pct": round(float(np.mean(err_eval < 0.08) * 100.0), 1),
        "react_ms": round(float(np.mean(react_list)), 1) if react_list else None,
        "settle_ms": round(float(np.mean(settle_list)), 1) if settle_list else None,
        "settle_cnt": len(settle_list) if jump_steps is not None else None,
        "replan_jump_mean": round(float(np.mean(replan_jumps)) if replan_jumps else 0.0, 4),
        "replan_jump_max": round(float(np.max(replan_jumps)) if replan_jumps else 0.0, 4),
        "ee_rms_jerk": round(float(np.sqrt(np.mean(np.sum(ee_jerk ** 2, axis=1)))), 2),
        "q_rms_jerk": round(float(np.sqrt(np.mean(np.sum(q_jerk ** 2, axis=1)))), 2),
        "ws_infer_ms": round(float(np.mean(ws_lats_ms)) if ws_lats_ms else 0.0, 1),
    }
    print(f"[TRACK_V2_RES] {json.dumps(rec)}", flush=True)
    return rec, ee_traj[:, :2], err_xy

trajs = build_benchmark_trajectories(N_STEPS)
all_recs = []
save_arrays = {}

regimes = [
    ("Dual4090_120ms", 6,  ["M1_Chunk8_Sync", "M1_Async", "M2_Interleave_Last", "M2_Interleave_Bld2"]),
    ("SlowGPU_240ms",  12, ["M1_Chunk8_Sync", "M1_Async", "M2_Interleave_Bld2", "M4_Interleave_Bld4"]),
]

t_all = time.time()
for rname, t_steps, mode_list in regimes:
    print(f"\n=== REGIME: {rname} (T_inf={t_steps*20}ms) ===", flush=True)
    for tname, (txy, jsteps) in trajs.items():
        save_arrays[f"target_{tname}"] = txy
        for mode in mode_list:
            rec, ee_xy, err_xy = run_track(rname, tname, txy, jsteps, mode, t_steps, save_snap=(rname == "Dual4090_120ms" and tname == "Figure8_Fast"))
            all_recs.append(rec)
            save_arrays[f"ee_{rname}_{tname}_{mode}"] = ee_xy
            save_arrays[f"err_{rname}_{tname}_{mode}"] = err_xy

with open(f"{OUT_DIR}/tracking_metrics.json", "w") as f:
    json.dump({"records": all_recs, "elapsed_s": round(time.time() - t_all, 1)}, f, indent=2)
np.savez_compressed(f"{OUT_DIR}/tracking_trajectories.npz", **save_arrays)

print(f"[TRACK_V2_EVAL] ALL 24 ROLLOUTS DONE in {time.time() - t_all:.1f}s -> {OUT_DIR}", flush=True)
app.close()
