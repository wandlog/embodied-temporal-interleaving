"""
Speed-Sweep Moving-Target Tracking Evaluation on Dual RTX 4090 (T_inf = 120 ms).
Sweeps Figure-8 speed: 0.5x (~0.11 m/s), 1.0x (~0.23 m/s), 1.5x (~0.34 m/s), 2.0x (~0.45 m/s)
across 5 modes: M1_Chunk8_Sync, M1_Async, M2_Interleave_Last, M2_ExpDecay_tau35, M2_ExpFade_tau50.
"""
import concurrent.futures
import json
import os
import time
import numpy as np

t_boot = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 640, "height": 480})
print(f"[SPEED_SWEEP] Isaac Sim booted in {time.time() - t_boot:.2f}s", flush=True)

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
OUT_DIR = f"{PROJ}/outputs/track_speed_sweep"
os.makedirs(OUT_DIR, exist_ok=True)

DT_CTRL = 0.02
PHYSICS_DT = 0.005
DROID_HZ = 15.0
T_INF_STEPS = 6       # 120 ms real dual-4090 LoRA latency
V_MAX = 0.95
N_STEPS = 500         # 10.0 seconds per speed
CUBE_Z = 0.0275

Q_MIN = np.array([-2.85, -1.72, -2.85, -3.02, -2.85, -0.01, -2.85], dtype=np.float64)
Q_MAX = np.array([ 2.85,  1.72,  2.85, -0.08,  2.85,  3.70,  2.85], dtype=np.float64)
Q_INIT_ARM = np.array([0.0, -0.25, 0.0, -2.25, 0.0, 2.00, 0.785], dtype=np.float64)
Q_INIT = np.concatenate([Q_INIT_ARM, [0.0, 0.0]]).astype(np.float32)
PROMPT = "hover directly above the red cube"

world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=DT_CTRL)
world.scene.add_default_ground_plane(z_position=-0.75)
stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(350.0)
sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
sun.CreateIntensityAttr(900.0)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 25.0, 0.0))

world.scene.add(FixedCuboid(prim_path="/World/Table", name="table", position=np.array([0.42, 0.0, -0.025]), scale=np.array([1.1, 1.3, 0.05]), color=np.array([0.42, 0.34, 0.26])))
target_cube = world.scene.add(VisualCuboid(prim_path="/World/TargetCube", name="target_cube", position=np.array([0.47, 0.0, CUBE_Z]), scale=np.array([0.055, 0.055, 0.055]), color=np.array([0.92, 0.08, 0.08])))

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
wrist_cam.set_local_pose(translation=np.array([0.08, 0.0, 0.05]), orientation=np.array([1.0, 0.0, 0.0, 0.0]), camera_axes="ros")
hand_xform = UsdGeom.Xformable(stage.GetPrimAtPath(hand_prim_path))

clients = [websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=p) for p in [8010, 8011]]
dummy_obs = {
    "observation/exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/joint_position": Q_INIT_ARM.astype(np.float32),
    "observation/gripper_position": np.array([1.0], dtype=np.float32),
    "prompt": PROMPT,
}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    [f.result() for f in [pool.submit(c.infer, dummy_obs) for c in clients]]
print("[SPEED_SWEEP] Servers verified!", flush=True)

def get_tip_pos():
    mat = hand_xform.ComputeLocalToWorldTransform(0)
    tip = mat.Transform(Gf.Vec3d(0.0, 0.0, 0.103))
    return np.array([tip[0], tip[1], tip[2]], dtype=np.float64)

def capture_obs():
    return {
        "observation/exterior_image_1_left": ext_cam.get_rgba()[:, :, :3].astype(np.uint8),
        "observation/wrist_image_left": wrist_cam.get_rgba()[:, :, :3].astype(np.uint8),
        "observation/joint_position": franka.get_joint_positions()[:7].astype(np.float32),
        "observation/gripper_position": np.array([1.0], dtype=np.float32),
        "prompt": PROMPT,
    }

def sample_chunk_interp(t_ref, actions, t_now):
    elapsed = max(0.0, t_now - t_ref)
    f = float(np.clip(elapsed * DROID_HZ, 0.0, actions.shape[0] - 1.0))
    i0 = int(np.floor(f))
    i1 = min(i0 + 1, actions.shape[0] - 1)
    a = f - i0
    v = (1.0 - a) * actions[i0, :7] + a * actions[i1, :7]
    return np.clip(v.astype(np.float64), -1.0, 1.0)

def run_rollout(speed_label, omega, target_xy, mode_name):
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
    chunk_buf = []
    dispatch_count = 0

    CHUNK8_STEPS = 27
    sync_waiting = False
    sync_chunk_remaining = 0
    t_inf_s = T_INF_STEPS * DT_CTRL

    def submit_gpu(phys_gid, obs):
        return clients[phys_gid].infer(obs)["actions"]

    ee_traj = np.zeros((N_STEPS, 3), dtype=np.float64)
    q_traj = np.zeros((N_STEPS, 7), dtype=np.float64)
    replan_jumps = []

    for step in range(N_STEPS):
        t_now = step * DT_CTRL
        target_cube.set_world_pose(position=np.array([target_xy[step, 0], target_xy[step, 1], CUBE_Z], dtype=np.float32))

        if mode_name == "M1_Chunk8_Sync":
            if (not sync_waiting) and (sync_chunk_remaining <= 0):
                obs = capture_obs()
                deliver = step + T_INF_STEPS
                fut = gpu_pools[0].submit(submit_gpu, 0, obs)
                in_flight.append((deliver, deliver * DT_CTRL, fut))
                sync_waiting = True
        else:
            period = T_INF_STEPS if mode_name == "M1_Async" else (T_INF_STEPS // 2)
            if step % period == 0:
                obs = capture_obs()
                phys_gid = 0 if mode_name == "M1_Async" else (dispatch_count % 2)
                dispatch_count += 1
                fut = gpu_pools[phys_gid].submit(submit_gpu, phys_gid, obs)
                in_flight.append((step + T_INF_STEPS, t_now, fut))

        arrived = False
        still_flying = []
        for deliver_step, t_ref, fut in in_flight:
            if step >= deliver_step:
                actions = fut.result()
                chunk_buf.append((t_ref, t_now, actions))
                if len(chunk_buf) > 5:
                    chunk_buf = chunk_buf[-5:]
                arrived = True
                if mode_name == "M1_Chunk8_Sync":
                    sync_waiting = False
                    sync_chunk_remaining = CHUNK8_STEPS
            else:
                still_flying.append((deliver_step, t_ref, fut))
        in_flight = still_flying

        if mode_name == "M1_Chunk8_Sync":
            if sync_waiting or len(chunk_buf) == 0:
                v_cmd = np.zeros(7, dtype=np.float64)
            else:
                v_cmd = sample_chunk_interp(chunk_buf[-1][0], chunk_buf[-1][2], t_now)
                sync_chunk_remaining -= 1
        elif len(chunk_buf) == 0:
            v_cmd = np.zeros(7, dtype=np.float64)
        elif mode_name in ("M1_Async", "M2_Interleave_Last"):
            v_cmd = sample_chunk_interp(chunk_buf[-1][0], chunk_buf[-1][2], t_now)
        else:
            tau_s = 0.035 if mode_name == "M2_ExpDecay_tau35" else 0.050
            fade_in_s = 0.040 if mode_name == "M2_ExpFade_tau50" else 0.0
            w_sum = 0.0
            v_acc = np.zeros(7, dtype=np.float64)
            for t_cap, t_arr, acts in chunk_buf:
                age = max(0.0, t_now - t_cap)
                if age > 0.85: continue
                w = np.exp(-max(0.0, age - t_inf_s) / tau_s)
                if fade_in_s > 0.0 and len(chunk_buf) >= 2:
                    since_arr = max(0.0, t_now - t_arr)
                    if since_arr < fade_in_s:
                        w *= (0.25 + 0.75 * (since_arr / fade_in_s))
                v_acc += w * sample_chunk_interp(t_cap, acts, t_now)
                w_sum += w
            v_cmd = v_acc / max(w_sum, 1e-9)

        v_cmd = np.clip(v_cmd, -V_MAX, V_MAX)
        if arrived and step > T_INF_STEPS:
            replan_jumps.append(float(np.linalg.norm(v_cmd - v_prev)))
        v_prev = v_cmd.copy()

        q_ref = np.clip(q_ref + v_cmd * DT_CTRL, Q_MIN, Q_MAX)
        franka.apply_action(ArticulationAction(joint_positions=np.concatenate([q_ref, [0.0, 0.0]]).astype(np.float32)))
        world.step(render=True)

        ee_traj[step] = get_tip_pos()
        q_traj[step] = franka.get_joint_positions()[:7].astype(np.float64)

    for _, _, fut in in_flight:
        fut.result()
    for p in gpu_pools:
        p.shutdown(wait=True)

    err_xy = np.linalg.norm(ee_traj[:, :2] - target_xy, axis=1)
    err_eval = err_xy[35:]
    ee_vel = np.diff(ee_traj[35:], axis=0) / DT_CTRL
    ee_acc = np.diff(ee_vel, axis=0) / DT_CTRL
    ee_jerk = np.diff(ee_acc, axis=0) / DT_CTRL
    q_vel = np.diff(q_traj[35:], axis=0) / DT_CTRL
    q_acc = np.diff(q_vel, axis=0) / DT_CTRL
    q_jerk = np.diff(q_acc, axis=0) / DT_CTRL

    tgt_y = target_xy[35:, 1]; ee_y = ee_traj[35:, 1]
    best_lag, best_c = 0, -1.0
    for lag in range(0, 45):
        c = float(np.corrcoef(tgt_y[:-lag or None], ee_y[lag:])[0, 1])
        if c > best_c: best_c, best_lag = c, lag

    peak_v = float(np.max(np.linalg.norm(np.diff(target_xy, axis=0) / DT_CTRL, axis=1)))
    rec = {
        "speed": speed_label,
        "omega": omega,
        "peak_v_mps": round(peak_v, 3),
        "mode": mode_name,
        "err_mean_cm": round(float(np.mean(err_eval) * 100.0), 2),
        "err_p95_cm": round(float(np.percentile(err_eval, 95) * 100.0), 2),
        "lock_5cm_pct": round(float(np.mean(err_eval < 0.05) * 100.0), 1),
        "lock_8cm_pct": round(float(np.mean(err_eval < 0.08) * 100.0), 1),
        "lag_y_ms": int(best_lag * 20),
        "corr_y": round(best_c, 3),
        "replan_jump_mean": round(float(np.mean(replan_jumps)), 4),
        "ee_rms_jerk": round(float(np.sqrt(np.mean(np.sum(ee_jerk ** 2, axis=1)))), 2),
        "q_rms_jerk": round(float(np.sqrt(np.mean(np.sum(q_jerk ** 2, axis=1)))), 2),
    }
    print(f"[SPEED_RES] {json.dumps(rec)}", flush=True)
    return rec, ee_traj[:, :2], err_xy

ts = np.arange(N_STEPS) * DT_CTRL
speeds = [
    ("0.5x_Slow",    0.5),
    ("1.0x_Medium",  1.0),
    ("1.5x_Fast",    1.5),
    ("2.0x_Extreme", 2.0),
]
modes = ["M1_Chunk8_Sync", "M1_Async", "M2_Interleave_Last", "M2_ExpDecay_tau35", "M2_ExpFade_tau50"]

all_recs = []
save_arrays = {}
t_all = time.time()
for slbl, w in speeds:
    txy = np.zeros((N_STEPS, 2), dtype=np.float64)
    txy[:, 0] = 0.470 + 0.070 * np.sin(2.0 * w * ts)
    txy[:, 1] = 0.180 * np.sin(1.0 * w * ts)
    save_arrays[f"target_{slbl}"] = txy
    print(f"\n=== SPEED: {slbl} (omega={w}) ===", flush=True)
    for m in modes:
        rec, ee_xy, err_xy = run_rollout(slbl, w, txy, m)
        all_recs.append(rec)
        save_arrays[f"ee_{slbl}_{m}"] = ee_xy
        save_arrays[f"err_{slbl}_{m}"] = err_xy

with open(f"{OUT_DIR}/speed_metrics.json", "w") as f:
    json.dump({"records": all_recs, "elapsed_s": round(time.time() - t_all, 1)}, f, indent=2)
np.savez_compressed(f"{OUT_DIR}/speed_trajectories.npz", **save_arrays)
print(f"[SPEED_SWEEP] ALL 20 ROLLOUTS DONE in {time.time() - t_all:.1f}s!", flush=True)
app.close()
