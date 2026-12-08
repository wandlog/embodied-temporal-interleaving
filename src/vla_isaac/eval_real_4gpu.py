"""
REAL 4 x RTX 4090 Interleaving Closed-Loop Tracking Benchmark in Isaac Sim 6.2 (100 Hz servo, DT_CTRL=0.01s):
Uses 4 real independent pi05_droid_track_v2_lora WebSocket servers on GPUs 0,1,2,3 (ports 8010-8013)!
T_inf = 120 ms (12 steps @ 100Hz):
  - M=1 Async:     120 ms refresh (8.33 Hz)
  - M=2 Interleave: 60 ms refresh (16.67 Hz) -> GPUs 0,1
  - M=4 Interleave: 30 ms refresh (33.33 Hz) -> GPUs 0,1,2,3 (REAL 4-GPU ROUND ROBIN!)
Evaluates 4 tracks (1.0x_Med, 1.5x_Fast, ZigZag_Sharp, StepJumps_6x) across 7 modes,
AND records a real 3D 2x2 side-by-side MP4 video on 1.5x_Fast Figure-8!
"""
import concurrent.futures
import json
import os
import subprocess
import time
import cv2
import numpy as np

t_boot = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 640, "height": 480})
print(f"[4GPU_SIM] Isaac Sim 6.2 booted in {time.time() - t_boot:.2f}s", flush=True)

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
OUT_DIR = f"{PROJ}/outputs/track_4gpu"
VID_DIR = f"{PROJ}/outputs/videos"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(VID_DIR, exist_ok=True)

# 100 Hz control loop (exact 10ms tick -> 120ms=12, 60ms=6, 30ms=3!)
DT_CTRL = 0.01
PHYSICS_DT = 0.005    # 200 Hz physics (2 substeps per 10ms tick)
DROID_HZ = 15.0
T_INF_STEPS = 12      # 120 ms real LoRA latency
V_MAX = 0.95
N_STEPS = 1000        # 10.0 seconds @ 100 Hz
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

hd_cam_prim = UsdGeom.Camera.Define(stage, "/World/ViewerCamHD")
hd_cam_prim.CreateFocalLengthAttr(14.0)
hd_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
view_hd = Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.08, 0.28, 0.72), Gf.Vec3d(0.45, 0.0, 0.08), Gf.Vec3d(0.0, 0.0, 1.0))
UsdGeom.Xformable(hd_cam_prim.GetPrim()).AddTransformOp().Set(view_hd.GetInverse())
hd_cam = Camera(prim_path="/World/ViewerCamHD", resolution=(448, 448))

wrist_cam = Camera(prim_path=f"{hand_prim_path}/WristCam", resolution=(224, 224))

franka = world.scene.add(SingleArticulation(prim_path=art_root, name="franka"))
world.reset()
ext_cam.initialize()
hd_cam.initialize()
wrist_cam.initialize()
w_usd = UsdGeom.Camera(stage.GetPrimAtPath(f"{hand_prim_path}/WristCam"))
w_usd.GetFocalLengthAttr().Set(10.0)
w_usd.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 10.0))
wrist_cam.set_local_pose(translation=np.array([0.08, 0.0, 0.05]), orientation=np.array([1.0, 0.0, 0.0, 0.0]), camera_axes="ros")
hand_xform = UsdGeom.Xformable(stage.GetPrimAtPath(hand_prim_path))

clients = [websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=p) for p in [8010, 8011, 8012, 8013]]
dummy_obs = {
    "observation/exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/joint_position": Q_INIT_ARM.astype(np.float32),
    "observation/gripper_position": np.array([1.0], dtype=np.float32),
    "prompt": PROMPT,
}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    [f.result() for f in [pool.submit(c.infer, dummy_obs) for c in clients]]
print("[4GPU_SIM] All 4 real RTX 4090 servers verified!", flush=True)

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
    i0 = int(np.floor(f)); i1 = min(i0 + 1, actions.shape[0] - 1); a = f - i0
    return np.clip(((1.0 - a) * actions[i0, :7] + a * actions[i1, :7]).astype(np.float64), -1.0, 1.0)

def build_tracks(n_steps):
    ts = np.arange(n_steps) * DT_CTRL
    tr = {}
    for lbl, w in [("Fig8_1.0x", 1.0), ("Fig8_1.5x", 1.5)]:
        arr = np.zeros((n_steps, 2), dtype=np.float64)
        arr[:, 0] = 0.470 + 0.070 * np.sin(2.0 * w * ts)
        arr[:, 1] = 0.180 * np.sin(1.0 * w * ts)
        tr[lbl] = (arr, None)

    wps = [np.array([0.470, 0.00]), np.array([0.535, 0.17]), np.array([0.400, 0.17]), np.array([0.535, -0.17]), np.array([0.400, -0.17]), np.array([0.535, 0.14]), np.array([0.405, -0.12])]
    zz = np.zeros((n_steps, 2), dtype=np.float64)
    pos = wps[0].copy(); wi = 1; speed = 0.24
    for k in range(n_steps):
        zz[k] = pos
        if wi < len(wps):
            diff = wps[wi] - pos; dist = np.linalg.norm(diff); step_d = speed * DT_CTRL
            if dist <= step_d: pos = wps[wi].copy(); wi += 1
            else: pos = pos + diff * (step_d / dist)
    tr["ZigZag_Sharp"] = (zz, None)

    jump_pts = [(0.470, 0.00), (0.530, 0.18), (0.405, -0.17), (0.530, -0.15), (0.405, 0.17), (0.520, 0.02), (0.410, -0.16)]
    sj = np.zeros((n_steps, 2), dtype=np.float64)
    jsteps = [150, 300, 450, 600, 750, 900]
    seg = 0
    for k in range(n_steps):
        if seg < len(jsteps) and k >= jsteps[seg]: seg += 1
        sj[k] = jump_pts[seg]
    tr["StepJumps_6x"] = (sj, jsteps)
    return tr

def run_mode(track_name, target_xy, jump_steps, mode_name, record_vid_title=None, title_bgr=(255,255,255)):
    world.reset()
    franka.set_joint_positions(Q_INIT)
    franka.set_joint_velocities(np.zeros(9, dtype=np.float32))
    franka.apply_action(ArticulationAction(joint_positions=Q_INIT))
    target_cube.set_world_pose(position=np.array([target_xy[0, 0], target_xy[0, 1], CUBE_Z], dtype=np.float32))
    for _ in range(20):
        world.step(render=True)

    q_ref = Q_INIT_ARM.copy()
    v_prev = np.zeros(7, dtype=np.float64)
    gpu_pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(4)]
    in_flight, chunk_buf = [], []
    dispatch_count = 0
    ws_lats = []

    CHUNK8_STEPS = 53  # 0.533s @ 100Hz
    sync_waiting = False
    sync_rem = 0
    t_inf_s = T_INF_STEPS * DT_CTRL  # 0.12s

    # Map mode -> (n_gpus, period_steps, tau_s, fade_s)
    cfg_map = {
        "M1_Chunk8_Sync":    (1, 12, None,  0.0),
        "M1_Async_8.3Hz":    (1, 12, None,  0.0),
        "M2_Last_16.7Hz":    (2,  6, None,  0.0),
        "M2_ExpFade_16.7Hz": (2,  6, 0.050, 0.040),
        "M4_Last_33.3Hz":    (4,  3, None,  0.0),
        "M4_ExpDecay_33.3Hz":(4,  3, 0.025, 0.0),
        "M4_ExpFade_33.3Hz": (4,  3, 0.040, 0.030),
    }
    n_gpus, period_steps, tau_s, fade_s = cfg_map[mode_name]

    def submit_gpu(gid, obs):
        ts0 = time.perf_counter()
        res = clients[gid].infer(obs)
        ws_lats.append((time.perf_counter() - ts0) * 1000.0)
        return res["actions"]

    ee_traj = np.zeros((N_STEPS, 3), dtype=np.float64)
    q_traj  = np.zeros((N_STEPS, 7), dtype=np.float64)
    replan_jumps = []
    vid_frames = []
    prev_tip = get_tip_pos()

    for step in range(N_STEPS):
        t_now = step * DT_CTRL
        target_cube.set_world_pose(position=np.array([target_xy[step, 0], target_xy[step, 1], CUBE_Z], dtype=np.float32))

        if mode_name == "M1_Chunk8_Sync":
            if (not sync_waiting) and (sync_rem <= 0):
                obs = capture_obs()
                deliver = step + T_INF_STEPS
                in_flight.append((deliver, deliver * DT_CTRL, gpu_pools[0].submit(submit_gpu, 0, obs)))
                sync_waiting = True
        else:
            if step % period_steps == 0:
                obs = capture_obs()
                gid = dispatch_count % n_gpus
                dispatch_count += 1
                in_flight.append((step + T_INF_STEPS, t_now, gpu_pools[gid].submit(submit_gpu, gid, obs)))

        arrived = False
        still = []
        for deliver_step, t_ref, fut in in_flight:
            if step >= deliver_step:
                chunk_buf.append((t_ref, t_now, fut.result()))
                if len(chunk_buf) > 8: chunk_buf = chunk_buf[-8:]
                arrived = True
                if mode_name == "M1_Chunk8_Sync":
                    sync_waiting = False
                    sync_rem = CHUNK8_STEPS
            else:
                still.append((deliver_step, t_ref, fut))
        in_flight = still

        paused = False
        if mode_name == "M1_Chunk8_Sync":
            if sync_waiting or len(chunk_buf) == 0:
                v_cmd = np.zeros(7, dtype=np.float64); paused = True
            else:
                v_cmd = sample_chunk_interp(chunk_buf[-1][0], chunk_buf[-1][2], t_now)
                sync_rem -= 1
        elif len(chunk_buf) == 0:
            v_cmd = np.zeros(7, dtype=np.float64)
        elif tau_s is None:
            v_cmd = sample_chunk_interp(chunk_buf[-1][0], chunk_buf[-1][2], t_now)
        else:
            w_sum = 0.0; v_acc = np.zeros(7, dtype=np.float64)
            for t_cap, t_arr, acts in chunk_buf:
                age = max(0.0, t_now - t_cap)
                if age > 0.85: continue
                w = np.exp(-max(0.0, age - t_inf_s) / tau_s)
                if fade_s > 0.0 and len(chunk_buf) >= 2:
                    sa = max(0.0, t_now - t_arr)
                    if sa < fade_s: w *= (0.25 + 0.75 * (sa / fade_s))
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

        tip = get_tip_pos()
        ee_traj[step] = tip
        q_traj[step] = franka.get_joint_positions()[:7].astype(np.float64)

        if record_vid_title is not None and step % 4 == 0:  # 25 fps exact 1.0x real-time!
            spd = float(np.linalg.norm(tip[:2] - prev_tip[:2]) / (4 * DT_CTRL)) if step > 0 else 0.0
            prev_tip = tip
            err_cm = float(np.linalg.norm(tip[:2] - target_xy[step]) * 100.0)
            rgb = hd_cam.get_rgba()[:, :, :3].astype(np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (0, 0), (448, 54), (20, 22, 28), -1)
            cv2.putText(bgr, record_vid_title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, title_bgr, 2, cv2.LINE_AA)
            cv2.putText(bgr, f"t={t_now:4.1f}s | Err: {err_cm:4.1f} cm | v={spd:4.2f} m/s", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
            if paused and step > 20:
                cv2.rectangle(bgr, (295, 60), (440, 88), (30, 30, 220), -1)
                cv2.putText(bgr, "SYNC STALL", (306, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            vid_frames.append(bgr)

    for _, _, fut in in_flight: fut.result()
    for p in gpu_pools: p.shutdown(wait=True)

    # Subsample 100Hz -> 50Hz (every 2 steps) for exact apples-to-apples Jerk derivative scale with prior 50Hz runs!
    ee_50 = ee_traj[::2]; q_50 = q_traj[::2]; tgt_50 = target_xy[::2]
    err_xy = np.linalg.norm(ee_50[:, :2] - tgt_50, axis=1)
    err_eval = err_xy[35:]
    dt50 = 0.02
    ee_jerk = np.diff(np.diff(np.diff(ee_50[35:], axis=0)/dt50, axis=0)/dt50, axis=0)/dt50
    q_jerk  = np.diff(np.diff(np.diff(q_50[35:],  axis=0)/dt50, axis=0)/dt50, axis=0)/dt50

    tgt_y = tgt_50[35:, 1]; ee_y = ee_50[35:, 1]
    best_lag, best_c = 0, -1.0
    for lag in range(0, 45):
        c = float(np.corrcoef(tgt_y[:-lag or None], ee_y[lag:])[0, 1])
        if c > best_c: best_c, best_lag = c, lag

    react_l, settle_l = [], []
    if jump_steps is not None:
        for js in [j // 2 for j in jump_steps]:
            p0 = ee_50[js, :2]; tgt = tgt_50[js]; d_v = tgt - p0; u = d_v / (np.linalg.norm(d_v) + 1e-9)
            rm, sm = None, None
            for k in range(js, min(js + 75, len(ee_50))):
                if rm is None and float(np.dot(ee_50[k, :2] - p0, u)) > 0.015: rm = (k - js) * 20.0
                if sm is None and err_xy[k] < 0.040: sm = (k - js) * 20.0
            if rm is not None: react_l.append(rm)
            if sm is not None: settle_l.append(sm)

    rec = {
        "track": track_name,
        "mode": mode_name,
        "n_gpus": n_gpus,
        "refresh_hz": round(100.0 / period_steps, 1) if mode_name != "M1_Chunk8_Sync" else 1.5,
        "err_mean_cm": round(float(np.mean(err_eval) * 100.0), 2),
        "err_p95_cm": round(float(np.percentile(err_eval, 95) * 100.0), 2),
        "lock_5cm_pct": round(float(np.mean(err_eval < 0.05) * 100.0), 1),
        "lock_8cm_pct": round(float(np.mean(err_eval < 0.08) * 100.0), 1),
        "lag_y_ms": int(best_lag * 20),
        "corr_y": round(best_c, 3),
        "react_ms": round(float(np.mean(react_l)), 1) if react_l else None,
        "settle_ms": round(float(np.mean(settle_l)), 1) if settle_l else None,
        "settle_cnt": len(settle_l) if jump_steps is not None else None,
        "replan_jump_mean": round(float(np.mean(replan_jumps)), 4),
        "replan_jump_max": round(float(np.max(replan_jumps)), 4),
        "ee_rms_jerk": round(float(np.sqrt(np.mean(np.sum(ee_jerk ** 2, axis=1)))), 2),
        "q_rms_jerk": round(float(np.sqrt(np.mean(np.sum(q_jerk ** 2, axis=1)))), 2),
        "ws_infer_ms": round(float(np.mean(ws_lats)), 1),
    }
    print(f"[4GPU_RES] {json.dumps(rec)}", flush=True)
    return rec, ee_50[:, :2], err_xy, vid_frames

tracks = build_tracks(N_STEPS)
modes = [
    "M1_Chunk8_Sync",
    "M1_Async_8.3Hz",
    "M2_Last_16.7Hz",
    "M2_ExpFade_16.7Hz",
    "M4_Last_33.3Hz",
    "M4_ExpDecay_33.3Hz",
    "M4_ExpFade_33.3Hz",
]
vid_specs = {
    "M1_Chunk8_Sync":    ("1. M1 Sync (OpenPi Default)",         (90, 90, 255)),
    "M1_Async_8.3Hz":    ("2. M1 Async (1x 4090, 8.3 Hz)",       (60, 180, 255)),
    "M2_ExpFade_16.7Hz": ("3. M2 ExpFade (2x 4090, 16.7 Hz)",    (240, 190, 60)),
    "M4_ExpFade_33.3Hz": ("4. M4 ExpFade (4x 4090, 33.3 Hz!)",   (85, 240, 110)),
}

all_recs = []
save_arr = {}
vid_quads = {}
t_all = time.time()

for tname, (txy, jsteps) in tracks.items():
    save_arr[f"target_{tname}"] = txy[::2]
    print(f"\n=== TRACK: {tname} ===", flush=True)
    for m in modes:
        vtitle, vbgr = vid_specs[m] if (tname == "Fig8_1.5x" and m in vid_specs) else (None, (255,255,255))
        rec, ee50, err50, vframes = run_mode(tname, txy, jsteps, m, record_vid_title=vtitle, title_bgr=vbgr)
        all_recs.append(rec)
        save_arr[f"ee_{tname}_{m}"] = ee50
        save_arr[f"err_{tname}_{m}"] = err50
        if vframes:
            vid_quads[m] = vframes

# Stitch real 3D 2x2 side-by-side MP4 video!
raw_mp4 = f"{VID_DIR}/franka_3d_4gpu_fast15x_raw.mp4"
out_mp4 = f"{VID_DIR}/franka_3d_4gpu_fast15x_2x2.mp4"
f0 = vid_quads["M1_Chunk8_Sync"]
f1 = vid_quads["M1_Async_8.3Hz"]
f2 = vid_quads["M2_ExpFade_16.7Hz"]
f3 = vid_quads["M4_ExpFade_33.3Hz"]
wtr = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (896, 896))
for i in range(len(f0)):
    grid = np.vstack([np.hstack([f0[i], f1[i]]), np.hstack([f2[i], f3[i]])])
    cv2.line(grid, (448, 0), (448, 896), (255, 255, 255), 2)
    cv2.line(grid, (0, 448), (896, 448), (255, 255, 255), 2)
    wtr.write(grid)
wtr.release()
if subprocess.call(["which", "ffmpeg"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
    subprocess.check_call(["ffmpeg", "-y", "-i", raw_mp4, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_mp4], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_mp4)
else:
    os.rename(raw_mp4, out_mp4)
print(f"[4GPU_SIM] SAVED 3D 2x2 VIDEO -> {out_mp4} ({os.path.getsize(out_mp4)/1024/1024:.2f} MB)", flush=True)

with open(f"{OUT_DIR}/metrics_4gpu.json", "w") as f:
    json.dump({"records": all_recs, "elapsed_s": round(time.time() - t_all, 1)}, f, indent=2)
np.savez_compressed(f"{OUT_DIR}/trajectories_4gpu.npz", **save_arr)
print(f"[4GPU_SIM] ALL 28 ROLLOUTS + 3D VIDEO DONE in {time.time() - t_all:.1f}s!", flush=True)
app.close()
