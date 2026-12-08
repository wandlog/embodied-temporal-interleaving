"""
Full-Task End-to-End Closed-Loop Evaluation in Isaac Sim 6.2 with LoRA Fine-Tuned pi05_droid:
Task: Pick randomized red cube -> lift over 9cm blue obstacle bar -> cross over -> place on green pad -> retreat.

Runs 3 rigorous benchmarks in a single Isaac Sim session:
  1) StaticHurdle  (real 2x4090 LoRA T_inf=120ms): M1_Chunk8_Sync vs M1_Async vs M2_Interleave_Last vs M2_Interleave_Bld2
  2) DynamicHurdle (real 2x4090 LoRA T_inf=120ms, cube shifts mid-reach at t=1.30s): same 4 modes
  3) SlowGPU_240ms (T_inf=240ms simulating RTX 3070/3080 latency): M1_Chunk8_Sync vs M1_Async vs M2_Interleave_Bld2 vs M4_Interleave_Bld4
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
parser.add_argument("--n-static", type=int, default=12)
parser.add_argument("--n-dynamic", type=int, default=8)
parser.add_argument("--n-slow240", type=int, default=5)
parser.add_argument("--seed", type=int, default=999)
parser.add_argument("--tag", type=str, default="full_v1")
args = parser.parse_args()

t_boot = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 640, "height": 480})
print(f"[EVAL] Isaac Sim 6.2 booted in {time.time() - t_boot:.2f}s", flush=True)

import omni.usd
from pxr import UsdLux, UsdGeom, UsdPhysics, UsdShade, Gf
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from openpi_client import websocket_client_policy

WS = os.environ.get("EMBODIED_WS", "./workspace")
PROJ = f"{WS}/projects/franka_interleave"
USD_FILE = f"{PROJ}/assets/panda_arm_hand/panda_arm_hand/panda_arm_hand.usda"
OUT_DIR = f"{PROJ}/outputs/hurdle_eval/{args.tag}"
os.makedirs(OUT_DIR, exist_ok=True)

DT_CTRL = 0.02        # 50 Hz servo
PHYSICS_DT = 0.005    # 200 Hz physics
DROID_HZ = 15.0
V_MAX = 0.85
MAX_STEPS = 700       # 14.0 s max per trial

Q_MIN = np.array([-2.85, -1.72, -2.85, -3.02, -2.85, -0.01, -2.85], dtype=np.float64)
Q_MAX = np.array([ 2.85,  1.72,  2.85, -0.08,  2.85,  3.70,  2.85], dtype=np.float64)
Q_INIT_ARM = np.array([0.0, -0.35, 0.0, -2.15, 0.0, 1.85, 0.785], dtype=np.float64)
Q_INIT = np.concatenate([Q_INIT_ARM, [0.04, 0.04]]).astype(np.float32)

PAD_POS = np.array([0.48, -0.22, 0.003], dtype=np.float64)
OBSTACLE_POS = np.array([0.48, -0.05, 0.045], dtype=np.float64)
PROMPT = "pick up the red cube and place it on the green pad"

world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=DT_CTRL)
world.scene.add_default_ground_plane(z_position=-0.75)

stage = omni.usd.get_context().get_stage()
dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
dome.CreateIntensityAttr(350.0)
sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
sun.CreateIntensityAttr(900.0)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 25.0, 0.0))

high_fric = PhysicsMaterial(
    prim_path="/World/PhysicsMaterials/HighFriction",
    static_friction=1.5,
    dynamic_friction=1.2,
    restitution=0.0,
)

table = world.scene.add(
    FixedCuboid(
        prim_path="/World/Table",
        name="table",
        position=np.array([0.42, 0.0, -0.025]),
        scale=np.array([1.1, 1.3, 0.05]),
        color=np.array([0.42, 0.34, 0.26]),
    )
)
obstacle = world.scene.add(
    FixedCuboid(
        prim_path="/World/ObstacleBar",
        name="obstacle_bar",
        position=OBSTACLE_POS,
        scale=np.array([0.34, 0.025, 0.09]),
        color=np.array([0.18, 0.42, 0.82]),
    )
)
target_pad = world.scene.add(
    FixedCuboid(
        prim_path="/World/GreenPad",
        name="green_pad",
        position=PAD_POS,
        scale=np.array([0.14, 0.14, 0.006]),
        color=np.array([0.12, 0.65, 0.22]),
    )
)
cube = world.scene.add(
    DynamicCuboid(
        prim_path="/World/RedCube",
        name="red_cube",
        position=np.array([0.48, 0.12, 0.028]),
        scale=np.array([0.052, 0.052, 0.052]),
        color=np.array([0.88, 0.10, 0.10]),
        mass=0.08,
        physics_material=high_fric,
    )
)

franka_prim = add_reference_to_stage(usd_path=USD_FILE, prim_path="/World/Franka")
vsets = franka_prim.GetVariantSets()
if vsets.HasVariantSet("Physics"):
    vsets.GetVariantSet("Physics").SetVariantSelection("physx")
link0_path = "/World/Franka/Geometry/panda_link0"
if stage.GetPrimAtPath(link0_path).IsValid():
    fj = UsdPhysics.FixedJoint.Define(stage, "/World/FrankaBaseFixedJoint")
    fj.CreateBody1Rel().SetTargets([link0_path])

art_root = None
hand_prim_path = None
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if not p.startswith("/World/Franka"):
        continue
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and art_root is None:
        art_root = p
    if p.endswith("panda_hand"):
        hand_prim_path = p
    if prim.IsA(UsdPhysics.RevoluteJoint):
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.GetStiffnessAttr().Set(1200.0)
        drive.GetDampingAttr().Set(120.0)
        drive.GetMaxForceAttr().Set(87.0)
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
        drive.GetStiffnessAttr().Set(4000.0)
        drive.GetDampingAttr().Set(200.0)
        drive.GetMaxForceAttr().Set(70.0)
    if "finger" in p.lower() and prim.HasAPI(UsdPhysics.CollisionAPI):
        mat_bind = UsdShade.MaterialBindingAPI.Apply(prim)
        mat_bind.Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/PhysicsMaterials/HighFriction")),
            UsdShade.Tokens.weakerThanDescendants,
            "physics",
        )

ext_cam_prim = UsdGeom.Camera.Define(stage, "/World/ExteriorCam")
ext_cam_prim.CreateFocalLengthAttr(14.0)
ext_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
view_mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.96, 0.78, 0.64), Gf.Vec3d(0.42, -0.04, 0.16), Gf.Vec3d(0.0, 0.0, 1.0))
UsdGeom.Xformable(ext_cam_prim.GetPrim()).AddTransformOp().Set(view_mat.GetInverse())
ext_cam = Camera(prim_path="/World/ExteriorCam", resolution=(224, 224))
wrist_cam = Camera(prim_path=f"{hand_prim_path}/WristCam", resolution=(224, 224))

franka = world.scene.add(SingleArticulation(prim_path=art_root, name="franka"))
world.reset()
ext_cam.initialize()
wrist_cam.initialize()
wrist_cam.set_focal_length(10.0)
wrist_cam.set_clipping_range(0.01, 10.0)
wrist_cam.set_local_pose(
    translation=np.array([0.06, 0.0, 0.03]),
    orientation=np.array([1.0, 0.0, 0.0, 0.0]),
    camera_axes="ros",
)
hand_xform = UsdGeom.Xformable(stage.GetPrimAtPath(hand_prim_path))

clients = [websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=p) for p in args.ports]
dummy_obs = {
    "observation/exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/joint_position": Q_INIT_ARM.astype(np.float32),
    "observation/gripper_position": np.array([0.0], dtype=np.float32),
    "prompt": PROMPT,
}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    [f.result() for f in [pool.submit(c.infer, dummy_obs) for c in clients]]
print("[EVAL] Both LoRA servers verified & ready!", flush=True)

def get_tip_pos():
    mat = hand_xform.ComputeLocalToWorldTransform(0)
    tip = mat.Transform(Gf.Vec3d(0.0, 0.0, 0.103))
    return np.array([tip[0], tip[1], tip[2]], dtype=np.float64)

def reset_scene(cube_xy):
    world.reset()
    franka.set_joint_positions(Q_INIT)
    franka.set_joint_velocities(np.zeros(9, dtype=np.float32))
    franka.apply_action(ArticulationAction(joint_positions=Q_INIT))
    cube.set_world_pose(
        position=np.array([cube_xy[0], cube_xy[1], 0.028], dtype=np.float32),
        orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    cube.set_linear_velocity(np.zeros(3, dtype=np.float32))
    cube.set_angular_velocity(np.zeros(3, dtype=np.float32))
    for _ in range(15):
        world.step(render=True)

def capture_obs():
    ext_rgb = ext_cam.get_rgba()[:, :, :3].astype(np.uint8)
    wrist_rgb = wrist_cam.get_rgba()[:, :, :3].astype(np.uint8)
    q_meas = franka.get_joint_positions()
    g_meas = float(np.clip(1.0 - (q_meas[7] + q_meas[8]) / 0.08, 0.0, 1.0))
    return {
        "observation/exterior_image_1_left": ext_rgb,
        "observation/wrist_image_left": wrist_rgb,
        "observation/joint_position": q_meas[:7].astype(np.float32),
        "observation/gripper_position": np.array([g_meas], dtype=np.float32),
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
    g = (1.0 - alpha) * actions[i0, 7] + alpha * actions[i1, 7]
    return np.clip(v.astype(np.float64), -1.0, 1.0), (1.0 if g > 0.5 else 0.0)

def run_trial(task_type, trial_idx, cube_xy, mode_name, t_inf_steps, shift_target=None, shift_step=None, save_frames=False):
    reset_scene(cube_xy)
    q_ref = Q_INIT_ARM.copy()
    grip_cmd = 0.0
    v_prev = np.zeros(7, dtype=np.float64)

    gpu_pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(2)]
    in_flight = []       # (deliver_step, t_ref, slot_id, fut)
    latest_chunks = {}   # slot_id -> (t_ref, actions)
    dispatch_count = 0
    ws_lats_ms = []

    CHUNK8_STEPS = 27
    sync_waiting = False
    sync_chunk_remaining = 0

    if mode_name == "M1_Async":
        n_slots = 1
        period_steps = t_inf_steps
        use_blend = False
    elif mode_name == "M2_Interleave_Last":
        n_slots = 2
        period_steps = max(1, t_inf_steps // 2)
        use_blend = False
    elif mode_name == "M2_Interleave_Bld2":
        n_slots = 2
        period_steps = max(1, t_inf_steps // 2)
        use_blend = True
    elif mode_name == "M4_Interleave_Bld4":
        n_slots = 4
        period_steps = max(1, t_inf_steps // 4)
        use_blend = True
    else:  # M1_Chunk8_Sync
        n_slots = 1
        period_steps = t_inf_steps
        use_blend = False

    def submit_gpu(phys_gid, obs):
        ts = time.perf_counter()
        res = clients[phys_gid].infer(obs)
        ws_lats_ms.append((time.perf_counter() - ts) * 1000.0)
        return res["actions"]

    ee_traj, q_traj, cube_traj = [], [], []
    replan_jumps = []

    max_cube_z = 0.0
    grasp_ok = False
    clear_ok = False
    bar_hit = False
    t_grasp = None
    t_clear = None
    t_place = None
    placed_hold = 0
    retreat_steps_after_place = 0
    saved_flags = {"start": False, "shifted": False, "over_bar": False, "placed": False}

    for step in range(MAX_STEPS):
        t_now = step * DT_CTRL

        if shift_step is not None and step == shift_step:
            cpos, cori = cube.get_world_pose()
            if float(cpos[2]) < 0.05:
                new_p = np.array([shift_target[0], shift_target[1], 0.028], dtype=np.float32)
                cube.set_world_pose(position=new_p, orientation=cori)
                cube.set_linear_velocity(np.zeros(3, dtype=np.float32))
                cube.set_angular_velocity(np.zeros(3, dtype=np.float32))
                if save_frames and not saved_flags["shifted"]:
                    Image.fromarray(ext_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/{task_type}_t{trial_idx}_{mode_name}_1_shifted.png")
                    saved_flags["shifted"] = True

        if save_frames and not saved_flags["start"]:
            Image.fromarray(ext_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/{task_type}_t{trial_idx}_{mode_name}_0_start.png")
            saved_flags["start"] = True

        # --- 1. Dispatch ---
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

        # --- 2. Collect arrived ---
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

        # --- 3. Compute command ---
        if mode_name == "M1_Chunk8_Sync":
            if sync_waiting or len(latest_chunks) == 0:
                v_cmd = np.zeros(7, dtype=np.float64)
            else:
                v_cmd, grip_cmd = sample_chunk_interp(latest_chunks[0], t_now)
                sync_chunk_remaining -= 1
        else:
            if len(latest_chunks) == 0:
                v_cmd = np.zeros(7, dtype=np.float64)
                grip_cmd = 0.0
            elif use_blend and len(latest_chunks) >= 2:
                # Equal 1/M incremental blend across all active staggered workers!
                vs = []
                for sid, centry in latest_chunks.items():
                    v_s, _ = sample_chunk_interp(centry, t_now)
                    vs.append(v_s)
                v_cmd = np.mean(vs, axis=0)
                newest_sid = max(latest_chunks.keys(), key=lambda k: latest_chunks[k][0])
                _, grip_cmd = sample_chunk_interp(latest_chunks[newest_sid], t_now)
            else:
                newest_sid = max(latest_chunks.keys(), key=lambda k: latest_chunks[k][0])
                v_cmd, grip_cmd = sample_chunk_interp(latest_chunks[newest_sid], t_now)

        v_cmd = np.clip(v_cmd, -V_MAX, V_MAX)

        if arrived and step > t_inf_steps:
            replan_jumps.append(float(np.linalg.norm(v_cmd - v_prev)))
        v_prev = v_cmd.copy()

        q_ref = np.clip(q_ref + v_cmd * DT_CTRL, Q_MIN, Q_MAX)
        finger_pos = 0.0 if grip_cmd > 0.5 else 0.04
        franka.apply_action(ArticulationAction(joint_positions=np.concatenate([q_ref, [finger_pos, finger_pos]]).astype(np.float32)))
        world.step(render=True)

        # --- 4. Physical state & task milestones ---
        tip_pos = get_tip_pos()
        q_now = franka.get_joint_positions().astype(np.float64)
        cpos, _ = cube.get_world_pose()
        cpos = cpos.astype(np.float64)
        cvel = cube.get_linear_velocity().astype(np.float64)

        ee_traj.append(tip_pos)
        q_traj.append(q_now[:7])
        cube_traj.append(cpos)

        max_cube_z = max(max_cube_z, float(cpos[2]))
        if abs(float(cpos[1]) - OBSTACLE_POS[1]) < 0.042 and float(cpos[2]) < 0.112:
            bar_hit = True

        if (not grasp_ok) and float(cpos[2]) > 0.08:
            grasp_ok = True
            t_grasp = t_now

        if (not clear_ok) and (max_cube_z > 0.14) and (float(cpos[1]) < -0.05):
            clear_ok = True
            t_clear = t_now
            if save_frames and not saved_flags["over_bar"]:
                Image.fromarray(ext_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/{task_type}_t{trial_idx}_{mode_name}_2_overbar.png")
                saved_flags["over_bar"] = True

        xy_err = float(np.linalg.norm(cpos[:2] - PAD_POS[:2]))
        finger_avg = 0.5 * (q_now[7] + q_now[8])
        cube_speed = float(np.linalg.norm(cvel))
        released = (finger_avg > 0.020) or (tip_pos[2] - cpos[2] > 0.045)

        if clear_ok and (xy_err < 0.075) and (float(cpos[2]) < 0.055) and (cube_speed < 0.06) and released:
            placed_hold += 1
            if placed_hold == 10 and t_place is None:
                t_place = t_now - 9 * DT_CTRL
                if save_frames and not saved_flags["placed"]:
                    Image.fromarray(ext_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/{task_type}_t{trial_idx}_{mode_name}_3_placed.png")
                    saved_flags["placed"] = True
        else:
            if t_place is None:
                placed_hold = 0

        if t_place is not None:
            retreat_steps_after_place += 1
            if retreat_steps_after_place >= 20:
                break

    for _, _, _, fut in in_flight:
        fut.result()
    for p in gpu_pools:
        p.shutdown(wait=True)

    cpos_end = cube_traj[-1]
    pad_err_m = float(np.linalg.norm(cpos_end[:2] - PAD_POS[:2]))
    success = (t_place is not None) and (pad_err_m < 0.08) and (float(cpos_end[2]) < 0.06)

    if save_frames and not saved_flags["placed"]:
        Image.fromarray(ext_cam.get_rgba()[:, :, :3].astype(np.uint8)).save(f"{OUT_DIR}/{task_type}_t{trial_idx}_{mode_name}_3_end.png")

    ee = np.array(ee_traj)
    q = np.array(q_traj)
    end_idx = len(ee)
    if t_place is not None:
        end_idx = min(len(ee), int(round(t_place / DT_CTRL)) + 1)
    start_idx = min(10, max(0, end_idx - 5))
    ee_seg = ee[start_idx:end_idx]
    q_seg = q[start_idx:end_idx]

    if len(ee_seg) >= 5:
        ee_vel = np.diff(ee_seg, axis=0) / DT_CTRL
        ee_acc = np.diff(ee_vel, axis=0) / DT_CTRL
        ee_jerk = np.diff(ee_acc, axis=0) / DT_CTRL
        q_vel = np.diff(q_seg, axis=0) / DT_CTRL
        q_acc = np.diff(q_vel, axis=0) / DT_CTRL
        q_jerk = np.diff(q_acc, axis=0) / DT_CTRL
        ee_rms_jerk = float(np.sqrt(np.mean(np.sum(ee_jerk ** 2, axis=1))))
        q_rms_jerk = float(np.sqrt(np.mean(np.sum(q_jerk ** 2, axis=1))))
        ee_path = float(np.sum(np.linalg.norm(np.diff(ee_seg, axis=0), axis=1)))
    else:
        ee_rms_jerk = q_rms_jerk = ee_path = 0.0

    rec = {
        "task": task_type,
        "trial": trial_idx,
        "mode": mode_name,
        "t_inf_ms": int(t_inf_steps * DT_CTRL * 1000),
        "cube_init": [round(float(cube_xy[0]), 4), round(float(cube_xy[1]), 4)],
        "success": bool(success),
        "grasp_ok": bool(grasp_ok),
        "clear_ok": bool(clear_ok),
        "bar_hit": bool(bar_hit),
        "max_cube_z": round(max_cube_z, 3),
        "pad_err_cm": round(pad_err_m * 100.0, 2),
        "t_grasp_s": round(t_grasp, 2) if t_grasp is not None else None,
        "t_clear_s": round(t_clear, 2) if t_clear is not None else None,
        "t_place_s": round(t_place, 2) if t_place is not None else None,
        "replan_jump_mean": round(float(np.mean(replan_jumps)) if replan_jumps else 0.0, 4),
        "replan_jump_max": round(float(np.max(replan_jumps)) if replan_jumps else 0.0, 4),
        "ee_rms_jerk": round(ee_rms_jerk, 2),
        "q_rms_jerk": round(q_rms_jerk, 2),
        "ee_path_m": round(ee_path, 3),
        "ws_infer_ms": round(float(np.mean(ws_lats_ms)) if ws_lats_ms else 0.0, 1),
    }
    print(f"[TRIAL] {json.dumps(rec)}", flush=True)
    return rec

rng = np.random.default_rng(args.seed)
static_positions = [(float(rng.uniform(0.43, 0.54)), float(rng.uniform(0.06, 0.20))) for _ in range(args.n_static)]

# Dynamic perturbation: cube starts on one side of the workspace and shifts 7-9 cm mid-reach (t=1.30s) inside [0.43,0.54]x[0.06,0.20]!
dynamic_specs = []
for i in range(args.n_dynamic):
    cx = float(rng.uniform(0.44, 0.53))
    if i % 2 == 0:
        cy_init = float(rng.uniform(0.065, 0.105))
        cy_new = cy_init + float(rng.uniform(0.070, 0.085))
    else:
        cy_init = float(rng.uniform(0.155, 0.195))
        cy_new = cy_init - float(rng.uniform(0.070, 0.085))
    cx_new = float(np.clip(cx + rng.choice([-0.03, 0.03]), 0.435, 0.535))
    dynamic_specs.append(((cx, cy_init), (cx_new, cy_new), 65))

slow240_positions = static_positions[:args.n_slow240]

all_records = []
modes_120 = ["M1_Chunk8_Sync", "M1_Async", "M2_Interleave_Last", "M2_Interleave_Bld2"]
modes_240 = ["M1_Chunk8_Sync", "M1_Async", "M2_Interleave_Bld2", "M4_Interleave_Bld4"]

t_all = time.time()
if args.n_static > 0:
    print(f"\n=== EXP 1: Static Hurdle ({args.n_static} unseen trials x 4 modes, T_inf=120ms) ===", flush=True)
    for ti, cxy in enumerate(static_positions):
        for mode in modes_120:
            all_records.append(run_trial("StaticHurdle_120ms", ti, cxy, mode, t_inf_steps=6, save_frames=(ti == 0)))

if args.n_dynamic > 0:
    print(f"\n=== EXP 2: Dynamic Mid-Reach Perturbation Hurdle ({args.n_dynamic} unseen trials x 4 modes, T_inf=120ms) ===", flush=True)
    for ti, (cxy, new_xy, sstep) in enumerate(dynamic_specs):
        for mode in modes_120:
            all_records.append(run_trial("DynamicHurdle_120ms", ti, cxy, mode, t_inf_steps=6, shift_target=new_xy, shift_step=sstep, save_frames=(ti == 0)))

if args.n_slow240 > 0:
    print(f"\n=== EXP 3: Slower GPU Latency T_inf=240ms ({args.n_slow240} trials x 4 modes: M=1 vs M=2 vs M=4) ===", flush=True)
    for ti, cxy in enumerate(slow240_positions):
        for mode in modes_240:
            all_records.append(run_trial("StaticHurdle_240ms", ti, cxy, mode, t_inf_steps=12, save_frames=False))

summary = []
for task_type, mode_list in [
    ("StaticHurdle_120ms", modes_120),
    ("DynamicHurdle_120ms", modes_120),
    ("StaticHurdle_240ms", modes_240),
]:
    for mode in mode_list:
        sub = [r for r in all_records if r["task"] == task_type and r["mode"] == mode]
        if not sub:
            continue
        succ = [r for r in sub if r["success"]]
        s_rec = {
            "task": task_type,
            "mode": mode,
            "n_trials": len(sub),
            "grasp_rate": f"{sum(r['grasp_ok'] for r in sub)}/{len(sub)}",
            "clear_rate": f"{sum(r['clear_ok'] for r in sub)}/{len(sub)}",
            "success_rate": f"{len(succ)}/{len(sub)} ({100.0*len(succ)/len(sub):.1f}%)",
            "bar_hit_cnt": sum(r["bar_hit"] for r in sub),
            "t_place_mean_s": round(float(np.mean([r["t_place_s"] for r in succ])), 2) if succ else None,
            "t_place_std_s": round(float(np.std([r["t_place_s"] for r in succ])), 2) if succ else None,
            "t_grasp_mean_s": round(float(np.mean([r["t_grasp_s"] for r in sub if r["t_grasp_s"] is not None])), 2) if any(r["t_grasp_s"] is not None for r in sub) else None,
            "pad_err_succ_cm": round(float(np.mean([r["pad_err_cm"] for r in succ])), 2) if succ else None,
            "replan_jump_mean": round(float(np.mean([r["replan_jump_mean"] for r in sub])), 4),
            "replan_jump_max_mean": round(float(np.mean([r["replan_jump_max"] for r in sub])), 4),
            "ee_rms_jerk_mean": round(float(np.mean([r["ee_rms_jerk"] for r in sub])), 2),
            "q_rms_jerk_mean": round(float(np.mean([r["q_rms_jerk"] for r in sub])), 2),
            "ws_infer_ms": round(float(np.mean([r["ws_infer_ms"] for r in sub])), 1),
        }
        summary.append(s_rec)
        print(f"[SUMMARY] {json.dumps(s_rec)}", flush=True)

with open(f"{OUT_DIR}/metrics.json", "w") as f:
    json.dump({"records": all_records, "summary": summary, "elapsed_s": round(time.time() - t_all, 1)}, f, indent=2)

print(f"[EVAL] FULL BENCHMARK DONE in {time.time() - t_all:.1f}s -> {OUT_DIR}/metrics.json", flush=True)
app.close()
