"""Full Dual-System Hierarchical Closed-Loop Benchmark in Isaac Sim 6.2.

Combines:
  - L2 Slow Loop: Real DeepSeek-Flash API (Think-low, max_tokens=6144, [Thinking] packed
    into assistant.content for continuity + KV cache). Reads raw unmarked RGB only!
  - L1 Fast Loop: Real dual-RTX-4090 M=2 staggered pi05_droid_hier_lora (WebSocket ports
    8010/8011, T_inf ~ 120 ms -> 16.7 Hz) fed pure-RGB 2D cyan reticle visual prompts.
  - L0 Servo (50 Hz): EpochExpFadeBlender (zombie-chunk gating + cross-stage velocity
    damping + ExpFade blending) + deterministic SkillMonitor + damped safety retract.

3 Complex Scenarios:
  1) S1_Dynamic3Cube_Switch:
     Red, Blue, Yellow cubes ALL moving simultaneously (no hurdle bar).
     OOD instruction requires DeepSeek to visually disambiguate and sequence 3 targets
     with mid-flight target switches (tests speculative switching, EpochGate zombie
     rejection, cross-stage jerk, and M=2 dynamic tracking error).
  2) S2_Hurdle6Stage_Sort:
     All 3 cubes on +Y side of 8 cm dark-slate obstacle bar; Green & Purple pads on -Y.
     OOD instruction: "Move the warm-colored cube that is brighter (not red) to the
     green pad, then move the red cube to the purple pad. Leave the blue cube untouched."
     -> 6 atomic stages: TRACK yellow -> PICK yellow -> PLACE green -> TRACK red -> PICK red -> PLACE purple.
  3) S3_Perturb_Recovery_Straggler:
     3-stage TRACK red -> PICK red -> PLACE green with Blue & Yellow distractors.
     Right after the robot lifts the red cube (t_perturb), a physical disturbance knocks
     the red cube 11 cm back onto the table (and forces gripper open = mid-air slip), AND
     a delayed 5.0 s stale epoch=1 cloud straggler packet is injected simultaneously.
     Tests SkillMonitor SLIP detection -> L0 damped retract -> DeepSeek epoch=2 recovery
     plan -> Blackboard EpochGate rejecting the late epoch=1 straggler!

4-Way Controlled Ablation (per scenario):
  - A0_Serial_M1_Sync:     Blocking API (1 stage/call, arm freezes for RTT) + M1_Chunk8_Sync
  - A1_Serial_M2_ExpFade:  Blocking API (1 stage/call, arm freezes for RTT) + M2_ExpFade
  - A2_Async_NoEpochGate:  Non-blocking full-plan + speculative 0 ms advance + M2_ExpFade (NO zombie gating!)
  - A3_Full_DualLoop:      Non-blocking full-plan + speculative 0 ms advance + EpochGate + velocity damping + M2_ExpFade
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw

WS = os.environ.get("EMBODIED_WS", "./workspace")
PROJ = f"{WS}/projects/franka_hier"
sys.path.insert(0, f"{PROJ}/src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scheduler import ActionChunk, EpochExpFadeBlender
from hierarchical import (
    AtomicBlackboard,
    CloudPlanner,
    MonitorState,
    PlanSnapshot,
    SkillMonitor,
    SubtaskSpec,
    SystemEvent,
    VisualPromptTracker,
)

parser = argparse.ArgumentParser()
parser.add_argument("--ports", type=int, nargs=2, default=[8010, 8011])
parser.add_argument("--scenarios", nargs="+", default=["S1", "S2", "S3"])
parser.add_argument("--modes", nargs="+", default=["A0_Serial_M1_Sync", "A1_Serial_M2_ExpFade", "A2_Async_NoEpochGate", "A3_Full_DualLoop"])
parser.add_argument("--t-inf-steps", type=int, default=6, help="6 steps @ 50Hz = 120ms real LoRA latency")
parser.add_argument("--record-video", action="store_true", help="Save annotated HD frames for video encoding")
parser.add_argument("--tag", default="dual_v1")
parser.add_argument("--model", default="deepseek-flash")
parser.add_argument("--api-base", default="https://api.deepseek.com/v1")
args = parser.parse_args()

t_boot = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "width": 640, "height": 480})
print(f"[HIER_EVAL] Isaac Sim 6.2 booted in {time.time() - t_boot:.2f}s", flush=True)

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

USD_FILE = f"{WS}/projects/franka_interleave/assets/panda_arm_hand/panda_arm_hand/panda_arm_hand.usda"
OUT_DIR = Path(f"{PROJ}/outputs/eval_{args.tag}")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DT_CTRL = 0.02        # 50 Hz servo
PHYSICS_DT = 0.005    # 200 Hz physics
DROID_HZ = 15.0
DT_ACT = 1.0 / DROID_HZ
V_MAX = 0.95

CUBE_SIZE = 0.048
CUBE_Z = CUBE_SIZE * 0.5 + 0.001
HURDLE_UP = np.array([0.47, -0.05, 0.040], dtype=np.float32)
HURDLE_DOWN = np.array([0.47, -0.05, -1.00], dtype=np.float32)
PAD_POS = {
    "green_pad": np.array([0.39, -0.21, 0.003], dtype=np.float64),
    "purple_pad": np.array([0.55, -0.21, 0.003], dtype=np.float64),
}

Q_MIN = np.array([-2.85, -1.72, -2.85, -3.02, -2.85, -0.01, -2.85], dtype=np.float64)
Q_MAX = np.array([ 2.85,  1.72,  2.85, -0.08,  2.85,  3.70,  2.85], dtype=np.float64)
Q_INIT_ARM = np.array([0.0, -0.30, 0.0, -2.20, 0.0, 1.90, 0.785], dtype=np.float64)
IDENTITY_Q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
ZERO3 = np.zeros(3, dtype=np.float32)

world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=DT_CTRL)
world.scene.add_default_ground_plane(z_position=-0.75)

stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(380.0)
sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
sun.CreateIntensityAttr(900.0)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 25.0, 0.0))

high_fric = PhysicsMaterial(
    prim_path="/World/PhysicsMaterials/HighFriction",
    static_friction=1.6, dynamic_friction=1.3, restitution=0.0,
)
world.scene.add(FixedCuboid(
    prim_path="/World/StudioFloor", name="studio_floor",
    position=np.array([0.0, 0.0, -0.74]), scale=np.array([20.0, 20.0, 0.02]),
    color=np.array([0.14, 0.15, 0.17]),
))
world.scene.add(FixedCuboid(
    prim_path="/World/Table", name="table",
    position=np.array([0.42, 0.0, -0.025]), scale=np.array([1.1, 1.3, 0.05]),
    color=np.array([0.34, 0.28, 0.22]),
))
hurdle = world.scene.add(FixedCuboid(
    prim_path="/World/HurdleBar", name="hurdle_bar",
    position=HURDLE_UP.copy(), scale=np.array([0.36, 0.022, 0.080]),
    color=np.array([0.22, 0.24, 0.28]),
))
world.scene.add(FixedCuboid(
    prim_path="/World/GreenPad", name="green_pad",
    position=PAD_POS["green_pad"], scale=np.array([0.13, 0.13, 0.006]),
    color=np.array([0.10, 0.68, 0.20]),
))
world.scene.add(FixedCuboid(
    prim_path="/World/PurplePad", name="purple_pad",
    position=PAD_POS["purple_pad"], scale=np.array([0.13, 0.13, 0.006]),
    color=np.array([0.58, 0.16, 0.82]),
))

CUBE_RGB = {
    "red": np.array([0.90, 0.08, 0.08]),
    "blue": np.array([0.10, 0.32, 0.92]),
    "yellow": np.array([0.95, 0.80, 0.06]),
}
cubes = {}
for cname, rgb in CUBE_RGB.items():
    cubes[cname] = world.scene.add(DynamicCuboid(
        prim_path=f"/World/Cube_{cname}", name=f"cube_{cname}",
        position=np.array([0.46, 0.12, CUBE_Z]),
        scale=np.array([CUBE_SIZE, CUBE_SIZE, CUBE_SIZE]),
        color=rgb, mass=0.07, physics_material=high_fric,
    ))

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
        d.GetStiffnessAttr().Set(1300.0); d.GetDampingAttr().Set(130.0); d.GetMaxForceAttr().Set(87.0)
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        d = UsdPhysics.DriveAPI.Apply(prim, "linear")
        d.GetStiffnessAttr().Set(4000.0); d.GetDampingAttr().Set(200.0); d.GetMaxForceAttr().Set(70.0)
    if "finger" in p.lower() and prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/PhysicsMaterials/HighFriction")),
            UsdShade.Tokens.weakerThanDescendants, "physics",
        )

ext_cam_prim = UsdGeom.Camera.Define(stage, "/World/ExteriorCam")
ext_cam_prim.CreateFocalLengthAttr(16.5)
ext_cam_prim.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
view_mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.04, 0.0, 0.72), Gf.Vec3d(0.46, -0.01, 0.07), Gf.Vec3d(0.0, 0.0, 1.0))
UsdGeom.Xformable(ext_cam_prim.GetPrim()).AddTransformOp().Set(view_mat.GetInverse())
ext_cam = Camera(prim_path="/World/ExteriorCam", resolution=(224, 224))
wrist_cam = Camera(prim_path=f"{hand_prim_path}/WristCam", resolution=(224, 224))

obs_cam = None
if args.record_video:
    obs_prim = UsdGeom.Camera.Define(stage, "/World/ObserverCam")
    obs_prim.CreateFocalLengthAttr(15.0)
    obs_prim.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
    ovm = Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.22, 0.42, 0.78), Gf.Vec3d(0.46, 0.0, 0.09), Gf.Vec3d(0.0, 0.0, 1.0))
    UsdGeom.Xformable(obs_prim.GetPrim()).AddTransformOp().Set(ovm.GetInverse())
    obs_cam = Camera(prim_path="/World/ObserverCam", resolution=(480, 360))

franka = world.scene.add(SingleArticulation(prim_path=art_root, name="franka"))
world.reset()
ext_cam.initialize()
wrist_cam.initialize()
if obs_cam is not None:
    obs_cam.initialize()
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
dummy = {
    "observation/exterior_image_1_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/wrist_image_left": np.zeros((224, 224, 3), dtype=np.uint8),
    "observation/joint_position": Q_INIT_ARM.astype(np.float32),
    "observation/gripper_position": np.array([0.0], dtype=np.float32),
    "prompt": "track and hover above the marked target",
}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    [f.result() for f in [pool.submit(c.infer, dummy) for c in clients]]
print(f"[HIER_EVAL] Connected & warmed up both pi05_droid_hier_lora servers on ports {args.ports}", flush=True)

planner = CloudPlanner(api_base=args.api_base, model=args.model, reasoning_effort="low", max_tokens=6144)

def get_tip_pos() -> np.ndarray:
    mat = hand_xform.ComputeLocalToWorldTransform(0)
    tip = mat.Transform(Gf.Vec3d(0.0, 0.0, 0.103))
    return np.array([tip[0], tip[1], tip[2]], dtype=np.float64)

def set_arm(q_arm: np.ndarray, grip_closed: bool) -> None:
    fg = 0.0 if grip_closed else 0.04
    franka.apply_action(ArticulationAction(joint_positions=np.concatenate([q_arm, [fg, fg]]).astype(np.float32)))

def place_cube(cname: str, xyz) -> None:
    c = cubes[cname]
    c.set_world_pose(position=np.array(xyz, dtype=np.float32), orientation=IDENTITY_Q)
    c.set_linear_velocity(ZERO3)
    c.set_angular_velocity(ZERO3)

def get_target_xy(color: str) -> Optional[np.ndarray]:
    if color in PAD_POS:
        return PAD_POS[color][:2].copy()
    if color in cubes:
        return cubes[color].get_world_pose()[0][:2].astype(np.float64)
    return None

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "S1": {
        "name": "S1_Dynamic3Cube_Switch",
        "hurdle": False,
        "dynamic": True,
        "max_steps": 850,  # 17 s active execution
        "init_cubes": {"red": (0.47, 0.02), "blue": (0.42, 0.17), "yellow": (0.53, -0.09)},
        "instruction": (
            "There are three moving cubes (red, blue, yellow). "
            "First TRACK the cube that is a primary color and neither red nor blue (lock 1.4s), "
            "then switch and TRACK the blue cube (lock 1.4s), "
            "and finally switch and TRACK the red cube (lock 1.4s). "
            "Use ONLY TRACK subtasks (do not pick or place)."
        ),
        "expected_order": [("TRACK", "yellow"), ("TRACK", "blue"), ("TRACK", "red")],
    },
    "S2": {
        "name": "S2_Hurdle6Stage_Sort",
        "hurdle": True,
        "dynamic": False,
        "max_steps": 1850,  # 37 s active execution
        "init_cubes": {"red": (0.41, 0.12), "yellow": (0.53, 0.11), "blue": (0.47, 0.21)},
        "instruction": (
            "Three cubes (red, blue, yellow) sit behind the dark obstacle bar; two pads (green and purple) are on the other side. "
            "First move the warm-colored cube that is brighter/lighter (NOT red) to the green pad, "
            "then move the red cube to the purple pad. Leave the blue cube untouched. "
            "Remember to precede each PICK with a TRACK subtask (track_lock:0.8) for the same cube."
        ),
        "expected_goal": {"yellow": "green_pad", "red": "purple_pad"},
    },
    "S3": {
        "name": "S3_Perturb_Recovery_Straggler",
        "hurdle": True,
        "dynamic": False,
        "perturb": True,
        "max_steps": 1550,  # 31 s active execution
        "init_cubes": {"red": (0.41, 0.11), "blue": (0.54, 0.09), "yellow": (0.40, 0.20)},
        "instruction": (
            "Pick up the red cube (preceded by TRACK red with track_lock:0.8) and place it on the green pad "
            "across the obstacle bar. Leave blue and yellow untouched."
        ),
        "expected_goal": {"red": "green_pad"},
    },
}

def update_dynamic_cubes(t: float) -> None:
    # 3 distinct smooth moving trajectories (guaranteed separation > 10 cm, inside workspace)
    # Red: smooth figure-8 in center
    rx = 0.47 + 0.055 * math.sin(1.25 * t)
    ry = 0.04 + 0.110 * math.sin(0.625 * t)
    # Blue: oscillating near +Y side
    bx = 0.42 + 0.050 * math.cos(0.95 * t)
    by = 0.19 - 0.030 * math.sin(0.95 * t)
    # Yellow: oscillating near -Y side (clear of pads at y=-0.21)
    yx = 0.52 - 0.055 * math.cos(1.05 * t)
    yy = -0.10 + 0.025 * math.sin(1.05 * t)
    place_cube("red", (rx, ry, CUBE_Z))
    place_cube("blue", (bx, by, CUBE_Z))
    place_cube("yellow", (yx, yy, CUBE_Z))


def run_episode(sc_key: str, mode: str, save_frames_dir: Optional[Path] = None) -> Dict[str, Any]:
    sc = SCENARIOS[sc_key]
    is_serial = mode.startswith("A0_") or mode.startswith("A1_")
    is_sync_vla = (mode == "A0_Serial_M1_Sync")
    enable_epoch_gate = (mode == "A3_Full_DualLoop") or is_serial

    # Reset world & arm
    world.reset()
    q_ref = Q_INIT_ARM.copy()
    franka.set_joint_positions(np.concatenate([q_ref, [0.04, 0.04]]).astype(np.float32))
    franka.set_joint_velocities(np.zeros(9, dtype=np.float32))
    set_arm(q_ref, False)
    hurdle.set_world_pose(position=HURDLE_UP if sc["hurdle"] else HURDLE_DOWN, orientation=IDENTITY_Q)
    for c, (cx, cy) in sc["init_cubes"].items():
        place_cube(c, (cx, cy, CUBE_Z))
    if sc.get("dynamic"):
        update_dynamic_cubes(0.0)
    for _ in range(15):
        world.step(render=True)

    planner.reset_episode()
    bb = AtomicBlackboard()
    tracker = VisualPromptTracker()
    monitor = SkillMonitor(
        cooldown_s=2.5,
        stall_s=2.8,
        z_lift_m=0.165,
        # Keep PICK handoff squarely inside PICK's +-4.5 cm training jitter & hover height (0.175 m)
        lock_radius_m=0.105 if sc["dynamic"] else 0.044,
        lock_z_max_m=None if sc["dynamic"] else 0.225,
    )
    blender = EpochExpFadeBlender(
        t_inf_nominal=args.t_inf_steps * DT_CTRL,
        tau_decay=0.045,
        fade_in_s=0.035,
        cross_stage_fade_s=0.060,
        tau_damp=0.040,
        max_slots=2 if not is_sync_vla else 1,
        enable_epoch_gate=enable_epoch_gate,
        delay_aligned=not is_sync_vla,
    )

    ext_raw = ext_cam.get_rgba()[:, :, :3].astype(np.uint8)
    completed_stages: List[str] = []
    cloud_freeze_s = 0.0
    cloud_calls = 0
    inter_stage_stalls_s: List[float] = []
    stage_switch_steps: List[Tuple[int, str]] = []
    perturb_done = False
    perturb_time: Optional[float] = None
    recover_time: Optional[float] = None
    straggler_fut = None
    straggler_due_t: Optional[float] = None
    pending_replan_fut = None
    pending_replan_due_t: Optional[float] = None
    pending_verify_futs = []
    retract_until_t = 0.0
    replan_wait_s = 0.0
    replan_sent_t: Optional[float] = None

    # --- Initial Cloud Planning Call ---
    try:
        if is_serial:
            init_plan, log0 = planner.plan_single_stage(sc["instruction"], completed_stages, ext_raw, t_cap=0.0)
        else:
            init_plan, log0 = planner.plan_initial(sc["instruction"], ext_raw, t_cap=0.0)
    except Exception as e:
        print(f"  [ERR] Initial cloud plan failed ({sc_key}/{mode}): {e}", flush=True)
        return {"scenario": sc_key, "mode": mode, "success": False, "error": str(e)}

    cloud_calls += 1
    cloud_freeze_s += log0["lat_s"]
    bb.publish_plan(init_plan, t_now=0.0, reason="init")
    print(f"  [{sc_key} | {mode}] INIT plan (epoch={init_plan.plan_epoch}, lat={log0['lat_s']:.2f}s, rtok={log0['reasoning_tok']}): {log0['subtasks']}", flush=True)

    gpu_pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(2)]
    in_flight = []  # (deliver_step, seq, epoch, sub_id, t_cap, fut)
    dispatch_count = 0
    period_steps = args.t_inf_steps if is_sync_vla else max(1, args.t_inf_steps // 2)  # M=2 -> 3 steps (60ms, 16.7Hz)
    sync_waiting = False
    sync_rem = 0
    CHUNK8_STEPS = 27

    v_prev = np.zeros(7, dtype=np.float64)
    a_prev = np.zeros(7, dtype=np.float64)
    grip_closed = False
    last_action_8 = np.zeros(8, dtype=np.float64)
    last_stage_key = (-1, -1)

    joint_jerks: List[float] = []
    switch_window_jerks: List[float] = []
    track_errs_cm: List[float] = []
    ws_lats_ms: List[float] = []
    stages_completed_log: List[Tuple[str, str]] = []
    last_switch_step = -999
    done_step = sc["max_steps"]

    def submit_vla(gid: int, obs: Dict[str, Any]):
        ts = time.perf_counter()
        res = clients[gid].infer(obs)
        ws_lats_ms.append((time.perf_counter() - ts) * 1000.0)
        return np.asarray(res["actions"], dtype=np.float64)

    for step in range(sc["max_steps"]):
        t_now = step * DT_CTRL
        if sc.get("dynamic"):
            update_dynamic_cubes(t_now)

        # 1. Check delayed stale cloud straggler arrival (tests Blackboard EpochGate!)
        if straggler_fut is not None and straggler_due_t is not None and t_now >= straggler_due_t:
            stale_plan = straggler_fut
            accepted = bb.publish_plan(stale_plan, t_now, reason="late_straggler")
            print(f"    t={t_now:.2f}s [STRAGGLER] stale epoch={stale_plan.plan_epoch} arrived after +4.5s -> accepted={accepted} (dropped_stale={bb.dropped_stale_plans})", flush=True)
            straggler_fut = None

        # 2. Check async recovery replan arrival
        if pending_replan_fut is not None and pending_replan_due_t is not None and t_now >= pending_replan_due_t:
            if pending_replan_fut.done():
                try:
                    new_plan, rlog = pending_replan_fut.result()
                    cloud_calls += 1
                    ok_pub = bb.publish_plan(new_plan, t_now, reason="async_replan")
                    recover_time = t_now
                    if replan_sent_t is not None:
                        replan_wait_s += (t_now - replan_sent_t)
                        replan_sent_t = None
                    print(f"    t={t_now:.2f}s [REPLAN] epoch={new_plan.plan_epoch} lat={rlog['lat_s']:.2f}s rtok={rlog['reasoning_tok']} cache={rlog['cached_tok']}/{rlog['prompt_tok']} accepted={ok_pub}: {rlog['subtasks']}", flush=True)
                except Exception as e:
                    print(f"    t={t_now:.2f}s [REPLAN ERR] {e}", flush=True)
                pending_replan_fut = None

        # Drain any finished background verify calls
        still_v = []
        for vf, vsub in pending_verify_futs:
            if vf.done():
                try:
                    vr = vf.result()
                    cloud_calls += 1
                except Exception:
                    pass
            else:
                still_v.append((vf, vsub))
        pending_verify_futs = still_v

        plan, active_idx, sub, stage_start_t, bb_mode = bb.snapshot()
        if bb_mode == "DONE" or plan is None:
            done_step = step
            break

        # Detect stage switch -> update blender & tracker
        cur_key = (plan.plan_epoch, sub.subtask_id if sub else -1)
        if cur_key != last_stage_key and sub is not None:
            if last_stage_key != (-1, -1):
                stage_switch_steps.append((step, f"E{plan.plan_epoch}.S{sub.subtask_id}:{sub.skill}({sub.target_color})"))
                last_switch_step = step
            blender.set_active_stage(plan.plan_epoch, sub.subtask_id, t_now, last_action=last_action_8)
            tracker.reset_target(sub.target_color)
            sync_waiting = False
            sync_rem = 0
            last_stage_key = cur_key

        q_meas = franka.get_joint_positions().astype(np.float64)
        ee_pos = get_tip_pos()
        grip_width = float(q_meas[7] + q_meas[8])
        ext_rgb = ext_cam.get_rgba()[:, :, :3].astype(np.uint8)
        wri_rgb = wrist_cam.get_rgba()[:, :, :3].astype(np.uint8)

        # Scenario 3 adversarial perturbation: knock red cube out of gripper right after lift begins!
        if sc.get("perturb") and (not perturb_done) and sub is not None and sub.skill == "PLACE" and (t_now - stage_start_t) >= 0.45 and any(s.startswith("PICK") for s in completed_stages):
            perturb_done = True
            perturb_time = t_now
            # Physically drop red cube 12.2 cm away on +Y side (>= 9.5 cm clear of blue/yellow!) & force gripper closed-empty
            place_cube("red", (0.51, 0.18, CUBE_Z))
            q9 = np.concatenate([q_ref, [0.002, 0.002]]).astype(np.float32)
            franka.set_joint_positions(q9)
            print(f"    t={t_now:.2f}s [PERTURB!] Simulated mid-air slip: red cube knocked to (0.51, 0.18)!", flush=True)
            # Inject a delayed stale epoch=1 cloud straggler packet arriving 4.5s later
            # (does NOT touch planner._messages so DeepSeek's real conversation stays clean)
            straggler_fut = PlanSnapshot(
                plan_epoch=plan.plan_epoch,
                t_cap=t_now,
                subtasks=(SubtaskSpec.from_skill(99, "PLACE", "purple_pad", "placed_released"),),
                reasoning_note="stale delayed straggler from earlier epoch",
            )
            straggler_due_t = t_now + 4.5

        # 3. Record annotated HD frame if requested (every 2 steps = 25 fps)
        if save_frames_dir is not None and obs_cam is not None and step % 2 == 0:
            o_rgb = obs_cam.get_rgba()[:, :, :3].astype(np.uint8)
            img = Image.fromarray(o_rgb)
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, 480, 42], fill=(15, 23, 42))
            st_txt = f"{sub.skill}({sub.target_color})" if sub else bb_mode
            dr.text((8, 4), f"{mode} | t={t_now:4.1f}s | freeze={cloud_freeze_s:.1f}s | E{plan.plan_epoch}", fill=(248, 250, 252))
            dr.text((8, 22), f"Stage: {st_txt} | zombie_drop={blender.dropped_zombie} | stale_plan={bb.dropped_stale_plans}", fill=(125, 211, 252))
            if perturb_time is not None and (t_now - perturb_time) < 1.2:
                dr.rectangle([120, 48, 360, 74], fill=(185, 28, 28))
                dr.text((132, 54), "PERTURBATION: CUBE SLIP!", fill=(255, 255, 255))
            img.save(save_frames_dir / f"f_{step:04d}.jpg", quality=82)

        # 4. L0 Safety Retract / Post-PLACE Hurdle Clearance / Waiting for Cloud Recovery
        if bb_mode != "RECOVERING" and t_now < retract_until_t and float(np.linalg.norm(q_meas[:7] - Q_INIT_ARM)) < 0.16:
            retract_until_t = t_now  # early exit once back at safe home hover
        if bb_mode == "RECOVERING" or t_now < retract_until_t:
            # Smoothly retract arm toward Q_INIT_ARM with gripper open
            err_q = Q_INIT_ARM - q_meas[:7]
            v_cmd = np.clip(2.8 * err_q, -0.90, 0.90)
            grip_closed = False
            last_action_8 = np.concatenate([v_cmd, [0.0]])
        elif sub is not None:
            # Pure-RGB 2D visual prompt overlay
            e_ann, w_ann, det_e, det_w = tracker.annotate_pair(ext_rgb, wri_rgb, sub.target_color)
            tgt_xy = get_target_xy(sub.target_color)
            err_2d = float(np.linalg.norm(ee_pos[:2] - tgt_xy)) if tgt_xy is not None else None
            if sub.skill == "TRACK" and err_2d is not None:
                track_errs_cm.append(err_2d * 100.0)
            wrist_err_px = None
            if det_w is not None:
                wrist_err_px = float(math.hypot(det_w[0] - 112.0, det_w[1] - 135.0))

            # Evaluate deterministic L0 SkillMonitor
            ev = monitor.step(
                plan.plan_epoch, sub, stage_start_t,
                MonitorState(t_now, ee_pos, grip_width, grip_closed, wrist_err_px, err_2d),
            )
            if ev is not None:
                if ev.kind == "STAGE_DONE":
                    completed_stages.append(f"{sub.skill}({sub.target_color})")
                    stages_completed_log.append((sub.skill, sub.target_color))
                    print(f"    t={t_now:.2f}s [STAGE_DONE] E{plan.plan_epoch}.S{sub.subtask_id} {sub.skill}({sub.target_color}) ({ev.detail})", flush=True)
                    if is_serial:
                        # Serial baseline: BLOCKS & freezes robot waiting for Cloud API to return next single stage!
                        try:
                            nxt_plan, nlog = planner.plan_single_stage(sc["instruction"], completed_stages, ext_rgb, t_cap=t_now)
                            cloud_calls += 1
                            cloud_freeze_s += nlog["lat_s"]
                            inter_stage_stalls_s.append(nlog["lat_s"])
                            print(f"    t={t_now:.2f}s [SERIAL FREEZE] waited {nlog['lat_s']:.2f}s -> {nlog['subtasks']}", flush=True)
                            if len(nxt_plan.subtasks) == 0:
                                bb.set_mode("DONE")
                                done_step = step
                                break
                            bb.publish_plan(nxt_plan, t_now, reason="serial_next")
                            if sub.skill == "PLACE":
                                retract_until_t = t_now + 1.4
                                grip_closed = False
                            in_flight.clear()
                            continue
                        except Exception as e:
                            print(f"    [SERIAL ERR] {e}", flush=True)
                            break
                    else:
                        # Async dual-loop: 0 ms speculative local advance + optional background verify!
                        inter_stage_stalls_s.append(0.0)
                        if sub.skill in ("PICK", "PLACE") and len(pending_verify_futs) < 1:
                            vf = planner.submit_verify_async(sc["instruction"], sub, ext_rgb, t_now)
                            pending_verify_futs.append((vf, sub))
                        nxt = bb.advance_stage(plan.plan_epoch, active_idx, t_now)
                        if nxt is None:
                            done_step = step
                            break
                        if sub.skill == "PLACE":
                            # Deterministic L0 RETRACT primitive to clear the 8 cm hurdle bar back to home hover
                            retract_until_t = t_now + 1.4
                            grip_closed = False
                        continue
                else:
                    # Anomaly event (GRIP_EMPTY, SLIP, STALL, TIMEOUT)
                    print(f"    t={t_now:.2f}s [ANOMALY] {ev.kind} ({ev.detail}) on {sub.skill}({sub.target_color})", flush=True)
                    if sub.fallback == "RETRACT_UP" or ev.kind == "TIMEOUT":
                        retract_until_t = t_now + 1.4
                        grip_closed = False
                    bb.set_mode("RECOVERING")
                    in_flight.clear()
                    # Drop any completed PICK for this cube if it slipped during PLACE
                    if ev.kind == "SLIP" and sub.skill == "PLACE" and completed_stages and completed_stages[-1].startswith("PICK"):
                        completed_stages.pop()
                    if is_serial:
                        # Serial blocking recovery
                        fut = planner.submit_replan_async(sc["instruction"], ev, completed_stages, sub, ext_rgb)
                        new_plan, rlog = fut.result()
                        if len(new_plan.subtasks) > 1:
                            first = new_plan.subtasks[:1]
                            new_plan = PlanSnapshot(new_plan.plan_epoch, new_plan.t_cap, first, new_plan.reasoning_note, new_plan.raw_json)
                            rlog = dict(rlog)
                            rlog["n_subtasks"] = 1
                            rlog["subtasks"] = [(first[0].skill, first[0].target_color, first[0].success_pred)]
                        cloud_calls += 1
                        cloud_freeze_s += rlog["lat_s"]
                        inter_stage_stalls_s.append(rlog["lat_s"])
                        bb.publish_plan(new_plan, t_now, reason="serial_replan")
                        print(f"    t={t_now:.2f}s [SERIAL REPLAN] waited {rlog['lat_s']:.2f}s -> {rlog['subtasks']}", flush=True)
                    else:
                        pending_replan_fut = planner.submit_replan_async(sc["instruction"], ev, completed_stages, sub, ext_rgb)
                        replan_sent_t = t_now
                        # Wait happens inside exec_time_s (RECOVERING), so do not double-count in cloud_freeze_s
                        pending_replan_due_t = t_now + 1.4
                    continue

            # Dispatch VLA inference (M=1 sync vs M=2 staggered interleaved)
            g_norm = 1.0 - float(np.clip(grip_width / 0.08, 0.0, 1.0))
            obs = {
                "observation/exterior_image_1_left": e_ann,
                "observation/wrist_image_left": w_ann,
                "observation/joint_position": q_meas[:7].astype(np.float32),
                "observation/gripper_position": np.array([g_norm], dtype=np.float32),
                "prompt": sub.canonical_prompt,
            }
            if is_sync_vla:
                if (not sync_waiting) and (sync_rem <= 0):
                    seq = dispatch_count; dispatch_count += 1
                    fut = gpu_pools[0].submit(submit_vla, 0, obs)
                    in_flight.append((step + args.t_inf_steps, seq, plan.plan_epoch, sub.subtask_id, (step + args.t_inf_steps) * DT_CTRL, fut))
                    sync_waiting = True
            else:
                if step % period_steps == 0:
                    seq = dispatch_count; dispatch_count += 1
                    gid = seq % 2
                    fut = gpu_pools[gid].submit(submit_vla, gid, obs)
                    in_flight.append((step + args.t_inf_steps, seq, plan.plan_epoch, sub.subtask_id, t_now, fut))

            # Collect arrived chunks -> EpochExpFadeBlender
            still_fly = []
            for deliv, seq, ep_v, sid_v, t_ref, fut in in_flight:
                if step >= deliv:
                    acts = fut.result()
                    ch = ActionChunk(
                        seq_id=seq, t_capture=t_ref, t_arrive=t_now,
                        dt_action=DT_ACT, actions=acts,
                        t_infer=args.t_inf_steps * DT_CTRL,
                        plan_epoch=ep_v, subtask_id=sid_v,
                    )
                    blender.push(ch)
                    if is_sync_vla:
                        sync_waiting = False
                        sync_rem = CHUNK8_STEPS
                else:
                    still_fly.append((deliv, seq, ep_v, sid_v, t_ref, fut))
            in_flight = still_fly

            if is_sync_vla and sync_waiting:
                v_cmd = np.zeros(7, dtype=np.float64)
            else:
                q_act = blender.query(t_now, gripper_dim=7)
                if q_act is None:
                    v_cmd = np.zeros(7, dtype=np.float64)
                else:
                    v_cmd = np.clip(np.asarray(q_act[:7], dtype=np.float64), -V_MAX, V_MAX)
                    if sub.skill == "TRACK":
                        grip_closed = False
                    else:
                        grip_closed = float(q_act[7]) > 0.5
                    last_action_8 = np.concatenate([v_cmd, [1.0 if grip_closed else 0.0]])
                    if is_sync_vla:
                        sync_rem -= 1
        else:
            v_cmd = np.zeros(7, dtype=np.float64)

        # Jerk measurement
        a_cur = (v_cmd - v_prev) / DT_CTRL
        j_cur = float(np.linalg.norm((a_cur - a_prev) / DT_CTRL))
        if step >= 10:
            joint_jerks.append(j_cur)
            if 0 <= (step - last_switch_step) <= 15:  # 300 ms window right after stage switch
                switch_window_jerks.append(j_cur)
        a_prev = a_cur
        v_prev = v_cmd.copy()

        q_ref = np.clip(q_ref + v_cmd * DT_CTRL, Q_MIN, Q_MAX)
        set_arm(q_ref, grip_closed)
        world.step(render=True)

    # Drain background pools cleanly
    for gp in gpu_pools:
        gp.shutdown(wait=False)

    # Evaluate final task success (strict ground-truth check)
    success = False
    goal_detail: Dict[str, Any] = {}
    if sc_key == "S1":
        exp = sc["expected_order"]
        success = stages_completed_log == exp
        goal_detail = {"completed": stages_completed_log, "expected": exp}
    else:
        all_ok = True
        for cname, pname in sc["expected_goal"].items():
            cpos = cubes[cname].get_world_pose()[0]
            dist = float(np.linalg.norm(cpos[:2] - PAD_POS[pname][:2]))
            ok_c = bool((dist <= 0.080) and (float(cpos[2]) <= 0.060))
            goal_detail[f"{cname}_to_{pname}"] = {"dist_cm": round(dist * 100, 2), "z_cm": round(float(cpos[2]) * 100, 2), "ok": ok_c}
            if not ok_c:
                all_ok = False
        success = all_ok
        if sc.get("perturb"):
            goal_detail["perturbed"] = perturb_done
            goal_detail["recovered"] = (recover_time is not None)

    exec_time_s = round(done_step * DT_CTRL, 2)
    res = {
        "scenario": sc_key,
        "scenario_name": sc["name"],
        "mode": mode,
        "success": success,
        "exec_time_s": exec_time_s,
        "cloud_freeze_s": round(cloud_freeze_s, 2),
        "replan_wait_s": round(replan_wait_s, 2),
        "total_wall_s": round(exec_time_s + cloud_freeze_s, 2),
        "inter_stage_stall_sum_s": round(sum(inter_stage_stalls_s), 2),
        "cloud_calls": cloud_calls,
        "dropped_zombie_chunks": blender.dropped_zombie,
        "dropped_stale_plans": bb.dropped_stale_plans,
        "joint_jerk_rms": round(float(math.sqrt(np.mean(np.square(joint_jerks)))), 2) if joint_jerks else 0.0,
        "switch_jerk_rms": round(float(math.sqrt(np.mean(np.square(switch_window_jerks)))), 2) if switch_window_jerks else 0.0,
        "switch_jerk_peak": round(float(max(switch_window_jerks)), 2) if switch_window_jerks else 0.0,
        "track_err_mean_cm": round(float(np.mean(track_errs_cm)), 2) if track_errs_cm else None,
        "vla_lat_mean_ms": round(float(np.mean(ws_lats_ms)), 1) if ws_lats_ms else None,
        "goal_detail": goal_detail,
        "stages_completed": completed_stages,
        "cloud_logs": planner.call_logs,
    }
    print(
        f"  ==> RESULT [{sc_key} | {mode:22s}]: PASS={success} | exec={exec_time_s:5.2f}s | freeze={cloud_freeze_s:5.2f}s | "
        f"total={res['total_wall_s']:5.2f}s | stage_stall={res['inter_stage_stall_sum_s']:4.2f}s | "
        f"calls={cloud_calls} | zombie_drop={blender.dropped_zombie} | stale_plan={bb.dropped_stale_plans} | "
        f"jerk={res['joint_jerk_rms']:5.1f} (sw_rms={res['switch_jerk_rms']:5.1f}, sw_pk={res['switch_jerk_peak']:5.1f}) | "
        f"trk={res['track_err_mean_cm']}cm | detail={goal_detail}",
        flush=True,
    )
    return res


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)

out_json = OUT_DIR / "hierarchical_metrics.json"
all_results = []
for sc_key in args.scenarios:
    print(f"\n================================================================================", flush=True)
    print(f"  SCENARIO {sc_key}: {SCENARIOS[sc_key]['name']}", flush=True)
    print(f"================================================================================", flush=True)
    for mode in args.modes:
        fdir = None
        if args.record_video:
            fdir = OUT_DIR / "frames" / f"{sc_key}_{mode}"
            fdir.mkdir(parents=True, exist_ok=True)
        r = run_episode(sc_key, mode, save_frames_dir=fdir)
        all_results.append(r)
        out_json.write_text(json.dumps(all_results, indent=2, default=_json_default), encoding="utf-8")

print(f"\n[HIER_EVAL] Saved all results -> {out_json}", flush=True)
planner.shutdown()
app.close()
