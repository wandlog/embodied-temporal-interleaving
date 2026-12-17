"""Public-Benchmark Dual-System Hierarchical Evaluation on LIBERO (MuJoCo).

Uses 100% official LIBERO environments/BDDL predicates + official OpenPI `pi05_libero`
served on dual RTX 4090 (WebSocket ports 8010/8011) + live DeepSeek-Flash Think(low)
with packed `[Thinking]` context continuity and a 3-retry JSON watchdog.

Two evaluation tracks:
  1. --track libero10:
       Standard official LIBERO-10 (LIBERO-Long, 10 long-horizon tasks).
       Compares M1_Sync_K5 (official replan_steps=5) vs M2_Interleave_ExpFade (20 Hz
       staggered dual-GPU arrival with staleness-aware ExpFade blending).
  2. --track chain:
       5 ultra-long-horizon compositional LIBERO-Chain scenarios (2-5 official tasks
       chained inside a single live MuJoCo episode, 400-1200 steps) using OOD
       composite instructions (NO 3D coordinates passed to the cloud planner!):
         - L1_Kitchen_4Task_Prep      (libero_goal: stove + rack + cream_cheese + plate)
         - L2_Kitchen_4Task_Drawer    (libero_goal: stove + cabinet_top + mid_drawer + top_drawer_bowl)
         - L3_LivingRoom_4Obj_Basket  (libero_10 T0+T1: pack all 4 groceries into basket)
         - L4_Kitchen_Perturb_Straggler (libero_goal: physical bottle knock-back + +4.5s stale epoch packet)
         - L5_Kitchen_Preempt_5Task   (libero_goal: live mid-motion human rule-change preemption)
       5-way controlled ablation per scenario:
         - B0_Flat_Pi05:          Flat pi05_libero fed raw composite OOD prompt (no Cloud System-2)
         - A0_Serial_M1_Sync:     Blocking Cloud (1 skill/call) + M1_Sync_K5
         - A1_Serial_M2_ExpFade:  Blocking Cloud (1 skill/call) + M2_Interleave_ExpFade
         - A2_Async_NoEpochGate:  Full-plan async + 0 ms speculative advance + M2 (NO zombie gating!)
         - A3_Full_DualLoop:      Full-plan async + 0 ms speculative advance + EpochExpFade + M2
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import math
import os
import pathlib
import re
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

REPO_SRC = str(pathlib.Path(__file__).resolve().parents[1])
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from scheduler import ActionChunk, EpochExpFadeBlender

# Lazy-friendly LIBERO + OpenPI client imports
from libero.libero import benchmark as libero_benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools, websocket_client_policy

DT_CTRL = 0.05  # LIBERO control_freq = 20 Hz
LIBERO_RES = 256
RESIZE_SIZE = 224
DUMMY_ACTION = [0.0] * 6 + [-1.0]


# ---------------------------------------------------------------------------
# Canonical LIBERO skill catalogs (exact official pi05_libero prompts + BDDL)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LiberoSkill:
    skill_id: str
    prompt: str
    predicates: Tuple[Tuple[str, ...], ...]
    timeout_s: float = 16.0


GOAL_SKILLS: Dict[str, LiberoSkill] = {
    "G0": LiberoSkill("G0", "open the middle drawer of the cabinet", (("open", "wooden_cabinet_1_middle_region"),), 16.0),
    "G1": LiberoSkill("G1", "put the bowl on the stove", (("on", "akita_black_bowl_1", "flat_stove_1_cook_region"),), 18.0),
    "G2": LiberoSkill("G2", "put the wine bottle on top of the cabinet", (("on", "wine_bottle_1", "wooden_cabinet_1_top_side"),), 16.0),
    "G3": LiberoSkill("G3", "open the top drawer and put the bowl inside", (("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"),), 22.0),
    "G4": LiberoSkill("G4", "put the bowl on top of the cabinet", (("on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"),), 18.0),
    "G5": LiberoSkill("G5", "push the plate to the front of the stove", (("on", "plate_1", "main_table_stove_front_region"),), 16.0),
    "G6": LiberoSkill("G6", "put the cream cheese in the bowl", (("on", "cream_cheese_1", "akita_black_bowl_1"),), 18.0),
    "G7": LiberoSkill("G7", "turn on the stove", (("turnon", "flat_stove_1"),), 14.0),
    "G8": LiberoSkill("G8", "put the bowl on the plate", (("on", "akita_black_bowl_1", "plate_1"),), 18.0),
    "G9": LiberoSkill("G9", "put the wine bottle on the rack", (("on", "wine_bottle_1", "wine_rack_1_top_region"),), 18.0),
}

LIVING_SKILLS: Dict[str, LiberoSkill] = {
    "S0": LiberoSkill(
        "S0",
        "put both the alphabet soup and the tomato sauce in the basket",
        (
            ("in", "alphabet_soup_1", "basket_1_contain_region"),
            ("in", "tomato_sauce_1", "basket_1_contain_region"),
        ),
        28.0,
    ),
    "S1": LiberoSkill(
        "S1",
        "put both the cream cheese box and the butter in the basket",
        (
            ("in", "cream_cheese_1", "basket_1_contain_region"),
            ("in", "butter_1", "basket_1_contain_region"),
        ),
        28.0,
    ),
}


@dataclass(frozen=True)
class LiberoPlan:
    plan_epoch: int
    t_cap: float
    skill_ids: Tuple[str, ...]
    note: str = ""


class LiberoBlackboard:
    """Thread-safe plan board with strict Monotonic Epoch Gate."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.plan: Optional[LiberoPlan] = None
        self.active_idx: int = 0
        self.stage_start_t: float = 0.0
        self.mode: str = "INIT"  # INIT | EXEC | RECOVERING | DONE
        self.dropped_stale_plans: int = 0

    def publish(self, plan: LiberoPlan, t_now: float) -> bool:
        with self._lock:
            if self.plan is not None and plan.plan_epoch <= self.plan.plan_epoch:
                self.dropped_stale_plans += 1
                return False
            self.plan = plan
            self.active_idx = 0
            self.stage_start_t = t_now
            self.mode = "EXEC" if len(plan.skill_ids) > 0 else "DONE"
            return True

    def advance(self, expected_epoch: int, expected_idx: int, t_now: float) -> Optional[str]:
        with self._lock:
            if self.plan is None or self.plan.plan_epoch != expected_epoch or self.active_idx != expected_idx:
                return None
            self.active_idx += 1
            self.stage_start_t = t_now
            if self.active_idx >= len(self.plan.skill_ids):
                self.mode = "DONE"
                return None
            return self.plan.skill_ids[self.active_idx]

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self.mode = mode

    def set_stage_start(self, t_now: float) -> None:
        with self._lock:
            self.stage_start_t = t_now

    def snapshot(self) -> Tuple[Optional[LiberoPlan], int, Optional[str], float, str]:
        with self._lock:
            sid = None
            if self.plan is not None and 0 <= self.active_idx < len(self.plan.skill_ids):
                sid = self.plan.skill_ids[self.active_idx]
            return self.plan, self.active_idx, sid, self.stage_start_t, self.mode


# ---------------------------------------------------------------------------
# L2 Cloud Planner (DeepSeek-Flash Think-low + packed [Thinking] + 3x retry)
# ---------------------------------------------------------------------------
def _encode_rgb_b64(rgb: np.ndarray, size: Tuple[int, int] = (320, 320), quality: int = 85) -> str:
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    if img.size != size:
        img = img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    if not text:
        raise ValueError("Empty reply text")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError(f"No JSON object found: {text[:200]}")
        return json.loads(m.group(0))


class LiberoCloudPlanner:
    """Async DeepSeek Think(low) planner with packed [Thinking] & 3-retry watchdog."""

    def __init__(
        self,
        api_base: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-flash",
        reasoning_effort: str = "low",
        max_tokens: int = 6144,
        max_retries: int = 3,
    ) -> None:
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or DEEPSEEK_API_KEY in environment.")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._messages: List[Dict[str, Any]] = []
        self._epoch = 0
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.call_logs: List[Dict[str, Any]] = []
        self.retries_used = 0
        self.catalog: Dict[str, LiberoSkill] = {}

    def reset(self, catalog: Dict[str, LiberoSkill]) -> None:
        cat_lines = "\n".join(f'  - "{sid}": "{sk.prompt}"' for sid, sk in catalog.items())
        sys_prompt = (
            "You are the high-level System-2 task planner for a Franka Panda robot in a LIBERO household scene.\n"
            "A fast local interleaved VLA controller (pi0.5, System-1) executes your chosen skill IDs sequentially.\n"
            "You inspect ONLY the raw upright exterior RGB image (no 3D coordinates are provided).\n\n"
            f"Available canonical skill IDs:\n{cat_lines}\n\n"
            "CRITICAL OUTPUT RULES:\n"
            "- Output ONLY a single valid JSON object (no markdown fences, no extra prose).\n"
            "- Schema: {\"skills\": [\"G7\", \"G9\", ...], \"note\": \"one concise sentence\"}.\n"
            "- Only output skill IDs from the catalog above. If all required goals are already achieved, output {\"skills\": [], \"note\": \"done\"}.\n"
            "- Pay close attention to already-completed goals vs. objects that were knocked back or instructions that changed.\n"
        )
        with self._lock:
            self.catalog = dict(catalog)
            self._messages = [{"role": "system", "content": sys_prompt}]
            self._epoch = 0
            self.call_logs = []
            self.retries_used = 0

    def _evict_old_images_locked(self, max_imgs: int = 8, low_imgs: int = 5) -> None:
        locs = []
        for mi, m in enumerate(self._messages):
            c = m.get("content")
            if isinstance(c, list):
                for pi, part in enumerate(c):
                    if isinstance(part, dict) and part.get("type") == "image_url" and not part.get("_pinned"):
                        locs.append((mi, pi))
        if len(locs) + 1 <= max_imgs:
            return
        for mi, pi in locs[: (len(locs) + 1) - low_imgs]:
            self._messages[mi]["content"][pi] = {"type": "text", "text": "[earlier image evicted]"}

    def _build_wire_locked(self) -> List[Dict[str, Any]]:
        last_u = max((i for i, m in enumerate(self._messages) if m["role"] == "user"), default=-1)
        out = []
        for i, m in enumerate(self._messages):
            mc = dict(m)
            if isinstance(mc.get("content"), list):
                mc["content"] = [{k: v for k, v in p.items() if not k.startswith("_")} for p in mc["content"]]
            if self.reasoning_effort != "none" and mc["role"] == "assistant" and i > last_u:
                mc.setdefault("reasoning_content", "")
            out.append(mc)
        return out

    def _invoke(
        self,
        user_text: str,
        rgb: np.ndarray,
        t_cap: float,
        pin_image: bool = False,
        tag: str = "plan",
        single_stage: bool = False,
    ) -> Tuple[LiberoPlan, Dict[str, Any]]:
        b64 = _encode_rgb_b64(rgb)
        with self._lock:
            self._evict_old_images_locked()
            self._epoch += 1
            epoch = self._epoch
            user_msg = {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}, "_pinned": pin_image},
                ],
            }
            self._messages.append(user_msg)
            wire = self._build_wire_locked()

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            body = {
                "model": self.model,
                "messages": wire,
                "reasoning_effort": self.reasoning_effort,
                "max_tokens": self.max_tokens,
                "temperature": 0.0,
            }
            req = urllib.request.Request(
                self.url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=50) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                lat_s = time.perf_counter() - t0
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                parsed = _extract_json(content)
                raw_skills = parsed.get("skills") or []
                skills = [str(s).strip().upper() for s in raw_skills if str(s).strip().upper() in self.catalog]
                if single_stage and len(skills) > 1:
                    skills = skills[:1]
                note = str(parsed.get("note") or "")[:180]
                usage = data.get("usage") or {}
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("prompt_cache_hit_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                packed = f"[Thinking]\n{reasoning}\n[/Thinking]\n{content}" if reasoning else content
                with self._lock:
                    self._messages.append({"role": "assistant", "content": packed})
                    log = {
                        "tag": tag,
                        "epoch": epoch,
                        "t_cap": round(t_cap, 3),
                        "lat_s": round(lat_s, 3),
                        "attempt": attempt + 1,
                        "prompt_tok": ptok,
                        "cached_tok": ctok,
                        "reasoning_tok": rtok,
                        "skills": skills,
                        "note": note,
                    }
                    self.call_logs.append(log)
                return LiberoPlan(epoch, t_cap, tuple(skills), note), log
            except Exception as e:
                last_err = e
                with self._lock:
                    self.retries_used += 1
                if attempt + 1 < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))

        # Roll back trailing unpaired user message so context stays valid for future watchdog calls
        with self._lock:
            if self._messages and self._messages[-1] is user_msg:
                self._messages.pop()
        raise RuntimeError(f"CloudPlanner failed after {self.max_retries} attempts: {last_err}")

    def plan_initial(self, instruction: str, rgb: np.ndarray, single_stage: bool = False) -> Tuple[LiberoPlan, Dict[str, Any]]:
        if single_stage:
            prompt = (
                f"TASK: {instruction}\n"
                "Inspect the attached upright image and return JSON with ONLY the single next skill ID to execute first."
            )
            return self._invoke(prompt, rgb, 0.0, pin_image=True, tag="init_serial", single_stage=True)
        prompt = (
            f"TASK: {instruction}\n"
            "Inspect the attached upright image and return JSON with the COMPLETE ordered list of skill IDs to accomplish the task."
        )
        return self._invoke(prompt, rgb, 0.0, pin_image=True, tag="init_plan", single_stage=False)

    def plan_next_serial(self, instruction: str, done_skills: List[str], rgb: np.ndarray, t_cap: float) -> Tuple[LiberoPlan, Dict[str, Any]]:
        ds = ", ".join(done_skills) if done_skills else "none"
        prompt = (
            f"TASK: {instruction}\n"
            f"Currently satisfied skills: [{ds}].\n"
            "Inspect the image and return JSON with ONLY the single next skill ID (or [] if all goals are done)."
        )
        return self._invoke(prompt, rgb, t_cap, pin_image=False, tag="serial_next", single_stage=True)

    def submit_replan_async(
        self,
        reason: str,
        instruction: str,
        done_skills: List[str],
        rgb: np.ndarray,
        t_cap: float,
        single_stage: bool = False,
        tag: str = "replan",
    ) -> concurrent.futures.Future:
        ds = ", ".join(done_skills) if done_skills else "none"
        mode_hint = (
            "Return JSON with ONLY the single next skill ID."
            if single_stage
            else "Return JSON with the COMPLETE remaining ordered list of skill IDs to finish (or [] if done)."
        )
        prompt = (
            f"EVENT at t={t_cap:.2f}s: {reason}\n"
            f"ACTIVE TASK: {instruction}\n"
            f"Currently satisfied skills: [{ds}].\n"
            f"Inspect the live image carefully. {mode_hint}"
        )
        return self._pool.submit(self._invoke, prompt, rgb, t_cap, False, tag, single_stage)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (np.asarray(quat[:3], dtype=np.float64) * 2.0 * math.acos(w)) / den


def make_env(suite_name: str, task_id: int, trial_idx: int = 0, seed: int = 7, horizon: int = 1600):
    suite = libero_benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl_path = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=LIBERO_RES,
        camera_widths=LIBERO_RES,
        horizon=horizon,
    )
    env.seed(seed)
    env.reset()
    init_states = suite.get_task_init_states(task_id)
    obs = env.set_init_state(init_states[trial_idx % len(init_states)])
    for _ in range(10):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    return env, obs, task.language


def extract_obs_pair(obs: Dict[str, Any]):
    # LIBERO cameras require 180-degree rotation to match pi05_libero training
    ext_up = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wri_up = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(ext_up, RESIZE_SIZE, RESIZE_SIZE))
    wimg = image_tools.convert_to_uint8(image_tools.resize_with_pad(wri_up, RESIZE_SIZE, RESIZE_SIZE))
    state = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]))
    return ext_up, wri_up, img, wimg, state


def eval_skill_done(env, skill: LiberoSkill) -> bool:
    return all(bool(env.env._eval_predicate(list(p))) for p in skill.predicates)


def save_annotated_frame(
    out_path: pathlib.Path,
    ext_up: np.ndarray,
    wri_up: np.ndarray,
    line1: str,
    line2: str,
    banner: Optional[Tuple[str, Tuple[int, int, int]]] = None,
) -> None:
    canvas = Image.new("RGB", (320, 296), (15, 23, 42))
    main_im = Image.fromarray(ext_up).resize((320, 256), Image.Resampling.BILINEAR)
    pip = Image.fromarray(wri_up).resize((88, 88), Image.Resampling.BILINEAR)
    canvas.paste(main_im, (0, 40))
    canvas.paste(pip, (320 - 92, 296 - 92))
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([320 - 93, 296 - 93, 319, 295], outline=(148, 163, 184), width=1)
    dr.text((6, 4), line1[:52], fill=(248, 250, 252))
    dr.text((6, 21), line2[:52], fill=(125, 211, 252))
    if banner is not None:
        btxt, bcol = banner
        dr.rectangle([16, 46, 304, 68], fill=bcol)
        dr.text((24, 51), btxt[:46], fill=(255, 255, 255))
    canvas.save(out_path, quality=82)


# ---------------------------------------------------------------------------
# Track 1: Standard Official LIBERO-10 (LIBERO-Long)
# ---------------------------------------------------------------------------
def run_libero10_episode(
    clients,
    task_id: int,
    trial_idx: int,
    mode: str,
    t_inf_steps: int,
    replan_k: int = 5,
    max_steps: int = 520,
    seed: int = 7,
) -> Dict[str, Any]:
    is_sync = mode == "M1_Sync_K5"
    env, obs, lang = make_env("libero_10", task_id, trial_idx, seed=seed, horizon=max_steps + 200)
    blender = EpochExpFadeBlender(
        t_inf_nominal=t_inf_steps * DT_CTRL,
        tau_decay=0.055,
        fade_in_s=0.045,
        cross_stage_fade_s=0.080,
        tau_damp=0.045,
        max_slots=2 if not is_sync else 1,
        enable_epoch_gate=True,
        delay_aligned=not is_sync,
    )
    blender.set_active_stage(1, 0, 0.0)
    pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(len(clients))]
    in_flight = []
    dispatch = 0
    sync_wait = False
    sync_rem = 0
    last_grip = -1.0
    v_prev = np.zeros(6)
    a_prev = np.zeros(6)
    jerks: List[float] = []
    lats_ms: List[float] = []
    sync_wait_steps = 0
    success = False
    done_step = max_steps

    def submit(gid: int, elem: Dict[str, Any]):
        ts = time.perf_counter()
        out = clients[gid].infer(elem)
        lats_ms.append((time.perf_counter() - ts) * 1000.0)
        return np.asarray(out["actions"], dtype=np.float64)

    for step in range(max_steps):
        t_now = step * DT_CTRL
        _, _, img, wimg, state = extract_obs_pair(obs)
        elem = {"observation/image": img, "observation/wrist_image": wimg, "observation/state": state, "prompt": str(lang)}

        if is_sync:
            if (not sync_wait) and sync_rem <= 0:
                seq = dispatch; dispatch += 1
                fut = pools[0].submit(submit, 0, elem)
                in_flight.append((step + t_inf_steps, seq, (step + t_inf_steps) * DT_CTRL, fut))
                sync_wait = True
        else:
            # M=2 staggered every 1 step (50 ms = 20 Hz) alternating GPU 0 / GPU 1
            seq = dispatch; dispatch += 1
            gid = seq % len(clients)
            fut = pools[gid].submit(submit, gid, elem)
            in_flight.append((step + t_inf_steps, seq, t_now, fut))

        still = []
        for deliv, seq, tref, fut in in_flight:
            if step >= deliv:
                acts = fut.result()
                blender.push(ActionChunk(seq, tref, t_now, DT_CTRL, acts, t_inf_steps * DT_CTRL, 1, 0))
                if is_sync:
                    sync_wait = False
                    sync_rem = replan_k
            else:
                still.append((deliv, seq, tref, fut))
        in_flight = still

        if is_sync and sync_wait:
            act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip], dtype=np.float64)
            sync_wait_steps += 1
        else:
            q = blender.query(t_now, gripper_dim=6)
            if q is None:
                act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip], dtype=np.float64)
            else:
                act = np.asarray(q[:7], dtype=np.float64)
                act[6] = 1.0 if act[6] > 0.0 else -1.0
                last_grip = float(act[6])
                if is_sync:
                    sync_rem -= 1

        a_cur = (act[:6] - v_prev) / DT_CTRL
        if step >= 4:
            jerks.append(float(np.linalg.norm((a_cur - a_prev) / DT_CTRL)))
        a_prev = a_cur; v_prev = act[:6].copy()

        obs, _, done, _ = env.step(act.tolist())
        if done:
            success = True
            done_step = step + 1
            break

    for p in pools:
        p.shutdown(wait=False)
    env.close()
    return {
        "track": "libero10",
        "task_id": task_id,
        "language": str(lang),
        "trial": trial_idx,
        "mode": mode,
        "success": bool(success),
        "steps": done_step,
        "sync_wait_steps": sync_wait_steps,
        "active_steps": done_step - sync_wait_steps,
        "exec_time_s": round(done_step * DT_CTRL, 2),
        "action_jerk_rms": round(float(math.sqrt(np.mean(np.square(jerks)))), 2) if jerks else 0.0,
        "vla_lat_mean_ms": round(float(np.mean(lats_ms)), 1) if lats_ms else None,
        "vla_calls": dispatch,
    }


# ---------------------------------------------------------------------------
# Track 2: Ultra-Long-Horizon LIBERO-Chain Scenarios
# ---------------------------------------------------------------------------
CHAIN_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "L1": {
        "name": "L1_Kitchen_4Task_Prep",
        "suite": "libero_goal",
        "base_task_id": 7,
        "catalog": "goal",
        "max_steps": 1000,
        "instruction": (
            "I am preparing the kitchen for dinner. First switch on the flat stove burner, "
            "next lift the wine bottle up onto the top of the wooden cabinet, "
            "then drop the cream cheese inside the black bowl, "
            "and finally slide the plate over to the front of the stove."
        ),
        "target_skills": ["G7", "G2", "G6", "G5"],
    },
    "L2": {
        "name": "L2_Kitchen_4Task_Drawer",
        "suite": "libero_goal",
        "base_task_id": 3,
        "catalog": "goal",
        "max_steps": 1150,
        "instruction": (
            "Tidy up the counter using the top drawer first (so nothing on top gets bumped): "
            "first open the top drawer and store the black bowl inside it, "
            "next lift the wine bottle onto the top of the wooden cabinet, "
            "then power on the stove, "
            "and finally slide the plate to the front of the stove."
        ),
        "target_skills": ["G3", "G2", "G7", "G5"],
    },
    "L3": {
        "name": "L3_LivingRoom_4Obj_Basket",
        "suite": "libero_10",
        "base_task_id": 0,
        "catalog": "living",
        "max_steps": 1100,
        "instruction": (
            "Pack all four grocery items into the wicker basket: start with the two canned/jarred items "
            "(the alphabet soup and the tomato sauce), and then pack the two dairy items "
            "(the cream cheese box and the butter)."
        ),
        "target_skills": ["S0", "S1"],
    },
    "L4": {
        "name": "L4_Kitchen_Perturb_Straggler",
        "suite": "libero_goal",
        "base_task_id": 7,
        "catalog": "goal",
        "max_steps": 1050,
        "instruction": (
            "First turn on the stove, then put the wine bottle on top of the wooden cabinet, "
            "and finally push the plate to the front of the stove."
        ),
        "target_skills": ["G7", "G2", "G5"],
        "perturb": {"after_skill": "G2", "delay_s": 1.8, "joint": "wine_bottle_1_joint0", "stale_skill": "G0"},
    },
    "L5": {
        "name": "L5_Kitchen_Preempt_4Task",
        "suite": "libero_goal",
        "base_task_id": 7,
        "catalog": "goal",
        "max_steps": 1300,
        "instruction": (
            "Turn on the stove, put the cream cheese in the black bowl, "
            "and push the plate to the front of the stove."
        ),
        "preempt": {
            "during_skill": "G6",
            "after_s": 0.8,
            "new_instruction": (
                "CHANGE OF PLANS! Do NOT put the cream cheese in the bowl — "
                "instead keep the stove on, put the wine bottle on top of the wooden cabinet, "
                "push the plate to the front of the stove, and put the black bowl on the stove."
            ),
            "new_target_skills": ["G7", "G2", "G5", "G1"],
        },
        "target_skills": ["G7", "G2", "G5", "G1"],
    },
}


def run_chain_episode(
    clients,
    planner: LiberoCloudPlanner,
    sc_key: str,
    mode: str,
    t_inf_steps: int,
    trial_idx: int = 0,
    seed: int = 7,
    frames_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    sc = CHAIN_SCENARIOS[sc_key]
    catalog = GOAL_SKILLS if sc["catalog"] == "goal" else LIVING_SKILLS
    is_flat = mode == "B0_Flat_Pi05"
    is_serial = mode.startswith("A0_") or mode.startswith("A1_")
    is_sync_vla = mode == "A0_Serial_M1_Sync"
    enable_epoch_gate = (mode == "A3_Full_DualLoop") or is_serial or is_flat

    env, obs, _ = make_env(sc["suite"], sc["base_task_id"], trial_idx, seed=seed, horizon=sc["max_steps"] + 300)
    home_pos = np.array(obs["robot0_eef_pos"], dtype=np.float64).copy()
    home_rot = Rotation.from_quat(obs["robot0_eef_quat"])
    saved_joints: Dict[str, np.ndarray] = {}
    if sc.get("perturb"):
        jn = sc["perturb"]["joint"]
        saved_joints[jn] = np.array(env.sim.data.get_joint_qpos(jn), dtype=np.float64).copy()

    ext_up, _, _, _, _ = extract_obs_pair(obs)
    active_instruction = sc["instruction"]
    target_skills = list(sc["target_skills"])

    bb = LiberoBlackboard()
    blender = EpochExpFadeBlender(
        t_inf_nominal=t_inf_steps * DT_CTRL,
        tau_decay=0.055,
        fade_in_s=0.045,
        cross_stage_fade_s=0.080,
        tau_damp=0.045,
        max_slots=2 if not is_sync_vla else 1,
        enable_epoch_gate=enable_epoch_gate,
        delay_aligned=not is_sync_vla,
    )

    cloud_calls = 0
    cloud_freeze_s = 0.0
    replan_wait_s = 0.0
    inter_stage_stalls: List[float] = []
    if not is_flat:
        planner.reset(catalog)
        try:
            init_plan, log0 = planner.plan_initial(active_instruction, ext_up, single_stage=is_serial)
        except Exception as e:
            env.close()
            return {"track": "chain", "scenario": sc_key, "mode": mode, "success": False, "error": str(e)}
        cloud_calls += 1
        cloud_freeze_s += log0["lat_s"]
        bb.publish(init_plan, 0.0)
        print(f"  [{sc_key} | {mode:20s}] INIT E{init_plan.plan_epoch} ({log0['lat_s']:.2f}s, rtok={log0['reasoning_tok']}): {list(init_plan.skill_ids)}", flush=True)
    else:
        blender.set_active_stage(1, 0, 0.0)
        print(f"  [{sc_key} | {mode:20s}] FLAT raw OOD prompt -> pi05_libero", flush=True)

    pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(len(clients))]
    in_flight = []
    dispatch = 0
    sync_wait = False
    sync_rem = 0
    replan_k = 5
    last_grip = -1.0
    last_act7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    last_stage_key = (-1, -1)
    last_switch_step = -999

    hold_cnt = 0
    regress_cnt = 0
    completed_ever: set[str] = set()
    stage_done_log: List[Tuple[float, str]] = []
    last_anomaly_t = -999.0

    perturb_done = False
    perturb_trigger_t: Optional[float] = None
    perturb_time: Optional[float] = None
    straggler_plan: Optional[LiberoPlan] = None
    straggler_due_t: Optional[float] = None

    preempt_done = False
    preempt_time: Optional[float] = None

    retract_steps = 0
    retract_release_steps = 0
    retract_lift_steps = 0
    retract_mode = "none"  # "none" | "home"
    pending_fut: Optional[concurrent.futures.Future] = None
    pending_due_t: Optional[float] = None
    pending_sent_t: Optional[float] = None
    pending_is_preempt = False

    v_prev = np.zeros(6)
    a_prev = np.zeros(6)
    jerks: List[float] = []
    sw_jerks: List[float] = []
    lats_ms: List[float] = []
    done_step = sc["max_steps"]

    def submit(gid: int, elem: Dict[str, Any]):
        ts = time.perf_counter()
        out = clients[gid].infer(elem)
        lats_ms.append((time.perf_counter() - ts) * 1000.0)
        return np.asarray(out["actions"], dtype=np.float64)

    def current_satisfied() -> List[str]:
        return [sid for sid, sk in catalog.items() if eval_skill_done(env, sk)]

    for step in range(sc["max_steps"]):
        t_now = step * DT_CTRL
        ext_up, wri_up, img, wimg, state = extract_obs_pair(obs)

        # 1. Delayed stale straggler arrival
        if (not is_flat) and straggler_plan is not None and straggler_due_t is not None and t_now >= straggler_due_t:
            ok = bb.publish(straggler_plan, t_now)
            print(f"    t={t_now:5.2f}s [STRAGGLER] stale E{straggler_plan.plan_epoch} -> accepted={ok} (dropped={bb.dropped_stale_plans})", flush=True)
            straggler_plan = None

        # 2. Async replan / preemption arrival (with retry watchdog on failure!)
        if (not is_flat) and pending_fut is not None and pending_due_t is not None and t_now >= pending_due_t:
            if pending_fut.done():
                try:
                    new_plan, rlog = pending_fut.result()
                    cloud_calls += 1
                    ok_pub = bb.publish(new_plan, t_now)
                    if pending_sent_t is not None and not pending_is_preempt:
                        replan_wait_s += (t_now - pending_sent_t)
                    rate = 100.0 * rlog["cached_tok"] / max(1, rlog["prompt_tok"])
                    print(
                        f"    t={t_now:5.2f}s [REPLAN:{rlog['tag']}] E{new_plan.plan_epoch} lat={rlog['lat_s']:.2f}s "
                        f"cache={rlog['cached_tok']}/{rlog['prompt_tok']}({rate:.0f}%) ok={ok_pub}: {list(new_plan.skill_ids)}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"    t={t_now:5.2f}s [REPLAN ERR -> WATCHDOG RETRY] {e}", flush=True)
                    # Watchdog: recover from RECOVERING by allowing immediate retry next cycle
                    bb.set_mode("RECOVERING")
                pending_fut = None
                pending_sent_t = None
                pending_is_preempt = False

        # 3. Record annotated frame (every 2 steps = 10 fps)
        banner = None
        if perturb_time is not None and (t_now - perturb_time) < 2.0:
            banner = ("PERTURBATION: BOTTLE KNOCKED BACK!", (185, 28, 28))
        elif preempt_time is not None and (t_now - preempt_time) < 2.0:
            banner = ("HUMAN PREEMPTION: RULE CHANGED!", (126, 34, 206))

        if frames_dir is not None and step % 2 == 0:
            if is_flat:
                st_txt = "FLAT OOD PROMPT"
                ep_txt = "E0"
            else:
                pl_s, _, sid_s, _, bm_s = bb.snapshot()
                st_txt = f"{sid_s}" if sid_s else bm_s
                ep_txt = f"E{pl_s.plan_epoch}" if pl_s else "E0"
            l1 = f"{mode[:14]} t={t_now:4.1f}s frz={cloud_freeze_s:.1f}s {ep_txt}"
            l2 = f"Stage:{st_txt} zmb={blender.dropped_zombie} stale={bb.dropped_stale_plans}"
            save_annotated_frame(frames_dir / f"f_{step:04d}.jpg", ext_up, wri_up, l1, l2, banner)

        # 4. Determine active prompt & handle L0 monitoring / events
        active_prompt: Optional[str] = None
        if is_flat:
            active_prompt = active_instruction
            # Check preemption instruction swap for fairness on L5
            if sc.get("preempt") and (not preempt_done) and t_now >= 12.0:
                preempt_done = True
                preempt_time = t_now
                active_instruction = sc["preempt"]["new_instruction"]
                active_prompt = active_instruction
            # Check if all target skills satisfied
            sat = current_satisfied()
            if sc.get("perturb") and (not perturb_done):
                p_cfg = sc["perturb"]
                if p_cfg["after_skill"] in sat and perturb_trigger_t is None:
                    perturb_trigger_t = t_now + p_cfg["delay_s"]
                if perturb_trigger_t is not None and t_now >= perturb_trigger_t:
                    perturb_done = True
                    perturb_time = t_now
                    jn = p_cfg["joint"]
                    env.sim.data.set_joint_qpos(jn, saved_joints[jn])
                    env.sim.data.set_joint_qvel(jn, np.zeros(len(env.sim.data.get_joint_qvel(jn))))
                    env.sim.forward()
                    sat = current_satisfied()
            if all(s in sat for s in target_skills):
                done_step = step + 1
                break
        else:
            plan, aidx, sid, st_t, bb_mode = bb.snapshot()
            if bb_mode == "DONE" or plan is None:
                done_step = step
                break

            # Watchdog: if stuck in RECOVERING with no in-flight replan, re-submit immediately
            if bb_mode == "RECOVERING" and pending_fut is None and (t_now - last_anomaly_t) >= 2.0:
                last_anomaly_t = t_now
                pending_fut = planner.submit_replan_async(
                    "WATCHDOG_RETRY (previous replan returned error)",
                    active_instruction, current_satisfied(), ext_up, t_now,
                    single_stage=is_serial, tag="watchdog_replan",
                )
                pending_due_t = t_now + 1.4
                pending_sent_t = t_now
                pending_is_preempt = False

            cur_key = (plan.plan_epoch, aidx if sid else -1)
            if cur_key != last_stage_key and sid is not None:
                if last_stage_key != (-1, -1):
                    last_switch_step = step
                blender.set_active_stage(plan.plan_epoch, aidx, t_now, last_action=last_act7)
                sync_wait = False
                sync_rem = 0
                hold_cnt = 0
                last_stage_key = cur_key

            # Scenario L4: physical perturbation after target skill completes
            if sc.get("perturb") and (not perturb_done):
                p_cfg = sc["perturb"]
                if p_cfg["after_skill"] in completed_ever and perturb_trigger_t is None:
                    perturb_trigger_t = t_now + p_cfg["delay_s"]
                if perturb_trigger_t is not None and t_now >= perturb_trigger_t:
                    perturb_done = True
                    perturb_time = t_now
                    jn = p_cfg["joint"]
                    env.sim.data.set_joint_qpos(jn, saved_joints[jn])
                    env.sim.data.set_joint_qvel(jn, np.zeros(len(env.sim.data.get_joint_qvel(jn))))
                    env.sim.forward()
                    print(f"    t={t_now:5.2f}s [PERTURB!] Knocked {jn} back to initial table pose!", flush=True)
                    straggler_plan = LiberoPlan(plan.plan_epoch, t_now, (p_cfg["stale_skill"],), "stale delayed straggler")
                    straggler_due_t = t_now + 4.5

            # Scenario L5: live mid-motion human preemption
            if sc.get("preempt") and (not preempt_done) and sid == sc["preempt"]["during_skill"] and (t_now - st_t) >= sc["preempt"]["after_s"]:
                preempt_done = True
                preempt_time = t_now
                active_instruction = sc["preempt"]["new_instruction"]
                target_skills = list(sc["preempt"]["new_target_skills"])
                print(f"    t={t_now:5.2f}s [PREEMPT!] Human changed instruction mid-motion during {sid}!", flush=True)
                sat_now = current_satisfied()
                if is_serial:
                    fut = planner.submit_replan_async("HUMAN_PREEMPTION", active_instruction, sat_now, ext_up, t_now, single_stage=True, tag="preempt_serial")
                    try:
                        np_plan, rlog = fut.result()
                        cloud_calls += 1
                        cloud_freeze_s += rlog["lat_s"]
                        inter_stage_stalls.append(rlog["lat_s"])
                        bb.publish(np_plan, t_now)
                        in_flight.clear()
                        print(f"    t={t_now:5.2f}s [SERIAL PREEMPT] waited {rlog['lat_s']:.2f}s -> {list(np_plan.skill_ids)}", flush=True)
                    except Exception as e:
                        print(f"    t={t_now:5.2f}s [SERIAL PREEMPT ERR] {e}", flush=True)
                    continue
                else:
                    # Non-blocking: robot keeps executing smoothly until new epoch arrives!
                    pending_fut = planner.submit_replan_async("HUMAN_PREEMPTION", active_instruction, sat_now, ext_up, t_now, single_stage=False, tag="preempt")
                    pending_due_t = t_now + 1.4
                    pending_sent_t = t_now
                    pending_is_preempt = True

            if bb_mode == "EXEC" and sid is not None:
                sk = catalog[sid]
                sat_now = current_satisfied()

                # Check regression of previously completed required skill (e.g. L4 knock-back!)
                if perturb_done and sc.get("perturb") and sc["perturb"]["after_skill"] in completed_ever and sc["perturb"]["after_skill"] not in sat_now and sid != sc["perturb"]["after_skill"]:
                    regress_cnt += 1
                else:
                    regress_cnt = 0

                if regress_cnt >= 4 and (t_now - last_anomaly_t) >= 3.0 and pending_fut is None:
                    last_anomaly_t = t_now
                    reg_s = sc["perturb"]["after_skill"]
                    completed_ever.discard(reg_s)
                    print(f"    t={t_now:5.2f}s [ANOMALY:REGRESSION] {reg_s} reverted (detected in {regress_cnt*DT_CTRL:.2f}s)!", flush=True)
                    bb.set_mode("RECOVERING")
                    retract_release_steps = 5
                    retract_lift_steps = 12
                    retract_steps = 28
                    retract_mode = "home"
                    in_flight.clear()
                    if is_serial:
                        fut = planner.submit_replan_async(f"REGRESSION: {reg_s} was knocked back and is no longer satisfied.", active_instruction, sat_now, ext_up, t_now, single_stage=True, tag="replan_regress")
                        try:
                            np_plan, rlog = fut.result()
                            cloud_calls += 1
                            cloud_freeze_s += rlog["lat_s"]
                            inter_stage_stalls.append(rlog["lat_s"])
                            bb.publish(np_plan, t_now)
                            print(f"    t={t_now:5.2f}s [SERIAL REPLAN] waited {rlog['lat_s']:.2f}s -> {list(np_plan.skill_ids)}", flush=True)
                        except Exception as e:
                            print(f"    t={t_now:5.2f}s [SERIAL REPLAN ERR] {e}", flush=True)
                    else:
                        pending_fut = planner.submit_replan_async(f"REGRESSION: {reg_s} was knocked back and is no longer satisfied.", active_instruction, sat_now, ext_up, t_now, single_stage=False, tag="replan_regress")
                        pending_due_t = t_now + 1.4
                        pending_sent_t = t_now
                        pending_is_preempt = False
                    continue

                # Check current subtask BDDL completion (0.40s hysteresis + gripper open for put/place so object is fully released!)
                is_place_skill = any(p[0] in ("on", "in") for p in sk.predicates)
                grip_ok = (last_grip < 0.0) if is_place_skill else True
                if (sid in sat_now) and grip_ok:
                    hold_cnt += 1
                else:
                    hold_cnt = 0

                req_hold = 10 if sid == "G7" else 8
                if hold_cnt >= req_hold:
                    completed_ever.add(sid)
                    stage_done_log.append((round(t_now, 2), sid))
                    print(f"    t={t_now:5.2f}s [STAGE_DONE] E{plan.plan_epoch}.S{aidx} {sid} ({sk.prompt})", flush=True)
                    if is_serial:
                        try:
                            np_plan, nlog = planner.plan_next_serial(active_instruction, sat_now, ext_up, t_now)
                            cloud_calls += 1
                            cloud_freeze_s += nlog["lat_s"]
                            inter_stage_stalls.append(nlog["lat_s"])
                            print(f"    t={t_now:5.2f}s [SERIAL FREEZE] waited {nlog['lat_s']:.2f}s -> {list(np_plan.skill_ids)}", flush=True)
                            if len(np_plan.skill_ids) == 0:
                                bb.set_mode("DONE")
                                done_step = step + 1
                                break
                            bb.publish(np_plan, t_now)
                            retract_release_steps = 5
                            retract_lift_steps = 12
                            retract_steps = 28
                            retract_mode = "home"
                            in_flight.clear()
                        except Exception as e:
                            print(f"    t={t_now:5.2f}s [SERIAL ERR] {e}", flush=True)
                            bb.set_mode("RECOVERING")
                        continue
                    else:
                        inter_stage_stalls.append(0.0)
                        nxt = bb.advance(plan.plan_epoch, aidx, t_now)
                        if nxt is None:
                            done_step = step + 1
                            break
                        retract_release_steps = 5
                        retract_lift_steps = 12
                        retract_steps = 28
                        retract_mode = "home"
                        continue

                # Timeout watchdog for a stuck subtask
                if (t_now - st_t) >= sk.timeout_s and (t_now - last_anomaly_t) >= 4.0 and pending_fut is None:
                    last_anomaly_t = t_now
                    print(f"    t={t_now:5.2f}s [ANOMALY:TIMEOUT] {sid} exceeded {sk.timeout_s:.1f}s", flush=True)
                    retract_release_steps = 5
                    retract_lift_steps = 12
                    retract_steps = 28
                    retract_mode = "home"
                    if is_serial:
                        bb.set_mode("RECOVERING")
                        in_flight.clear()
                        fut = planner.submit_replan_async(f"TIMEOUT: {sid} did not complete in {sk.timeout_s:.1f}s.", active_instruction, sat_now, ext_up, t_now, single_stage=True, tag="replan_timeout")
                        try:
                            np_plan, rlog = fut.result()
                            cloud_calls += 1
                            cloud_freeze_s += rlog["lat_s"]
                            inter_stage_stalls.append(rlog["lat_s"])
                            bb.publish(np_plan, t_now)
                            print(f"    t={t_now:5.2f}s [SERIAL REPLAN] waited {rlog['lat_s']:.2f}s -> {list(np_plan.skill_ids)}", flush=True)
                        except Exception as e:
                            print(f"    t={t_now:5.2f}s [SERIAL REPLAN ERR] {e}", flush=True)
                    else:
                        # Skip stuck subtask or replan asynchronously while lifting slightly
                        bb.set_mode("RECOVERING")
                        in_flight.clear()
                        pending_fut = planner.submit_replan_async(f"TIMEOUT: {sid} did not complete in {sk.timeout_s:.1f}s. Retry or skip to finish remaining goals.", active_instruction, sat_now, ext_up, t_now, single_stage=False, tag="replan_timeout")
                        pending_due_t = t_now + 1.4
                        pending_sent_t = t_now
                        pending_is_preempt = False
                    continue

                active_prompt = sk.prompt

        # 5. VLA inference dispatch & EpochExpFade blending (or 2-phase L0 LIFT-THEN-HOME retract)
        if (not is_flat) and retract_mode == "home" and (retract_release_steps > 0 or retract_lift_steps > 0 or retract_steps > 0):
            # Drain arrived chunks into blender so EpochGate still rejects zombie chunks from prior stage
            still = []
            for deliv, seq, ep_v, sid_v, tref, fut in in_flight:
                if step >= deliv:
                    acts = fut.result()
                    blender.push(ActionChunk(seq, tref, t_now, DT_CTRL, acts, t_inf_steps * DT_CTRL, ep_v, sid_v))
                else:
                    still.append((deliv, seq, ep_v, sid_v, tref, fut))
            in_flight = still

            if retract_release_steps > 0:
                # Phase 0: pause 0.25s with gripper open so tall objects settle cleanly
                act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                retract_release_steps -= 1
            elif retract_lift_steps > 0:
                # Phase 1: lift straight vertically (+Z) to clear wine bottle / drawer handle / stove knob
                act = np.array([0.0, 0.0, 0.70, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                retract_lift_steps -= 1
            else:
                # Phase 2: translate cleanly back to proprioceptive home (pos, rot)
                cur_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                cur_rot = Rotation.from_quat(obs["robot0_eef_quat"])
                dp = home_pos - cur_pos
                dr = (home_rot * cur_rot.inv()).as_rotvec()
                if np.linalg.norm(dp) < 0.035 and np.linalg.norm(dr) < 0.15:
                    retract_steps = 0
                    retract_mode = "none"
                    if active_prompt is not None:
                        bb.set_stage_start(t_now)
                    act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
                else:
                    v_lin = np.clip(5.5 * dp, -0.80, 0.80)
                    v_ang = np.clip(2.0 * dr, -0.60, 0.60)
                    act = np.concatenate([v_lin, v_ang, [-1.0]])
                    retract_steps -= 1
                    if retract_steps == 0 and active_prompt is not None:
                        retract_mode = "none"
                        bb.set_stage_start(t_now)
            last_grip = -1.0
            last_act7 = act.copy()
        elif active_prompt is None:
            # RECOVERING: hold open at home; pace sim clock ~1:1 with wall clock while waiting for Cloud API
            act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
            last_grip = -1.0
            if pending_fut is not None and (not pending_fut.done()):
                time.sleep(DT_CTRL * 0.85)
        else:
            ep_cur = 1 if is_flat else (plan.plan_epoch if plan else 1)
            sid_cur = 0 if is_flat else aidx
            elem = {"observation/image": img, "observation/wrist_image": wimg, "observation/state": state, "prompt": active_prompt}

            if is_sync_vla:
                if (not sync_wait) and sync_rem <= 0:
                    seq = dispatch; dispatch += 1
                    fut = pools[0].submit(submit, 0, elem)
                    in_flight.append((step + t_inf_steps, seq, ep_cur, sid_cur, (step + t_inf_steps) * DT_CTRL, fut))
                    sync_wait = True
            else:
                seq = dispatch; dispatch += 1
                gid = seq % len(clients)
                fut = pools[gid].submit(submit, gid, elem)
                in_flight.append((step + t_inf_steps, seq, ep_cur, sid_cur, t_now, fut))

            still = []
            for deliv, seq, ep_v, sid_v, tref, fut in in_flight:
                if step >= deliv:
                    acts = fut.result()
                    blender.push(ActionChunk(seq, tref, t_now, DT_CTRL, acts, t_inf_steps * DT_CTRL, ep_v, sid_v))
                    if is_sync_vla:
                        sync_wait = False
                        sync_rem = replan_k
                else:
                    still.append((deliv, seq, ep_v, sid_v, tref, fut))
            in_flight = still

            if is_sync_vla and sync_wait:
                act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip], dtype=np.float64)
            else:
                q = blender.query(t_now, gripper_dim=6)
                if q is None:
                    act = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, last_grip], dtype=np.float64)
                else:
                    act = np.asarray(q[:7], dtype=np.float64)
                    act[6] = 1.0 if act[6] > 0.0 else -1.0
                    last_grip = float(act[6])
                    last_act7 = act.copy()
                    if is_sync_vla:
                        sync_rem -= 1

        # 6. Action-space jerk measurement (6-DoF delta pose)
        a_cur = (act[:6] - v_prev) / DT_CTRL
        if step >= 4:
            j_val = float(np.linalg.norm((a_cur - a_prev) / DT_CTRL))
            jerks.append(j_val)
            if 0 <= (step - last_switch_step) <= 6:  # 300 ms post-switch window
                sw_jerks.append(j_val)
        a_prev = a_cur; v_prev = act[:6].copy()

        obs, _, _, _ = env.step(act.tolist())

    # Evaluate final BDDL sub-goal satisfaction
    final_sat = current_satisfied()
    subgoal_detail = {s: (s in final_sat) for s in target_skills}
    n_done = sum(1 for v in subgoal_detail.values() if v)
    n_tot = len(target_skills)
    success = (n_done == n_tot)
    exec_time_s = round(done_step * DT_CTRL, 2)

    for p in pools:
        p.shutdown(wait=False)
    env.close()

    res = {
        "track": "chain",
        "scenario": sc_key,
        "scenario_name": sc["name"],
        "mode": mode,
        "success": bool(success),
        "subgoals_done": n_done,
        "subgoals_total": n_tot,
        "subgoals_reached_ever": sorted(completed_ever),
        "subgoal_detail": subgoal_detail,
        "steps": done_step,
        "exec_time_s": exec_time_s,
        "cloud_freeze_s": round(cloud_freeze_s, 2),
        "replan_wait_s": round(replan_wait_s, 2),
        "total_wall_s": round(exec_time_s + cloud_freeze_s, 2),
        "inter_stage_stall_sum_s": round(sum(inter_stage_stalls), 2),
        "cloud_calls": cloud_calls,
        "cloud_retries": 0 if is_flat else planner.retries_used,
        "dropped_zombie_chunks": blender.dropped_zombie,
        "dropped_stale_plans": bb.dropped_stale_plans,
        "action_jerk_rms": round(float(math.sqrt(np.mean(np.square(jerks)))), 2) if jerks else 0.0,
        "switch_jerk_rms": round(float(math.sqrt(np.mean(np.square(sw_jerks)))), 2) if sw_jerks else 0.0,
        "switch_jerk_peak": round(float(max(sw_jerks)), 2) if sw_jerks else 0.0,
        "vla_lat_mean_ms": round(float(np.mean(lats_ms)), 1) if lats_ms else None,
        "stage_done_log": stage_done_log,
        "cloud_logs": [] if is_flat else planner.call_logs,
    }
    print(
        f"  ==> RESULT [{sc_key} | {mode:20s}]: PASS={str(success):5s} ({n_done}/{n_tot}) | "
        f"exec={exec_time_s:5.2f}s frz={cloud_freeze_s:5.2f}s rwait={replan_wait_s:4.2f}s tot={res['total_wall_s']:5.2f}s | "
        f"stall={res['inter_stage_stall_sum_s']:5.2f}s calls={cloud_calls} zmb={blender.dropped_zombie:2d} stale={bb.dropped_stale_plans} | "
        f"jerk={res['action_jerk_rms']:6.1f} sw_rms={res['switch_jerk_rms']:6.1f} sw_pk={res['switch_jerk_peak']:6.1f} | {subgoal_detail}",
        flush=True,
    )
    return res


def _json_default(o: Any) -> Any:
    return o.item() if hasattr(o, "item") else str(o)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["libero10", "chain", "both"], default="both")
    ap.add_argument("--ports", type=int, nargs="+", default=[8010, 8011])
    ap.add_argument("--t-inf-steps", type=int, default=2, help="2 steps @ 20Hz = 100ms real-time VLA latency")
    ap.add_argument("--l10-tasks", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--l10-trials", type=int, default=1)
    ap.add_argument("--l10-modes", nargs="+", default=["M1_Sync_K5", "M2_Interleave_ExpFade"])
    ap.add_argument("--scenarios", nargs="+", default=["L1", "L2", "L3", "L4", "L5"])
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["B0_Flat_Pi05", "A0_Serial_M1_Sync", "A1_Serial_M2_ExpFade", "A2_Async_NoEpochGate", "A3_Full_DualLoop"],
    )
    ap.add_argument("--record-video", action="store_true")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    ws = os.environ.get("EMBODIED_WS", "./workspace")
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(ws) / "projects" / "libero_hier" / f"eval_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    clients = [websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=p) for p in args.ports]
    dummy = {
        "observation/image": np.zeros((RESIZE_SIZE, RESIZE_SIZE, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((RESIZE_SIZE, RESIZE_SIZE, 3), dtype=np.uint8),
        "observation/state": np.zeros((8,), dtype=np.float32),
        "prompt": "turn on the stove",
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(clients)) as pool:
        outs = [f.result() for f in [pool.submit(c.infer, dummy) for c in clients]]
    # Measure warm latency across 4 calls
    ts = []
    for _ in range(4):
        t0 = time.perf_counter()
        clients[0].infer(dummy)
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(f"[LIBERO_EVAL] Connected ports={args.ports}, action_shape={np.asarray(outs[0]['actions']).shape}, warm_lat={np.mean(ts):.1f} ms", flush=True)

    all_res: Dict[str, Any] = {"libero10": [], "chain": []}
    out_json = out_dir / "libero_hierarchical_metrics.json"

    if args.track in ("libero10", "both"):
        print("\n==================== TRACK 1: OFFICIAL LIBERO-10 ====================", flush=True)
        for tid in args.l10_tasks:
            for tr in range(args.l10_trials):
                for mode in args.l10_modes:
                    r = run_libero10_episode(clients, tid, tr, mode, args.t_inf_steps, seed=args.seed)
                    all_res["libero10"].append(r)
                    print(
                        f"  [L10 T{tid:d} tr={tr} | {mode:21s}] PASS={str(r['success']):5s} | "
                        f"steps={r['steps']:3d} (wait={r['sync_wait_steps']:3d}) | t={r['exec_time_s']:5.2f}s | "
                        f"jerk={r['action_jerk_rms']:6.1f} | vla={r['vla_lat_mean_ms']}ms | {r['language'][:48]}",
                        flush=True,
                    )
                    out_json.write_text(json.dumps(all_res, indent=2, default=_json_default), encoding="utf-8")

    if args.track in ("chain", "both"):
        print("\n==================== TRACK 2: LIBERO-CHAIN ====================", flush=True)
        planner = LiberoCloudPlanner(api_base=args.api_base, model=args.model, reasoning_effort="low", max_tokens=6144)
        for sc_key in args.scenarios:
            print(f"\n--- SCENARIO {sc_key}: {CHAIN_SCENARIOS[sc_key]['name']} ---", flush=True)
            for mode in args.modes:
                fdir = None
                if args.record_video:
                    fdir = out_dir / "frames" / f"{sc_key}_{mode}"
                    fdir.mkdir(parents=True, exist_ok=True)
                r = run_chain_episode(clients, planner, sc_key, mode, args.t_inf_steps, seed=args.seed, frames_dir=fdir)
                all_res["chain"].append(r)
                out_json.write_text(json.dumps(all_res, indent=2, default=_json_default), encoding="utf-8")
        planner.shutdown()

    print(f"\n[LIBERO_EVAL] ALL DONE -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
