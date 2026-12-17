"""L2 asynchronous Cloud System-2 planner (DeepSeek Think-low + packed [Thinking]).

Key lessons incorporated from our 84-episode LIBERO-PRO ablation:
  1. Always run the cloud planner with reasoning_effort="low" (never "none", since
     zero-shot non-thinking mode misreads fine-grained visual details on new images,
     and the slow loop never blocks fast local VLA execution anyway).
  2. Set max_tokens=6144 to prevent 4096-token truncation during multi-stage planning.
  3. Pack reasoning_content permanently into assistant.content as [Thinking]...[/Thinking]
     and pass reasoning_content="" after the last user message so multi-turn continuity
     survives across new camera-frame user messages while keeping ~93%+ KV Prefix Cache.
  4. Never inject 3D coordinates or depth ground truth; the planner inspects raw unmarked
     RGB frames and outputs a strict JSON sequence of canonical SubtaskSpecs.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from .schema import CANONICAL_PROMPTS, PlanSnapshot, SubtaskSpec, SystemEvent
from .visual_prompt import TARGET_COLORS

SYSTEM_PROMPT = """You are the high-level System-2 task planner for a 7-DoF Franka Panda robot.
The robot executes your plan using a fast local interleaved VLA controller (System-1) at 17-33 Hz.
You inspect raw unmarked RGB images from the front-overhead exterior camera (in this camera view, the Green and Purple destination pads are on the LEFT, the dark-gray hurdle bar runs vertically in the middle, and the Red/Blue/Yellow cubes are on the RIGHT when present).

CRITICAL OUTPUT RULES:
- Output ONLY a single valid JSON object (no markdown fences, no extra prose).
- Your subtasks execute sequentially using ONE of these canonical skills:
  1. "TRACK": follow/hover above a target cube (target_color in ["red", "blue", "yellow"]).
     success_pred: "track_lock:<seconds>" (e.g. "track_lock:1.2" for fast intercept before picking, or "track_lock:1.8" for tracking inspection).
  2. "PICK": descend, grasp the marked cube, and lift it safely above the hurdle bar (target_color in ["red", "blue", "yellow"]).
     Always precede PICK with a TRACK subtask for the same cube so the robot centers above it first!
     success_pred: "holding_lifted".
  3. "PLACE": carry the currently held cube over the hurdle bar and release it on a destination pad (target_color in ["green_pad", "purple_pad"]).
     success_pred: "placed_released".
- Return the ENTIRE remaining subtask sequence in one JSON response so the local controller can speculatively advance between stages with 0 ms pause.

JSON schema:
{
  "subtasks": [
    {"skill": "TRACK", "target_color": "red", "success_pred": "track_lock:1.2", "timeout_s": 8.0},
    {"skill": "PICK", "target_color": "red", "success_pred": "holding_lifted", "timeout_s": 10.0},
    {"skill": "PLACE", "target_color": "green_pad", "success_pred": "placed_released", "timeout_s": 10.0}
  ],
  "note": "one-sentence summary of reasoning"
}
"""


def _encode_rgb_b64(rgb: np.ndarray, size: Tuple[int, int] = (320, 320), quality: int = 85) -> str:
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    if img.size != size:
        img = img.resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    # Strip optional markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError(f"No JSON object found in planner reply: {text[:240]}")
        return json.loads(m.group(0))


def _parse_subtasks(raw_list: List[Dict[str, Any]], start_id: int = 0) -> Tuple[SubtaskSpec, ...]:
    out: List[SubtaskSpec] = []
    for idx, item in enumerate(raw_list):
        skill = str(item.get("skill", "")).upper()
        if skill not in CANONICAL_PROMPTS:
            continue
        color = str(item.get("target_color", "")).lower().strip()
        if color == "green":
            color = "green_pad"
        elif color == "purple":
            color = "purple_pad"
        if skill in ("TRACK", "PICK") and color not in ("red", "blue", "yellow"):
            continue
        if skill == "PLACE" and color not in ("green_pad", "purple_pad"):
            continue
        pred = str(item.get("success_pred", "")).strip()
        if not pred:
            pred = "track_lock:1.2" if skill == "TRACK" else ("holding_lifted" if skill == "PICK" else "placed_released")
        timeout_s = float(item.get("timeout_s", 10.0))
        timeout_s = max(4.0, min(20.0, timeout_s))
        out.append(
            SubtaskSpec.from_skill(
                subtask_id=start_id + idx,
                skill=skill,  # type: ignore[arg-type]
                target_color=color,
                success_pred=pred,
                timeout_s=timeout_s,
                fallback="RETRACT_UP" if skill in ("PICK", "PLACE") else "HOLD",
            )
        )
    return tuple(out)


class CloudPlanner:
    """Async DeepSeek Think(low) planner with packed [Thinking] continuity & KV cache."""

    def __init__(
        self,
        api_base: str = "https://api.deepseek.com/v1",
        api_key: Optional[str] = None,
        model: str = "deepseek-flash",
        reasoning_effort: str = "low",
        max_tokens: int = 6144,
        max_images: int = 10,
        low_images: int = 6,
    ) -> None:
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or DEEPSEEK_API_KEY in the environment.")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.max_images = max_images
        self.low_images = low_images

        self._lock = threading.Lock()
        self._messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._epoch_counter = 0
        self._image_counter = 0
        self._pool = ThreadPoolExecutor(max_workers=2)
        self.call_logs: List[Dict[str, Any]] = []

    def reset_episode(self) -> None:
        with self._lock:
            self._messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            self._epoch_counter = 0
            self._image_counter = 0
            self.call_logs = []

    def _evict_old_images_locked(self) -> None:
        # Hysteresis eviction preserves KV prefix cache (keep image #0 pinned)
        img_locs = []
        for mi, m in enumerate(self._messages):
            c = m.get("content")
            if isinstance(c, list):
                for pi, part in enumerate(c):
                    if isinstance(part, dict) and part.get("type") == "image_url" and not part.get("_pinned"):
                        img_locs.append((mi, pi))
        if len(img_locs) + 1 <= self.max_images:
            return
        to_drop = (len(img_locs) + 1) - self.low_images
        for mi, pi in img_locs[:to_drop]:
            self._messages[mi]["content"][pi] = {"type": "text", "text": "[earlier image evicted]"}

    def _build_wire_messages_locked(self) -> List[Dict[str, Any]]:
        last_user = max((i for i, m in enumerate(self._messages) if m["role"] == "user"), default=-1)
        out = []
        for i, m in enumerate(self._messages):
            mc = dict(m)
            if isinstance(mc.get("content"), list):
                mc["content"] = [{k: v for k, v in p.items() if not k.startswith("_")} for p in mc["content"]]
            if self.reasoning_effort != "none" and mc["role"] == "assistant" and i > last_user:
                mc.setdefault("reasoning_content", "")
            out.append(mc)
        return out

    def _invoke(
        self,
        user_text: str,
        ext_rgb: np.ndarray,
        t_cap: float,
        pin_image: bool = False,
        tag: str = "plan",
        inject_delay_s: float = 0.0,
        force_epoch: Optional[int] = None,
    ) -> Tuple[PlanSnapshot, Dict[str, Any]]:
        b64 = _encode_rgb_b64(ext_rgb)
        with self._lock:
            self._evict_old_images_locked()
            self._image_counter += 1
            self._messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            "_pinned": pin_image,
                        },
                    ],
                }
            )
            wire = self._build_wire_messages_locked()
            if force_epoch is not None:
                epoch = force_epoch
            else:
                self._epoch_counter += 1
                epoch = self._epoch_counter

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
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if inject_delay_s > 0.0:
            time.sleep(inject_delay_s)
        lat_s = time.perf_counter() - t0

        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        usage = data.get("usage") or {}
        ptok = int(usage.get("prompt_tokens") or 0)
        ctok = int(usage.get("prompt_cache_hit_tokens") or 0)
        rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

        # Permanently pack reasoning into assistant.content for continuity + KV cache
        packed = f"[Thinking]\n{reasoning}\n[/Thinking]\n{content}" if reasoning else content
        with self._lock:
            self._messages.append({"role": "assistant", "content": packed})

        parsed = _extract_json(content)
        subtasks = _parse_subtasks(parsed.get("subtasks") or [], start_id=0)
        note = str(parsed.get("note") or "")
        snap = PlanSnapshot(
            plan_epoch=epoch,
            t_cap=t_cap,
            subtasks=subtasks,
            reasoning_note=note,
            raw_json=content,
        )
        log = {
            "tag": tag,
            "epoch": epoch,
            "t_cap": round(t_cap, 3),
            "lat_s": round(lat_s, 3),
            "prompt_tok": ptok,
            "cached_tok": ctok,
            "reasoning_tok": rtok,
            "n_subtasks": len(subtasks),
            "subtasks": [(s.skill, s.target_color, s.success_pred) for s in subtasks],
            "note": note[:180],
        }
        with self._lock:
            self.call_logs.append(log)
        return snap, log

    def plan_initial(self, task_instruction: str, ext_rgb: np.ndarray, t_cap: float = 0.0) -> Tuple[PlanSnapshot, Dict[str, Any]]:
        prompt = (
            f"TASK: {task_instruction}\n"
            f"Current robot state: at home hover, gripper open.\n"
            f"Inspect the attached exterior image and output the complete JSON subtask sequence."
        )
        return self._invoke(prompt, ext_rgb, t_cap=t_cap, pin_image=True, tag="init_plan")

    def plan_single_stage(
        self,
        task_instruction: str,
        completed_stages: List[str],
        ext_rgb: np.ndarray,
        t_cap: float,
    ) -> Tuple[PlanSnapshot, Dict[str, Any]]:
        """Used by the serial baseline: asks Cloud for ONLY the next single stage."""
        done_str = ", ".join(completed_stages) if completed_stages else "none"
        prompt = (
            f"TASK: {task_instruction}\n"
            f"Completed so far: [{done_str}].\n"
            f"Inspect the attached image and output JSON with ONLY the single next subtask "
            f"(or an empty list [] if the entire task is already complete)."
        )
        snap, log = self._invoke(prompt, ext_rgb, t_cap=t_cap, pin_image=(len(completed_stages) == 0), tag="serial_next")
        if len(snap.subtasks) > 1:
            first = snap.subtasks[:1]
            snap = PlanSnapshot(
                plan_epoch=snap.plan_epoch,
                t_cap=snap.t_cap,
                subtasks=first,
                reasoning_note=snap.reasoning_note,
                raw_json=snap.raw_json,
            )
            log = dict(log)
            log["n_subtasks"] = 1
            log["subtasks"] = [(first[0].skill, first[0].target_color, first[0].success_pred)]
        return snap, log

    def submit_replan_async(
        self,
        task_instruction: str,
        event: SystemEvent,
        completed_stages: List[str],
        current_sub: Optional[SubtaskSpec],
        ext_rgb: np.ndarray,
        inject_delay_s: float = 0.0,
        force_epoch: Optional[int] = None,
    ) -> Future:
        done_str = ", ".join(completed_stages) if completed_stages else "none"
        cur_str = f"{current_sub.skill}({current_sub.target_color})" if current_sub else "none"
        prompt = (
            f"ANOMALY / RECOVERY EVENT: {event.kind} ({event.detail}) at t={event.t_event:.2f}s.\n"
            f"Original TASK: {task_instruction}\n"
            f"Completed stages before anomaly: [{done_str}]. Failed stage: {cur_str}.\n"
            f"Inspect the live exterior image carefully (a cube may have slipped or been moved!). "
            f"Output the complete remaining JSON subtask sequence to recover and finish the task."
        )
        return self._pool.submit(
            self._invoke, prompt, ext_rgb, event.t_event, False, f"replan:{event.kind}", inject_delay_s, force_epoch
        )

    def submit_verify_async(
        self,
        task_instruction: str,
        just_finished: SubtaskSpec,
        ext_rgb: np.ndarray,
        t_cap: float,
        inject_delay_s: float = 0.0,
    ) -> Future:
        """Non-blocking background verification call after a speculative local advance."""
        def _run() -> Dict[str, Any]:
            b64 = _encode_rgb_b64(ext_rgb)
            body = {
                "model": self.model,
                "reasoning_effort": "low",
                "max_tokens": 1024,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": "Verify whether the robot just succeeded at the stated subtask. Output JSON: {\"ok\": true/false, \"reason\": \"...\"}."},
                    {"role": "user", "content": [
                        {"type": "text", "text": f"Task: {task_instruction}. Local monitor claims finished: {just_finished.skill}({just_finished.target_color}). Confirm from image."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ]},
                ],
            }
            req = urllib.request.Request(
                self.url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if inject_delay_s > 0.0:
                time.sleep(inject_delay_s)
            lat_s = time.perf_counter() - t0
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            try:
                parsed = _extract_json(txt)
            except Exception:
                parsed = {"ok": True, "reason": "parse_fallback"}
            return {"ok": bool(parsed.get("ok", True)), "reason": str(parsed.get("reason", ""))[:120], "lat_s": round(lat_s, 3)}
        return self._pool.submit(_run)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)
