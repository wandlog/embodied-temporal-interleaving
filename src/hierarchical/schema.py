"""Core immutable contracts for the dual-system hierarchical architecture."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence, Tuple

SkillType = Literal["TRACK", "PICK", "PLACE", "HOLD_SAFE", "RETRACT"]

CANONICAL_PROMPTS: dict[SkillType, str] = {
    "TRACK": "track and hover above the marked target",
    "PICK": "pick up the marked cube",
    "PLACE": "place the cube on the marked pad",
    "HOLD_SAFE": "hold current position safely",
    "RETRACT": "retract upward to safe hover",
}

EventKind = Literal[
    "INIT",
    "STAGE_DONE",
    "GRIP_EMPTY",
    "SLIP",
    "STALL",
    "TIMEOUT",
    "VERIFY_FAIL",
    "CLOUD_TIMEOUT",
    "VLA_TIMEOUT",
]


@dataclass(frozen=True)
class SubtaskSpec:
    """Single atomic skill emitted by Cloud System-2 and executed by Local System-1."""

    subtask_id: int
    skill: SkillType
    target_color: str  # "red" | "blue" | "yellow" | "green_pad" | "purple_pad" | "none"
    canonical_prompt: str
    # Deterministic predicate evaluated by L0 SkillMonitor at servo rate (50-100 Hz):
    #   "track_lock:<hold_s>"  (e.g. "track_lock:1.5" -> stay locked on moving target for 1.5s)
    #   "holding_lifted"       (gripper closed on cube and lifted above z_lift)
    #   "placed_released"      (gripper opened over pad and cube released)
    #   "none"                 (manual / timeout driven)
    success_pred: str = "none"
    timeout_s: float = 10.0
    fallback: Literal["HOLD", "RETRACT_UP"] = "HOLD"
    init_bbox_px: Optional[Tuple[int, int, int, int]] = None

    @staticmethod
    def from_skill(
        subtask_id: int,
        skill: SkillType,
        target_color: str,
        success_pred: str = "none",
        timeout_s: float = 10.0,
        fallback: Literal["HOLD", "RETRACT_UP"] = "HOLD",
        init_bbox_px: Optional[Tuple[int, int, int, int]] = None,
    ) -> "SubtaskSpec":
        return SubtaskSpec(
            subtask_id=subtask_id,
            skill=skill,
            target_color=target_color,
            canonical_prompt=CANONICAL_PROMPTS[skill],
            success_pred=success_pred,
            timeout_s=timeout_s,
            fallback=fallback,
            init_bbox_px=init_bbox_px,
        )


@dataclass(frozen=True)
class PlanSnapshot:
    """Immutable versioned subtask plan published by Cloud System-2."""

    plan_epoch: int
    t_cap: float
    subtasks: Tuple[SubtaskSpec, ...]
    reasoning_note: str = ""
    raw_json: str = ""


@dataclass(frozen=True)
class SystemEvent:
    """Deterministic event raised by L0 SkillMonitor toward L2 Cloud Planner."""

    kind: EventKind
    t_event: float
    plan_epoch: int
    subtask_id: int
    detail: str = ""
