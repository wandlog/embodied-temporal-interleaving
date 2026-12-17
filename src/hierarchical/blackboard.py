"""Lock-free-style atomic Blackboard with Monotonic Epoch Gate for PlanSnapshots."""

from __future__ import annotations

import threading
from typing import List, Optional, Tuple

from .schema import PlanSnapshot, SubtaskSpec


class AtomicBlackboard:
    """Shared state bridge between L2 Cloud Planner, L1 VLA Dispatcher, and L0 Servo."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._plan: Optional[PlanSnapshot] = None
        self._active_idx: int = 0
        self._stage_start_t: float = 0.0
        self._mode: str = "INIT_PLAN"  # INIT_PLAN | EXEC | RECOVERING | DONE | WATCHDOG
        self.dropped_stale_plans: int = 0
        self.accepted_plans: int = 0
        self.plan_history: List[Tuple[float, int, str]] = []

    def publish_plan(self, plan: PlanSnapshot, t_now: float, reason: str = "") -> bool:
        """Accept plan strictly if plan_epoch > current_epoch (Monotonic Epoch Gate)."""
        with self._lock:
            if self._plan is not None and plan.plan_epoch <= self._plan.plan_epoch:
                self.dropped_stale_plans += 1
                return False
            self._plan = plan
            self._active_idx = 0
            self._stage_start_t = t_now
            self._mode = "EXEC" if len(plan.subtasks) > 0 else "DONE"
            self.accepted_plans += 1
            self.plan_history.append((t_now, plan.plan_epoch, reason))
            return True

    def advance_stage(self, expected_epoch: int, expected_idx: int, t_now: float) -> Optional[SubtaskSpec]:
        """Speculatively advance active_idx locally at 0 ms delay without waiting for Cloud."""
        with self._lock:
            if self._plan is None or self._plan.plan_epoch != expected_epoch:
                return None
            if self._active_idx != expected_idx:
                return None
            self._active_idx += 1
            self._stage_start_t = t_now
            if self._active_idx >= len(self._plan.subtasks):
                self._mode = "DONE"
                return None
            return self._plan.subtasks[self._active_idx]

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self._mode = mode

    def snapshot(self) -> Tuple[Optional[PlanSnapshot], int, Optional[SubtaskSpec], float, str]:
        with self._lock:
            sub = None
            if self._plan is not None and 0 <= self._active_idx < len(self._plan.subtasks):
                sub = self._plan.subtasks[self._active_idx]
            return self._plan, self._active_idx, sub, self._stage_start_t, self._mode

    def peek_next(self) -> Optional[SubtaskSpec]:
        with self._lock:
            if self._plan is None:
                return None
            nxt = self._active_idx + 1
            if 0 <= nxt < len(self._plan.subtasks):
                return self._plan.subtasks[nxt]
            return None
