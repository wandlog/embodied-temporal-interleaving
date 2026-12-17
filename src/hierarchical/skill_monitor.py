"""L0 50-100 Hz deterministic SkillMonitor, anomaly detector, and watchdog.

Evaluates subtask termination predicates locally so speculative stage transitions
happen at 0 ms delay, and detects physical anomalies (slip, empty grasp, stall,
timeout) with hysteresis and cooldown to prevent cloud replanning ping-pong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .schema import SubtaskSpec, SystemEvent


@dataclass
class MonitorState:
    t_now: float
    ee_pos: np.ndarray        # (3,) fingertip position in world frame
    gripper_width: float      # total jaw gap in meters (0.0 = closed, 0.08 = fully open)
    gripper_cmd_closed: bool  # True if policy commanded gripper closed
    wrist_target_err_px: Optional[float] = None  # optional 2D RGB wrist centering error (px)
    target_err_2d_m: Optional[float] = None      # optional 2D horizontal distance for eval predicate


class SkillMonitor:
    """Deterministic L0 monitor for subtask completion and anomaly detection."""

    def __init__(
        self,
        cooldown_s: float = 3.0,
        stall_s: float = 2.8,
        stall_dist_m: float = 0.012,
        cube_width_m: float = 0.048,
        z_lift_m: float = 0.165,
        lock_radius_m: float = 0.095,
        lock_z_max_m: Optional[float] = None,
    ) -> None:
        self.cooldown_s = cooldown_s
        self.stall_s = stall_s
        self.stall_dist_m = stall_dist_m
        self.cube_width_m = cube_width_m
        self.z_lift_m = z_lift_m
        self.lock_radius_m = lock_radius_m
        self.lock_z_max_m = lock_z_max_m

        self._cur_key = (-1, -1)
        self._lock_accum_s = 0.0
        self._hold_accum_s = 0.0
        self._empty_accum_s = 0.0
        self._slip_accum_s = 0.0
        self._was_holding = False
        self._release_accum_s = 0.0
        self._last_motion_t = 0.0
        self._last_motion_ee: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None
        self._last_anomaly_t = -999.0
        self._recoveries_this_subtask = 0

    def reset_for_stage(self, epoch: int, subtask_id: int, t_now: float, ee_pos: np.ndarray) -> None:
        self._cur_key = (epoch, subtask_id)
        self._lock_accum_s = 0.0
        self._hold_accum_s = 0.0
        self._empty_accum_s = 0.0
        self._slip_accum_s = 0.0
        self._was_holding = False
        self._release_accum_s = 0.0
        self._last_motion_t = t_now
        self._last_motion_ee = ee_pos.copy()
        self._last_t = t_now

    def is_holding_cube(self, width: float, cmd_closed: bool) -> bool:
        # 4.8 cm cube held between parallel jaws: gap stays clearly above empty (< 0.015 m) and below open (> 0.068 m)
        return cmd_closed and (0.018 <= width <= 0.066)

    def _can_emit_anomaly(self, t_now: float) -> bool:
        return (t_now - self._last_anomaly_t) >= self.cooldown_s and self._recoveries_this_subtask < 3

    def step(
        self,
        epoch: int,
        sub: SubtaskSpec,
        stage_start_t: float,
        st: MonitorState,
    ) -> Optional[SystemEvent]:
        if (epoch, sub.subtask_id) != self._cur_key:
            self.reset_for_stage(epoch, sub.subtask_id, st.t_now, st.ee_pos)
            self._recoveries_this_subtask = 0

        dt = 0.02 if self._last_t is None else max(0.0, min(0.2, st.t_now - self._last_t))
        self._last_t = st.t_now
        elapsed = st.t_now - stage_start_t

        # Track physical motion for stall detection
        if self._last_motion_ee is None or np.linalg.norm(st.ee_pos - self._last_motion_ee) > self.stall_dist_m:
            self._last_motion_ee = st.ee_pos.copy()
            self._last_motion_t = st.t_now

        holding = self.is_holding_cube(st.gripper_width, st.gripper_cmd_closed)
        if holding:
            self._hold_accum_s += dt
            if self._hold_accum_s >= 0.16:
                self._was_holding = True
            self._empty_accum_s = 0.0
            self._slip_accum_s = 0.0
        else:
            self._hold_accum_s = 0.0

        # 1. Evaluate deterministic stage completion predicate
        pred = sub.success_pred
        if pred.startswith("track_lock:"):
            req_s = float(pred.split(":")[1])
            # Count accumulated lock time when close to moving target (or time-based fallback for min dwell)
            in_lock = False
            if st.target_err_2d_m is not None:
                in_lock = st.target_err_2d_m <= self.lock_radius_m
            elif st.wrist_target_err_px is not None:
                in_lock = st.wrist_target_err_px <= 55.0
            if in_lock and self.lock_z_max_m is not None:
                in_lock = float(st.ee_pos[2]) <= self.lock_z_max_m
            if in_lock:
                self._lock_accum_s += dt
            else:
                self._lock_accum_s = max(0.0, self._lock_accum_s - 0.5 * dt)
            if self._lock_accum_s >= req_s:
                return SystemEvent("STAGE_DONE", st.t_now, epoch, sub.subtask_id, f"locked {self._lock_accum_s:.2f}s")

        elif pred == "holding_lifted":
            if self._was_holding and holding and st.ee_pos[2] >= self.z_lift_m:
                return SystemEvent("STAGE_DONE", st.t_now, epoch, sub.subtask_id, f"holding at z={st.ee_pos[2]:.3f}")

        elif pred == "placed_released":
            if (not st.gripper_cmd_closed) and st.gripper_width >= 0.068:
                # Released near or after reaching destination zone
                near_pad = (st.target_err_2d_m is None) or (st.target_err_2d_m <= 0.095)
                if near_pad and st.ee_pos[2] >= 0.08:
                    self._release_accum_s += dt
                    if self._release_accum_s >= 0.18:
                        return SystemEvent("STAGE_DONE", st.t_now, epoch, sub.subtask_id, "released over pad")
            else:
                self._release_accum_s = 0.0

        # 2. Evaluate deterministic anomalies (with hysteresis & cooldown)
        if sub.skill == "PICK":
            # Empty grasp: gripper closed all the way down (< 1.2 cm) while low or after descending
            if st.gripper_cmd_closed and st.gripper_width < 0.012:
                self._empty_accum_s += dt
                if self._empty_accum_s >= 0.35 and self._can_emit_anomaly(st.t_now):
                    self._last_anomaly_t = st.t_now
                    self._recoveries_this_subtask += 1
                    return SystemEvent("GRIP_EMPTY", st.t_now, epoch, sub.subtask_id, f"gap={st.gripper_width*100:.2f}cm")
            else:
                self._empty_accum_s = 0.0

        if sub.skill in ("PICK", "PLACE") and self._was_holding and st.gripper_cmd_closed and not holding:
            self._slip_accum_s += dt
            if self._slip_accum_s >= 0.20 and self._can_emit_anomaly(st.t_now):
                self._last_anomaly_t = st.t_now
                self._recoveries_this_subtask += 1
                return SystemEvent("SLIP", st.t_now, epoch, sub.subtask_id, f"lost grip gap={st.gripper_width*100:.2f}cm")

        if sub.skill == "PLACE" and elapsed >= 0.25 and st.gripper_cmd_closed and not holding and not self._was_holding:
            # Entered PLACE without actually holding a cube (e.g., dropped during transition / perturbation!)
            self._slip_accum_s += dt
            if self._slip_accum_s >= 0.20 and self._can_emit_anomaly(st.t_now):
                self._last_anomaly_t = st.t_now
                self._recoveries_this_subtask += 1
                return SystemEvent("SLIP", st.t_now, epoch, sub.subtask_id, f"not holding during PLACE gap={st.gripper_width*100:.2f}cm")

        # Stall (ignored during active tracking of slow/stationary cube if already locked)
        if sub.skill in ("PICK", "PLACE") and (st.t_now - self._last_motion_t) >= self.stall_s:
            if self._can_emit_anomaly(st.t_now):
                self._last_anomaly_t = st.t_now
                self._last_motion_t = st.t_now
                self._recoveries_this_subtask += 1
                return SystemEvent("STALL", st.t_now, epoch, sub.subtask_id, f"stalled {self.stall_s:.1f}s")

        if elapsed >= sub.timeout_s and self._can_emit_anomaly(st.t_now):
            self._last_anomaly_t = st.t_now
            self._recoveries_this_subtask += 1
            return SystemEvent("TIMEOUT", st.t_now, epoch, sub.subtask_id, f"exceeded {sub.timeout_s:.1f}s")

        return None
