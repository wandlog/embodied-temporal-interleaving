"""Staleness-aware exponential decay action chunk blender (ExpFade).

In M-way temporally interleaved control, multiple inference workers return
overlapping action chunks generated from observations captured at different
timestamps t_cap. Uniform 1/M averaging trades away the freshness gain of
interleaving (effective observation age reverts to ~1.5 * T_inf), whereas
hard switching ("latest wins") amplifies flow-matching / diffusion sample
variance into joint-space jerk spikes.

ExpFade weights each active chunk by:
    w_i(t) = exp(-max(0, t - t_cap_i - T_inf) / tau_decay) * fade_in(t - t_arr_i)

where fade_in ramps linearly from 0 to 1 over fade_in_s (typically 30-40 ms)
so new chunk arrivals never inject step discontinuities into the servo loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class ActionChunk:
    """Single action chunk returned by an inference worker."""

    seq_id: int
    t_capture: float          # Observation timestamp (seconds)
    t_arrive: float           # Arrival timestamp at controller (seconds)
    dt_action: float          # Action step interval inside chunk (seconds)
    actions: Sequence[Sequence[float]]  # Shape [H, D]
    t_infer: float = 0.0      # Measured inference duration (seconds)
    plan_epoch: int = 0       # Optional System-2 plan version for hierarchical gating
    subtask_id: int = 0       # Optional subtask index within plan_epoch

    def sample_at(self, t_now: float, delay_aligned: bool = True) -> Optional[List[float]]:
        """Query the linearly interpolated action vector at wall-clock time t_now."""
        if self.actions is None or len(self.actions) == 0:
            return None
        ref_t = self.t_capture if delay_aligned else self.t_arrive
        elapsed = max(0.0, t_now - ref_t)
        f = elapsed / self.dt_action
        n = len(self.actions)
        if f >= n:
            return None
        i0 = min(int(math.floor(f)), n - 1)
        i1 = min(i0 + 1, n - 1)
        alpha = f - i0
        a0, a1 = self.actions[i0], self.actions[i1]
        return [(1.0 - alpha) * float(a0[j]) + alpha * float(a1[j]) for j in range(len(a0))]


class ExpFadeBlender:
    """Combines overlapping action chunks with exponential staleness decay + linear fade-in."""

    def __init__(
        self,
        t_inf_nominal: float = 0.12,
        tau_decay: float = 0.04,
        fade_in_s: float = 0.03,
        max_slots: int = 4,
        monotonic_gate: bool = True,
        delay_aligned: bool = True,
    ) -> None:
        self.t_inf_nominal = t_inf_nominal
        self.tau_decay = max(1e-4, tau_decay)
        self.fade_in_s = max(0.0, fade_in_s)
        self.max_slots = max(1, max_slots)
        self.monotonic_gate = monotonic_gate
        self.delay_aligned = delay_aligned

        self._slots: List[ActionChunk] = []
        self._max_seq: int = -1
        self.dropped_ooo: int = 0

    def push(self, chunk: ActionChunk) -> bool:
        """Insert a newly arrived chunk. Returns False if rejected as out-of-order."""
        if self.monotonic_gate and chunk.seq_id <= self._max_seq:
            self.dropped_ooo += 1
            return False
        if chunk.seq_id > self._max_seq:
            self._max_seq = chunk.seq_id
        self._slots.append(chunk)
        if len(self._slots) > self.max_slots:
            self._slots = self._slots[-self.max_slots :]
        return True

    def query(self, t_now: float) -> Optional[List[float]]:
        """Return the blended action vector at time t_now, or None if all chunks expired."""
        active = []
        for ch in self._slots:
            act = ch.sample_at(t_now, delay_aligned=self.delay_aligned)
            if act is None:
                continue
            staleness = max(0.0, (t_now - ch.t_capture) - self.t_inf_nominal)
            decay_w = math.exp(-staleness / self.tau_decay)
            if self.fade_in_s > 0.0:
                fade_w = min(1.0, max(0.05, (t_now - ch.t_arrive) / self.fade_in_s))
            else:
                fade_w = 1.0
            active.append((decay_w * fade_w, act))

        if not active:
            return None

        dim = len(active[0][1])
        w_sum = sum(w for w, _ in active)
        if w_sum <= 1e-12:
            return active[-1][1]

        out = [0.0] * dim
        for w, act in active:
            scale = w / w_sum
            for j in range(dim):
                out[j] += scale * act[j]
        return out


class EpochExpFadeBlender(ExpFadeBlender):
    """ExpFadeBlender extended with (plan_epoch, subtask_id) zombie-chunk gating
    and exponential velocity damping across stage transitions.

    When System-2 publishes a new plan_epoch or SkillMonitor speculatively advances
    subtask_id, in-flight chunks from the previous stage may still arrive for up to
    T_inf seconds. With enable_epoch_gate=True, those zombie chunks are dropped and
    the arm smoothly damps its last velocity until the first new-stage chunk arrives.
    """

    def __init__(
        self,
        t_inf_nominal: float = 0.12,
        tau_decay: float = 0.04,
        fade_in_s: float = 0.03,
        cross_stage_fade_s: float = 0.06,
        tau_damp: float = 0.04,
        max_slots: int = 4,
        enable_epoch_gate: bool = True,
        delay_aligned: bool = True,
    ) -> None:
        super().__init__(
            t_inf_nominal=t_inf_nominal,
            tau_decay=tau_decay,
            fade_in_s=fade_in_s,
            max_slots=max_slots,
            monotonic_gate=True,
            delay_aligned=delay_aligned,
        )
        self.cross_stage_fade_s = max(0.0, cross_stage_fade_s)
        self.tau_damp = max(1e-3, tau_damp)
        self.enable_epoch_gate = enable_epoch_gate

        self.cur_epoch: int = 0
        self.cur_subtask_id: int = 0
        self.dropped_zombie: int = 0
        self._switch_t: Optional[float] = None
        self._switch_vel: Optional[List[float]] = None
        self._fade_start_t: Optional[float] = None
        self._fade_base_vel: Optional[List[float]] = None
        self._awaiting_new_stage: bool = False

    def set_active_stage(
        self,
        plan_epoch: int,
        subtask_id: int,
        t_now: float,
        last_action: Optional[Sequence[float]] = None,
    ) -> None:
        if (plan_epoch, subtask_id) == (self.cur_epoch, self.cur_subtask_id):
            return
        self.cur_epoch = plan_epoch
        self.cur_subtask_id = subtask_id
        if self.enable_epoch_gate:
            self._max_seq = -1
            self._slots.clear()
            self._switch_t = t_now
            self._switch_vel = list(last_action) if last_action is not None else None
            self._fade_start_t = None
            self._fade_base_vel = None
            self._awaiting_new_stage = True

    def push(self, chunk: ActionChunk) -> bool:
        if self.enable_epoch_gate and (chunk.plan_epoch, chunk.subtask_id) < (self.cur_epoch, self.cur_subtask_id):
            self.dropped_zombie += 1
            return False
        accepted = super().push(chunk)
        if accepted and self._awaiting_new_stage and (chunk.plan_epoch, chunk.subtask_id) == (self.cur_epoch, self.cur_subtask_id):
            if self._switch_vel is not None and self._switch_t is not None:
                dt_sw = max(0.0, chunk.t_arrive - self._switch_t)
                decay = math.exp(-dt_sw / self.tau_damp)
                self._fade_base_vel = [v * decay for v in self._switch_vel]
                self._fade_start_t = chunk.t_arrive
            self._awaiting_new_stage = False
        return accepted

    def query(self, t_now: float, gripper_dim: Optional[int] = None) -> Optional[List[float]]:
        if self.enable_epoch_gate and self._awaiting_new_stage:
            if self._switch_vel is None or self._switch_t is None:
                return None
            dt = max(0.0, t_now - self._switch_t)
            decay = math.exp(-dt / self.tau_damp)
            damped = [v * decay for v in self._switch_vel]
            if gripper_dim is not None and 0 <= gripper_dim < len(damped):
                damped[gripper_dim] = self._switch_vel[gripper_dim]
            return damped

        act = super().query(t_now)
        if act is not None and self.enable_epoch_gate and self._fade_start_t is not None and self._fade_base_vel is not None:
            dt_f = max(0.0, t_now - self._fade_start_t)
            if dt_f < self.cross_stage_fade_s and self.cross_stage_fade_s > 0.0:
                alpha = dt_f / self.cross_stage_fade_s
                blended = [
                    alpha * act[j] + (1.0 - alpha) * self._fade_base_vel[j]
                    for j in range(len(act))
                ]
                if gripper_dim is not None and 0 <= gripper_dim < len(blended):
                    blended[gripper_dim] = act[gripper_dim]
                return blended
            self._fade_start_t = None
            self._fade_base_vel = None
            self._switch_t = None
            self._switch_vel = None
        return act
