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

    def sample_at(self, t_now: float, delay_aligned: bool = True) -> Optional[List[float]]:
        """Query the action vector corresponding to wall-clock time t_now."""
        if not self.actions:
            return None
        ref_t = self.t_capture if delay_aligned else self.t_arrive
        elapsed = max(0.0, t_now - ref_t)
        idx = int(round(elapsed / self.dt_action))
        if idx >= len(self.actions):
            return None
        return list(self.actions[idx])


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
