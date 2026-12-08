"""Cloud VLM temporal interleaving scheduler with OOO/jitter correction.

When running M-way staggered requests against a remote API (e.g., deepseek-flash),
network + server queueing jitter (std ~200-300 ms, occasional multi-second tails)
causes responses to arrive out of order once stagger_ms <= jitter tail (M >= 3-4).

This module provides:
  1. MonotonicGate: zero-wait latest-capture-wins filter (seq > max_seq).
     Eliminates 100% of OOO regressions and acts as a tail-latency shield when
     a newer interleaved frame overtakes a cloud straggler.
  2. ReorderJitterBuffer: causal sliding-window reorder buffer for comparison.
  3. CloudInterleaveScheduler: runnable CLI benchmark for M=1/2/3/4 against any
     OpenAI-compatible multimodal endpoint (reads OPENAI_API_KEY from env).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class FrameResult:
    seq: int
    ok: bool
    t_cap: float
    t_send: float
    t_recv: float
    lat_ms: float
    prompt_tok: int = 0
    cached_tok: int = 0
    comp_tok: int = 0
    error: str = ""


class MonotonicGate:
    """Drop-stale gate: accepts frame iff seq > max_applied_seq."""

    def __init__(self) -> None:
        self.max_seq: int = -1
        self.accepted: int = 0
        self.dropped: int = 0

    def accept(self, seq: int) -> bool:
        if seq > self.max_seq:
            self.max_seq = seq
            self.accepted += 1
            return True
        self.dropped += 1
        return False


class ReorderJitterBuffer:
    """Causal reorder buffer that waits up to slack_ms beyond nominal latency."""

    def __init__(self, nominal_lat_ms: float, slack_ms: float = 250.0) -> None:
        self.nominal_lat_ms = nominal_lat_ms
        self.slack_ms = slack_ms

    def replay(self, records: List[FrameResult]) -> List[Tuple[float, FrameResult]]:
        ok_recs = [r for r in records if r.ok]
        if not ok_recs:
            return []
        by_arr = sorted(ok_recs, key=lambda r: r.t_recv)
        by_seq = {r.seq: r for r in ok_recs}
        next_exp = min(by_seq)
        pending: Dict[int, FrameResult] = {}
        released: List[Tuple[float, FrameResult]] = []

        for r in by_arr:
            t_now = r.t_recv
            pending[r.seq] = r
            while next_exp in pending:
                rec = pending.pop(next_exp)
                released.append((max(t_now, rec.t_recv), rec))
                next_exp += 1
            while next_exp in by_seq:
                deadline = by_seq[next_exp].t_cap + (self.nominal_lat_ms + self.slack_ms) / 1000.0
                if t_now >= deadline:
                    next_exp += 1
                    while next_exp in pending:
                        released.append((t_now, pending.pop(next_exp)))
                        next_exp += 1
                else:
                    break

        for s in sorted(pending):
            if not released or s > released[-1][1].seq:
                released.append((pending[s].t_recv, pending[s]))
        return released


def _make_synthetic_frame_b64(seq_id: int, cam: str) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (256, 256), (215, 220, 228) if cam == "ext" else (195, 200, 210))
    draw = ImageDraw.Draw(img)
    t = seq_id * 0.32
    cx = int(128 + 55 * math.sin(t))
    cy = int(128 + 38 * math.sin(2 * t))
    draw.rectangle([20, 20, 236, 236], outline=(110, 115, 125), width=2)
    draw.rectangle([cx - 18, cy - 18, cx + 18, cy + 18], fill=(210, 45, 40), outline=(90, 20, 20), width=2)
    gx = int(128 + 45 * math.sin(max(0.0, t - 0.5)))
    gy = int(128 + 30 * math.sin(2 * max(0.0, t - 0.5)))
    draw.ellipse([gx - 10, gy - 10, gx + 10, gy + 10], outline=(35, 35, 45), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


class CloudInterleaveScheduler:
    """Runs M-way staggered vision-control calls and evaluates OOO/staleness metrics."""

    SYSTEM_PROMPT = (
        "You are a 7-DoF Franka arm visual-servoing controller. Given exterior and wrist views, "
        'output a compact JSON 8-step velocity chunk: {"vx":[...],"vy":[...],"vz":[...]} in m/s.'
    )

    def __init__(
        self,
        api_base: str = "https://api.deepseek.com/v1",
        api_key: Optional[str] = None,
        model: str = "deepseek-flash",
        reasoning_effort: str = "none",
    ) -> None:
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or DEEPSEEK_API_KEY in the environment.")
        self.model = model
        self.reasoning_effort = reasoning_effort

    def call_one(self, seq_id: int, t_cap: float) -> FrameResult:
        img_ext = _make_synthetic_frame_b64(seq_id, "ext")
        img_wri = _make_synthetic_frame_b64(seq_id, "wrist")
        body = {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "max_tokens": 96,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"seq={seq_id} t={t_cap:.3f}s. Output 8-step JSON velocity chunk."},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_ext}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_wri}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        t_send = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
            t_recv = time.perf_counter()
            u = data.get("usage") or {}
            return FrameResult(
                seq=seq_id,
                ok=True,
                t_cap=t_cap,
                t_send=t_send,
                t_recv=t_recv,
                lat_ms=(t_recv - t_send) * 1000.0,
                prompt_tok=u.get("prompt_tokens", 0),
                cached_tok=u.get("prompt_cache_hit_tokens", 0),
                comp_tok=u.get("completion_tokens", 0),
            )
        except Exception as exc:
            t_recv = time.perf_counter()
            return FrameResult(
                seq=seq_id, ok=False, t_cap=t_cap, t_send=t_send, t_recv=t_recv,
                lat_ms=(t_recv - t_send) * 1000.0, error=str(exc)[:120],
            )

    def run(self, concurrency: int, n_requests: int, stagger_ms: float) -> List[FrameResult]:
        for w in range(2):
            self.call_one(-1 - w, time.perf_counter())
        t0 = time.perf_counter()
        if concurrency == 1:
            return [self.call_one(i, time.perf_counter()) for i in range(n_requests)]
        futs = []
        with ThreadPoolExecutor(max_workers=max(concurrency + 2, 6)) as pool:
            for i in range(n_requests):
                rem = (t0 + i * stagger_ms / 1000.0) - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)
                futs.append(pool.submit(self.call_one, i, time.perf_counter()))
            return [f.result() for f in futs]


def summarize_stream(records: List[FrameResult]) -> Dict[str, Any]:
    ok = sorted([r for r in records if r.ok], key=lambda r: r.t_recv)
    lats = sorted(r.lat_ms for r in ok)
    p50 = lats[len(lats) // 2]
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))]

    def _calc(seq_pairs: List[Tuple[float, FrameResult]]) -> Dict[str, float]:
        dts, lavg, lworst = [], [], []
        for i in range(1, len(seq_pairs)):
            t_prev, r_prev = seq_pairs[i - 1]
            t_cur, _ = seq_pairs[i]
            dt = max(0.0, (t_cur - t_prev) * 1000.0)
            age0 = (t_prev - r_prev.t_cap) * 1000.0
            dts.append(dt)
            lavg.append(age0 + 0.5 * dt)
            lworst.append(age0 + dt)
        hz = 1000.0 / statistics.mean(dts) if dts and statistics.mean(dts) > 0 else 0.0
        return {
            "hz": round(hz, 2),
            "L_avg_ms": round(statistics.mean(lavg), 1) if lavg else 0.0,
            "L_worst_ms": round(max(lworst), 1) if lworst else 0.0,
        }

    raw_ooo = 0
    max_s = -1
    for r in ok:
        if r.seq < max_s:
            raw_ooo += 1
        else:
            max_s = r.seq

    gate = MonotonicGate()
    kept = [(r.t_recv, r) for r in ok if gate.accept(r.seq)]
    jb250 = ReorderJitterBuffer(p50, 250.0).replay(ok)

    raw_m = _calc([(r.t_recv, r) for r in ok])
    raw_m["ooo_pct"] = round(100.0 * raw_ooo / max(len(ok) - 1, 1), 1)
    gate_m = _calc(kept)
    gate_m["drop_pct"] = round(100.0 * gate.dropped / max(len(ok), 1), 1)
    gate_m["ooo_pct"] = 0.0

    return {
        "n_ok": len(ok),
        "lat_p50_ms": round(p50, 1),
        "lat_p95_ms": round(p95, 1),
        "raw": raw_m,
        "monotonic_gate": gate_m,
        "jitter_buf_250ms": _calc(jb250),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark cloud VLM temporal interleaving with OOO gating.")
    parser.add_argument("--api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sched = CloudInterleaveScheduler(api_base=args.api_base, model=args.model)
    out = {}
    t_nom = 1300.0
    for m in args.concurrency:
        st = 0.0 if m == 1 else round(max(t_nom / m, 280.0), 1)
        recs = sched.run(m, 14 if m == 1 else args.n, st)
        s = summarize_stream(recs)
        if m == 1:
            t_nom = s["lat_p50_ms"]
        s["M"] = m
        s["stagger_ms"] = st
        out[f"M{m}"] = s
        print(json.dumps({f"M{m}": s}, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
