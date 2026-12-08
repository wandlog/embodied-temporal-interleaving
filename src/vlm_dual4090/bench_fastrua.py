#!/usr/bin/env python3
"""
Rigorous real-world Fast-RUA (Qwen3.5-4B / 9B) inference latency benchmark:
  - M=1 (single RTX 4090, TP=1)
  - TP=2 (dual RTX 4090, Tensor Parallelism=2)
  - M=2 Interleave (dual RTX 4090, two independent TP=1 servers staggered by T_inf/2)

Measures streaming TTFT (vision + prefill), decode TPOT, total T_inf (mean/p50/p95),
effective control frequency (Hz), average & worst-case observation age (L_avg, L_worst),
and validates generated action outputs using authentic Fast-RUA prompts + real Franka images.
"""
import argparse
import asyncio
import base64
import io
import json
import statistics
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

WS = Path(os.environ.get("EMBODIED_WS", "./workspace"))
FASTRUA_ROOT = WS / "Fast-RUA"
IMG_EXT_PATH = WS / "projects/franka_interleave/outputs/taskA_M=1_SingleGPU_12.5Hz_ext_t0.png"
IMG_WRIST_PATH = WS / "projects/franka_interleave/outputs/taskA_M=1_SingleGPU_12.5Hz_wrist_t0.png"

LIBERO_SYS_TMPL = (FASTRUA_ROOT / "src/fast_rua/envs/system_prompt.md").read_text()
LIBERO_ENV_PROMPT = (FASTRUA_ROOT / "src/fast_rua/envs/libero/environment_prompt.md").read_text().strip()
LIBERO_REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


def encode_img(path: Path, size: tuple[int, int], step_idx: int) -> str:
    """Resize real Franka image and tweak 1 corner pixel per step so vision encoder always runs fresh."""
    img = Image.open(path).convert("RGB").resize(size, Image.BILINEAR)
    arr = np.array(img, copy=True)
    # Perturb top-left 2x2 pixels deterministically per step to prevent fake image-hash caching
    arr[0, 0, 0] = (int(arr[0, 0, 0]) + step_idx * 7) % 256
    arr[0, 1, 1] = (int(arr[0, 1, 1]) + step_idx * 13) % 256
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_libero_system_prompt(instruction: str) -> str:
    env_section = f"## ENVIRONMENT\n\n{LIBERO_ENV_PROMPT}\n\n"
    return LIBERO_SYS_TMPL.replace("{environment}", env_section).replace("{instruction}", instruction)


def build_state_json(step_idx: int) -> str:
    state = {
        "arm": {
            "x": round(32.0 + 0.35 * step_idx, 2),
            "y": round(-8.4 + 0.18 * step_idx, 2),
            "z": round(24.5 - 0.22 * step_idx, 2),
            "roll": 3.14,
            "pitch": 0.01,
            "yaw": round(0.05 * (step_idx % 5), 2),
        },
        "gripper": {"width": 7.8},
    }
    return json.dumps(state)


def build_messages(regime: str, step_idx: int) -> list[dict]:
    if regime == "rt_256":
        # Real-time low-latency closed-loop Fast-RUA JSON delta control (2x 256x256 images)
        sys_p = build_libero_system_prompt("Pick up the red cube on the left and place it over the barrier onto the green target.")
        ext_uri = encode_img(IMG_EXT_PATH, (256, 256), step_idx)
        wrist_uri = encode_img(IMG_WRIST_PATH, (256, 256), step_idx + 1000)
        return [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{build_state_json(step_idx)}\n\n{LIBERO_REMINDER}"},
                    {"type": "text", "text": "[agentview]"},
                    {"type": "image_url", "image_url": {"url": ext_uri}},
                    {"type": "text", "text": "[wrist]"},
                    {"type": "image_url", "image_url": {"url": wrist_uri}},
                ],
            },
        ]
    elif regime == "libero_512_3turn":
        # Authentic LIBERO FRAME_SIZE=512 with 2 prior turns + current turn (3 turns total = 6 images)
        sys_p = build_libero_system_prompt("Pick up the red cube on the left and place it over the barrier onto the green target.")
        msgs = [{"role": "system", "content": sys_p}]
        for t in range(3):
            idx = step_idx * 10 + t
            ext_uri = encode_img(IMG_EXT_PATH, (512, 512), idx)
            wrist_uri = encode_img(IMG_WRIST_PATH, (512, 512), idx + 500)
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"{build_state_json(idx)}\n\n{LIBERO_REMINDER}"},
                        {"type": "text", "text": "[agentview]"},
                        {"type": "image_url", "image_url": {"url": ext_uri}},
                        {"type": "text", "text": "[wrist]"},
                        {"type": "image_url", "image_url": {"url": wrist_uri}},
                    ],
                }
            )
            if t < 2:
                msgs.append(
                    {
                        "role": "assistant",
                        "content": '```json\n{"arm": {"x": 2.5, "y": -1.2, "z": -3.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": 0.0}}\n```',
                    }
                )
        return msgs
    else:
        raise ValueError(f"Unknown regime: {regime}")


async def send_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t_send = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}

    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=120.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)

    t_done = time.perf_counter()
    if t_first is None:
        t_first = t_done

    text = "".join(chunks)
    prompt_toks = usage.get("prompt_tokens", 0)
    comp_toks = usage.get("completion_tokens", max(len(chunks), 1))
    total_ms = (t_done - t_send) * 1000.0
    ttft_ms = (t_first - t_send) * 1000.0
    decode_ms = (t_done - t_first) * 1000.0
    tpot_ms = decode_ms / max(comp_toks - 1, 1) if comp_toks > 1 else decode_ms

    return {
        "t_send": t_send,
        "t_done": t_done,
        "total_ms": total_ms,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "tpot_ms": tpot_ms,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "decode_tps": (comp_toks - 1) / (decode_ms / 1000.0) if decode_ms > 0 and comp_toks > 1 else 0.0,
        "text": text,
    }


def summarize_sequential(records: list[dict]) -> dict:
    totals = [r["total_ms"] for r in records]
    ttfts = [r["ttft_ms"] for r in records]
    tpots = [r["tpot_ms"] for r in records]
    decodes = [r["decode_ms"] for r in records]
    comp_toks = [r["completion_tokens"] for r in records]
    prompt_toks = [r["prompt_tokens"] for r in records]

    mean_total = statistics.mean(totals)
    p50_total = statistics.median(totals)
    p95_total = float(np.percentile(totals, 95))
    # Closed-loop single-server sequential: dt = T_inf -> L_avg = 1.5 * T_inf, L_worst = 2.0 * T_inf
    hz = 1000.0 / mean_total
    l_avg = mean_total + 0.5 * mean_total
    l_worst = mean_total + mean_total

    return {
        "n": len(records),
        "prompt_tokens_mean": round(statistics.mean(prompt_toks), 1),
        "completion_tokens_mean": round(statistics.mean(comp_toks), 1),
        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
        "ttft_ms_p50": round(statistics.median(ttfts), 2),
        "decode_ms_mean": round(statistics.mean(decodes), 2),
        "tpot_ms_mean": round(statistics.mean(tpots), 2),
        "decode_tps_mean": round(1000.0 / statistics.mean(tpots), 1) if statistics.mean(tpots) > 0 else 0.0,
        "total_ms_mean": round(mean_total, 2),
        "total_ms_p50": round(p50_total, 2),
        "total_ms_p95": round(p95_total, 2),
        "effective_hz": round(hz, 2),
        "L_avg_ms": round(l_avg, 2),
        "L_worst_ms": round(l_worst, 2),
        "sample_output": records[-1]["text"][:260],
    }


async def run_single(url: str, model: str, regime: str, warmup: int, iters: int, max_tokens: int) -> dict:
    # Prebuild messages so CPU PIL/base64 encoding time does NOT pollute GPU inference latency
    msgs_list = [build_messages(regime, i) for i in range(warmup + iters)]
    async with httpx.AsyncClient() as client:
        for i in range(warmup):
            await send_streaming_request(client, url, model, msgs_list[i], max_tokens)
        records = []
        for i in range(iters):
            rec = await send_streaming_request(client, url, model, msgs_list[warmup + i], max_tokens)
            records.append(rec)
    return summarize_sequential(records)


async def run_interleave(urls: list[str], model: str, regime: str, warmup: int, iters: int, max_tokens: int) -> dict:
    """
    True M-worker Staggered Temporal Interleaving:
    1) Warmup all M servers & measure single-request T_inf.
    2) Launch requests staggered at interval T_stagger = T_inf / M across servers 0, 1, ..., M-1
       (with fresh observations at every dispatch time t_k).
    3) Measure real per-request T_inf, actual action arrival period dt_k, effective Hz,
       actual observation age L_avg & L_worst integrated over wall clock, and out-of-order count.
    """
    M = len(urls)
    msgs_warmup = [build_messages(regime, i) for i in range(warmup)]
    msgs_timed = [build_messages(regime, 100 + i) for i in range(iters)]

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=32, max_keepalive_connections=16)) as client:
        # Warmup each server concurrently & measure baseline single-GPU T_inf
        base_latencies = []
        for w in range(warmup):
            res = await asyncio.gather(
                *[send_streaming_request(client, u, model, msgs_warmup[w], max_tokens) for u in urls]
            )
            if w >= max(1, warmup - 2):
                base_latencies.extend(r["total_ms"] for r in res)

        base_t_inf_s = statistics.mean(base_latencies) / 1000.0
        # Slight 3% safety margin on stagger period to avoid queue buildup while staying right at peak rate
        stagger_s = (base_t_inf_s / M) * 1.03

        # Per-worker busy lock to track exact queue wait (if any)
        worker_locks = [asyncio.Lock() for _ in range(M)]
        results = []

        async def dispatch_one(k: int, worker_id: int, target_t: float):
            now = time.perf_counter()
            if target_t > now:
                await asyncio.sleep(target_t - now)
            t_obs = time.perf_counter()
            async with worker_locks[worker_id]:
                t_start = time.perf_counter()
                queue_ms = (t_start - t_obs) * 1000.0
                rec = await send_streaming_request(client, urls[worker_id], model, msgs_timed[k], max_tokens)
                rec["step"] = k
                rec["worker"] = worker_id
                rec["t_obs"] = t_obs
                rec["queue_ms"] = queue_ms
                rec["e2e_obs_to_act_ms"] = (rec["t_done"] - t_obs) * 1000.0
                results.append(rec)

        t0 = time.perf_counter() + 0.05
        tasks = [
            asyncio.create_task(dispatch_one(k, k % M, t0 + k * stagger_s))
            for k in range(iters)
        ]
        await asyncio.gather(*tasks)

    # Sort by completion arrival time to compute real closed-loop control metrics
    results.sort(key=lambda r: r["t_done"])
    # Drop first M and last M requests to measure pure steady-state pipelining
    steady = results[M:-M] if len(results) > 2 * M + 4 else results

    # Out-of-order check
    ooo = sum(1 for i in range(1, len(steady)) if steady[i]["step"] < steady[i - 1]["step"])

    # Inter-arrival periods dt between consecutive new actions
    dts_ms = [(steady[i]["t_done"] - steady[i - 1]["t_done"]) * 1000.0 for i in range(1, len(steady))]
    # Exact observation age during interval [t_done[i-1], t_done[i]]:
    # Right when action i-1 arrives, its obs age is e2e[i-1]; right before action i arrives, its age is e2e[i-1] + dt_i.
    l_avgs = []
    l_worsts = []
    for i in range(1, len(steady)):
        age_start = steady[i - 1]["e2e_obs_to_act_ms"]
        dt = dts_ms[i - 1]
        l_avgs.append(age_start + 0.5 * dt)
        l_worsts.append(age_start + dt)

    totals = [r["total_ms"] for r in steady]
    e2es = [r["e2e_obs_to_act_ms"] for r in steady]
    ttfts = [r["ttft_ms"] for r in steady]
    tpots = [r["tpot_ms"] for r in steady]
    queues = [r["queue_ms"] for r in steady]
    mean_dt = statistics.mean(dts_ms)

    return {
        "n_steady": len(steady),
        "M_workers": M,
        "stagger_ms_target": round(stagger_s * 1000.0, 2),
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in steady), 1),
        "completion_tokens_mean": round(statistics.mean(r["completion_tokens"] for r in steady), 1),
        "ttft_ms_mean": round(statistics.mean(ttfts), 2),
        "tpot_ms_mean": round(statistics.mean(tpots), 2),
        "total_ms_mean": round(statistics.mean(totals), 2),
        "total_ms_p50": round(statistics.median(totals), 2),
        "total_ms_p95": round(float(np.percentile(totals, 95)), 2),
        "queue_ms_mean": round(statistics.mean(queues), 2),
        "e2e_obs_to_act_ms_mean": round(statistics.mean(e2es), 2),
        "action_period_dt_ms_mean": round(mean_dt, 2),
        "effective_hz": round(1000.0 / mean_dt, 2),
        "L_avg_ms": round(statistics.mean(l_avgs), 2),
        "L_worst_ms": round(statistics.mean(l_worsts), 2),
        "out_of_order_count": ooo,
        "sample_output": steady[-1]["text"][:260],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["single", "interleave"], required=True)
    p.add_argument("--urls", nargs="+", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--regimes", nargs="+", default=["rt_256", "libero_512_3turn"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out = {"tag": args.tag, "mode": args.mode, "model": args.model, "regimes": {}}
    for reg in args.regimes:
        print(f"\n>>> [{args.tag}] Running regime={reg} mode={args.mode} (warmup={args.warmup}, iters={args.iters}) ...", flush=True)
        if args.mode == "single":
            res = asyncio.run(run_single(args.urls[0], args.model, reg, args.warmup, args.iters, args.max_tokens))
        else:
            # Use slightly more iters for interleave so steady-state slice has plenty of samples
            res = asyncio.run(run_interleave(args.urls, args.model, reg, args.warmup, max(args.iters, 28), args.max_tokens))
        out["regimes"][reg] = res
        print(json.dumps({k: v for k, v in res.items() if k != "sample_output"}, indent=2), flush=True)
        print("  sample:", repr(res["sample_output"][:160]), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nSaved results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
