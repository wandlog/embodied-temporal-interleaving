"""Real Dual-GPU (2x RTX 4090) Staggered Round-Robin Interleaving Benchmark for pi05_droid."""
import concurrent.futures
import subprocess
import sys
import time
import numpy as np
from openpi_client import websocket_client_policy

PORTS = [int(p) for p in sys.argv[1:]]
assert len(PORTS) == 2, "Pass two ports, e.g. 18800 18801"

def make_obs(step_idx: int):
    # Slightly varying synthetic frame + smooth joint state trajectory to avoid trivial caching
    img = np.full((224, 224, 3), (step_idx * 7) % 255, dtype=np.uint8)
    q = np.linspace(0.0, 0.5, 7, dtype=np.float32) + 0.005 * np.sin(step_idx * 0.2)
    return {
        "observation/exterior_image_1_left": img,
        "observation/wrist_image_left": img,
        "observation/joint_position": q,
        "observation/gripper_position": np.array([0.0], dtype=np.float32),
        "prompt": "pick up the red cube",
    }

print(f"[DUAL] Connecting persistent WebSocket clients to ports {PORTS}...", flush=True)
clients = [websocket_client_policy.WebsocketClientPolicy(host="127.0.0.1", port=p) for p in PORTS]

# Warmup both GPUs in parallel (JIT compile)
print("[DUAL] Warming up both GPUs in parallel (JIT compile)...", flush=True)
t_w0 = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    futs = [pool.submit(c.infer, make_obs(i)) for i, c in enumerate(clients)]
    for i, f in enumerate(futs):
        res = f.result()
        print(f"  GPU {i} warmup done | actions shape={res['actions'].shape}", flush=True)
print(f"[DUAL] Both GPUs warmed up in {time.perf_counter() - t_w0:.2f}s", flush=True)

# Extra 3 short warmups to stabilize CUDA/XLA clocks
for _ in range(3):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        [f.result() for f in [pool.submit(c.infer, make_obs(0)) for c in clients]]

def compute_event_reaction_stats(records):
    """
    Given list of (t_capture, t_done) in seconds (sorted by t_capture):
    For an event occurring at random time t_ev in [t_cap[2], t_cap[-3]],
    the first frame that sees it is the earliest frame with t_cap[i] >= t_ev,
    and reaction occurs at t_done[i].
    """
    caps = np.array([r[0] for r in records])
    dones = np.array([r[1] for r in records])
    t_start, t_end = caps[2], caps[-3]
    ev_times = np.linspace(t_start, t_end, 2000, endpoint=False)
    idx = np.searchsorted(caps, ev_times, side="left")
    react_ms = (dones[idx] - ev_times) * 1000.0
    return float(np.mean(react_ms)), float(np.percentile(react_ms, 95)), float(np.max(react_ms))

def report(label, records, target_period_ms=None):
    caps = np.array([r[0] for r in records])
    dones = np.array([r[1] for r in records])
    inf_ms = (dones - caps) * 1000.0
    out_periods_ms = np.diff(np.sort(dones)) * 1000.0
    # Ignore first 2 frames for steady-state stats
    inf_ss = inf_ms[2:]
    per_ss = out_periods_ms[2:]
    l_avg, l_p95, l_max = compute_event_reaction_stats(records)
    out_of_order = int(np.sum(np.diff(dones) < 0))
    tp = f"target={target_period_ms:.1f}ms" if target_period_ms else "back-to-back"
    print(
        f"[{label} | {tp}]\n"
        f"  T_inf (single-frame): mean={np.mean(inf_ss):.2f}ms, med={np.median(inf_ss):.2f}ms, p95={np.percentile(inf_ss,95):.2f}ms, max={np.max(inf_ss):.2f}ms\n"
        f"  Output period dt_out: mean={np.mean(per_ss):.2f}ms ({1000/np.mean(per_ss):.2f} Hz), std={np.std(per_ss):.2f}ms, p95={np.percentile(per_ss,95):.2f}ms\n"
        f"  Event-to-action latency: avg={l_avg:.2f}ms | p95={l_p95:.2f}ms | worst={l_max:.2f}ms | out_of_order={out_of_order}",
        flush=True,
    )
    return float(np.mean(inf_ss))

# 1. Baseline M=1 (single GPU 0 back-to-back, 30 frames)
rec_m1 = []
for i in range(30):
    obs = make_obs(i)
    tc = time.perf_counter()
    _ = clients[0].infer(obs)
    td = time.perf_counter()
    rec_m1.append((tc, td))
t1_mean = report("M=1 Single-GPU", rec_m1)

# 2. Dual-GPU M=2 fixed-period staggered round-robin tests
# Test periods slightly above T1/2, right near T1/2, and tight T1/2 - 2ms
test_periods = [round(t1_mean / 2.0 + 4.0, 1), round(t1_mean / 2.0 + 1.0, 1), round(t1_mean / 2.0 - 2.0, 1)]
for period_ms in test_periods:
    period_s = period_ms / 1000.0
    n_frames = 50
    records = [None] * n_frames
    # One worker thread per GPU so calls on the same GPU serialize cleanly if ever overdue
    gpu_pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1) for _ in range(2)]
    futs = []

    def run_one(idx, gpu_id, obs, t_cap):
        _ = clients[gpu_id].infer(obs)
        t_done = time.perf_counter()
        records[idx] = (t_cap, t_done)

    t0 = time.perf_counter()
    for i in range(n_frames):
        target_t = t0 + i * period_s
        now = time.perf_counter()
        if target_t > now:
            time.sleep(target_t - now)
        t_cap = time.perf_counter()
        obs = make_obs(i)
        gpu_id = i % 2
        futs.append(gpu_pools[gpu_id].submit(run_one, i, gpu_id, obs, t_cap))

    for f in futs:
        f.result()
    for p in gpu_pools:
        p.shutdown(wait=True)

    report(f"M=2 Dual-GPU", records, target_period_ms=period_ms)

# Check GPU memory across both GPUs
gpu_mem = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"]).decode().strip()
print(f"[DUAL] GPU Status:\n{gpu_mem}", flush=True)
print("[DUAL] DUAL_GPU_INTERLEAVE_BENCH_PASS", flush=True)
