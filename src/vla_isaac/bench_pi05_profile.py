import os, time, subprocess
import numpy as np
from openpi.training import config as _config
from openpi.policies import policy_config, droid_policy

ckpt_dir = os.path.join(os.environ["OPENPI_DATA_HOME"], "openpi-assets/checkpoints/pi05_droid")
print(f"[BENCH] Loading pi05_droid from {ckpt_dir} ...")
t0 = time.time()
cfg = _config.get_config("pi05_droid")
policy = policy_config.create_trained_policy(cfg, ckpt_dir)
print(f"[BENCH] Loaded in {time.time() - t0:.2f}s")

example = droid_policy.make_droid_example()
print("[BENCH] Warmup (JIT compile)...")
t_jit = time.time()
out = policy.infer(example)
print(f"[BENCH] JIT warmup done in {time.time() - t_jit:.2f}s | actions shape: {out['actions'].shape}, dtype: {out['actions'].dtype}")

times = []
for i in range(10):
    ts = time.perf_counter()
    out = policy.infer(example)
    _ = float(out["actions"][0, 0])
    dt = (time.perf_counter() - ts) * 1000.0
    times.append(dt)

print(f"[BENCH] 10-run latencies (ms): {[round(x, 1) for x in times]}")
print(f"[BENCH] Mean: {np.mean(times):.1f} ms ({1000.0/np.mean(times):.1f} Hz) | Median: {np.median(times):.1f} ms | Min: {np.min(times):.1f} ms")
vram = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"]).decode().strip()
print(f"[BENCH] GPU VRAM used during pi05_droid: {vram}")
print("[BENCH] PI05_DROID_INFER_PASS")
