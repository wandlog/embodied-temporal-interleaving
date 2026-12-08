import os, time, subprocess
import jax
import jax.numpy as jnp
import numpy as np
from openpi.training import config as _config
from openpi.models import model as _model
from openpi.policies import policy_config, droid_policy

ckpt_dir = os.path.join(os.environ["OPENPI_DATA_HOME"], "openpi-assets/checkpoints/pi05_droid")
cfg = _config.get_config("pi05_droid")
policy = policy_config.create_trained_policy(cfg, ckpt_dir)
model = policy._model

ex = droid_policy.make_droid_example()
inputs = policy._input_transform(ex)
inputs_jax = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], inputs)
base_obs = _model.Observation.from_dict(inputs_jax)

for bs in [1, 2, 4]:
    obs_b = jax.tree.map(lambda x: jnp.repeat(x, bs, axis=0), base_obs)
    sample_fn = jax.jit(lambda rng, o: model.sample_actions(rng, o, num_steps=10))
    rng = jax.random.key(0)
    out = sample_fn(rng, obs_b)
    jax.block_until_ready(out)
    times = []
    for i in range(8):
        rng = jax.random.key(i + 1)
        t0 = time.perf_counter()
        out = sample_fn(rng, obs_b)
        jax.block_until_ready(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times))
    vram = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"]).decode().strip()
    print(f"batch={bs}: T_N={mean_ms:.1f} ms | per-item={mean_ms/bs:.1f} ms ({1000.0*bs/mean_ms:.1f} chunks/s) | VRAM={vram}")
