"""Why does the wave amplitude of a unit-amplitude emulator stop decaying? (midway cohort, explicit teacher, FNO)

For each archived model a unit wave is rolled out for 400 steps. At selected steps we record the wave amplitude,
the mean offset and harmonics that the network has added, and two one-step gains: the gain on a pure wave of the
current amplitude, and the gain on the actual rolled-out state. Evaluation only; weights are in
results/advection_lock/*.eqx (copies of the midway models).

    python src/advection_lock.py
"""
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

import emusup

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "advection_lock"
STEPS = (1, 50, 100, 200, 400)


def modes(u):
    f = np.fft.rfft(np.asarray(u[0])) / 50
    f[0] /= 2
    return f


def main():
    x = jnp.arange(100) / 100
    rows = []
    for path in sorted(OUT.glob("*.json")):
        meta = json.loads(path.read_text())
        cfg = emusup.Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["config"].items()})
        model = emusup.build_network(cfg, jax.random.key(cfg.seed_init))
        step = eqx.filter_jit(eqx.tree_deserialise_leaves(path.with_suffix(".eqx"), model))
        u = jnp.cos(2 * jnp.pi * x)[None]
        for t in range(1, max(STEPS) + 1):
            u = step(u)
            if t in STEPS:
                f = modes(u)
                a = abs(f[1])
                pure = jnp.asarray(np.fft.irfft(np.where(np.arange(51) == 1, f * 50, 0), 100), dtype=u.dtype)[None]
                rows.append(dict(data="unit" if cfg.ic_train == "ind;1;True" else "varied", N=cfg.num_unrolled_steps,
                                 seed=cfg.seed_init, step=t, amplitude=a, mean_offset=f[0].real, mode2=abs(f[2]),
                                 mode3=abs(f[3]), gain_pure_wave=abs(modes(step(pure))[1]) / a,
                                 gain_rolled_out_state=abs(modes(step(u))[1]) / a))
    table = pd.DataFrame(rows).sort_values(["data", "N", "seed", "step"])
    table.to_csv(OUT / "lock.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
