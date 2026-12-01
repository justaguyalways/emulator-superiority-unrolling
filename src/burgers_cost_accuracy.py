"""Cost of the Burgers methods at comparable accuracy, including a structured numerical baseline.

The joint networks are compared with Picard iteration at the same *error*, not only with the
one-iteration teacher. Two implementations of the same Picard iteration are timed: the project's
dense 60x60 solve, and a cyclic tridiagonal solve (Thomas/LAPACK gtsv plus Sherman-Morrison), which
exploits the structure of the discrete equation. Everything is evaluation only: the archived models,
test waves and converged references of results/burgers_joint are reused and nothing is trained.

    python src/burgers_cost_accuracy.py        # about 90 seconds on a laptop CPU

Timing files are labelled by JAX version, because the ranking of the methods depends on it.
"""
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/emusup-mpl")
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

import emusup
from burgers_correction import ROOT, Corrector, advance, get_config
from burgers_emulator_correction import forecast
from burgers_frozen_certificate import median_time, rmse
from burgers_joint import predict_pair, start_pair

JOINT = ROOT / "results/burgers_joint"
OUT = ROOT / "results/burgers_cost_accuracy"
MAX_ITERATIONS = 20


def weights(y):
    a = .1 + 4*jnp.maximum(y + jnp.roll(y, 1, -1), 0)
    b = .1 + 4*jnp.maximum(-y - jnp.roll(y, -1, -1), 0)
    return a, b


def cyclic_tridiagonal_step(y, x):
    """One Picard update: solve -a_i z_{i-1} + (1+a_i+b_i) z_i - b_i z_{i+1} = x_i, periodic in i."""
    a, b = weights(y)
    diag = 1 + a + b
    top, bottom = -a[..., 0], -b[..., -1]          # corner entries A[0,-1] and A[-1,0]
    gamma = -diag[..., 0]
    diag = diag.at[..., 0].add(-gamma)
    diag = diag.at[..., -1].add(-top*bottom/gamma)
    lower, upper = (-a).at[..., 0].set(0.), (-b).at[..., -1].set(0.)
    u = jnp.zeros_like(x).at[..., 0].set(gamma).at[..., -1].set(bottom)
    rhs = jnp.stack([x, u], axis=-1)
    sol = jax.lax.linalg.tridiagonal_solve(lower, diag, upper, rhs)
    p, q = sol[..., 0], sol[..., 1]
    ratio = top/gamma
    factor = (p[..., 0] + ratio*p[..., -1])/(1 + q[..., 0] + ratio*q[..., -1])
    return p - factor[..., None]*q


@eqx.filter_jit
def tri_advance(x, n):
    return jax.lax.fori_loop(0, n, lambda _, y: cyclic_tridiagonal_step(y, x), x)


@eqx.filter_jit
def tri_forecast(x, n, horizon=20):
    def step(state, _):
        new = jax.lax.fori_loop(0, n, lambda _, y: cyclic_tridiagonal_step(y, state), state)
        return new, new
    return jax.lax.scan(step, x, None, length=horizon)[1].swapaxes(0, 1)


def dense_picard(x, n):
    """Reference implementation in double precision (accuracy only)."""
    y, size, i = x.copy(), x.shape[-1], np.arange(x.shape[-1])
    for _ in range(n):
        a = .1 + 4*np.maximum(y + np.roll(y, 1, -1), 0)
        b = .1 + 4*np.maximum(-y - np.roll(y, -1, -1), 0)
        m = np.zeros((*x.shape, size))
        m[..., i, i], m[..., i, (i-1) % size], m[..., i, (i+1) % size] = 1 + a + b, -a, -b
        y = np.linalg.solve(m, x[..., None])[..., 0]
    return y


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = np.load(JOINT/"evaluation.npz")
    x, truth, truth20 = data["initial"], data["truth"], data["truth_rollout"]
    x64, start = x.astype(float), x[:100].astype(float)
    archived = pd.read_csv(JOINT/"results.csv")

    # 1. Accuracy of K Picard iterations (double precision, implementation independent).
    rows = []
    for k in range(1, MAX_ITERATIONS + 1):
        state, path = start, []
        for _ in range(20):
            state = dense_picard(state, k)
            path.append(state)
        rows.append(dict(iterations=k, one_step_error=rmse(dense_picard(x64, k), truth).mean(),
                         rollout20_error=rmse(np.stack(path, 1), truth20).mean()))
    acc = pd.DataFrame(rows)
    acc["one_step_ratio"] = acc.one_step_error/acc.one_step_error[0]
    acc["rollout20_ratio"] = acc.rollout20_error/acc.rollout20_error[0]
    checks = {}
    for k in (2, 4):
        ref = archived[archived.method == f"P{k}"].iloc[0]
        mine = acc[acc.iterations == k].iloc[0]
        checks[f"P{k}_difference_from_archive"] = [abs(mine.one_step_ratio - ref.one_step_ratio),
                                                   abs(mine.rollout20_ratio - ref.rollout20_ratio)]
    joint = archived[archived.method == "joint"]
    match1 = int(acc[acc.one_step_ratio <= joint.one_step_ratio.median()].iterations.min())
    match20 = int(acc[acc.rollout20_ratio <= joint.rollout20_ratio.median()].iterations.min())
    acc.to_csv(OUT/"accuracy.csv", index=False)

    # Solver correction (teacher step followed by its corrector) on the same waves, for the matched table.
    xj = jnp.asarray(x)
    sim = emusup.build_train_simulator(get_config()).stepper
    rows = []
    for seed in (0, 1, 2):
        corrector = eqx.tree_deserialise_leaves(ROOT/f"results/burgers_correction/seed{seed}/model.eqx", Corrector(seed))
        state, path = xj[:100], []
        for _ in range(20):
            state = corrector(state, advance(sim, state, 1))
            path.append(np.asarray(state))
        e20 = rmse(np.stack(path, 1), truth20)
        rows.append(dict(method="solver_correction", seed=seed,
                         one_step_ratio=rmse(np.asarray(corrector(xj, advance(sim, xj, 1))), truth).mean()
                         / acc.one_step_error[0], rollout20_ratio=e20.mean()/acc.rollout20_error[0]))
    pd.DataFrame(rows).to_csv(OUT/"solver_correction.csv", index=False)

    # 2. The structured solver reproduces the dense Picard iterates.
    for k in (1, match1, match20):
        checks[f"tridiagonal_vs_dense_max_difference_K{k}"] = float(
            np.max(np.abs(np.asarray(tri_advance(xj, k)) - dense_picard(x64, k))))

    # 3. Timings on one machine, same warm-up and synchronization convention as the archive.
    import importlib.metadata as md
    label = f"jax{md.version('jax')}"
    timing = []

    def add(method, k, seed, size, one, many):
        timing.append(dict(method=method, iterations=k, seed=seed, batch=size,
                           one_step_ms=median_time(lambda: one().block_until_ready()),
                           rollout20_ms=median_time(lambda: many().block_until_ready())))
        print(timing[-1], flush=True)

    for size in (1, 64):
        probe = xj[:size]
        for k in (1, 2, 4, match1, match20):
            add("dense_picard", k, -1, size, lambda: advance(sim, probe, k),
                lambda: forecast(None, None, sim, probe, "solver", k))
            add("tridiagonal_picard", k, -1, size, lambda: tri_advance(probe, k),
                lambda: tri_forecast(probe, k))
        for method in ("joint", "emulator_only", "correction_only", "previous_pair"):
            for seed in (0, 1, 2):
                pair = start_pair(seed, "joint" if method == "previous_pair" else method)
                if method != "previous_pair":
                    pair = eqx.tree_deserialise_leaves(JOINT/f"{method}_seed{seed}/model.eqx", pair)
                if size == 1:
                    pred = np.asarray(predict_pair(pair, xj))
                    checks[f"{method}_seed{seed}_one_step_ratio_difference_from_archive"] = float(abs(
                        rmse(pred, truth).mean()/acc.one_step_error[0] - archived[
                            (archived.method == method) & (archived.seed == seed)].one_step_ratio.iloc[0]))
                kind = "frozen" if pair[1] is None else "emulator_correction"
                add(method, 0, seed, size, lambda: predict_pair(pair, probe),
                    lambda: forecast(pair[0], pair[1], None, probe, kind))
    pd.DataFrame(timing).to_csv(OUT/f"timing_{label}.csv", index=False)
    (OUT/f"audit_{label}.json").write_text(json.dumps(dict(
        iterations_matching_joint_one_step=match1, iterations_matching_joint_rollout20=match20,
        checks=checks, platform=platform.platform(), machine=platform.processor(),
        devices=str(jax.devices()), versions={p: md.version(p) for p in ("jax", "jaxlib", "equinox", "numpy")},
        repeats="median of 31 warmed, synchronized calls"), indent=2))


if __name__ == "__main__":
    main()
