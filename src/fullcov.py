"""
Full-coverage data regime (December 2026): train and test on data that varies along every axis on which the
states of these problems differ, and generate the training and the test data the same way.

Axes and how each is covered

    size        every starting wave is rescaled by a random amplitude in [AMP_LO, AMP_HI]
    modes       a random non-empty subset of the modes 1..kmax is active (how many: 1..kmax equally likely),
                so pure single-mode waves, every pair, ..., and the full mixture all occur (advection: kmax = 5;
                Burgers: kmax = 1, because the reference solver does not converge on richer waves, see below)
    strength,   every active mode gets a random strength and a random phase (the draws of exponax's
    position    RandomTruncatedFourierSeries, the generator behind the paper's multi-mode and Burgers waves)
    mean        a random offset in [-offset, +offset] before normalisation (Burgers; 0 for advection)
    time/shape  the teacher's own rollout states of every training wave, for the whole horizon that is
                tested, are training inputs, so the training set is the same for every unroll length

The paper's wave families are special cases: with every mode active the wave is exponax's
'fourier;<kmax>;...' wave drawn with the same key; with kmax = 1 it is the paper's Burgers wave (offset 0.5)
or its single-mode advection family (offset 0).

The test set is drawn from the same generator with the test seed. After training three things are measured:

    1. same-distribution test : network error / teacher error, pooled over the test waves (stored by
                                emusup.run) and for every test wave separately
    2. paper-family sweep     : the paper's own test waves rescaled to the eight amplitudes of ampmix.AMPS
                                (the test of the amplitude-mixing study, for comparison across networks)
    3. imitation              : (network vs teacher) / (teacher vs reference). A ratio near 1 in (1) and (2)
                                only means "no superiority" if the network did learn its teacher.

The default network is the paper's Dilated ResNet; ConvNet, FNO and U-Net can be run in the same regime.

    python src/fullcov.py list --seeds 3
    python src/fullcov.py coverage --setting burgers          # no training: how well training covers testing
    python src/fullcov.py run --arch Dil --setting burgers --N 1 --seed 0
    python src/fullcov.py bench --arch Dil --setting burgers --N 1 --steps 30
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
import equinox as eqx  # noqa: E402
import exponax as ex  # noqa: E402
import apebench  # noqa: E402
import pandas as pd  # noqa: E402
from exponax._spectral import build_scaling_array, ifft, wavenumber_shape  # noqa: E402
import emusup  # noqa: E402
from emusup import Config  # noqa: E402
import run_sweep  # noqa: E402
import ampmix  # noqa: E402

# ----------------------------------------------------------------------------------------------------
# The regime's fixed choices
# ----------------------------------------------------------------------------------------------------
AMP_LO, AMP_HI = ampmix.AMP_LO, ampmix.AMP_HI
ARCHS = {"Dil": "Dil;2;32;2;relu",  # the paper's Dilated ResNet
         "Conv": "Conv;34;10;relu", "FNO": "FNO;12;18;4;gelu", "UNet": "UNet;12;2;relu"}
DEFAULT_ARCHS = ("Dil",)
SETTINGS = ("explicit_cfl0.9", "implicit_cfl3.0", "burgers")
UNROLL_STEPS = ampmix.UNROLL_STEPS

ADVECTION_KMAX, ADVECTION_OFFSET = 5, 0.0  # the paper's multi-mode advection test uses five modes, zero mean
# The paper's Burgers waves: first mode, offset in +-0.5. Higher modes cannot be added to the starting waves:
# at amplitude 1.5 the reference solver's Picard iteration no longer converges on some visited states
# (kmax 2: 4 of 4000 states reach the cap of 100 iterations and 2 still do with a cap of 400; kmax 3: 21 and 17;
# kmax 1: at most 76 iterations, identical with either cap). Higher modes still enter the Burgers training set
# through the teacher's rollout states, which steepen.
BURGERS_KMAX, BURGERS_OFFSET = 1, 0.5
ADVECTION_HORIZON = 100   # rollout steps tested and teacher steps of every training wave used for training
BURGERS_HORIZON = 20
ADVECTION_TRAIN_WAVES, BURGERS_TRAIN_WAVES = 600, 2000
TEST_WAVES = 200
PAPER_TEST = {"advection": ("ind;1;True", 10), "burgers": (ampmix.BURGERS_IC, 100)}  # as in the ampmix study

EVAL_FILE, SUMMARY_FILE, PAPER_SWEEP_FILE = "fullcov_eval.npz", "fullcov_summary.json", "paper_sweep.csv"


def wave_config(kmax: int, offset: float, lo: float = AMP_LO, hi: float = AMP_HI) -> str:
    return f"fullcov;{lo};{hi};{kmax};{offset}"


ADVECTION_IC = wave_config(ADVECTION_KMAX, ADVECTION_OFFSET)
BURGERS_IC = wave_config(BURGERS_KMAX, BURGERS_OFFSET)


# ----------------------------------------------------------------------------------------------------
# Starting waves
# ----------------------------------------------------------------------------------------------------
def full_coverage_gen(ic_config: str, num_spatial_dims: int):
    """'fullcov;<lo>;<hi>;<kmax>;<offset>' (one space dimension).

    The strengths, phases and the offset are drawn exactly as exponax.ic.RandomTruncatedFourierSeries draws
    them (strength uniform in (-1, 1), phase uniform in (0, 2 pi), offset uniform in +-offset placed in the
    mean coefficient, then max |u| = 1). Instead of keeping all modes up to a cutoff, a random subset of the
    modes 1..kmax is kept: the number of active modes is uniform on 1..kmax and the subset of that size is
    uniform. Finally the wave is multiplied by an amplitude uniform in [lo, hi] (key derived as in emusup's
    'indamp' and ampmix's 'ampmix')."""
    parts = ic_config.split(";")
    lo, hi, kmax, offset = float(parts[1]), float(parts[2]), int(parts[3]), float(parts[4])
    if num_spatial_dims != 1:
        raise ValueError("the full-coverage waves are defined in one space dimension")
    if not lo <= hi:
        raise ValueError(f"amplitude range is empty: {ic_config}")
    if kmax < 1 or offset < 0:
        raise ValueError(f"need kmax >= 1 and offset >= 0: {ic_config}")

    def generate(num_points: int, key):
        shape = (1,) + wavenumber_shape(1, num_points)
        if kmax >= shape[-1] - 1:
            raise ValueError(f"kmax = {kmax} is too large for {num_points} points")
        amplitude_key, angle_key, offset_key = jr.split(key, 3)
        strength = jr.uniform(amplitude_key, shape=shape, minval=-1.0, maxval=1.0)
        angle = jr.uniform(angle_key, shape=shape, minval=0.0, maxval=2.0 * jnp.pi)
        coef = strength * jnp.exp(1j * angle)

        count_key, pick_key = jr.split(jr.fold_in(key, 104729))
        n_active = jr.randint(count_key, (), 1, kmax + 1)
        order = jnp.argsort(jnp.argsort(jr.uniform(pick_key, (kmax,))))  # a random ranking of the modes
        mask = jnp.zeros(shape[-1]).at[1:kmax + 1].set(order < n_active)
        coef = coef * mask

        off = jr.uniform(offset_key, shape=(1,), minval=-offset, maxval=offset)[0]
        coef = coef.flatten().at[0].set(off).reshape(shape)
        coef = coef * build_scaling_array(1, num_points, mode="coef_extraction")
        u = ifft(coef, num_spatial_dims=1, num_points=num_points)
        u = u / jnp.max(jnp.abs(u))
        amp = jr.uniform(jr.fold_in(key, 7919), (), minval=lo, maxval=hi)
        return u * amp

    return generate


apebench.components.ic_dict["fullcov"] = full_coverage_gen


# ----------------------------------------------------------------------------------------------------
# Configurations
# ----------------------------------------------------------------------------------------------------
def make_cfg(arch: str, setting: str, N: int, seed: int, updates: int = 1) -> Config:
    """`updates` > 1 gives the same run with that many times the training updates (the learning-rate schedule
    is stretched by the same factor): a check of whether a longer-trained, more faithful copy of the teacher
    behaves differently. Such runs are not part of the standard grid."""
    if updates != 1:
        base = make_cfg(arch, setting, N, seed)
        return dataclasses.replace(base, num_training_steps=base.num_training_steps * updates,
                                   warmup_steps=base.warmup_steps * updates, tag="fullcov_long")
    if arch not in ARCHS or setting not in SETTINGS:
        raise ValueError(f"unknown cell: {arch} {setting}")
    s = ampmix.seed_tuple(seed)
    seeds = dict(seed_init=s[0], seed_train=s[1], seed_test=s[2], seed_shuffle=s[3])
    if setting == "burgers":
        # the paper's Burgers problem and optimiser (run_sweep.burgers_cfg), with the full-coverage data
        return Config(network=ARCHS[arch], linear_difficulties=(0.0, 0.0, 0.2, 0.0, 0.0), convection_difficulty=-8.0,
                      num_points=60, train_simulator="fd;1.0;1", test_simulator="fd;1.0;100",
                      ic_train=BURGERS_IC, ic_test=BURGERS_IC, num_samples_train=BURGERS_TRAIN_WAVES,
                      num_samples_test=TEST_WAVES, num_training_steps=100_000, lr=3e-4, warmup_steps=5_000,
                      metric_test="mean_nRMSE", temporal_horizon_test=BURGERS_HORIZON, train_mode="sup",
                      num_unrolled_steps=N, temporal_horizon_train=BURGERS_HORIZON, tag="fullcov", **seeds)
    ld, sim = run_sweep.PDE_SETTINGS[setting]
    return Config(network=ARCHS[arch], linear_difficulties=ld, train_simulator=sim, train_mode="sup",
                  num_unrolled_steps=N, temporal_horizon_train=ADVECTION_HORIZON, ic_train=ADVECTION_IC,
                  ic_test=ADVECTION_IC, num_samples_train=ADVECTION_TRAIN_WAVES, num_samples_test=TEST_WAVES,
                  temporal_horizon_test=ADVECTION_HORIZON, tag="fullcov", **seeds)


def all_cells(seeds, archs=DEFAULT_ARCHS, extra=()):
    """Running order: seed by seed; within a seed the advection settings first (cheaper), then Burgers.
    `extra` cells (see parse_extra) are appended."""
    return [{"arch": arch, "setting": setting, "N": N, "seed": seed}
            for seed in seeds for arch in archs for setting in SETTINGS for N in UNROLL_STEPS] + list(extra)


def parse_extra(spec: str):
    """'Dil:explicit_cfl0.9:1:0:10' -> [{arch, setting, N, seed, updates}]: additional runs with `updates`
    times the training updates."""
    cells = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        arch, setting, steps, seed, updates = item.split(":")
        cells.append({"arch": arch, "setting": setting, "N": int(steps), "seed": int(seed), "updates": int(updates)})
    return cells


def kmax_of(cfg: Config) -> int:
    return int(cfg.ic_train.split(";")[3])


# ----------------------------------------------------------------------------------------------------
# Coverage: does the training set contain the kinds of states that testing visits?
# ----------------------------------------------------------------------------------------------------
DESCRIPTORS = ("size", "mean", "higher_modes", "beyond_kmax")


def descriptors(states, kmax: int) -> dict:
    """Four numbers per state (states: (M, 1, P)): max |u|; the mean; the share of the non-mean energy that
    sits in modes 2 and above (0 for a pure first-mode wave); the share that sits above mode kmax."""
    u = np.asarray(states, dtype=np.float64)[:, 0, :]
    P = u.shape[-1]
    energy = np.abs(np.fft.rfft(u, axis=-1)) ** 2
    weight = np.full(energy.shape[-1], 2.0)
    weight[0] = 1.0
    if P % 2 == 0:
        weight[-1] = 1.0
    energy = energy * weight
    wave = energy[:, 1:].sum(-1)
    safe = np.where(wave > 1e-20 * P * P, wave, np.inf)  # a constant state has no shape
    return {"size": np.max(np.abs(u), axis=-1), "mean": u.mean(-1),
            "higher_modes": energy[:, 2:].sum(-1) / safe, "beyond_kmax": energy[:, kmax + 1:].sum(-1) / safe}


def _padded_range(values, pad: float):
    """Range of the training values, widened by 1% of its width (and an absolute `pad`): a finite sample of
    amplitudes drawn from [0.5, 1.5] stops just short of 1.5, which is still an amplitude it covers."""
    lo, hi = float(np.min(values)), float(np.max(values))
    margin = pad + 0.01 * (hi - lo)
    return lo - margin, hi + margin


def coverage_shares(train: dict, test: dict, bins: int = 10, min_count: int = 5, pad: float = 1e-5) -> dict:
    """Share of the test states that the training inputs cover.

    per descriptor : inside the (slightly widened) range of the training inputs
    size_x_shape   : in a cell of a (bins x bins) grid over (size, higher_modes) that holds at least
    size_x_mean      `min_count` training inputs; likewise for (size, mean)"""
    out = {}
    for name in DESCRIPTORS:
        lo, hi = _padded_range(train[name], pad)
        out[name] = float(np.mean((test[name] >= lo) & (test[name] <= hi)))
    for label, a, b in (("size_x_shape", "size", "higher_modes"), ("size_x_mean", "size", "mean")):
        edges = [np.linspace(*_padded_range(train[k], pad), bins + 1) for k in (a, b)]
        counts, _, _ = np.histogram2d(train[a], train[b], bins=edges)
        ia = np.searchsorted(edges[0], test[a], side="right") - 1
        ib = np.searchsorted(edges[1], test[b], side="right") - 1
        inside = (ia >= 0) & (ia < bins) & (ib >= 0) & (ib < bins)
        ok = np.zeros(len(test[a]), dtype=bool)
        ok[inside] = counts[ia[inside], ib[inside]] >= min_count
        out[label] = float(ok.mean())
    return out


def training_inputs(cfg: Config):
    """Every state the network is trained to step from: the teacher's states 0..H-1 of every training wave."""
    sim = emusup.build_train_simulator(cfg)
    ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
    trj = jax.vmap(ex.rollout(sim, cfg.horizon_train(), include_init=True))(ic)
    return np.asarray(trj[:, :-1]).reshape(-1, 1, cfg.num_points)


def visited_states(stepper, ic, horizon: int):
    """States a rollout steps from: the starting waves and the next horizon-1 states."""
    trj = jax.vmap(ex.rollout(stepper, horizon - 1, include_init=True))(ic)
    return np.asarray(trj).reshape(-1, 1, ic.shape[-1])


def test_wave_sets(cfg: Config) -> dict:
    """The two test sets: drawn like the training waves, and the paper's waves at the eight amplitudes."""
    same = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
    paper_ic, paper_n = PAPER_TEST[problem_of(cfg)]
    base = emusup.make_ic_set(paper_ic, cfg.num_points, paper_n, jax.random.key(cfg.seed_test))
    return {"same_distribution": same, "paper_family": jnp.concatenate([base * a for a in ampmix.AMPS])}


def problem_of(cfg: Config) -> str:
    return "advection" if cfg.is_linear() else "burgers"


def coverage_report(cfg: Config, bins: int = 10, min_count: int = 5) -> pd.DataFrame:
    """One row per test set and solver whose rollout is followed: shares of visited states that are covered."""
    kmax = kmax_of(cfg)
    train = descriptors(training_inputs(cfg), kmax)
    steppers = {"teacher": emusup.build_train_simulator(cfg), "reference": emusup.build_test_simulator(cfg)}
    rows = []
    for set_name, ic in test_wave_sets(cfg).items():
        for who, stepper in steppers.items():
            test = descriptors(visited_states(stepper, ic, cfg.temporal_horizon_test), kmax)
            rows.append({"test_set": set_name, "rollout": who, "states": len(test["size"]),
                         **coverage_shares(train, test, bins, min_count)})
    report = pd.DataFrame(rows)
    report.attrs["training_inputs"] = len(train["size"])
    report.attrs["training_ranges"] = {k: (float(v.min()), float(v.max())) for k, v in train.items()}
    return report


# ----------------------------------------------------------------------------------------------------
# Evaluation after training
# ----------------------------------------------------------------------------------------------------
def per_wave_metric(cfg: Config):
    """cfg.metric_test without the mean over the test waves: (S, C, P), (S, C, P) -> (S,)."""
    base = {"mean_RMSE": ex.metrics.RMSE, "mean_nRMSE": ex.metrics.nRMSE}[cfg.metric_test]
    return lambda pred, ref: jax.vmap(base)(pred, ref)


def _per_wave_and_step(fn, a, b):
    """fn on every wave and step of two sets of trajectories (S, T, C, P): (T, S)."""
    return np.asarray(jax.vmap(jax.vmap(fn))(a, b)).T


def evaluate_same_distribution(cfg: Config, model) -> dict:
    """Errors for every rollout step and test wave, (T, S), on the test set drawn like the training set.

    error_network    network rollout vs reference       error_teacher   teacher rollout vs reference
    error_imitation  network rollout vs teacher rollout: how well the network copies its teacher. For the
                     normalised error it is normalised like error_teacher (by the size of the reference
                     state), so error_imitation / error_teacher is |network - teacher| / |teacher - reference|."""
    T = cfg.temporal_horizon_test
    teacher, reference = emusup.build_train_simulator(cfg), emusup.build_test_simulator(cfg)
    base = {"mean_RMSE": ex.metrics.RMSE, "mean_nRMSE": ex.metrics.nRMSE}[cfg.metric_test]
    ic = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
    ref_trj = jax.vmap(ex.rollout(reference, T, include_init=False))(ic)
    teacher_trj = jax.vmap(ex.rollout(teacher, T, include_init=False))(ic)
    net_trj = jax.vmap(ex.rollout(model, T, include_init=False))(ic)
    imitation = _per_wave_and_step(ex.metrics.RMSE, net_trj, teacher_trj)
    if cfg.metric_test == "mean_nRMSE":
        imitation = imitation / _per_wave_and_step(ex.metrics.RMSE, ref_trj, jnp.zeros_like(ref_trj))
    d = descriptors(np.asarray(ic), kmax_of(cfg))
    return {"error_network": _per_wave_and_step(base, net_trj, ref_trj),
            "error_teacher": _per_wave_and_step(base, teacher_trj, ref_trj),
            "error_imitation": imitation,
            "wave_size": d["size"], "wave_mean": d["mean"], "wave_higher_modes": d["higher_modes"]}


def headline_steps(cfg: Config):
    """(kind, step): advection is read at rollout step 100, Burgers as errors summed over steps 1 to 10
    (the measures of the amplitude-mixing study)."""
    return ("at", min(100, cfg.temporal_horizon_test)) if cfg.is_linear() else ("sum", min(10, cfg.temporal_horizon_test))


def _collapse(err, kind: str, step: int):
    """(T, S) -> (S,): the error at one step, or summed over the first `step` steps."""
    return err[step - 1] if kind == "at" else err[:step].sum(0)


def summarise(cfg: Config, ev: dict) -> dict:
    kind, step = headline_steps(cfg)
    e_n, e_t, e_i = (_collapse(ev[k], kind, step) for k in ("error_network", "error_teacher", "error_imitation"))
    valid = e_t > 0
    ratios = e_n[valid] / e_t[valid]
    return {
        "headline": f"{'error at rollout step' if kind == 'at' else 'errors summed over rollout steps 1 to'} {step}",
        "test_waves": int(len(e_t)),
        "pooled_ratio": float(e_n.mean() / e_t.mean()),
        "per_wave_median_ratio": float(np.median(ratios)),
        "per_wave_share_won": float(np.mean(e_n < e_t)),
        "per_wave_share_clearly_won": float(np.mean(e_n < 0.95 * e_t)),
        "waves_without_teacher_error": int(np.sum(~valid)),
        "imitation_ratio": float(e_i.mean() / e_t.mean()),
        "imitation_ratio_step_1": float(ev["error_imitation"][0].mean() / ev["error_teacher"][0].mean()),
    }


def paper_family_sweep(cfg: Config, model) -> pd.DataFrame:
    """The amplitude sweep of the amplitude-mixing study: the paper's test waves at the eight amplitudes."""
    paper_ic, paper_n = PAPER_TEST[problem_of(cfg)]
    paper_cfg = dataclasses.replace(cfg, ic_test=paper_ic, num_samples_test=paper_n)
    return ampmix.amplitude_sweep(paper_cfg, model, horizon=cfg.temporal_horizon_test)


def summarise_paper_sweep(cfg: Config, sweep: pd.DataFrame) -> dict:
    kind, step = headline_steps(cfg)
    ratios = []
    for _, d in sweep.groupby("amplitude"):
        d = d.sort_values("time_step")
        e_m, e_s = d.error_emulator.to_numpy(), d.error_solver.to_numpy()
        ratios.append(e_m[step - 1] / e_s[step - 1] if kind == "at" else e_m[:step].sum() / e_s[:step].sum())
    ratios = np.asarray(ratios)
    return {"paper_family_plain_average": float(ratios.mean()),
            "paper_family_geometric_average": float(np.exp(np.log(ratios).mean())),
            "paper_family_amplitudes_won": int(np.sum(ratios < 1)), "paper_family_amplitudes": int(len(ratios))}


def network_state_coverage(cfg: Config, model) -> dict:
    """Coverage of the states the trained network itself steps from in the same-distribution test rollout."""
    kmax = kmax_of(cfg)
    ic = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
    visited = descriptors(visited_states(model, ic, cfg.temporal_horizon_test), kmax)
    shares = coverage_shares(descriptors(training_inputs(cfg), kmax), visited)
    return {f"network_states_covered_{k}": v for k, v in shares.items()}


# ----------------------------------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------------------------------
def summary_path(cfg: Config) -> str:
    return os.path.join(emusup.run_dir(cfg), SUMMARY_FILE)


def is_complete(cfg: Config) -> bool:
    return emusup.is_done(cfg) and os.path.exists(summary_path(cfg))


SNAPSHOT_CHUNK = 1000  # updates between checkpoints when weight snapshots are requested


def run_cell(cfg: Config, verbose: bool = True, checkpoint: bool = True, chunk: int | None = None,
             snapshots=()) -> dict:
    """Train (checkpointed, same arithmetic as emusup.train) or reuse the cached run, then evaluate.
    `snapshots`: update counts at which a copy of the weights is kept (ampmix.snapshot_dir)."""
    if not emusup.is_done(cfg):
        ckpt = ampmix.checkpoint_path(cfg)
        if checkpoint:
            emusup.TRAIN_FN = ampmix.make_checkpointed_train(
                ckpt, chunk or (SNAPSHOT_CHUNK if snapshots else ampmix.default_chunk(cfg.num_training_steps)),
                tag=cfg.name(), log=ampmix._say if verbose else (lambda m: None), snapshots=snapshots,
                snapshot_folder=ampmix.snapshot_dir(cfg) if snapshots else None)
        try:
            emusup.run_and_save(cfg, verbose=verbose)
        finally:
            emusup.TRAIN_FN = emusup.train_in_one_scan
        if checkpoint:
            shutil.rmtree(os.path.dirname(ckpt), ignore_errors=True)
    path = summary_path(cfg)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    t0 = time.time()
    d = emusup.run_dir(cfg)
    model = emusup.load_model(cfg)
    ev = evaluate_same_distribution(cfg, model)
    sweep = paper_family_sweep(cfg, model)
    summary = {"name": cfg.name(), "config": cfg.to_json(), **summarise(cfg, ev), **summarise_paper_sweep(cfg, sweep),
               **network_state_coverage(cfg, model)}
    finite = all(np.all(np.isfinite(ev[k])) for k in ("error_network", "error_teacher", "error_imitation"))
    summary["finite"] = bool(finite and np.all(np.isfinite(sweep[["error_emulator", "error_solver"]].to_numpy())))
    if not summary["finite"]:
        print(f"WARNING [{cfg.name()}] non-finite errors in the evaluation", flush=True)
    np.savez_compressed(os.path.join(d, EVAL_FILE), **ev)
    sweep.to_csv(os.path.join(d, PAPER_SWEEP_FILE), index=False)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(tmp, path)  # the summary appears last, and only when everything else is written
    if verbose:
        print(f"[{cfg.name()}] evaluation {time.time() - t0:.0f}s ({summary['headline']}): same-distribution ratio "
              f"{summary['pooled_ratio']:.3f}, per-wave median {summary['per_wave_median_ratio']:.3f}, waves won "
              f"{100 * summary['per_wave_share_won']:.0f}%, imitation {summary['imitation_ratio']:.3f}, paper-family "
              f"geometric average {summary['paper_family_geometric_average']:.3f}", flush=True)
    return summary


# ----------------------------------------------------------------------------------------------------
def bench(cfg: Config, steps: int) -> dict:
    """Seconds per update and peak memory of the real training routine on a few updates (ampmix_bench's method)."""
    import resource
    train_sim = emusup.build_train_simulator(cfg)
    network = emusup.build_network(cfg, jax.random.key(0))
    n_params = sum(int(np.prod(a.shape)) for a in jax.tree_util.tree_leaves(eqx.filter(network, eqx.is_array)))
    ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
    trj = jax.vmap(ex.rollout(train_sim, cfg.horizon_train(), include_init=True))(ic)
    windows = emusup.make_windows(trj, cfg.num_unrolled_steps + 1)
    loss_cfg, opt = emusup.build_loss_config(cfg), emusup.build_optimizer(cfg)
    f = eqx.filter_jit(emusup.train)
    idx = emusup.make_batch_indices(windows.shape[0], 5, cfg.batch_size, jax.random.key(2))
    t = time.time()
    jax.block_until_ready(f(network, windows, loss_cfg, train_sim, opt, idx)[1])
    t_compile = time.time() - t
    idx = emusup.make_batch_indices(windows.shape[0], steps, cfg.batch_size, jax.random.key(2))
    t = time.time()
    jax.block_until_ready(f(network, windows, loss_cfg, train_sim, opt, idx)[1])
    ms = 1000 * (time.time() - t) / steps
    return {"parameters": n_params, "windows": int(windows.shape[0]), "compile_s": t_compile, "ms_per_update": ms,
            "minutes_per_run": ms * cfg.num_training_steps / 60000,
            "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--seeds", type=int, default=3)
    p_list.add_argument("--archs", nargs="+", default=list(DEFAULT_ARCHS), choices=sorted(ARCHS))
    p_list.add_argument("--extra", default="", help="additional longer-trained runs, e.g. Dil:explicit_cfl0.9:1:0:10")
    for name in ("run", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--arch", required=True, choices=sorted(ARCHS))
        p.add_argument("--setting", required=True, choices=SETTINGS)
        p.add_argument("--N", type=int, required=True, choices=UNROLL_STEPS)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--updates", type=int, default=1, help="times the standard number of training updates")
        p.add_argument("--snapshots", default="", help="update counts at which to keep the weights, e.g. 1000,5000")
        if name == "bench":
            p.add_argument("--steps", type=int, default=30)
    p_cov = sub.add_parser("coverage")
    p_cov.add_argument("--setting", required=True, choices=SETTINGS)
    p_cov.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cmd == "list":
        cells = all_cells(range(args.seeds), tuple(args.archs), parse_extra(args.extra))
        for c in cells:
            cfg = make_cfg(**c)
            print(("done  " if is_complete(cfg) else "todo  ") + json.dumps(c) + "  " + cfg.name())
        print(f"{len(cells)} configurations, runs directory: {emusup.RUNS_DIR}")
    elif args.cmd == "coverage":
        cfg = make_cfg("Dil", args.setting, 1, 0)  # the data do not depend on the network or on N
        report = coverage_report(cfg)
        print(f"{args.setting}: {report.attrs['training_inputs']} training inputs; training ranges: "
              + ", ".join(f"{k} {lo:.3g} to {hi:.3g}" for k, (lo, hi) in report.attrs["training_ranges"].items()))
        print(report.round(4).to_string(index=False))
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            report.to_csv(args.out, index=False)
    elif args.cmd == "bench":
        cfg = make_cfg(args.arch, args.setting, args.N, args.seed, args.updates)
        r = bench(cfg, args.steps)
        print(f"{args.arch} {args.setting} N={args.N}: {r['parameters']} parameters, {r['windows']} windows, compile "
              f"{r['compile_s']:.1f}s, {r['ms_per_update']:.1f} ms/update -> {r['minutes_per_run']:.0f} min per run, "
              f"peak memory {r['peak_memory_mb']:.0f} MB", flush=True)
    else:
        cfg = make_cfg(args.arch, args.setting, args.N, args.seed, args.updates)
        snapshots = tuple(int(x) for x in args.snapshots.split(",") if x.strip())
        every = int(os.environ.get("FULLCOV_SNAPSHOT_EVERY", "0"))
        if not snapshots and every:  # set for a whole queue: keep the weights every so many updates
            snapshots = tuple(range(every, cfg.num_training_steps + 1, every))
        try:
            run_cell(cfg, snapshots=snapshots)
        except ampmix.TrainingDiverged as e:
            ampmix._say(f"DIVERGED {e}")
            sys.exit(4)


if __name__ == "__main__":
    main()
