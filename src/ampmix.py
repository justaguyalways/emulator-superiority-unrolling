"""
Amplitude-mixed training AND testing, with and without unrolled training (December 2026).

One rule for every run in this file:

    training : every training wave is rescaled by a random amplitude drawn from [AMP_LO, AMP_HI]
    testing  : the trained network is tested on the test waves rescaled to every amplitude in AMPS

and, on top of that, the network is trained with N = 1, 2 or 5 unrolled steps (N = 1 is one-step training).

Three networks:

    FNO, ConvNet : linear advection, explicit (CFL 0.9) and implicit (CFL 3.0) first-order upwind teachers.
                   These are exactly the October 'randamp' configurations of run_sweep.py, so their run
                   names (and therefore cached October results) are unchanged.
    U-Net        : Burgers (the paper's Sec. 4.2 setting), one-Picard-iteration teacher. Burgers waves change
                   shape as well as size while they roll forward, so the training set also contains the
                   teacher's next BURGERS_TRAIN_HORIZON states of every training wave ("shape mixing").
                   The training set is then the same for every N.

Nothing in emusup.py's training or evaluation code is changed; this file only adds a starting-wave
generator, the list of configurations, and the amplitude sweep that is run after training.

    python src/ampmix.py list --seeds 3                          # show the configurations
    python src/ampmix.py run --arch FNO --setting explicit_cfl0.9 --N 1 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import equinox as eqx  # noqa: E402
import optax  # noqa: E402
import exponax as ex  # noqa: E402
import apebench  # noqa: E402
import pandas as pd  # noqa: E402
import emusup  # noqa: E402
from emusup import Config  # noqa: E402
import run_sweep  # noqa: E402

# ----------------------------------------------------------------------------------------------------
# The experiment's fixed choices
# ----------------------------------------------------------------------------------------------------
AMP_LO, AMP_HI = 0.5, 1.5
AMPS = (0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.5)  # test amplitudes; identical to eval_amplitude.AMPS (October)
UNROLL_STEPS = (1, 2, 5)
ADVECTION_SETTINGS = ("explicit_cfl0.9", "implicit_cfl3.0")
ADVECTION_ARCHS = ("FNO", "Conv")
UNET = "UNet;12;2;relu"
BURGERS_TRAIN_HORIZON = 20  # teacher steps of every training wave that are used as training inputs
BURGERS_TEST_HORIZON = 50
BURGERS_IC = "fourier;1;False;True"  # the paper's Burgers starting waves (first mode + offset, max |u| = 1)
SWEEP_FILE = "amp_sweep.csv"


# ----------------------------------------------------------------------------------------------------
# Starting waves with a random amplitude, for any base generator
# ----------------------------------------------------------------------------------------------------
def amplitude_mixed_gen(ic_config: str, num_spatial_dims: int):
    """'ampmix;<lo>;<hi>;<base config>': a sample of the base generator multiplied by a random amplitude
    ~ U(lo, hi). With a base generator that normalises to max |u| = 1 the sample has max |u| = amplitude.
    The amplitude key is derived exactly as in emusup's 'indamp', so
    'ampmix;0.5;1.5;ind;1;True' and 'indamp;1;0.5;1.5' produce identical waves."""
    parts = ic_config.split(";")
    lo, hi = float(parts[1]), float(parts[2])
    if not lo <= hi:
        raise ValueError(f"amplitude range is empty: {ic_config}")
    base_config = ";".join(parts[3:])
    base = apebench.components.ic_dict[base_config.split(";")[0].lower()](base_config, num_spatial_dims)

    def generate(num_points: int, key):
        state = base(num_points, key=key)
        amp = jax.random.uniform(jax.random.fold_in(key, 7919), (), minval=lo, maxval=hi)
        return state * amp

    return generate


apebench.components.ic_dict["ampmix"] = amplitude_mixed_gen


# ----------------------------------------------------------------------------------------------------
# Configurations
# ----------------------------------------------------------------------------------------------------
def seed_tuple(seed: int):
    """Same convention as the October runs: the seed changes the network's starting weights; the training
    waves (10), the test waves (20) and the batch order (30) are the same for every seed."""
    return (seed, 10, 20, 30)


def advection_cfg(arch: str, setting: str, N: int, seed: int) -> Config:
    """Amplitude-mixed single-mode training waves, supervised unrolling over N steps. This is the October
    'randamp' configuration (run_sweep._randamp); the test waves have amplitude 1 and are rescaled by the
    amplitude sweep."""
    return run_sweep._randamp(arch, setting, "sup", N, seed_tuple(seed))


def burgers_cfg(N: int, seed: int) -> Config:
    """The paper's Burgers setting (run_sweep.burgers_cfg) with a U-Net, amplitude-mixed training waves and
    the teacher's next BURGERS_TRAIN_HORIZON states of every wave in the training set."""
    s = seed_tuple(seed)
    return Config(network=UNET, linear_difficulties=(0.0, 0.0, 0.2, 0.0, 0.0), convection_difficulty=-8.0,
                  num_points=60, train_simulator="fd;1.0;1", test_simulator="fd;1.0;100",
                  ic_train=f"ampmix;{AMP_LO};{AMP_HI};{BURGERS_IC}", ic_test=BURGERS_IC,
                  num_samples_train=500, num_samples_test=100, num_training_steps=100_000, lr=3e-4,
                  warmup_steps=5_000, metric_test="mean_nRMSE", temporal_horizon_test=BURGERS_TEST_HORIZON,
                  train_mode="sup", num_unrolled_steps=N, temporal_horizon_train=BURGERS_TRAIN_HORIZON,
                  tag="ampmix_burgers", seed_init=s[0], seed_train=s[1], seed_test=s[2], seed_shuffle=s[3])


def make_cfg(arch: str, setting: str, N: int, seed: int) -> Config:
    if arch == "UNet":
        if setting != "burgers":
            raise ValueError("the U-Net is only run on Burgers")
        return burgers_cfg(N, seed)
    if arch not in ADVECTION_ARCHS or setting not in ADVECTION_SETTINGS:
        raise ValueError(f"unknown cell: {arch} {setting}")
    return advection_cfg(arch, setting, N, seed)


def all_cells(seeds):
    """Every configuration, in running order: seed by seed, and within a seed cheapest first (FNO, then
    ConvNet, then U-Net), so each completed seed is a complete set of results."""
    cells = []
    for seed in seeds:
        for arch in ADVECTION_ARCHS:
            for N in UNROLL_STEPS:
                for setting in ADVECTION_SETTINGS:
                    cells.append({"arch": arch, "setting": setting, "N": N, "seed": seed})
        for N in UNROLL_STEPS:
            cells.append({"arch": "UNet", "setting": "burgers", "N": N, "seed": seed})
    return cells


# ----------------------------------------------------------------------------------------------------
# Checkpointed training: emusup.train's loop, cut into pieces
# ----------------------------------------------------------------------------------------------------
class TrainingDiverged(RuntimeError):
    pass


def default_chunk(num_training_steps: int) -> int:
    """Updates between checkpoints: 10 pieces for the 10,000-update advection runs, 50 for Burgers."""
    return 1000 if num_training_steps <= 20_000 else 2000


def snapshot_dir(cfg: Config) -> str:
    """Where weight snapshots taken during a run's training are kept (next to the runs folder)."""
    return os.path.join(os.path.dirname(emusup.RUNS_DIR.rstrip(os.sep)), "snapshots", cfg.name())


def snapshot_file(folder: str, step: int) -> str:
    return os.path.join(folder, f"model_{step:07d}.eqx")


def make_checkpointed_train(ckpt_path: str, chunk: int, tag: str = "", log=print, snapshots=(), snapshot_folder=None):
    """A drop-in replacement for emusup.train_in_one_scan. The update step is emusup.train's, applied to the
    same batches in the same order; the only difference is that the scan over updates is run `chunk`
    updates at a time. After every piece the weights, the optimiser state and the losses so far are written
    to `ckpt_path`, so an interrupted run continues from its last piece, and a piece with a non-finite loss
    stops the run at once.
    `snapshots` (update counts, multiples of `chunk`) additionally keeps a copy of the network's weights at
    those points of the training in `snapshot_folder`; training itself is unchanged."""
    snapshots = tuple(sorted(set(int(s) for s in snapshots)))
    if snapshots and (snapshot_folder is None or any(s % chunk for s in snapshots)):
        raise ValueError(f"snapshot steps must be multiples of {chunk} and need a folder: {snapshots}")

    def train(model, windows, loss_cfg, ref_stepper, optimizer, batch_idx):
        params, static = eqx.partition(model, eqx.is_array)
        opt_state = optimizer.init(params)
        num_steps = int(batch_idx.shape[0])

        def loss_fn(p, batch):
            return loss_cfg(eqx.combine(p, static), batch, ref_stepper=ref_stepper)

        @jax.jit
        def run_piece(carry, win, idx_piece):
            def step(c, idx):  # identical to the step inside emusup.train
                p, s = c
                loss, grads = jax.value_and_grad(loss_fn)(p, win[idx])
                updates, s = optimizer.update(grads, s)
                p = optax.apply_updates(p, updates)
                return (p, s), loss

            return jax.lax.scan(step, carry, idx_piece)

        losses = np.zeros(num_steps, dtype=np.float32)
        done = 0
        meta = {"tag": tag, "num_steps": num_steps, "chunk": chunk,
                "batch_idx_checksum": int(np.asarray(batch_idx, dtype=np.int64).sum())}
        meta_path = ckpt_path + ".json"
        skeleton = (params, opt_state, jnp.zeros(num_steps, dtype=jnp.float32), jnp.zeros((), dtype=jnp.int32))
        if os.path.exists(ckpt_path) and os.path.exists(meta_path):
            with open(meta_path) as f:
                stored = json.load(f)
            if stored == meta:
                params, opt_state, l, d = eqx.tree_deserialise_leaves(ckpt_path, skeleton)
                losses, done = np.array(l), int(d)
                log(f"[{tag}] resuming from checkpoint at update {done}/{num_steps}")
            else:
                log(f"[{tag}] ignoring a checkpoint that belongs to a different run")
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        with open(meta_path, "w") as f:
            json.dump(meta, f)

        t0, start = time.time(), done
        while done < num_steps:
            end = min(done + chunk, num_steps)
            (params, opt_state), piece = run_piece((params, opt_state), windows, batch_idx[done:end])
            piece = np.asarray(piece)
            if not np.all(np.isfinite(piece)):
                raise TrainingDiverged(f"{tag}: non-finite loss between updates {done} and {end}")
            losses[done:end] = piece
            done = end
            tmp = ckpt_path + ".tmp"
            eqx.tree_serialise_leaves(tmp, (params, opt_state, jnp.asarray(losses), jnp.asarray(done, dtype=jnp.int32)))
            os.replace(tmp, ckpt_path)
            if done in snapshots:
                os.makedirs(snapshot_folder, exist_ok=True)
                tmp = snapshot_file(snapshot_folder, done) + ".tmp"
                eqx.tree_serialise_leaves(tmp, eqx.combine(params, static))
                os.replace(tmp, snapshot_file(snapshot_folder, done))
            elapsed = time.time() - t0
            eta = elapsed / (done - start) * (num_steps - done)
            log(f"[{tag}] {done}/{num_steps} updates  loss {float(np.median(piece[-100:])):.2e}  "
                f"this session {elapsed / 60:.1f} min  remaining about {eta / 60:.0f} min")
        return eqx.combine(params, static), jnp.asarray(losses)

    return train


def checkpoint_path(cfg: Config) -> str:
    return os.path.join(os.path.dirname(emusup.RUNS_DIR.rstrip(os.sep)), "checkpoints", cfg.name(), "train.eqx")


# ----------------------------------------------------------------------------------------------------
# Amplitude sweep (run after training)
# ----------------------------------------------------------------------------------------------------
def sweep_horizon(cfg: Config) -> int:
    return min(100, cfg.temporal_horizon_test)


def amplitude_sweep(cfg: Config, model, amps=AMPS, horizon: int | None = None) -> pd.DataFrame:
    """Roll the trained network and its teacher from the test waves rescaled to every amplitude in `amps`
    and measure both against the reference from the same rescaled waves. Returns one row per (amplitude,
    time step) with the two errors; the ratio error_emulator / error_solver is the superiority ratio.
    Same procedure as eval_amplitude.evaluate (October), with every time step kept."""
    T = sweep_horizon(cfg) if horizon is None else horizon
    train_sim = emusup.build_train_simulator(cfg)
    test_sim = emusup.build_test_simulator(cfg)
    metric = apebench.components.metric_dict[cfg.metric_test](cfg.metric_test)
    ic = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
    frames = []
    for a in amps:
        ic_a = ic * a
        ref = jax.vmap(ex.rollout(test_sim, T, include_init=False))(ic_a)
        e_s = np.asarray(emusup.rollout_error(train_sim, ic_a, ref, metric))
        e_m = np.asarray(emusup.rollout_error(model, ic_a, ref, metric))
        frames.append(pd.DataFrame({"amplitude": a, "time_step": np.arange(1, T + 1),
                                    "error_emulator": e_m, "error_solver": e_s}))
    return pd.concat(frames, ignore_index=True)


def sweep_path(cfg: Config) -> str:
    return os.path.join(emusup.run_dir(cfg), SWEEP_FILE)


def is_complete(cfg: Config) -> bool:
    return emusup.is_done(cfg) and os.path.exists(sweep_path(cfg))


def _say(message: str):
    print(time.strftime("%m-%d %H:%M ") + message, flush=True)


def run_cell(cfg: Config, verbose: bool = True, checkpoint: bool = True, chunk: int | None = None) -> pd.DataFrame:
    """Train (or reuse the cached run), then run and store the amplitude sweep. With `checkpoint` the
    training loop is run in pieces that are saved as it goes (same arithmetic, see make_checkpointed_train)."""
    if not emusup.is_done(cfg):
        ckpt = checkpoint_path(cfg)
        if checkpoint:
            emusup.TRAIN_FN = make_checkpointed_train(ckpt, chunk or default_chunk(cfg.num_training_steps),
                                                      tag=cfg.name(), log=_say if verbose else (lambda m: None))
        try:
            emusup.run_and_save(cfg, verbose=verbose)
        finally:
            emusup.TRAIN_FN = emusup.train_in_one_scan
        if checkpoint:  # the finished run is saved; its checkpoint is no longer needed
            shutil.rmtree(os.path.dirname(ckpt), ignore_errors=True)
    path = sweep_path(cfg)
    if os.path.exists(path):
        return pd.read_csv(path)
    t0 = time.time()
    model = emusup.load_model(cfg)
    df = amplitude_sweep(cfg, model)
    if not np.all(np.isfinite(df[["error_emulator", "error_solver"]].to_numpy())):
        print(f"WARNING [{cfg.name()}] non-finite errors in the amplitude sweep", flush=True)
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)  # the sweep file appears only when it is complete
    if verbose:
        last = df[df.time_step == df.time_step.max()]
        ratios = " ".join(f"{a:g}:{r:.3f}" for a, r in zip(last.amplitude, last.error_emulator / last.error_solver))
        print(f"[{cfg.name()}] amplitude sweep {time.time() - t0:.0f}s, ratio at step {int(df.time_step.max())}: "
              f"{ratios}", flush=True)
    return df


# ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_list = sub.add_parser("list")
    p_list.add_argument("--seeds", type=int, default=3)
    p_run = sub.add_parser("run")
    p_run.add_argument("--arch", required=True, choices=ADVECTION_ARCHS + ("UNet",))
    p_run.add_argument("--setting", required=True, choices=ADVECTION_SETTINGS + ("burgers",))
    p_run.add_argument("--N", type=int, required=True, choices=UNROLL_STEPS)
    p_run.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    if args.cmd == "list":
        cells = all_cells(range(args.seeds))
        for c in cells:
            cfg = make_cfg(**c)
            print(("done  " if is_complete(cfg) else "todo  ") + json.dumps(c) + "  " + cfg.name())
        print(f"{len(cells)} configurations, runs directory: {emusup.RUNS_DIR}")
        return
    cfg = make_cfg(args.arch, args.setting, args.N, args.seed)
    try:
        run_cell(cfg)
    except TrainingDiverged as e:
        _say(f"DIVERGED {e}")
        sys.exit(4)


if __name__ == "__main__":
    main()
