"""
Tests for the amplitude-mixing study (src/ampmix.py). Standard library unittest only.

    source ampmix_local.env && $AMPMIX_PYTHON -m unittest discover -s tests -v
    AMPMIX_SLOW=1 ...   also retrains one October configuration (a few minutes)

Tests that compare against the October archive need AMPMIX_OCTOBER_RUNS and AMPMIX_OCTOBER_SWEEP and are
skipped without them.
"""
import dataclasses
import json
import os
import sys
import tempfile
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import exponax as ex  # noqa: E402
import apebench  # noqa: E402
import pandas as pd  # noqa: E402
import emusup  # noqa: E402
import ampmix  # noqa: E402
import run_sweep  # noqa: E402
from superape._parser import parse_simulator  # noqa: E402

OCT_RUNS = os.environ.get("AMPMIX_OCTOBER_RUNS", "")
OCT_SWEEP = os.environ.get("AMPMIX_OCTOBER_SWEEP", "")
HAVE_OCTOBER = os.path.isdir(OCT_RUNS) and os.path.isfile(OCT_SWEEP)
SLOW = os.environ.get("AMPMIX_SLOW") == "1"

# run-folder names of the October amplitude-mixed runs (seed 0), copied from the October results folder
OCTOBER_NAMES = {
    ("FNO", "explicit_cfl0.9", 1): "adv-0.9_fd-0.0-1_FNO_sup_N1_H1_s0-10-20-30_a77abdd217",
    ("FNO", "explicit_cfl0.9", 2): "adv-0.9_fd-0.0-1_FNO_sup_N2_H2_s0-10-20-30_d2e0055d14",
    ("FNO", "explicit_cfl0.9", 5): "adv-0.9_fd-0.0-1_FNO_sup_N5_H5_s0-10-20-30_24c6469b07",
    ("FNO", "implicit_cfl3.0", 1): "adv-3_fd-1.0-1_FNO_sup_N1_H1_s0-10-20-30_43509a5b40",
    ("FNO", "implicit_cfl3.0", 2): "adv-3_fd-1.0-1_FNO_sup_N2_H2_s0-10-20-30_0d6e26c06b",
    ("FNO", "implicit_cfl3.0", 5): "adv-3_fd-1.0-1_FNO_sup_N5_H5_s0-10-20-30_efab8b28f9",
    ("Conv", "explicit_cfl0.9", 1): "adv-0.9_fd-0.0-1_Conv_sup_N1_H1_s0-10-20-30_dd34f188c4",
    ("Conv", "implicit_cfl3.0", 1): "adv-3_fd-1.0-1_Conv_sup_N1_H1_s0-10-20-30_766ad28333",
}


def ic_set(config, num_points, n, seed):
    return np.asarray(emusup.make_ic_set(config, num_points, n, jax.random.key(seed)))


def max_abs(x):
    return np.max(np.abs(x), axis=tuple(range(1, x.ndim)))


class RunsDirMixin:
    """Point emusup at another runs folder for the duration of a test."""

    def use_runs_dir(self, path):
        old = emusup.RUNS_DIR
        emusup.RUNS_DIR = path
        self.addCleanup(setattr, emusup, "RUNS_DIR", old)


# ----------------------------------------------------------------------------------------------------
class TestStartingWaves(unittest.TestCase):
    def test_wrapper_reproduces_the_october_generator(self):
        a = ic_set("ampmix;0.5;1.5;ind;1;True", 100, 300, 10)
        b = ic_set("indamp;1;0.5;1.5", 100, 300, 10)
        np.testing.assert_array_equal(a, b)

    def test_test_waves_have_amplitude_exactly_one(self):
        for config, points in (("ind;1;True", 100), (ampmix.BURGERS_IC, 60)):
            m = max_abs(ic_set(config, points, 100, 20))
            np.testing.assert_allclose(m, 1.0, atol=1e-6, err_msg=config)

    def test_burgers_training_waves_are_rescaled_paper_waves(self):
        cfg = ampmix.burgers_cfg(1, 0)
        mixed = ic_set(cfg.ic_train, 60, 500, cfg.seed_train)
        base = ic_set(ampmix.BURGERS_IC, 60, 500, cfg.seed_train)
        amp = max_abs(mixed)
        self.assertTrue(np.all(amp >= ampmix.AMP_LO - 1e-6) and np.all(amp <= ampmix.AMP_HI + 1e-6))
        # same shape as the paper's wave drawn with the same key, only the size differs
        np.testing.assert_allclose(mixed / amp[:, None, None], base, atol=2e-6)
        self.assertEqual(mixed.shape, (500, 1, 60))

    def test_amplitudes_are_spread_uniformly_over_the_range(self):
        for config, points, n in (("indamp;1;0.5;1.5", 100, 300), (ampmix.burgers_cfg(1, 0).ic_train, 60, 500)):
            amp = np.sort(max_abs(ic_set(config, points, n, 10)))
            uniform = ampmix.AMP_LO + (ampmix.AMP_HI - ampmix.AMP_LO) * (np.arange(n) + 0.5) / n
            ks = np.max(np.abs(amp - uniform)) / (ampmix.AMP_HI - ampmix.AMP_LO)
            self.assertLess(ks, 1.95 / np.sqrt(n), config)  # Kolmogorov-Smirnov, 0.1% level
            self.assertLess(amp[0], 0.53)
            self.assertGreater(amp[-1], 1.47)
            self.assertGreater(len(np.unique(np.round(amp, 5))), 0.95 * n)

    def test_generator_is_deterministic_and_seed_dependent(self):
        config = ampmix.burgers_cfg(1, 0).ic_train
        np.testing.assert_array_equal(ic_set(config, 60, 20, 10), ic_set(config, 60, 20, 10))
        self.assertFalse(np.allclose(ic_set(config, 60, 20, 10), ic_set(config, 60, 20, 20)))

    def test_degenerate_and_invalid_ranges(self):
        np.testing.assert_allclose(max_abs(ic_set("ampmix;0.7;0.7;ind;1;True", 100, 20, 1)), 0.7, atol=1e-6)
        with self.assertRaises(ValueError):
            emusup.make_ic_set("ampmix;1.5;0.5;ind;1;True", 100, 2, jax.random.key(0))


# ----------------------------------------------------------------------------------------------------
class TestConfigurations(unittest.TestCase):
    def test_default_configuration_hash_is_unchanged(self):
        self.assertEqual(emusup.Config().name(), "adv-0.9_fd-0.0-1_Conv_sup_N1_H1_s0-10-20-30_6278b9de07")

    def test_advection_names_equal_the_october_names(self):
        for (arch, setting, N), name in OCTOBER_NAMES.items():
            self.assertEqual(ampmix.make_cfg(arch, setting, N, 0).name(), name)

    @unittest.skipUnless(HAVE_OCTOBER, "October archive not available")
    def test_october_archive_holds_identical_configurations(self):
        checked = 0
        for seed in (0, 1, 2):
            for arch, Ns in (("FNO", (1, 2, 5)), ("Conv", (1,))):
                for N in Ns:
                    for setting in ampmix.ADVECTION_SETTINGS:
                        cfg = ampmix.make_cfg(arch, setting, N, seed)
                        path = os.path.join(OCT_RUNS, cfg.name(), "summary.json")
                        self.assertTrue(os.path.exists(path), cfg.name())
                        stored = emusup.config_from_summary(path)
                        a, b = cfg.to_json(), stored.to_json()
                        a.pop("tag"), b.pop("tag")
                        self.assertEqual(a, b)
                        checked += 1
        self.assertEqual(checked, 24)

    def test_every_run_has_its_own_name(self):
        cells = ampmix.all_cells(range(10))
        names = [ampmix.make_cfg(**c).name() for c in cells]
        self.assertEqual(len(cells), 10 * 15)
        self.assertEqual(len(set(names)), len(names))

    def test_cells_cover_the_whole_grid_once(self):
        cells = ampmix.all_cells(range(2))
        keys = {(c["arch"], c["setting"], c["N"], c["seed"]) for c in cells}
        self.assertEqual(len(keys), len(cells))
        expected = {(a, s, N, seed) for a in ampmix.ADVECTION_ARCHS for s in ampmix.ADVECTION_SETTINGS
                    for N in ampmix.UNROLL_STEPS for seed in (0, 1)}
        expected |= {("UNet", "burgers", N, seed) for N in ampmix.UNROLL_STEPS for seed in (0, 1)}
        self.assertEqual(keys, expected)

    def test_training_is_amplitude_mixed_and_testing_starts_from_unit_waves(self):
        for c in ampmix.all_cells(range(1)):
            cfg = ampmix.make_cfg(**c)
            self.assertIn(cfg.ic_train.split(";")[0], ("indamp", "ampmix"))
            self.assertIn("0.5", cfg.ic_train)
            self.assertIn("1.5", cfg.ic_train)
            self.assertIn(cfg.ic_test, ("ind;1;True", ampmix.BURGERS_IC))
            self.assertEqual(cfg.train_mode, "sup")
            self.assertEqual(cfg.num_unrolled_steps, c["N"])

    def test_only_the_network_seed_changes_between_seeds(self):
        for arch, setting in (("FNO", "explicit_cfl0.9"), ("Conv", "implicit_cfl3.0"), ("UNet", "burgers")):
            a, b = ampmix.make_cfg(arch, setting, 2, 0).to_json(), ampmix.make_cfg(arch, setting, 2, 7).to_json()
            diff = {k for k in a if a[k] != b[k]}
            self.assertEqual(diff, {"seed_init"})
            self.assertEqual((b["seed_init"], b["seed_train"], b["seed_test"], b["seed_shuffle"]), (7, 10, 20, 30))

    def test_burgers_differs_from_the_october_burgers_setting_only_as_intended(self):
        for N in ampmix.UNROLL_STEPS:
            new = ampmix.burgers_cfg(N, 1).to_json()
            old = run_sweep.burgers_cfg("FNO", "sup", N, (1, 10, 20, 30)).to_json()
            diff = {k for k in new if new[k] != old[k]}
            self.assertEqual(diff, {"network", "ic_train", "num_samples_test", "temporal_horizon_test",
                                    "temporal_horizon_train", "tag"})
            self.assertEqual(new["network"], "UNet;12;2;relu")
            self.assertEqual(new["temporal_horizon_train"], 20)
            self.assertEqual(new["num_training_steps"], 100_000)
            self.assertEqual(new["ic_test"], "fourier;1;False;True")

    def test_advection_horizon_equals_unroll_length_and_burgers_horizon_is_fixed(self):
        for N in ampmix.UNROLL_STEPS:
            self.assertEqual(ampmix.advection_cfg("FNO", "explicit_cfl0.9", N, 0).horizon_train(), N)
            self.assertEqual(ampmix.burgers_cfg(N, 0).horizon_train(), ampmix.BURGERS_TRAIN_HORIZON)


# ----------------------------------------------------------------------------------------------------
class TestTrainingData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = ampmix.burgers_cfg(1, 0)
        cls.cfg = cfg
        cls.teacher = emusup.build_train_simulator(cfg)
        ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
        cls.trj = jax.vmap(ex.rollout(cls.teacher, cfg.horizon_train(), include_init=True))(ic)

    def test_burgers_trajectories_and_window_counts(self):
        self.assertEqual(self.trj.shape, (500, 21, 1, 60))
        self.assertTrue(bool(jnp.all(jnp.isfinite(self.trj))))
        for N, count in ((1, 500 * 20), (2, 500 * 19), (5, 500 * 16)):
            w = emusup.make_windows(self.trj, N + 1)
            self.assertEqual(w.shape, (count, N + 1, 1, 60))

    def test_every_window_is_a_run_of_consecutive_teacher_steps(self):
        rng = np.random.default_rng(0)
        for N in ampmix.UNROLL_STEPS:
            w = emusup.make_windows(self.trj, N + 1)
            pick = rng.choice(w.shape[0], 200, replace=False)
            for k in range(N):
                nxt = jax.vmap(self.teacher)(w[pick, k])
                np.testing.assert_allclose(np.asarray(nxt), np.asarray(w[pick, k + 1]), atol=2e-5)

    def test_one_step_training_inputs_are_all_teacher_states_0_to_19(self):
        w = emusup.make_windows(self.trj, 2)
        inputs = np.asarray(w[:, 0]).reshape(500, 20, 1, 60)
        np.testing.assert_array_equal(inputs, np.asarray(self.trj[:, :20]))

    def test_training_set_contains_steepened_shapes_not_only_sines(self):
        spec = np.abs(np.fft.rfft(np.asarray(self.trj[:, :, 0, :]), axis=-1)) ** 2  # (500, 21, 31)
        higher = spec[..., 2:].sum(-1) / spec[..., 1:].sum(-1)
        self.assertLess(higher[:, 0].max(), 1e-8)  # starting waves: first mode only
        self.assertGreater(np.median(higher[:, 2]), 0.02)
        self.assertGreater(np.median(higher[:, 5:]), 0.05)

    def test_training_amplitudes_cover_the_range_and_never_grow(self):
        amp = np.max(np.abs(np.asarray(self.trj)), axis=(2, 3))  # (500, 21)
        self.assertLess(amp[:, 0].min(), 0.53)
        self.assertGreater(amp[:, 0].max(), 1.47)
        self.assertTrue(np.all(amp[:, 1:] <= amp[:, :-1] + 1e-5))  # maximum principle of the implicit scheme

    def test_advection_windows_start_at_the_starting_wave(self):
        for N in ampmix.UNROLL_STEPS:
            cfg = ampmix.advection_cfg("FNO", "implicit_cfl3.0", N, 0)
            sim = emusup.build_train_simulator(cfg)
            ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
            trj = jax.vmap(ex.rollout(sim, cfg.horizon_train(), include_init=True))(ic)
            w = emusup.make_windows(trj, N + 1)
            self.assertEqual(w.shape, (300, N + 1, 1, 100))
            np.testing.assert_array_equal(np.asarray(w[:, 0]), np.asarray(ic))
            np.testing.assert_allclose(np.asarray(jax.vmap(sim)(w[:, 0])), np.asarray(w[:, 1]), atol=1e-6)


# ----------------------------------------------------------------------------------------------------
class TestAmplitudeSweep(unittest.TestCase):
    def test_frame_layout(self):
        cfg = ampmix.advection_cfg("FNO", "explicit_cfl0.9", 1, 0)
        df = ampmix.amplitude_sweep(cfg, emusup.build_train_simulator(cfg))
        self.assertEqual(list(df.columns), ["amplitude", "time_step", "error_emulator", "error_solver"])
        self.assertEqual(len(df), len(ampmix.AMPS) * 100)
        self.assertEqual(tuple(sorted(df.amplitude.unique())), ampmix.AMPS)
        for _, d in df.groupby("amplitude"):
            self.assertEqual(list(d.time_step), list(range(1, 101)))

    def test_teacher_scores_exactly_one_and_reference_scores_zero(self):
        for cfg in (ampmix.advection_cfg("FNO", "explicit_cfl0.9", 1, 0),
                    ampmix.advection_cfg("FNO", "implicit_cfl3.0", 1, 0), ampmix.burgers_cfg(1, 0)):
            teacher = ampmix.amplitude_sweep(cfg, emusup.build_train_simulator(cfg), horizon=20)
            np.testing.assert_array_equal(teacher.error_emulator.to_numpy(), teacher.error_solver.to_numpy())
            self.assertTrue(np.all(teacher.error_solver > 0))
            reference = ampmix.amplitude_sweep(cfg, emusup.build_test_simulator(cfg), horizon=20)
            self.assertLess(reference.error_emulator.max(), 1e-6 * reference.error_solver.min() + 1e-7)

    def test_linear_teacher_error_scales_with_the_amplitude(self):
        for setting in ampmix.ADVECTION_SETTINGS:
            cfg = ampmix.advection_cfg("FNO", setting, 1, 0)
            df = ampmix.amplitude_sweep(cfg, emusup.build_train_simulator(cfg))
            base = df[df.amplitude == 1.0].error_solver.to_numpy()
            for a in ampmix.AMPS:
                np.testing.assert_allclose(df[df.amplitude == a].error_solver.to_numpy(), a * base, rtol=2e-3)

    def test_amplitude_one_equals_the_standard_evaluation(self):
        for cfg in (ampmix.advection_cfg("Conv", "implicit_cfl3.0", 1, 0), ampmix.burgers_cfg(1, 0)):
            T = 20
            model = emusup.build_network(cfg, jax.random.key(3))  # untrained network: any model will do
            df = ampmix.amplitude_sweep(cfg, model, horizon=T)
            train_sim, test_sim = emusup.build_train_simulator(cfg), emusup.build_test_simulator(cfg)
            metric = apebench.components.metric_dict[cfg.metric_test](cfg.metric_test)
            ic = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
            ref = jax.vmap(ex.rollout(test_sim, T, include_init=False))(ic)
            one = df[df.amplitude == 1.0]
            np.testing.assert_allclose(one.error_solver.to_numpy(),
                                       np.asarray(emusup.rollout_error(train_sim, ic, ref, metric)), rtol=1e-6)
            np.testing.assert_allclose(one.error_emulator.to_numpy(),
                                       np.asarray(emusup.rollout_error(model, ic, ref, metric)), rtol=1e-6)

    def test_burgers_teacher_error_grows_with_amplitude(self):
        cfg = ampmix.burgers_cfg(1, 0)
        df = ampmix.amplitude_sweep(cfg, emusup.build_train_simulator(cfg), horizon=5)
        step1 = df[df.time_step == 1].sort_values("amplitude").error_solver.to_numpy()
        self.assertTrue(np.all(np.isfinite(df[["error_emulator", "error_solver"]].to_numpy())))
        self.assertTrue(np.all(np.diff(step1) > 0), step1)

    def test_a_network_with_an_amplitude_defect_is_exposed_by_the_sweep(self):
        """A model that is exact at amplitude 1 but saturates elsewhere wins only at amplitude 1."""
        cfg = ampmix.advection_cfg("FNO", "implicit_cfl3.0", 1, 0)
        reference = emusup.build_test_simulator(cfg)

        def saturating(u):  # exact step, then the size is pulled towards the size a unit wave would have
            out = reference(u)
            m = jnp.max(jnp.abs(u))
            return out * (0.5 + 0.5 / m)

        df = ampmix.amplitude_sweep(cfg, saturating, horizon=10)
        ratio = (df.error_emulator / df.error_solver).groupby(df.amplitude).mean()
        self.assertLess(ratio[1.0], 1e-3)
        self.assertGreater(ratio[0.5], 1.0)
        self.assertGreater(ratio[1.5], 1.0)


# ----------------------------------------------------------------------------------------------------
class TestBurgersReference(unittest.TestCase):
    def test_reference_is_converged_at_every_test_amplitude(self):
        cfg = ampmix.burgers_cfg(1, 0)
        args = (cfg.num_points, tuple(cfg.linear_difficulties), cfg.convection_difficulty)
        ref100, ref400 = parse_simulator("fd;1.0;100", *args), parse_simulator("fd;1.0;400", *args)
        teacher = emusup.build_train_simulator(cfg)
        ic = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
        T = ampmix.BURGERS_TEST_HORIZON
        for a in (min(ampmix.AMPS), 1.0, max(ampmix.AMPS)):
            x = ic * a
            r100 = jax.vmap(ex.rollout(ref100, T, include_init=True))(x)
            r400 = jax.vmap(ex.rollout(ref400, T, include_init=False))(x)
            tch = jax.vmap(ex.rollout(teacher, T, include_init=True))(x)
            iters = np.asarray(jax.vmap(jax.vmap(ref100.diagnose_picard))(r100[:, :-1]))
            self.assertLess(int(iters.max()), 100, f"Picard iteration not converged at amplitude {a}")
            self.assertLess(float(jnp.max(jnp.abs(r100[:, 1:] - r400))), 1e-6)
            self.assertTrue(bool(jnp.all(jnp.isfinite(r100))) and bool(jnp.all(jnp.isfinite(tch))))
            for trj in (r100, tch):  # neither solver creates new extrema
                m = np.max(np.abs(np.asarray(trj)), axis=(2, 3))
                self.assertTrue(np.all(m[:, 1:] <= m[:, :1] + 1e-5))


# ----------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAVE_OCTOBER, "October archive not available")
class TestOctoberRegression(RunsDirMixin, unittest.TestCase):
    """The new sweep, applied to the networks trained in October, must give October's numbers."""

    def test_sweep_reproduces_the_october_amplitude_table(self):
        self.use_runs_dir(OCT_RUNS)
        october = pd.read_csv(OCT_SWEEP)
        for key in (("FNO", "explicit_cfl0.9", 1), ("FNO", "implicit_cfl3.0", 5),
                    ("Conv", "explicit_cfl0.9", 1), ("Conv", "implicit_cfl3.0", 1)):
            cfg = ampmix.make_cfg(*key, 0)
            rows = october[october.name == cfg.name()].sort_values("amplitude")
            self.assertEqual(len(rows), len(ampmix.AMPS), cfg.name())
            df = ampmix.amplitude_sweep(cfg, emusup.load_model(cfg))
            for t in (1, 10, 50, 100):
                d = df[df.time_step == t].sort_values("amplitude")
                np.testing.assert_allclose((d.error_emulator / d.error_solver).to_numpy(),
                                           rows[f"sup@{t}"].to_numpy(), rtol=2e-4, err_msg=f"{cfg.name()} t={t}")
            d = df[df.time_step == 100].sort_values("amplitude")
            np.testing.assert_allclose(d.error_emulator.to_numpy(), rows["err_emu@100"].to_numpy(), rtol=2e-4)
            np.testing.assert_allclose(d.error_solver.to_numpy(), rows["err_solver@100"].to_numpy(), rtol=2e-4)

    def test_sweep_at_amplitude_one_reproduces_the_october_metrics_file(self):
        self.use_runs_dir(OCT_RUNS)
        for key in (("FNO", "explicit_cfl0.9", 2), ("Conv", "implicit_cfl3.0", 1)):
            cfg = ampmix.make_cfg(*key, 0)
            stored = emusup.load_metrics(cfg).iloc[:100]
            df = ampmix.amplitude_sweep(cfg, emusup.load_model(cfg))
            one = df[df.amplitude == 1.0]
            np.testing.assert_allclose(one.error_emulator.to_numpy(), stored.error_emulator.to_numpy(), rtol=2e-4)
            np.testing.assert_allclose(one.error_solver.to_numpy(), stored.error_solver.to_numpy(), rtol=2e-4)

    @unittest.skipUnless(SLOW, "set AMPMIX_SLOW=1 to retrain an October configuration")
    def test_retraining_reproduces_an_october_run(self):
        cfg = ampmix.make_cfg("FNO", "implicit_cfl3.0", 1, 0)
        out = emusup.run(cfg, verbose=False)
        self.use_runs_dir(OCT_RUNS)
        stored = emusup.load_metrics(cfg)
        dev = np.max(np.abs(out["error_emulator"] / stored.error_emulator.to_numpy() - 1))
        print(f"\n  retrained {cfg.name()}: max relative deviation of the emulator error from October = {dev:.2e}")
        np.testing.assert_allclose(out["error_solver"], stored.error_solver.to_numpy(), rtol=1e-5)
        np.testing.assert_allclose(out["error_emulator"], stored.error_emulator.to_numpy(), rtol=5e-2)


# ----------------------------------------------------------------------------------------------------
class TestEndToEnd(RunsDirMixin, unittest.TestCase):
    """Train, save, sweep and reload a shrunken version of each of the three kinds of run."""

    def shrink(self, cfg):
        return dataclasses.replace(cfg, num_training_steps=60, warmup_steps=10, num_samples_train=48,
                                   num_samples_test=4, temporal_horizon_test=12)

    def test_three_kinds_of_run(self):
        tmp = tempfile.mkdtemp(prefix="ampmix_test_")
        self.use_runs_dir(tmp)
        for key in (("FNO", "explicit_cfl0.9", 2), ("Conv", "implicit_cfl3.0", 1), ("UNet", "burgers", 5)):
            cfg = self.shrink(ampmix.make_cfg(*key, 0))
            self.assertFalse(ampmix.is_complete(cfg))
            df = ampmix.run_cell(cfg, verbose=False)
            d = emusup.run_dir(cfg)
            for f in ("summary.json", "metrics.csv", "model.eqx", "loss.csv.gz", ampmix.SWEEP_FILE):
                self.assertTrue(os.path.exists(os.path.join(d, f)), f"{key}: {f}")
            self.assertFalse(os.path.exists(os.path.join(d, ampmix.SWEEP_FILE + ".tmp")))
            self.assertTrue(ampmix.is_complete(cfg))
            self.assertEqual(len(df), len(ampmix.AMPS) * 12)
            self.assertTrue(np.all(np.isfinite(df[["error_emulator", "error_solver"]].to_numpy())))
            # the sweep at amplitude 1 is the evaluation stored by the training run
            stored = emusup.load_metrics(cfg)
            one = df[df.amplitude == 1.0]
            np.testing.assert_allclose(one.error_emulator.to_numpy(), stored.error_emulator.to_numpy(), rtol=1e-4)
            np.testing.assert_allclose(one.error_solver.to_numpy(), stored.error_solver.to_numpy(), rtol=1e-5)
            # training moved the weights in the right direction
            loss = pd.read_csv(os.path.join(d, "loss.csv.gz")).loss.to_numpy()
            self.assertTrue(np.all(np.isfinite(loss)))
            self.assertLess(loss[-10:].mean(), loss[:10].mean())
            with open(os.path.join(d, "summary.json")) as f:
                self.assertEqual(json.load(f)["config"], cfg.to_json())
            # a second call reuses everything
            stamp = os.path.getmtime(os.path.join(d, ampmix.SWEEP_FILE))
            again = ampmix.run_cell(cfg, verbose=False)
            self.assertEqual(os.path.getmtime(os.path.join(d, ampmix.SWEEP_FILE)), stamp)
            np.testing.assert_allclose(again.to_numpy(), df.to_numpy(), rtol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
