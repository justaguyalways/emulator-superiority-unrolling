"""
Tests for the full-coverage starting waves, configurations and training data (src/fullcov.py).
Small: a few hundred waves on 60 or 100 points, no training.

    source ampmix_local.env && $AMPMIX_PYTHON -m unittest tests.test_fullcov_waves -v
"""
import dataclasses
import os
import sys
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import jax  # noqa: E402
import exponax as ex  # noqa: E402
import emusup  # noqa: E402
import ampmix  # noqa: E402
import fullcov  # noqa: E402

AUTHORS = os.environ.get("EMUSUP_AUTHORS_EXP", emusup.AUTHORS_EXP)


def waves(config, points, n, seed):
    return np.asarray(emusup.make_ic_set(config, points, n, jax.random.key(seed)))[:, 0, :]


def mode_energy(u):
    return np.abs(np.fft.rfft(u, axis=-1)) ** 2


def active_modes(u, kmax):
    e = mode_energy(u)
    return e[:, 1:kmax + 1] > 1e-9 * e[:, 1:].sum(-1, keepdims=True)


class TestWaves(unittest.TestCase):
    def test_kmax_1_with_the_papers_offset_is_the_papers_burgers_wave(self):
        a = waves("fullcov;0.5;1.5;1;0.5", 60, 200, 10)
        b = waves("ampmix;0.5;1.5;fourier;1;False;True", 60, 200, 10)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_all_modes_active_is_exponax_multi_mode_wave(self):
        ours = waves("fullcov;1.0;1.0;5;0.0", 100, 600, 3)
        theirs = waves("fourier;5;True;True", 100, 600, 3)
        full = active_modes(ours, 5).all(-1)
        self.assertGreater(full.sum(), 60)
        np.testing.assert_allclose(ours[full], theirs[full], atol=1e-6)
        self.assertFalse(np.allclose(ours[~full][:20], theirs[~full][:20], atol=1e-3))

    def test_kmax_1_without_offset_is_the_single_mode_family(self):
        u = waves("fullcov;0.5;1.5;1;0.0", 100, 300, 10)
        e = mode_energy(u)
        self.assertLess((e[:, 0] / e[:, 1]).max(), 1e-10)          # no mean
        self.assertLess((e[:, 2:].sum(-1) / e[:, 1]).max(), 1e-10)  # nothing but the first mode
        amp = np.abs(u).max(-1)
        self.assertTrue(np.all(amp >= 0.5 - 1e-6) and np.all(amp <= 1.5 + 1e-6))
        # same family as the amplitude-mixing study's training waves: unit sine, any position, times an amplitude
        phase = np.sort(np.angle(np.fft.rfft(u, axis=-1)[:, 1]) % (2 * np.pi)) / (2 * np.pi)
        self.assertLess(np.max(np.abs(phase - (np.arange(300) + 0.5) / 300)), 1.95 / np.sqrt(300))

    def test_amplitudes_are_uniform_on_the_range(self):
        for config, points in ((fullcov.ADVECTION_IC, 100), (fullcov.BURGERS_IC, 60)):
            n = 600
            amp = np.sort(np.abs(waves(config, points, n, 10)).max(-1))
            uniform = fullcov.AMP_LO + (fullcov.AMP_HI - fullcov.AMP_LO) * (np.arange(n) + 0.5) / n
            self.assertLess(np.max(np.abs(amp - uniform)) / (fullcov.AMP_HI - fullcov.AMP_LO), 1.95 / np.sqrt(n), config)
            self.assertLess(amp[0], 0.52)
            self.assertGreater(amp[-1], 1.48)

    def test_every_mode_count_and_every_mode_occurs(self):
        for config, points, kmax in ((fullcov.ADVECTION_IC, 100, fullcov.ADVECTION_KMAX),
                                     (fullcov.BURGERS_IC, 60, fullcov.BURGERS_KMAX),
                                     ("fullcov;0.5;1.5;3;0.5", 60, 3)):
            n = 1500
            u = waves(config, points, n, 10)
            act = active_modes(u, kmax)
            counts = np.bincount(act.sum(-1), minlength=kmax + 1)
            self.assertEqual(counts[0], 0)  # never an empty wave
            for c in counts[1:]:            # 1..kmax active modes, equally likely
                self.assertLessEqual(abs(c - n / kmax), 4.5 * np.sqrt(n / kmax * (1 - 1 / kmax)), counts)
            share = act.mean(0)             # each mode is active in (kmax + 1) / (2 kmax) of the waves
            np.testing.assert_allclose(share, (kmax + 1) / (2 * kmax), atol=0.06)
            single = act[act.sum(-1) == 1]
            self.assertTrue(single.any(0).all(), "a pure single-mode wave of every mode must occur")
            e = mode_energy(u)
            # nothing above kmax (measured against the whole wave: a nearly constant wave has so little
            # non-mean energy that single-precision rounding would otherwise show up)
            self.assertLess((e[:, kmax + 1:].sum(-1) / e.sum(-1)).max(), 1e-12)

    def test_strengths_of_the_active_modes_vary(self):
        u = waves("fullcov;1.0;1.0;5;0.0", 100, 800, 5)
        act = active_modes(u, 5)
        two = u[act.sum(-1) == 2]
        e = np.sort(mode_energy(two)[:, 1:6], axis=-1)[:, -2:]
        ratio = e[:, 0] / e[:, 1]  # weaker / stronger of the two active modes
        self.assertLess(np.quantile(ratio, 0.1), 0.05)
        self.assertGreater(np.quantile(ratio, 0.9), 0.5)

    def test_means(self):
        adv = waves(fullcov.ADVECTION_IC, 100, 300, 10)
        self.assertLess(np.abs(adv.mean(-1)).max(), 1e-6)
        bur = waves(fullcov.BURGERS_IC, 60, 3000, 10)
        rel = bur.mean(-1) / np.abs(bur).max(-1)
        self.assertGreater((rel > 0.2).mean(), 0.1)
        self.assertGreater((rel < -0.2).mean(), 0.1)
        self.assertLess(np.abs(rel).max(), 1.0)
        self.assertLess(abs(np.mean(rel)), 5 * rel.std() / np.sqrt(len(rel)))  # symmetric about zero

    def test_deterministic_seed_dependent_and_validated(self):
        np.testing.assert_array_equal(waves(fullcov.BURGERS_IC, 60, 30, 10), waves(fullcov.BURGERS_IC, 60, 30, 10))
        self.assertFalse(np.allclose(waves(fullcov.BURGERS_IC, 60, 30, 10), waves(fullcov.BURGERS_IC, 60, 30, 20)))
        for bad in ("fullcov;1.5;0.5;3;0.5", "fullcov;0.5;1.5;0;0.5", "fullcov;0.5;1.5;3;-1", "fullcov;0.5;1.5;30;0"):
            with self.assertRaises(ValueError, msg=bad):
                emusup.make_ic_set(bad, 60, 2, jax.random.key(0))
        self.assertEqual(fullcov.ADVECTION_IC, "fullcov;0.5;1.5;5;0.0")
        self.assertEqual(fullcov.BURGERS_IC, "fullcov;0.5;1.5;1;0.5")


class TestConfigurations(unittest.TestCase):
    def test_dilated_resnet_setting_is_the_authors(self):
        self.assertEqual(fullcov.ARCHS["Dil"], "Dil;2;32;2;relu")
        self.assertEqual(fullcov.DEFAULT_ARCHS, ("Dil",))
        notebook = os.path.join(AUTHORS, "advection_experiment_evaluation.ipynb")
        if os.path.exists(notebook):
            with open(notebook) as f:
                self.assertIn("Dil;2;32;2;relu", f.read())
        folder = os.path.join(AUTHORS, "advection_data")
        if os.path.isdir(folder):
            self.assertTrue(any('"network": "Dil;2;32;2;relu"' in name for name in os.listdir(folder)))

    def test_longer_trained_run_differs_only_in_its_training_length(self):
        base = fullcov.make_cfg("Dil", "explicit_cfl0.9", 1, 0)
        long = fullcov.make_cfg("Dil", "explicit_cfl0.9", 1, 0, updates=10)
        a, b = base.to_json(), long.to_json()
        self.assertEqual({k for k in a if a[k] != b[k]}, {"num_training_steps", "warmup_steps", "tag"})
        self.assertEqual((long.num_training_steps, long.warmup_steps), (100_000, 10_000))
        self.assertNotEqual(base.name(), long.name())
        self.assertEqual(fullcov.make_cfg("Dil", "explicit_cfl0.9", 1, 0, updates=1).name(), base.name())
        extra = fullcov.parse_extra("Dil:explicit_cfl0.9:1:0:10")
        self.assertEqual(extra, [{"arch": "Dil", "setting": "explicit_cfl0.9", "N": 1, "seed": 0, "updates": 10}])
        cells = fullcov.all_cells(range(3), extra=extra)
        self.assertEqual(len(cells), 28)
        self.assertEqual(fullcov.make_cfg(**cells[-1]).name(), long.name())
        self.assertEqual(len(fullcov.all_cells(range(3))), 27)  # the standard grid is unchanged

    def test_names_are_unique_and_do_not_collide_with_the_other_study(self):
        cells = fullcov.all_cells(range(10), tuple(fullcov.ARCHS))
        names = [fullcov.make_cfg(**c).name() for c in cells]
        self.assertEqual(len(cells), 10 * len(fullcov.ARCHS) * 3 * 3)
        self.assertEqual(len(set(names)), len(names))
        other = {ampmix.make_cfg(**c).name() for c in ampmix.all_cells(range(10))}
        self.assertEqual(set(names) & other, set())

    def test_the_other_studys_names_are_unchanged(self):
        self.assertEqual(emusup.Config().name(), "adv-0.9_fd-0.0-1_Conv_sup_N1_H1_s0-10-20-30_6278b9de07")
        self.assertEqual(ampmix.make_cfg("FNO", "explicit_cfl0.9", 1, 0).name(),
                         "adv-0.9_fd-0.0-1_FNO_sup_N1_H1_s0-10-20-30_a77abdd217")
        self.assertEqual(ampmix.make_cfg("Conv", "implicit_cfl3.0", 1, 0).name(),
                         "adv-3_fd-1.0-1_Conv_sup_N1_H1_s0-10-20-30_766ad28333")
        self.assertEqual(ampmix.make_cfg("UNet", "burgers", 1, 0).name(),
                         "burg_g20.2_d-8_fd-1.0-1_UNet_sup_N1_H20_s0-10-20-30_03729c59eb")

    def test_default_grid(self):
        cells = fullcov.all_cells(range(2))
        keys = {(c["arch"], c["setting"], c["N"], c["seed"]) for c in cells}
        self.assertEqual(len(keys), len(cells))
        self.assertEqual(keys, {("Dil", s, N, seed) for s in fullcov.SETTINGS for N in (1, 2, 5) for seed in (0, 1)})
        with self.assertRaises(ValueError):
            fullcov.make_cfg("Transformer", "burgers", 1, 0)

    def test_training_and_test_waves_come_from_one_generator_with_different_seeds(self):
        for c in fullcov.all_cells(range(1), tuple(fullcov.ARCHS)):
            cfg = fullcov.make_cfg(**c)
            self.assertEqual(cfg.ic_train, cfg.ic_test)
            self.assertTrue(cfg.ic_train.startswith("fullcov;0.5;1.5;"))
            self.assertNotEqual(cfg.seed_train, cfg.seed_test)
            self.assertEqual(cfg.horizon_train(), cfg.temporal_horizon_test)  # every tested step is trained on
            self.assertEqual(cfg.horizon_train(), 20 if c["setting"] == "burgers" else 100)
            self.assertEqual((cfg.train_mode, cfg.num_unrolled_steps), ("sup", c["N"]))
            self.assertEqual(cfg.num_samples_test, 200)

    def test_only_the_network_seed_changes_between_seeds(self):
        for setting in fullcov.SETTINGS:
            a, b = fullcov.make_cfg("Dil", setting, 2, 0).to_json(), fullcov.make_cfg("Dil", setting, 2, 6).to_json()
            self.assertEqual({k for k in a if a[k] != b[k]}, {"seed_init"})
            self.assertEqual((b["seed_init"], b["seed_train"], b["seed_test"], b["seed_shuffle"]), (6, 10, 20, 30))

    def test_only_the_data_differ_from_the_amplitude_mixing_study(self):
        data_fields = {"ic_train", "ic_test", "num_samples_train", "num_samples_test", "temporal_horizon_train",
                       "temporal_horizon_test", "tag"}
        for N in (1, 2, 5):
            new, old = fullcov.make_cfg("UNet", "burgers", N, 1).to_json(), ampmix.burgers_cfg(N, 1).to_json()
            diff = {k for k in new if new[k] != old[k]}
            self.assertTrue(diff <= data_fields, diff)
            self.assertEqual(new["num_training_steps"], 100_000)
            for setting in ampmix.ADVECTION_SETTINGS:
                new = fullcov.make_cfg("Conv", setting, N, 1).to_json()
                old = ampmix.advection_cfg("Conv", setting, N, 1).to_json()
                self.assertTrue({k for k in new if new[k] != old[k]} <= data_fields)
                self.assertEqual(new["num_training_steps"], 10_000)
        dil, conv = fullcov.make_cfg("Dil", "burgers", 1, 0).to_json(), fullcov.make_cfg("Conv", "burgers", 1, 0).to_json()
        self.assertEqual({k for k in dil if dil[k] != conv[k]}, {"network"})


class TestTrainingData(unittest.TestCase):
    def small(self, cfg, waves_=24):
        return dataclasses.replace(cfg, num_samples_train=waves_)

    def test_windows_are_consecutive_teacher_steps_over_the_whole_tested_horizon(self):
        rng = np.random.default_rng(0)
        for setting in ("implicit_cfl3.0", "burgers"):
            for N in (1, 5):
                cfg = self.small(fullcov.make_cfg("Dil", setting, N, 0))
                H = cfg.horizon_train()
                sim = emusup.build_train_simulator(cfg)
                ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
                trj = jax.vmap(ex.rollout(sim, H, include_init=True))(ic)
                w = emusup.make_windows(trj, N + 1)
                self.assertEqual(w.shape, (24 * (H + 1 - N), N + 1, 1, cfg.num_points))
                pick = rng.choice(w.shape[0], 60, replace=False)
                for k in range(N):
                    np.testing.assert_allclose(np.asarray(jax.vmap(sim)(w[pick, k])), np.asarray(w[pick, k + 1]), atol=3e-5)
                # the windows start from every teacher step 0 .. H - N, so with the later states of a window the
                # network is trained on teacher states 0 .. H - 1, the steps a test rollout of H steps starts from
                starts = np.asarray(w[:, 0]).reshape(24, H + 1 - N, 1, cfg.num_points)
                np.testing.assert_array_equal(starts, np.asarray(trj[:, :H + 1 - N]))

    def test_training_inputs_are_the_teacher_states_before_the_last(self):
        cfg = self.small(fullcov.make_cfg("Dil", "burgers", 1, 0))
        sim = emusup.build_train_simulator(cfg)
        ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
        trj = np.asarray(jax.vmap(ex.rollout(sim, cfg.horizon_train(), include_init=True))(ic))
        inputs = fullcov.training_inputs(cfg)
        self.assertEqual(inputs.shape, (24 * 20, 1, 60))
        np.testing.assert_array_equal(inputs.reshape(24, 20, 1, 60), trj[:, :20])
        visited = fullcov.visited_states(sim, ic, 20)  # a 20-step rollout steps from states 0 .. 19
        np.testing.assert_allclose(visited.reshape(24, 20, 1, 60), trj[:, :20], atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
