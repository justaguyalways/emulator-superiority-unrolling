"""
Tests for the evaluation and the coverage report of the full-coverage study (src/fullcov.py).
Small: a few dozen waves, short horizons, no training.

    source ampmix_local.env && $AMPMIX_PYTHON -m unittest tests.test_fullcov_eval -v
"""
import dataclasses
import os
import sys
import unittest

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import exponax as ex  # noqa: E402
import apebench  # noqa: E402
import emusup  # noqa: E402
import ampmix  # noqa: E402
import fullcov  # noqa: E402
from superape._parser import parse_simulator  # noqa: E402


def small(cfg, **kw):
    base = dict(num_samples_train=40, num_samples_test=12, temporal_horizon_train=8, temporal_horizon_test=8)
    base.update(kw)
    return dataclasses.replace(cfg, **base)


def sine(k, points, amplitude=1.0, mean=0.0):
    x = np.arange(points) / points
    return (mean + amplitude * np.sin(2 * np.pi * k * x))[None, None, :]


class TestEvaluation(unittest.TestCase):
    def test_per_wave_metric_averages_to_the_pooled_metric(self):
        rng = np.random.default_rng(0)
        pred, ref = jnp.asarray(rng.normal(size=(7, 1, 60))), jnp.asarray(rng.normal(size=(7, 1, 60)))
        for name in ("mean_RMSE", "mean_nRMSE"):
            cfg = dataclasses.replace(fullcov.make_cfg("Dil", "burgers", 1, 0), metric_test=name)
            per_wave = np.asarray(fullcov.per_wave_metric(cfg)(pred, ref))
            pooled = float(apebench.components.metric_dict[name](name)(pred, ref))
            self.assertEqual(per_wave.shape, (7,))
            self.assertAlmostEqual(float(per_wave.mean()), pooled, places=5)

    def test_teacher_scores_one_and_copies_itself_perfectly(self):
        for setting in ("explicit_cfl0.9", "implicit_cfl3.0", "burgers"):
            cfg = small(fullcov.make_cfg("Dil", setting, 1, 0))
            ev = fullcov.evaluate_same_distribution(cfg, emusup.build_train_simulator(cfg))
            self.assertEqual(ev["error_network"].shape, (8, 12))
            np.testing.assert_array_equal(ev["error_network"], ev["error_teacher"])
            self.assertLess(float(np.abs(ev["error_imitation"]).max()), 1e-6 * float(ev["error_teacher"].min()) + 1e-9)
            self.assertTrue(np.all(ev["error_teacher"] > 0))
            s = fullcov.summarise(cfg, ev)
            self.assertAlmostEqual(s["pooled_ratio"], 1.0, places=6)
            self.assertAlmostEqual(s["per_wave_median_ratio"], 1.0, places=6)
            self.assertEqual(s["per_wave_share_won"], 0.0)
            self.assertLess(s["imitation_ratio"], 1e-6)

    def test_reference_scores_zero_and_is_as_far_from_the_teacher_as_the_teacher_is_from_it(self):
        for setting in ("implicit_cfl3.0", "burgers"):
            cfg = small(fullcov.make_cfg("Dil", setting, 1, 0))
            ev = fullcov.evaluate_same_distribution(cfg, emusup.build_test_simulator(cfg))
            self.assertLess(ev["error_network"].max(), 1e-6)
            s = fullcov.summarise(cfg, ev)
            self.assertLess(s["pooled_ratio"], 1e-5)
            self.assertEqual(s["per_wave_share_won"], 1.0)
            # |reference - teacher| / |teacher - reference|: both sides are normalised by the same state
            self.assertAlmostEqual(s["imitation_ratio"], 1.0, delta=1e-5)
            np.testing.assert_allclose(ev["error_imitation"], ev["error_teacher"], rtol=1e-5)

    def test_pooled_per_step_errors_equal_the_standard_evaluation(self):
        for setting in ("explicit_cfl0.9", "burgers"):
            cfg = small(fullcov.make_cfg("Dil", setting, 1, 0))
            teacher = emusup.build_train_simulator(cfg)
            model = lambda u, t=teacher: 0.97 * t(u)  # noqa: E731  (a stand-in network that damps too much)
            ev = fullcov.evaluate_same_distribution(cfg, model)
            metric = apebench.components.metric_dict[cfg.metric_test](cfg.metric_test)
            ic = emusup.make_ic_set(cfg.ic_test, cfg.num_points, cfg.num_samples_test, jax.random.key(cfg.seed_test))
            ref = jax.vmap(ex.rollout(emusup.build_test_simulator(cfg), cfg.temporal_horizon_test, include_init=False))(ic)
            np.testing.assert_allclose(ev["error_network"].mean(1), np.asarray(emusup.rollout_error(model, ic, ref, metric)), rtol=1e-5)
            np.testing.assert_allclose(ev["error_teacher"].mean(1), np.asarray(emusup.rollout_error(teacher, ic, ref, metric)), rtol=1e-5)
            self.assertTrue(np.all(ev["error_imitation"] > 0))
            np.testing.assert_allclose(ev["wave_size"], np.abs(np.asarray(ic)).max(axis=(1, 2)), rtol=1e-6)

    def test_summary_numbers_on_known_errors(self):
        adv = small(fullcov.make_cfg("Dil", "explicit_cfl0.9", 1, 0), temporal_horizon_test=100)
        bur = small(fullcov.make_cfg("Dil", "burgers", 1, 0), temporal_horizon_test=20)
        self.assertEqual(fullcov.headline_steps(adv), ("at", 100))
        self.assertEqual(fullcov.headline_steps(bur), ("sum", 10))
        T, S = 20, 4
        e_t = np.ones((T, S))
        e_n = np.ones((T, S))
        e_n[:10, 0] = 0.5   # wave 0 wins clearly over the first 10 steps
        e_n[:10, 1] = 0.98  # wave 1 wins by 2%
        e_n[:10, 2] = 2.0   # wave 2 loses; wave 3 ties
        e_n[10:, :] = 9.0   # steps after the headline window do not count
        s = fullcov.summarise(bur, {"error_network": e_n, "error_teacher": e_t, "error_imitation": 0.1 * e_t})
        self.assertAlmostEqual(s["pooled_ratio"], (0.5 + 0.98 + 2.0 + 1.0) / 4)
        self.assertAlmostEqual(s["per_wave_median_ratio"], 0.99)
        self.assertEqual((s["per_wave_share_won"], s["per_wave_share_clearly_won"]), (0.5, 0.25))
        self.assertAlmostEqual(s["imitation_ratio"], 0.1)
        self.assertEqual(s["waves_without_teacher_error"], 0)
        e_t100, e_n100 = np.ones((100, S)), np.full((100, S), 5.0)
        e_n100[99] = [0.5, 0.5, 0.5, 3.0]  # only step 100 counts for advection
        s = fullcov.summarise(adv, {"error_network": e_n100, "error_teacher": e_t100, "error_imitation": e_t100})
        self.assertAlmostEqual(s["pooled_ratio"], 4.5 / 4)
        self.assertEqual(s["per_wave_share_won"], 0.75)

    def test_paper_family_sweep_uses_the_other_studys_test_waves(self):
        for arch, setting, other in (("Conv", "implicit_cfl3.0", ampmix.advection_cfg("Conv", "implicit_cfl3.0", 1, 0)),
                                     ("UNet", "burgers", ampmix.burgers_cfg(1, 0))):
            cfg = small(fullcov.make_cfg(arch, setting, 1, 0))
            teacher = emusup.build_train_simulator(cfg)
            model = lambda u, t=teacher: 0.97 * t(u)  # noqa: E731
            ours = fullcov.paper_family_sweep(cfg, model)
            theirs = ampmix.amplitude_sweep(other, model, horizon=8)
            self.assertEqual(len(ours), len(ampmix.AMPS) * 8)
            np.testing.assert_allclose(ours.error_solver.to_numpy(), theirs.error_solver.to_numpy(), rtol=1e-6)
            np.testing.assert_allclose(ours.error_emulator.to_numpy(), theirs.error_emulator.to_numpy(), rtol=1e-6)
            s = fullcov.summarise_paper_sweep(cfg, ours)
            self.assertEqual(s["paper_family_amplitudes"], 8)
            self.assertGreater(s["paper_family_plain_average"], 0.0)
            self.assertLessEqual(s["paper_family_geometric_average"], s["paper_family_plain_average"] + 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
