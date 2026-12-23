"""
Tests for the coverage report of the full-coverage study and for the Burgers reference solver on its waves
(src/fullcov.py). Small: a few hundred waves, short horizons, no training.

    source ampmix_local.env && $AMPMIX_PYTHON -m unittest tests.test_fullcov_coverage -v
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


class TestCoverage(unittest.TestCase):
    def test_descriptors_of_known_states(self):
        states = np.concatenate([sine(1, 60, 0.8), sine(3, 60, 1.2, mean=0.3), np.full((1, 1, 60), 0.7),
                                 sine(1, 60, 1.0) + sine(4, 60, 1.0)])
        d = fullcov.descriptors(states, kmax=3)
        np.testing.assert_allclose(d["size"], [0.8, 1.5, 0.7, np.abs(states[3]).max()], atol=2e-3)
        np.testing.assert_allclose(d["mean"], [0.0, 0.3, 0.7, 0.0], atol=1e-9)
        np.testing.assert_allclose(d["higher_modes"], [0.0, 1.0, 0.0, 0.5], atol=1e-9)
        np.testing.assert_allclose(d["beyond_kmax"], [0.0, 0.0, 0.0, 0.5], atol=1e-9)

    def test_shares_on_known_sets(self):
        rng = np.random.default_rng(0)
        wide = {"size": rng.uniform(0.5, 1.5, 4000), "mean": rng.uniform(-0.5, 0.5, 4000),
                "higher_modes": rng.uniform(0, 1, 4000), "beyond_kmax": np.zeros(4000)}
        narrow = {k: v[(wide["size"] > 0.9) & (wide["size"] < 1.1)] for k, v in wide.items()}
        same = fullcov.coverage_shares(wide, wide)
        self.assertTrue(all(v == 1.0 for v in same.values()), same)
        low = fullcov.coverage_shares(narrow, wide)
        self.assertAlmostEqual(low["size"], 0.2, delta=0.03)
        self.assertLess(low["size_x_shape"], 0.25)
        self.assertGreater(low["mean"], 0.99)  # the narrow set spans almost the whole range of means
        # a grid cell needs `min_count` training inputs: two lone training states cover nothing
        lone = {k: v[:2] for k, v in wide.items()}
        self.assertEqual(fullcov.coverage_shares(lone, wide)["size_x_shape"], 0.0)
        self.assertGreater(fullcov.coverage_shares(lone, lone, min_count=1)["size_x_shape"], 0.99)

    def test_report_is_high_for_the_regime_and_low_for_a_narrow_training_set(self):
        for setting in ("implicit_cfl3.0", "burgers"):
            cfg = small(fullcov.make_cfg("Dil", setting, 1, 0), num_samples_train=400, num_samples_test=40,
                        temporal_horizon_train=10, temporal_horizon_test=10)
            report = fullcov.coverage_report(cfg)
            self.assertEqual(set(report.test_set), {"same_distribution", "paper_family"})
            self.assertEqual(set(report.rollout), {"teacher", "reference"})
            self.assertEqual(report.attrs["training_inputs"], 400 * 10)
            # test states are inside the training ranges, the edge amplitudes 0.5 and 1.5 included (a handful of
            # states of waves that start at exactly 0.5 decay just below the smallest training state)
            for column in ("size", "mean", "higher_modes", "beyond_kmax"):
                self.assertGreater(report[column].min(), 0.995, f"{setting} {column}\n{report}")
            teacher = report[(report.test_set == "same_distribution") & (report.rollout == "teacher")].iloc[0]
            self.assertGreater(teacher["size_x_shape"], 0.95, f"{setting}\n{report}")
            self.assertGreater(teacher["size_x_mean"], 0.95, f"{setting}\n{report}")
            self.assertGreater(report["size_x_shape"].min(), 0.8, f"{setting}\n{report}")  # this shrunken set is thin
            # the paper's setting: unit single-mode (or unit first-mode) waves, starting waves only
            paper_like = "fullcov;1.0;1.0;1;0.0" if setting != "burgers" else "fullcov;1.0;1.0;1;0.5"
            narrow = dataclasses.replace(cfg, ic_train=paper_like, temporal_horizon_train=1)
            low = fullcov.coverage_report(narrow)
            low_same = low[low.test_set == "same_distribution"]
            self.assertLess(low_same["size_x_shape"].max(), 0.3, f"{setting}\n{low}")
            self.assertLess(low_same["size"].max(), 0.5)


class TestBurgersReference(unittest.TestCase):
    def test_reference_is_converged_on_the_richer_waves_at_the_largest_amplitude(self):
        cfg = fullcov.make_cfg("Dil", "burgers", 1, 0)
        args = (cfg.num_points, tuple(cfg.linear_difficulties), cfg.convection_difficulty)
        ref, ref_more = parse_simulator(cfg.test_simulator, *args), parse_simulator("fd;1.0;400", *args)
        teacher = emusup.build_train_simulator(cfg)
        top = fullcov.wave_config(fullcov.BURGERS_KMAX, fullcov.BURGERS_OFFSET, fullcov.AMP_HI, fullcov.AMP_HI)
        ic = emusup.make_ic_set(top, cfg.num_points, 60, jax.random.key(cfg.seed_test))
        T = cfg.temporal_horizon_test
        trj = jax.vmap(ex.rollout(ref, T, include_init=True))(ic)
        more = jax.vmap(ex.rollout(ref_more, T, include_init=False))(ic)
        cap = int(cfg.test_simulator.split(";")[2])
        iters = np.asarray(jax.vmap(jax.vmap(ref.diagnose_picard))(trj[:, :-1]))
        self.assertLess(int(iters.max()), cap, "Picard iteration reaches its cap")
        self.assertLess(float(jnp.max(jnp.abs(trj[:, 1:] - more))), 1e-6)
        tch = jax.vmap(ex.rollout(teacher, T, include_init=True))(ic)
        for t in (trj, tch):
            self.assertTrue(bool(jnp.all(jnp.isfinite(t))))
            m = np.max(np.abs(np.asarray(t)), axis=(2, 3))
            self.assertTrue(np.all(m[:, 1:] <= m[:, :1] + 1e-5))  # no new extrema


if __name__ == "__main__":
    unittest.main(verbosity=2)
