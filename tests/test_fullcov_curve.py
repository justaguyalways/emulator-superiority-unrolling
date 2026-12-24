"""
Tests for weight snapshots during training and the ratio-versus-training-progress scoring
(src/ampmix.py make_checkpointed_train, src/fullcov_training_curve.py).

    python -m unittest tests.test_fullcov_curve -v
"""
import dataclasses
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import jax  # noqa: E402
import equinox as eqx  # noqa: E402
import exponax as ex  # noqa: E402
import emusup  # noqa: E402
import ampmix  # noqa: E402
import fullcov  # noqa: E402
import fullcov_training_curve as curve  # noqa: E402


def weights(model):
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))]


def training_inputs(cfg):
    sim = emusup.build_train_simulator(cfg)
    net = emusup.build_network(cfg, jax.random.key(cfg.seed_init))
    ic = emusup.make_ic_set(cfg.ic_train, cfg.num_points, cfg.num_samples_train, jax.random.key(cfg.seed_train))
    trj = jax.vmap(ex.rollout(sim, cfg.horizon_train(), include_init=True))(ic)
    windows = emusup.make_windows(trj, cfg.num_unrolled_steps + 1)
    idx = emusup.make_batch_indices(windows.shape[0], cfg.num_training_steps, cfg.batch_size, jax.random.key(cfg.seed_shuffle))
    return net, windows, emusup.build_loss_config(cfg), sim, emusup.build_optimizer(cfg), idx


class TestSnapshots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fullcov_curve_")
        self.cfg = dataclasses.replace(ampmix.make_cfg("FNO", "explicit_cfl0.9", 1, 0), num_training_steps=60,
                                       warmup_steps=10, num_samples_train=48)

    def test_snapshots_are_the_weights_at_those_points_of_the_same_training(self):
        inputs = training_inputs(self.cfg)
        folder = os.path.join(self.tmp, "snap")
        train = ampmix.make_checkpointed_train(os.path.join(self.tmp, "ck", "train.eqx"), 20, log=lambda m: None,
                                               snapshots=(20, 60), snapshot_folder=folder)
        final, losses = train(*inputs)
        self.assertEqual([s for s, _ in curve.snapshot_steps(folder)], [20, 60])
        skeleton = emusup.build_network(self.cfg, jax.random.key(0))
        last = eqx.tree_deserialise_leaves(ampmix.snapshot_file(folder, 60), skeleton)
        for a, b in zip(weights(last), weights(final), strict=True):
            np.testing.assert_array_equal(a, b)
        # the snapshot at 20 is what the same schedule gives after its first 20 updates
        net, windows, loss_cfg, sim, opt, idx = inputs
        early, _ = emusup.train_in_one_scan(net, windows, loss_cfg, sim, opt, idx[:20])
        snap = eqx.tree_deserialise_leaves(ampmix.snapshot_file(folder, 20), skeleton)
        for a, b in zip(weights(snap), weights(early), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
        self.assertFalse(np.allclose(weights(snap)[0], weights(last)[0]))
        # snapshots do not change the training itself
        plain, plain_losses = emusup.train_in_one_scan(*inputs)
        np.testing.assert_array_equal(np.asarray(losses), np.asarray(plain_losses))

    def test_snapshot_steps_must_fit_the_pieces(self):
        with self.assertRaises(ValueError):
            ampmix.make_checkpointed_train(os.path.join(self.tmp, "ck", "train.eqx"), 20, snapshots=(30,),
                                           snapshot_folder=self.tmp)
        with self.assertRaises(ValueError):
            ampmix.make_checkpointed_train(os.path.join(self.tmp, "ck", "train.eqx"), 20, snapshots=(20,))

    def test_no_snapshots_by_default(self):
        folder = os.path.join(self.tmp, "none")
        ampmix.make_checkpointed_train(os.path.join(self.tmp, "ck2", "train.eqx"), 20, log=lambda m: None)(
            *training_inputs(self.cfg))
        self.assertFalse(os.path.exists(folder))


class TestScoring(unittest.TestCase):
    def test_even_average(self):
        self.assertAlmostEqual(curve.even_average([0.5, 1.0, 1.5], [1.0, 1.0, 1.0]), 1.0)
        self.assertAlmostEqual(curve.even_average([0.5, 1.5], [0.0, 2.0]), 1.0)
        # crowded points near 1 do not dominate: 0.9 on a narrow interval, 1.3 on a wide one
        a, r = [0.5, 0.95, 1.0, 1.05, 1.5], [1.3, 0.9, 0.9, 0.9, 1.3]
        self.assertAlmostEqual(curve.even_average(a, r), 1.08)  # 0.45 * 1.1 * 2 + 0.05 * 0.9 * 2
        self.assertGreater(curve.even_average(a, r), np.mean(r))
        self.assertAlmostEqual(curve.even_average([1.5, 0.5], [2.0, 0.0]), 1.0)  # order does not matter

    def test_scoring_a_run_with_snapshots(self):
        tmp = tempfile.mkdtemp(prefix="fullcov_curve_run_")
        old = emusup.RUNS_DIR
        emusup.RUNS_DIR = os.path.join(tmp, "runs")
        self.addCleanup(setattr, emusup, "RUNS_DIR", old)
        cfg = dataclasses.replace(fullcov.make_cfg("Dil", "explicit_cfl0.9", 1, 0), num_training_steps=40,
                                  warmup_steps=5, num_samples_train=16, num_samples_test=6,
                                  temporal_horizon_train=6, temporal_horizon_test=6)
        summary = fullcov.run_cell(cfg, verbose=False, chunk=20, snapshots=(20, 40))
        folder = ampmix.snapshot_dir(cfg)
        self.assertTrue(folder.startswith(tmp))
        scores = curve.score_snapshots(cfg, verbose=False)
        self.assertEqual(list(scores.updates_done), [20, 40])
        self.assertTrue(np.all(np.isfinite(scores.select_dtypes("number").to_numpy())))
        # the last snapshot is the finished network, so it scores like the finished run
        self.assertAlmostEqual(scores.same_distribution_ratio.iloc[-1], summary["pooled_ratio"], places=5)
        self.assertAlmostEqual(scores.paper_waves_geometric.iloc[-1], summary["paper_family_geometric_average"], places=5)
        self.assertEqual(scores.schedule_updates.iloc[0], 40)
        self.assertEqual(len([c for c in scores.columns if c.startswith("paper_ratio_at_")]), 8)

    def test_table_and_figure_from_scores(self):
        rng = np.random.default_rng(0)
        rows = []
        for schedule, steps in ((10_000, (1000, 5000, 10_000)), (100_000, (1000, 10_000, 100_000))):
            for seed in range(3):
                for s in steps:
                    rows.append({"seed": seed, "schedule_updates": schedule, "updates_done": s,
                                 "same_distribution_ratio": 1 + 50 / s * 1000 * rng.uniform(0.5, 1.5),
                                 "paper_waves_geometric": 1 + 80 / s * 1000 * rng.uniform(0.5, 1.5),
                                 "copy_error_over_teacher_error": 30 / s * 1000 * rng.uniform(0.5, 1.5)})
        scores = pd.DataFrame(rows)
        table = curve.summary_table(scores)
        self.assertEqual(len(table), 6)
        self.assertTrue(np.all(table.seeds == 3))
        self.assertTrue(np.all(table.same_distribution_ratio_min <= table.same_distribution_ratio_median))
        text = curve.markdown(table, "title")
        self.assertEqual(text.count("| 100,000 |"), 3)
        tmp = tempfile.mkdtemp(prefix="fullcov_curve_fig_")
        old = curve.FIG_DIR
        curve.FIG_DIR = tmp
        self.addCleanup(setattr, curve, "FIG_DIR", old)
        curve.figure(scores, "title", "fig_test")
        curve.figure(scores[scores.schedule_updates == 100_000], "title", "fig_test_base", base=10_000)
        for name in ("fig_test", "fig_test_base"):
            for ext in ("png", "pdf"):
                self.assertGreater(os.path.getsize(os.path.join(tmp, f"{name}.{ext}")), 2000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
