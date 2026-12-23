"""
End-to-end test of the full-coverage study with the Dilated ResNet, shrunk to a few dozen updates:
train (checkpointed), save, evaluate, reload.

    source ampmix_local.env && $AMPMIX_PYTHON -m unittest tests.test_fullcov_run -v
"""
import dataclasses
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import emusup  # noqa: E402
import ampmix  # noqa: E402
import fullcov  # noqa: E402


class TestEndToEnd(unittest.TestCase):
    def shrink(self, cfg):
        return dataclasses.replace(cfg, num_training_steps=40, warmup_steps=8, num_samples_train=24,
                                   num_samples_test=6, temporal_horizon_train=6, temporal_horizon_test=6)

    def run_one(self, arch, setting, N):
        tmp = tempfile.mkdtemp(prefix="fullcov_test_")
        old = emusup.RUNS_DIR
        emusup.RUNS_DIR = os.path.join(tmp, "runs")
        self.addCleanup(setattr, emusup, "RUNS_DIR", old)
        cfg = self.shrink(fullcov.make_cfg(arch, setting, N, 0))
        self.assertFalse(fullcov.is_complete(cfg))
        summary = fullcov.run_cell(cfg, verbose=False, chunk=20)
        d = emusup.run_dir(cfg)
        for f in ("summary.json", "metrics.csv", "model.eqx", "loss.csv.gz", fullcov.EVAL_FILE,
                  fullcov.PAPER_SWEEP_FILE, fullcov.SUMMARY_FILE):
            self.assertTrue(os.path.exists(os.path.join(d, f)), f)
        self.assertFalse(os.path.exists(fullcov.summary_path(cfg) + ".tmp"))
        self.assertTrue(fullcov.is_complete(cfg))
        self.assertFalse(os.path.exists(os.path.dirname(ampmix.checkpoint_path(cfg))))  # checkpoint removed
        self.assertIs(emusup.TRAIN_FN, emusup.train_in_one_scan)
        self.assertTrue(summary["finite"])
        self.assertEqual(summary["config"], cfg.to_json())
        self.assertEqual(summary["test_waves"], 6)

        # the pooled same-distribution ratio is the one emusup's own evaluation stored
        stored = emusup.load_metrics(cfg)
        kind, step = fullcov.headline_steps(cfg)
        e_m, e_s = stored.error_emulator.to_numpy(), stored.error_solver.to_numpy()
        expected = e_m[step - 1] / e_s[step - 1] if kind == "at" else e_m[:step].sum() / e_s[:step].sum()
        self.assertAlmostEqual(summary["pooled_ratio"], expected, delta=2e-4 * expected)
        ev = np.load(os.path.join(d, fullcov.EVAL_FILE))
        self.assertEqual(ev["error_network"].shape, (6, 6))
        np.testing.assert_allclose(ev["error_network"].mean(1), e_m, rtol=2e-4)
        np.testing.assert_allclose(ev["error_teacher"].mean(1), e_s, rtol=2e-4)
        self.assertGreater(summary["imitation_ratio"], 0.0)  # forty updates do not make a copy of the teacher

        sweep = pd.read_csv(os.path.join(d, fullcov.PAPER_SWEEP_FILE))
        self.assertEqual(len(sweep), len(ampmix.AMPS) * 6)
        self.assertTrue(np.all(np.isfinite(sweep[["error_emulator", "error_solver"]].to_numpy())))
        loss = pd.read_csv(os.path.join(d, "loss.csv.gz")).loss.to_numpy()
        self.assertEqual(len(loss), 40)
        self.assertTrue(np.all(np.isfinite(loss)))
        self.assertLess(loss[-8:].mean(), loss[:8].mean())
        for key in ("network_states_covered_size_x_shape", "per_wave_median_ratio", "per_wave_share_won",
                    "paper_family_geometric_average", "paper_family_plain_average"):
            self.assertTrue(np.isfinite(summary[key]), key)

        # a second call reuses everything
        stamp = os.path.getmtime(fullcov.summary_path(cfg))
        again = fullcov.run_cell(cfg, verbose=False)
        self.assertEqual(os.path.getmtime(fullcov.summary_path(cfg)), stamp)
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(summary, sort_keys=True))
        return cfg, summary

    def test_dilated_resnet_on_advection(self):
        cfg, _ = self.run_one("Dil", "implicit_cfl3.0", 2)
        self.assertTrue(cfg.name().startswith("adv-3_fd-1.0-1_Dil_sup_N2_H6_"))

    def test_dilated_resnet_on_burgers(self):
        cfg, _ = self.run_one("Dil", "burgers", 1)
        self.assertTrue(cfg.name().startswith("burg_g20.2_d-8_fd-1.0-1_Dil_sup_N1_H6_"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
