"""
Tests for the tables and the figure of the full-coverage study (src/fullcov_analyze.py), on made-up numbers.

    python -m unittest tests.test_fullcov_analyze -v
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import fullcov_analyze as an  # noqa: E402

SETTINGS = ("explicit_cfl0.9", "implicit_cfl3.0", "burgers")


def summary(ratio, paper=1.02, imitation=0.05):
    return {"headline": "x", "test_waves": 200, "pooled_ratio": ratio, "per_wave_median_ratio": ratio + 0.01,
            "per_wave_share_won": 0.4, "per_wave_share_clearly_won": 0.1, "waves_without_teacher_error": 0,
            "imitation_ratio": imitation, "imitation_ratio_step_1": imitation / 2,
            "paper_family_plain_average": paper + 0.05, "paper_family_geometric_average": paper,
            "paper_family_amplitudes_won": 3, "paper_family_amplitudes": 8,
            "network_states_covered_size_x_shape": 0.99, "network_states_covered_size_x_mean": 1.0, "finite": True}


def synthetic(archs=("Dil",), seeds=4):
    rng = np.random.default_rng(0)
    rows = []
    for arch in archs:
        for setting in SETTINGS:
            for N in (1, 2, 5):
                for seed in range(seeds):
                    cell = {"arch": arch, "setting": setting, "N": N, "seed": seed}
                    rows.append(an.run_row(cell, summary(float(np.exp(rng.normal(0, 0.1))),
                                                         float(np.exp(rng.normal(0, 0.1))), float(rng.uniform(0.02, 0.3)))))
    return pd.DataFrame(rows)


class TestTables(unittest.TestCase):
    def test_cell_table_on_known_numbers(self):
        rows = [an.run_row({"arch": "Dil", "setting": "burgers", "N": 2, "seed": s}, summary(r, p, i))
                for s, (r, p, i) in enumerate(((0.90, 1.10, 0.02), (1.00, 1.00, 0.04), (1.20, 0.97, 0.30)))]
        cell = an.per_cell_table(pd.DataFrame(rows)).iloc[0]
        self.assertEqual((cell.arch, cell.setting, cell.N, cell.seeds), ("Dil", "burgers", 2, 3))
        self.assertAlmostEqual(cell.same_distribution_median, 1.00)
        self.assertEqual((cell.same_distribution_min, cell.same_distribution_max), (0.90, 1.20))
        self.assertEqual((cell.seeds_below_1, cell["seeds_below_0.95"]), (1, 1))
        self.assertAlmostEqual(cell.paper_family_geometric_median, 1.00)
        self.assertEqual(cell.paper_family_seeds_below_1, 1)
        self.assertAlmostEqual(cell.imitation_median, 0.04)
        self.assertAlmostEqual(cell.imitation_max, 0.30)
        self.assertAlmostEqual(cell.share_of_waves_won, 0.4)

    def test_missing_summary_fields_become_blank_not_errors(self):
        row = an.run_row({"arch": "Dil", "setting": "burgers", "N": 1, "seed": 0}, {"pooled_ratio": 1.0})
        self.assertEqual(row["pooled_ratio"], 1.0)
        self.assertTrue(np.isnan(row["imitation_ratio"]))

    def test_results_text(self):
        per_run = synthetic()
        text = an.results_markdown(an.per_cell_table(per_run), len(per_run), ["a", "b"], 4)
        for title in an.SETTING_TITLES.values():
            self.assertIn(title, text)
        self.assertEqual(text.count("| Dilated ResNet |"), 9)
        self.assertIn("Runs complete: 36 of 38", text)
        self.assertIn("Imitation ratio", text)


class TestFigure(unittest.TestCase):
    def render(self, per_run):
        import matplotlib
        matplotlib.use("Agg")
        tmp = tempfile.mkdtemp(prefix="fullcov_fig_")
        old = an.FIG_DIR
        an.FIG_DIR = tmp
        self.addCleanup(setattr, an, "FIG_DIR", old)
        an.figure_unrolling(per_run)
        for arch in per_run.arch.unique():
            for ext in ("png", "pdf"):
                path = os.path.join(tmp, f"fig_fullcov_unrolling_{arch}.{ext}")
                self.assertTrue(os.path.exists(path) and os.path.getsize(path) > 2000, path)
        self.assertEqual(len(os.listdir(tmp)), 2 * per_run.arch.nunique())
        return tmp

    def test_one_network(self):
        self.render(synthetic())

    def test_several_networks_and_a_partial_set(self):
        self.render(synthetic(archs=("Dil", "Conv", "FNO", "UNet"), seeds=2))
        partial = synthetic(seeds=1)
        self.render(partial[(partial.setting != "burgers") & (partial.N == 1)])

    def test_names_and_colour(self):
        self.assertEqual(an.ARCH_NAMES["Dil"], "Dilated ResNet")
        self.assertEqual({k: an.ARCH_NAMES[k] for k in an.base.ARCH_NAMES}, an.base.ARCH_NAMES)
        self.assertEqual(an.SINGLE, "#257de0")  # first slot of the palette used by the other study's figures


if __name__ == "__main__":
    unittest.main(verbosity=2)
