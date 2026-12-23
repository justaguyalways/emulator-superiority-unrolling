"""
Tests for the tables and figures of the amplitude-mixing study (src/ampmix_analyze.py).

    python -m unittest tests.test_ampmix_analyze -v
"""
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC)
import ampmix_analyze as an  # noqa: E402

OCT_SWEEP = os.environ.get("AMPMIX_OCTOBER_SWEEP", "")
AMPS = (0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.5)


def sweep(error_emulator, error_solver, amplitudes=(1.0,)):
    T = len(error_solver)
    return pd.concat([pd.DataFrame({"amplitude": a, "time_step": np.arange(1, T + 1),
                                    "error_emulator": np.asarray(error_emulator, float) * a,
                                    "error_solver": np.asarray(error_solver, float) * a}) for a in amplitudes])


def synthetic(seeds=4, steps=(1, 2, 5)):
    """A per-amplitude table for all three networks with ratios scattered around 1."""
    rng = np.random.default_rng(1)
    rows = []
    for arch, setting in (("FNO", "explicit_cfl0.9"), ("Conv", "explicit_cfl0.9"), ("FNO", "implicit_cfl3.0"),
                          ("Conv", "implicit_cfl3.0"), ("UNet", "burgers")):
        for N in steps:
            for seed in range(seeds):
                for a in AMPS:
                    r = float(np.exp(rng.normal(0, 0.3)))
                    rows.append({"arch": arch, "setting": setting, "N": N, "seed": seed, "amplitude": a,
                                 "ratio_at_100": r, "ratio_sum_10": r, "ratio_sum_20": r})
    return pd.DataFrame(rows)


class TestNumbers(unittest.TestCase):
    def test_geometric_mean(self):
        self.assertAlmostEqual(an.geometric_mean([0.5, 2.0]), 1.0)
        self.assertAlmostEqual(an.geometric_mean([2.0, 8.0]), 4.0)
        self.assertAlmostEqual(an.geometric_mean([3.0]), 3.0)

    def test_headline_per_setting(self):
        self.assertEqual(an.headline("burgers"), "ratio_sum_10")
        self.assertEqual(an.headline("explicit_cfl0.9"), "ratio_at_100")
        self.assertEqual(an.headline("implicit_cfl3.0"), "ratio_at_100")

    def test_ratio_at_a_step_and_ratio_of_summed_errors(self):
        e_s = np.arange(1, 101, dtype=float)       # 1, 2, ..., 100
        e_m = np.where(np.arange(1, 101) <= 10, 0.5, 2.0) * e_s
        s = an.summarise_sweep(sweep(e_m, e_s, amplitudes=(0.5, 1.0)))
        self.assertEqual(len(s), 2)
        for _, row in s.iterrows():
            self.assertAlmostEqual(row.ratio_at_1, 0.5)
            self.assertAlmostEqual(row.ratio_at_10, 0.5)
            self.assertAlmostEqual(row.ratio_at_20, 2.0)
            self.assertAlmostEqual(row.ratio_at_100, 2.0)
            self.assertAlmostEqual(row.ratio_sum_10, 0.5)
            # steps 1-10 at half the teacher error, 11-20 at twice: (0.5*55 + 2*155) / 210
            self.assertAlmostEqual(row.ratio_sum_20, (0.5 * 55 + 2 * 155) / 210)
            self.assertEqual(row.horizon, 100)

    def test_short_sweeps_only_report_the_steps_they_have(self):
        s = an.summarise_sweep(sweep(np.ones(20), np.ones(20)))
        self.assertIn("ratio_sum_20", s.columns)
        self.assertNotIn("ratio_at_50", s.columns)
        self.assertNotIn("ratio_sum_100", s.columns)

    def test_run_and_cell_tables(self):
        rows = []
        # seed 0 wins at 6 of 8 amplitudes, seed 1 loses everywhere
        for seed, ratios in ((0, [0.5] * 6 + [2.0, 4.0]), (1, [1.5] * 8)):
            for a, r in zip(AMPS, ratios):
                rows.append({"arch": "Conv", "setting": "explicit_cfl0.9", "N": 2, "seed": seed, "amplitude": a,
                             "ratio_at_100": r})
        per_amp = pd.DataFrame(rows)
        per_run = an.per_run_table(per_amp)
        r0 = per_run[per_run.seed == 0].iloc[0]
        self.assertAlmostEqual(r0.plain_average, (0.5 * 6 + 2 + 4) / 8)
        self.assertAlmostEqual(r0.geometric_average, (0.5 ** 6 * 8) ** (1 / 8))
        self.assertEqual(r0.amplitudes_won, 6)
        self.assertAlmostEqual(r0.at_amplitude_1, 0.5)
        cell = an.per_cell_table(per_amp, per_run).iloc[0]
        self.assertEqual((cell.seeds, cell.cells, cell.cells_won), (2, 16, 6))
        self.assertAlmostEqual(cell.pooled_plain_average, (0.5 * 6 + 2 + 4 + 1.5 * 8) / 16)
        self.assertEqual(cell.seeds_won_geometric, 1)   # seed 0's geometric average is 0.65
        self.assertEqual(cell.seeds_won_plain, 0)       # its plain average is 1.125
        self.assertAlmostEqual(cell.seed_geometric_max, 1.5)

    @unittest.skipUnless(os.path.isfile(OCT_SWEEP), "October amplitude table not available")
    def test_reproduces_the_october_averages(self):
        oct_ = pd.read_csv(OCT_SWEEP)
        d = oct_[(oct_.ic_train == "indamp;1;0.5;1.5") & (oct_["mode"] == "sup") & (oct_.N == 1)]
        per_amp = pd.DataFrame({"arch": d.arch, "setting": d.gamma_1.map({-0.9: "explicit_cfl0.9", -3.0: "implicit_cfl3.0"}),
                                "N": d.N, "seed": d.seed_init, "amplitude": d.amplitude, "ratio_at_100": d["sup@100"]})
        cells = an.per_cell_table(per_amp, an.per_run_table(per_amp)).set_index(["arch", "setting"])
        conv, fno = cells.loc[("Conv", "explicit_cfl0.9")], cells.loc[("FNO", "explicit_cfl0.9")]
        self.assertEqual((round(conv.pooled_plain_average, 3), round(conv.pooled_geometric_average, 3)), (1.102, 1.002))
        self.assertEqual((conv.cells_won, conv.cells, conv.seeds), (13, 24, 3))
        self.assertEqual((round(fno.pooled_plain_average, 3), round(fno.pooled_geometric_average, 3)), (1.187, 1.073))
        self.assertEqual((fno.cells_won, fno.cells), (11, 24))


class TestOutputs(unittest.TestCase):
    def test_results_text_lists_every_cell(self):
        per_amp = synthetic()
        per_run = an.per_run_table(per_amp)
        text = an.results_markdown(an.per_cell_table(per_amp, per_run), per_run, ["missing_run"], 4)
        for title in an.SETTING_TITLES.values():
            self.assertIn(title, text)
        self.assertEqual(text.count("| ConvNet |"), 6)
        self.assertEqual(text.count("| U-Net |"), 3)
        self.assertIn("Runs complete: 60 of 61", text)

    def test_figures_are_written(self):
        import matplotlib
        matplotlib.use("Agg")
        tmp = tempfile.mkdtemp(prefix="ampmix_fig_")
        old = an.FIG_DIR
        an.FIG_DIR = tmp
        self.addCleanup(setattr, an, "FIG_DIR", old)
        per_amp = synthetic()
        an.figure_unrolling(an.per_run_table(per_amp))
        an.figure_by_amplitude(per_amp)
        rng = np.random.default_rng(2)
        steps = pd.DataFrame([{"arch": "UNet", "setting": "burgers", "N": N, "seed": s, "amplitude": a,
                               "time_step": t, "ratio": float(np.exp(rng.normal(0, 0.05)))}
                              for N in (1, 2, 5) for s in range(3) for a in AMPS for t in range(1, 51)])
        an.figure_burgers_steps(steps)
        for name in ("fig_ampmix_unrolling", "fig_ampmix_by_amplitude", "fig_ampmix_burgers_steps"):
            for ext in ("png", "pdf"):
                path = os.path.join(tmp, f"{name}.{ext}")
                self.assertTrue(os.path.exists(path) and os.path.getsize(path) > 2000, path)

    def test_figures_cope_with_a_partial_set_of_runs(self):
        import matplotlib
        matplotlib.use("Agg")
        tmp = tempfile.mkdtemp(prefix="ampmix_fig_")
        old = an.FIG_DIR
        an.FIG_DIR = tmp
        self.addCleanup(setattr, an, "FIG_DIR", old)
        per_amp = synthetic(seeds=1, steps=(1,))
        per_amp = per_amp[per_amp.arch != "UNet"]
        an.figure_unrolling(an.per_run_table(per_amp))
        an.figure_by_amplitude(per_amp)
        self.assertTrue(os.path.exists(os.path.join(tmp, "fig_ampmix_unrolling.png")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
