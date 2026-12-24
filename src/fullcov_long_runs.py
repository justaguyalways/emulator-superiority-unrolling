"""
Tables for the longer-trained extra runs of the full-coverage study (fullcov.make_cfg(..., updates=K)).

These runs are not part of the standard grid. They answer one question: when the network is trained long
enough to be a faithful copy of the explicit teacher, where does its error ratio end up?

    source ampmix_local.env && EMUSUP_RUNS_DIR=$FULLCOV_RUNS_DIR $AMPMIX_PYTHON src/fullcov_long_runs.py \
        --arch Dil --setting explicit_cfl0.9 --N 1 --seeds 3 --updates 10

Writes results/fullcov/long_runs_paper_waves.csv, long_runs_by_wave_kind.csv and LONG_RUNS.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "results", "fullcov")
WAVE_KINDS = ((-1.0, 0.01, "pure first mode"), (0.01, 0.5, "mostly first mode"),
              (0.5, 0.99, "mostly higher modes"), (0.99, 2.0, "no first mode"))


def geometric_mean(x) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(x, dtype=float)))))


def even_average(amplitudes, ratios) -> float:
    """Average of the ratio over the amplitude range with every amplitude weighted equally (trapezoid rule);
    the eight test amplitudes are crowded around 1, so their plain average over-weights that region."""
    a, r = np.asarray(amplitudes, float), np.asarray(ratios, float)
    return float(np.sum(np.diff(a) * (r[1:] + r[:-1]) / 2) / (a[-1] - a[0]))


def paper_waves_table(sweep: pd.DataFrame) -> pd.DataFrame:
    sweep = sweep.assign(ratio=sweep.error_emulator / sweep.error_solver)
    last = sweep.time_step.max()
    rows = []
    for a, d in sweep.groupby("amplitude"):
        d = d.sort_values("time_step")
        rows.append({"amplitude": float(a), "ratio_at_step_1": d.ratio.iloc[0], f"ratio_at_step_{last}": d.ratio.iloc[-1],
                     "teacher_error_at_last_step": d.error_solver.iloc[-1]})
    return pd.DataFrame(rows)


def wave_kind_table(error_network, error_teacher, error_imitation, higher_modes) -> pd.DataFrame:
    ratio = error_network[-1] / error_teacher[-1]
    copy = error_imitation[-1] / error_teacher[-1]
    rows = []
    for lo, hi, label in WAVE_KINDS:
        m = (higher_modes > lo) & (higher_modes <= hi)
        if m.sum():
            rows.append({"wave_kind": label, "waves": int(m.sum()), "median_ratio": float(np.median(ratio[m])),
                         "share_won": float(np.mean(ratio[m] < 1)), "share_won_by_5_percent": float(np.mean(ratio[m] < 0.95)),
                         "median_copy_error_over_teacher_error": float(np.median(copy[m]))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="Dil")
    ap.add_argument("--setting", default="explicit_cfl0.9")
    ap.add_argument("--N", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--updates", type=int, default=10)
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    import emusup
    import fullcov

    paper, kinds, lines = [], [], []
    summary_rows = []
    for seed in range(args.seeds):
        for updates in (1, args.updates):
            cfg = fullcov.make_cfg(args.arch, args.setting, args.N, seed, updates)
            d = emusup.run_dir(cfg)
            if not os.path.exists(os.path.join(d, "fullcov_summary.json")):
                continue
            with open(os.path.join(d, "fullcov_summary.json")) as f:
                s = json.load(f)
            t = paper_waves_table(pd.read_csv(os.path.join(d, "paper_sweep.csv")))
            last_col = [c for c in t.columns if c.startswith("ratio_at_step_") and c != "ratio_at_step_1"][0]
            z = np.load(os.path.join(d, "fullcov_eval.npz"))
            k = wave_kind_table(z["error_network"], z["error_teacher"], z["error_imitation"], z["wave_higher_modes"])
            for frame, store in ((t, paper), (k, kinds)):
                store.append(frame.assign(seed=seed, training_updates=cfg.num_training_steps))
            summary_rows.append({
                "seed": seed, "training_updates": cfg.num_training_steps,
                "same_distribution_ratio": s["pooled_ratio"], "copy_error_over_teacher_error": s["imitation_ratio"],
                "paper_waves_geometric": geometric_mean(t[last_col]), "paper_waves_plain": float(t[last_col].mean()),
                "paper_waves_even": even_average(t.amplitude, t[last_col]),
                "amplitudes_below_1": int((t[last_col] < 1).sum()), "amplitudes": len(t),
                "per_amplitude": " ".join(f"{a:g}: {r:.3f}" for a, r in zip(t.amplitude, t[last_col])),
            })
    if not summary_rows:
        print("no such runs found")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    pd.concat(paper).to_csv(os.path.join(OUT_DIR, "long_runs_paper_waves.csv"), index=False)
    pd.concat(kinds).to_csv(os.path.join(OUT_DIR, "long_runs_by_wave_kind.csv"), index=False)
    summary = pd.DataFrame(summary_rows).sort_values(["training_updates", "seed"])
    name = {"Dil": "Dilated ResNet"}.get(args.arch, args.arch)
    lines += [f"# Longer training: {name}, {args.setting}, {args.N} unrolled step(s)", "",
              "Generated by `src/fullcov_long_runs.py`; do not edit by hand.", "",
              "Ratio = network error / teacher error at the last rollout step. Below 1 the network beats its teacher.",
              "\"Paper's waves\" is the paper's own single-wave test set rescaled to eight amplitudes; \"even\" weights "
              "the amplitude range 0.5 to 1.5 uniformly (the eight amplitudes are crowded around 1).", "",
              "| Training updates | Seed | Same-distribution ratio | Copy error / teacher error | Paper's waves: geometric | "
              "plain | even | Amplitudes below 1 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.training_updates:,} | {r.seed} | {r.same_distribution_ratio:.4f} | "
                     f"{r.copy_error_over_teacher_error:.3f} | {r.paper_waves_geometric:.3f} | {r.paper_waves_plain:.3f} | "
                     f"{r.paper_waves_even:.3f} | {r.amplitudes_below_1} of {r.amplitudes} |")
    lines += ["", "## Paper's waves, ratio at each test amplitude", "", "| Training updates | Seed | Ratio by amplitude |",
              "|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r.training_updates:,} | {r.seed} | {r.per_amplitude} |")
    lines += ["", "## Same-distribution test waves, by kind of wave", "",
              "| Training updates | Seed | Kind of wave | Waves | Median ratio | Won | Won by 5% or more | "
              "Copy error / teacher error |", "|---|---|---|---|---|---|---|---|"]
    for _, r in pd.concat(kinds).sort_values(["training_updates", "seed"]).iterrows():
        lines.append(f"| {r.training_updates:,} | {r.seed} | {r.wave_kind} | {r.waves} | {r.median_ratio:.3f} | "
                     f"{100 * r.share_won:.0f}% | {100 * r.share_won_by_5_percent:.0f}% | "
                     f"{r.median_copy_error_over_teacher_error:.3f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT_DIR, "LONG_RUNS.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
