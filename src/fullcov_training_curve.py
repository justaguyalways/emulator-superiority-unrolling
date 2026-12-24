"""
The error ratio at intermediate points of training (full-coverage study).

Question: is a ratio above 1 just a sign that the network was not trained enough? To answer it, copies of the
weights are kept during training and every copy is scored like a finished network.

    # 1. train with snapshots (one process per run)
    python src/fullcov.py run --arch Dil --setting explicit_cfl0.9 --N 1 --seed 0 --updates 10 \
        --snapshots 1000,2000,5000,10000,20000,50000,100000
    # 2. score every snapshot of that run
    python src/fullcov_training_curve.py score --arch Dil --setting explicit_cfl0.9 --N 1 --seed 0 --updates 10
    # 3. table and figure from all scored runs
    python src/fullcov_training_curve.py plot --arch Dil --setting explicit_cfl0.9 --N 1 --seeds 3 --updates 1 10

A run with `--updates K` has K times the standard number of training updates and its learning-rate schedule
stretched by K, so a snapshot of the long run at 10,000 updates is not the finished standard run: the two
schedules are drawn as separate lines.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OUT_DIR = os.path.join(PROJ, "results", "fullcov")
FIG_DIR = os.path.join(PROJ, "figures", "fullcov")
SCORES_FILE = "scores.csv"
MEASURES = (("same_distribution_ratio", "Test waves drawn like the training data"),
            ("paper_waves_geometric", "The paper's single waves\n(geometric average over eight amplitudes)"),
            ("copy_error_over_teacher_error", "How far the network is from its teacher\n(distance ÷ teacher's own error)"))


def even_average(amplitudes, ratios) -> float:
    """Average of the ratio over the amplitude range with every amplitude weighted equally (trapezoid rule)."""
    a, r = np.asarray(amplitudes, float), np.asarray(ratios, float)
    order = np.argsort(a)
    a, r = a[order], r[order]
    return float(np.sum(np.diff(a) * (r[1:] + r[:-1]) / 2) / (a[-1] - a[0]))


def snapshot_steps(folder: str):
    """[(update count, file)] of the snapshots in a folder, in training order."""
    files = sorted(glob.glob(os.path.join(folder, "model_*.eqx")))
    return [(int(os.path.basename(f)[len("model_"):-len(".eqx")]), f) for f in files]


def score_snapshots(cfg, folder: str | None = None, verbose: bool = True) -> pd.DataFrame:
    """Score every snapshot of one run exactly like a finished network (fullcov.run_cell's evaluation)."""
    sys.path.insert(0, HERE)
    import jax
    import equinox as eqx
    import emusup
    import ampmix
    import fullcov

    folder = folder or ampmix.snapshot_dir(cfg)
    skeleton = emusup.build_network(cfg, jax.random.key(cfg.seed_init))
    kind, step = fullcov.headline_steps(cfg)
    rows = []
    for updates_done, path in snapshot_steps(folder):
        model = eqx.tree_deserialise_leaves(path, skeleton)
        summary = fullcov.summarise(cfg, fullcov.evaluate_same_distribution(cfg, model))
        sweep = fullcov.paper_family_sweep(cfg, model)
        paper = fullcov.summarise_paper_sweep(cfg, sweep)
        amps, ratios = [], []
        for a, d in sweep.groupby("amplitude"):
            d = d.sort_values("time_step")
            e_m, e_s = d.error_emulator.to_numpy(), d.error_solver.to_numpy()
            amps.append(float(a))
            ratios.append(e_m[step - 1] / e_s[step - 1] if kind == "at" else e_m[:step].sum() / e_s[:step].sum())
        rows.append({
            "name": cfg.name(), "seed": cfg.seed_init, "schedule_updates": cfg.num_training_steps,
            "updates_done": updates_done, "same_distribution_ratio": summary["pooled_ratio"],
            "per_wave_median_ratio": summary["per_wave_median_ratio"], "waves_won": summary["per_wave_share_won"],
            "copy_error_over_teacher_error": summary["imitation_ratio"],
            "paper_waves_geometric": paper["paper_family_geometric_average"],
            "paper_waves_plain": paper["paper_family_plain_average"], "paper_waves_even": even_average(amps, ratios),
            "paper_amplitudes_below_1": paper["paper_family_amplitudes_won"],
            **{f"paper_ratio_at_{a:g}": r for a, r in zip(amps, ratios)},
        })
        if verbose:
            r = rows[-1]
            print(f"[{cfg.name()}] {updates_done:>7d} updates: like-training waves {r['same_distribution_ratio']:.3f}, "
                  f"paper's waves {r['paper_waves_geometric']:.3f}, copy error {r['copy_error_over_teacher_error']:.3f}",
                  flush=True)
    return pd.DataFrame(rows)


def collect(cfgs, folder_of) -> pd.DataFrame:
    frames = [pd.read_csv(os.path.join(folder_of(c), SCORES_FILE)) for c in cfgs
              if os.path.exists(os.path.join(folder_of(c), SCORES_FILE))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Median, minimum and maximum over seeds at every snapshot of every schedule."""
    rows = []
    for (schedule, done), d in scores.groupby(["schedule_updates", "updates_done"]):
        row = {"schedule_updates": schedule, "updates_done": done, "seeds": d.seed.nunique()}
        for col, _ in MEASURES:
            row[f"{col}_median"], row[f"{col}_min"], row[f"{col}_max"] = d[col].median(), d[col].min(), d[col].max()
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame, title: str) -> str:
    lines = [f"# {title}", "", "Generated by `src/fullcov_training_curve.py`; do not edit by hand.", "",
             "Ratio = network error / teacher error (below 1: the network beats its teacher). Each cell is the median "
             "over seeds with [minimum, maximum]. \"Schedule\" is the total number of updates the run was set up for; "
             "the learning rate follows that schedule, so the same update count means different things in the two "
             "schedules.", "",
             "| Schedule | Updates done | Seeds | Waves like the training data | Paper's single waves | "
             "Distance from teacher / teacher's error |", "|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        cells = [f"{r[c + '_median']:.3f} [{r[c + '_min']:.3f}, {r[c + '_max']:.3f}]" for c, _ in MEASURES]
        lines.append(f"| {int(r.schedule_updates):,} | {int(r.updates_done):,} | {int(r.seeds)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def figure(scores: pd.DataFrame, title: str, name: str, base: int | None = None):
    """Top row: the whole range (logarithmic). Bottom row: the same curves close to 1.
    `base` is the paper's number of updates; the horizontal axis is then marked in multiples of it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    sys.path.insert(0, HERE)
    import ampmix_analyze as style

    schedules = sorted(scores.schedule_updates.unique())
    colors = dict(zip(schedules, ("#257de0", "#f47230", "#00b894")))  # categorical slots in fixed order
    last = int(scores.updates_done.max())
    fig, axes = plt.subplots(2, len(MEASURES), figsize=(3.9 * len(MEASURES), 5.8))
    for row in (0, 1):
        for ax, (col, label) in zip(axes[row], MEASURES):
            is_ratio = col != "copy_error_over_teacher_error"
            zoom = row == 1
            style._style(ax, log_y=not (zoom and is_ratio))
            if not is_ratio:
                for line in ax.lines:  # the reference line at 1 belongs to the ratio panels only
                    line.remove()
            for schedule in schedules:
                d = scores[scores.schedule_updates == schedule]
                g = d.groupby("updates_done")[col]
                ax.fill_between(g.min().index, g.min().values, g.max().values, color=colors[schedule], alpha=0.16, lw=0, zorder=2)
                ax.plot(g.median().index, g.median().values, color=colors[schedule], lw=2, zorder=3, solid_capstyle="round")
            values = scores[col].to_numpy()
            values = values[np.isfinite(values) & (values > 0)]
            if zoom and is_ratio:
                ax.set_ylim(0.8, 1.3)
                ax.yaxis.set_major_locator(FixedLocator([0.8, 0.9, 1.0, 1.1, 1.2, 1.3]))
            else:
                lo, hi = values.min() / 1.3, values.max() * 1.3
                if zoom:  # copy error: the part below 1
                    hi = min(hi, 1.0)
                if is_ratio:
                    lo, hi = min(lo, 0.7), max(hi, 1.4)
                ax.set_ylim(lo, hi)
                ticks = [t for t in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000) if lo <= t <= hi]
                ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlim(0, last * 1.02)
            if base:
                ax.xaxis.set_major_locator(FixedLocator([base * k for k in range(1, last // base + 1)]))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v / base))}×"))
            else:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}k"))
            if row == 0:
                ax.set_title(label, fontsize=8.5, color=style.INK, loc="left")
            elif ax is axes[1][len(MEASURES) // 2]:  # one label under the middle panel; three would collide
                ax.set_xlabel(f"Training done, in multiples of the paper's {base:,} updates" if base
                              else "Training updates done", fontsize=8.5, color=style.INK_2)
    axes[0][0].set_ylabel("Network error ÷ teacher error\n(whole range; 1 = same as teacher)", fontsize=8.5, color=style.INK_2)
    axes[1][0].set_ylabel("Network error ÷ teacher error\n(close-up around 1)", fontsize=8.5, color=style.INK_2)
    axes[0][-1].set_ylabel("Distance ÷ teacher's error\n(whole range)", fontsize=8.5, color=style.INK_2)
    axes[1][-1].set_ylabel("Distance ÷ teacher's error\n(part below 1)", fontsize=8.5, color=style.INK_2)
    n = scores.groupby("schedule_updates").seed.nunique()
    handles = [Line2D([], [], color=colors[sch], lw=2,
                      label=f"run set up for {int(sch):,} updates" + (f" ({int(sch) // base}× the paper's)" if base else "")
                            + f": median of {n[sch]} seeds; band: all seeds") for sch in schedules]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), labelcolor=style.INK)
    fig.suptitle(title, fontsize=10, color=style.INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.035 + 0.025 * len(handles), 1, 0.96), w_pad=2.5)
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "plot"):
        p = sub.add_parser(name)
        p.add_argument("--arch", default="Dil")
        p.add_argument("--setting", default="explicit_cfl0.9")
        p.add_argument("--N", type=int, default=1)
        if name == "score":
            p.add_argument("--seed", type=int, required=True)
            p.add_argument("--updates", type=int, default=1)
        else:
            p.add_argument("--seeds", type=int, default=3)
            p.add_argument("--updates", type=int, nargs="+", default=[10])
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    import ampmix
    import fullcov

    if args.cmd == "score":
        cfg = fullcov.make_cfg(args.arch, args.setting, args.N, args.seed, args.updates)
        folder = ampmix.snapshot_dir(cfg)
        scores = score_snapshots(cfg, folder)
        tmp = os.path.join(folder, SCORES_FILE + ".tmp")
        scores.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(folder, SCORES_FILE))
        return
    cfgs = [fullcov.make_cfg(args.arch, args.setting, args.N, seed, u) for seed in range(args.seeds) for u in args.updates]
    scores = collect(cfgs, ampmix.snapshot_dir)
    if scores.empty:
        print("no scored snapshots found")
        return
    net = {"Dil": "Dilated ResNet", "Conv": "ConvNet"}.get(args.arch, args.arch)
    teacher = {"explicit_cfl0.9": "explicit teacher", "implicit_cfl3.0": "implicit teacher", "burgers": "Burgers"}[args.setting]
    title = f"{net}, {teacher}: error ratio during training"
    tag = f"{args.arch}_{args.setting.split('_')[0]}_N{args.N}"
    os.makedirs(OUT_DIR, exist_ok=True)
    scores.to_csv(os.path.join(OUT_DIR, f"training_curve_{tag}.csv"), index=False)
    table = summary_table(scores)
    text = markdown(table, title)
    with open(os.path.join(OUT_DIR, f"TRAINING_CURVE_{tag}.md"), "w") as f:
        f.write(text)
    base = fullcov.make_cfg(args.arch, args.setting, args.N, 0).num_training_steps
    figure(scores, title, f"fig_fullcov_training_curve_{tag}", base=base)
    print(text)


if __name__ == "__main__":
    main()
