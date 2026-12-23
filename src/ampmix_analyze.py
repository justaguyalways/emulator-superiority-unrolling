"""
Tables and figures of the amplitude-mixing study, from whichever runs are complete.

    python src/ampmix_analyze.py --seeds 5

Reads <runs>/<name>/amp_sweep.csv and writes

    results/ampmix/per_run_amplitude.csv   one row per run and test amplitude
    results/ampmix/per_run.csv             one row per run (averages over the test amplitudes)
    results/ampmix/per_cell.csv            one row per network, setting and unroll length (across seeds)
    results/ampmix/RESULTS.md              the same numbers as tables
    figures/ampmix/*.png, *.pdf

The ratio is always  network error / teacher error  (below 1: the network beats the solver it was trained
on). The headline ratio of a run at one test amplitude is

    advection : the ratio at rollout step 100 (the measure of the October amplitude table)
    Burgers   : the ratio of the errors summed over the first 10 rollout steps (the paper's window)

and a run's score is the average of its headline ratio over the test amplitudes, reported as a plain
average and as a geometric average.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OUT_DIR = os.path.join(PROJ, "results", "ampmix")
FIG_DIR = os.path.join(PROJ, "figures", "ampmix")

SETTING_TITLES = {"explicit_cfl0.9": "Advection, explicit teacher", "implicit_cfl3.0": "Advection, implicit teacher",
                  "burgers": "Burgers, one-iteration teacher"}
ARCH_NAMES = {"FNO": "FNO", "Conv": "ConvNet", "UNet": "U-Net"}
POINT_STEPS = (1, 2, 3, 5, 10, 20, 50, 100)
CLEAR_WIN = 0.95  # a seed "clearly wins" if its average ratio is below this (at least 5% better than the teacher)
SUM_STEPS = (10, 20, 50, 100)


def headline(setting: str) -> str:
    return "ratio_sum_10" if setting == "burgers" else "ratio_at_100"


def headline_text(setting: str) -> str:
    return "errors summed over rollout steps 1 to 10" if setting == "burgers" else "error at rollout step 100"


# ----------------------------------------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------------------------------------
def geometric_mean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(x))))


def summarise_sweep(sweep: pd.DataFrame) -> pd.DataFrame:
    """One row per test amplitude: the ratio at single rollout steps and the ratio of summed errors."""
    rows = []
    for a, d in sweep.groupby("amplitude"):
        d = d.sort_values("time_step")
        e_m, e_s = d.error_emulator.to_numpy(), d.error_solver.to_numpy()
        row = {"amplitude": float(a), "horizon": len(d)}
        for t in POINT_STEPS:
            if t <= len(d):
                row[f"ratio_at_{t}"] = e_m[t - 1] / e_s[t - 1]
        for t in SUM_STEPS:
            if t <= len(d):
                row[f"ratio_sum_{t}"] = e_m[:t].sum() / e_s[:t].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def per_run_table(per_amp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arch, setting, N, seed), d in per_amp.groupby(["arch", "setting", "N", "seed"], sort=False):
        r = d[headline(setting)].to_numpy()
        one = d[np.isclose(d.amplitude, 1.0)][headline(setting)]
        rows.append({"arch": arch, "setting": setting, "N": N, "seed": seed, "amplitudes": len(r),
                     "plain_average": float(np.mean(r)), "geometric_average": geometric_mean(r),
                     "amplitudes_won": int(np.sum(r < 1)), "smallest": float(r.min()), "largest": float(r.max()),
                     "at_amplitude_1": float(one.iloc[0]) if len(one) else np.nan,
                     "finite": bool(np.all(np.isfinite(r)))})
    return pd.DataFrame(rows)


def per_cell_table(per_amp: pd.DataFrame, per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arch, setting, N), runs in per_run.groupby(["arch", "setting", "N"], sort=False):
        d = per_amp[(per_amp.arch == arch) & (per_amp.setting == setting) & (per_amp.N == N)]
        r = d[headline(setting)].to_numpy()
        geo, plain = runs.geometric_average.to_numpy(), runs.plain_average.to_numpy()
        rows.append({
            "arch": arch, "setting": setting, "N": N, "seeds": len(runs),
            # all seeds and amplitudes pooled (how the October table was summarised)
            "pooled_plain_average": float(np.mean(r)), "pooled_geometric_average": geometric_mean(r),
            "cells_won": int(np.sum(r < 1)), "cells": len(r),
            # one score per seed, then across seeds
            "seed_geometric_median": float(np.median(geo)), "seed_geometric_min": float(geo.min()),
            "seed_geometric_max": float(geo.max()), "seeds_won_geometric": int(np.sum(geo < 1)),
            "seeds_clearly_won_geometric": int(np.sum(geo < CLEAR_WIN)),
            "seed_plain_median": float(np.median(plain)), "seed_plain_min": float(plain.min()),
            "seed_plain_max": float(plain.max()), "seeds_won_plain": int(np.sum(plain < 1)),
            "at_amplitude_1_median": float(np.median(runs.at_amplitude_1)),
        })
    return pd.DataFrame(rows)


def load(seeds: int):
    """(per-amplitude table, per-step table, list of missing run names)."""
    sys.path.insert(0, HERE)
    import ampmix  # imported here so the numeric functions above can be used without JAX
    import emusup

    frames, steps, missing = [], [], []
    for cell in ampmix.all_cells(range(seeds)):
        cfg = ampmix.make_cfg(**cell)
        if not ampmix.is_complete(cfg):
            missing.append(cfg.name())
            continue
        sweep = pd.read_csv(ampmix.sweep_path(cfg))
        s = summarise_sweep(sweep)
        for k, v in cell.items():
            s.insert(0, k, v)
        s["name"] = cfg.name()
        s["from_october"] = os.path.exists(os.path.join(emusup.run_dir(cfg), "IMPORTED_FROM_OCTOBER.txt"))
        frames.append(s)
        sweep = sweep.assign(ratio=sweep.error_emulator / sweep.error_solver, **cell)
        steps.append(sweep[["arch", "setting", "N", "seed", "amplitude", "time_step", "ratio"]])
    if not frames:
        return pd.DataFrame(), pd.DataFrame(), missing
    cols = ["arch", "setting", "N", "seed", "amplitude"]
    per_amp = pd.concat(frames, ignore_index=True)
    per_amp = per_amp[cols + [c for c in per_amp.columns if c not in cols]]
    return per_amp, pd.concat(steps, ignore_index=True), missing


# ----------------------------------------------------------------------------------------------------
# Tables as text
# ----------------------------------------------------------------------------------------------------
def results_markdown(per_cell: pd.DataFrame, per_run: pd.DataFrame, missing, seeds: int) -> str:
    lines = ["# Amplitude-mixed training and testing, with unrolling", "",
             "Generated by `src/ampmix_analyze.py`; do not edit by hand.", "",
             "Ratio = network error / teacher error. Below 1 the network beats the solver it was trained on. "
             "Every network was trained on waves with amplitudes drawn from 0.5 to 1.5 and tested on eight "
             "amplitudes from 0.5 to 1.5. N is the number of unrolled training steps (N = 1: no unrolling).", "",
             f"Runs complete: {len(per_run)} of {len(per_run) + len(missing)} planned for {seeds} seeds.", ""]
    for setting, title in SETTING_TITLES.items():
        cells = per_cell[per_cell.setting == setting]
        if cells.empty:
            continue
        lines += [f"## {title}", "", f"Headline ratio: {headline_text(setting)}.", "",
                  "| Network | N | Seeds | Plain average | Geometric average | Amplitude cells below 1 | "
                  "Seeds below 1 | Seeds below 0.95 | Per-seed geometric average: median [min, max] |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, c in cells.iterrows():
            lines.append(f"| {ARCH_NAMES[c.arch]} | {c.N} | {c.seeds} | {c.pooled_plain_average:.3f} | "
                         f"{c.pooled_geometric_average:.3f} | {c.cells_won} of {c.cells} | "
                         f"{c.seeds_won_geometric} of {c.seeds} | {c.seeds_clearly_won_geometric} of {c.seeds} | "
                         f"{c.seed_geometric_median:.3f} "
                         f"[{c.seed_geometric_min:.3f}, {c.seed_geometric_max:.3f}] |")
        lines.append("")
    lines += ["Plain and geometric averages pool every seed and test amplitude. \"Seeds below 1\" counts seeds "
              "whose own geometric average over the eight amplitudes is below 1 by any margin; \"below 0.95\" "
              "counts seeds that are at least 5% better than the teacher.", ""]
    if missing:
        lines += [f"Not finished yet: {len(missing)} runs.", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"FNO": "#257de0", "Conv": "#f47230", "UNet": "#00b894"}  # categorical slots 1 to 3, fixed per network
UNROLL_RAMP = {1: "#84b9f3", 2: "#257de0", 5: "#0f4a96"}  # one hue, darker = more unrolled steps


def _style(ax, log_y=True):
    ax.set_facecolor("white")
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.8)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.8, color=AXIS, which="both")
    ax.axhline(1.0, color=INK, lw=1.0, zorder=1.5)


def _ratio_ticks(ax, lo, hi):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    span = hi / lo
    if span > 30:
        ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
    elif span > 6:
        ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10]
    elif span > 2:
        ticks = [0.5, 0.7, 1, 1.4, 2, 3]
    elif span > 1.25:
        ticks = [0.8, 0.9, 1, 1.1, 1.25, 1.5]
    else:
        ticks = [0.9, 0.95, 0.98, 1, 1.02, 1.05, 1.1]
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _limits(values, floor=1.12):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    reach = max(floor, values.max(), 1 / values.min()) if len(values) else floor
    reach = reach ** 1.12
    return 1 / reach, reach


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), bbox_inches="tight", dpi=200, facecolor="white")


def figure_unrolling(per_run: pd.DataFrame):
    """Headline figure: does unrolling change the ratio once amplitudes are mixed?"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    settings = [s for s in SETTING_TITLES if (per_run.setting == s).any()]
    fig, axes = plt.subplots(1, len(settings), figsize=(3.0 * len(settings) + 0.4, 3.1), squeeze=False)
    xs = {1: 0, 2: 1, 5: 2}
    for ax, setting in zip(axes[0], settings):
        d = per_run[per_run.setting == setting]
        _style(ax)
        archs = [a for a in SERIES if (d.arch == a).any()]
        for j, arch in enumerate(archs):
            da = d[d.arch == arch]
            shift = (j - (len(archs) - 1) / 2) * 0.16
            ax.scatter([xs[n] + shift for n in da.N], da.geometric_average, s=14, color=SERIES[arch], alpha=0.45,
                       linewidths=0, zorder=2)
            med = da.groupby("N").geometric_average.median()
            ax.plot([xs[n] + shift for n in med.index], med.values, color=SERIES[arch], lw=2, zorder=3,
                    solid_capstyle="round", marker="o", ms=7.5, mec="white", mew=1.6)
        _ratio_ticks(ax, *_limits(d.geometric_average))
        ax.set_xticks(list(xs.values()), [str(n) for n in xs])
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel("Unrolled training steps", fontsize=8.5, color=INK_2)
        n_seeds = d.groupby(["arch", "N"]).seed.nunique()
        seeds_text = (f"{n_seeds.min()} seed{'s' if n_seeds.min() > 1 else ''}" if n_seeds.min() == n_seeds.max()
                      else f"{n_seeds.min()} to {n_seeds.max()} seeds")
        ax.set_title(f"{SETTING_TITLES[setting]}\n{seeds_text}", fontsize=9, color=INK, loc="left")
    axes[0][0].set_ylabel("Network error ÷ teacher error\n(average over test amplitudes)", fontsize=8.5, color=INK_2)
    axes[0][0].annotate("same as teacher", xy=(2.45, 1.0), xytext=(0, 3), textcoords="offset points", ha="right",
                        va="bottom", fontsize=7.5, color=INK_2)
    handles = [Line2D([], [], color=SERIES[a], lw=2, marker="o", ms=7, mec="white", mew=1.4, label=ARCH_NAMES[a])
               for a in SERIES if (per_run.arch == a).any()]
    handles.append(Line2D([], [], color=INK_2, lw=0, marker="o", ms=4, alpha=0.45, label="one seed"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), labelcolor=INK)
    fig.suptitle("Ratio after amplitude mixing, by number of unrolled training steps",
                 fontsize=10, color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    _save(fig, "fig_ampmix_unrolling")
    plt.close(fig)


def figure_by_amplitude(per_amp: pd.DataFrame):
    """Detail: the ratio at each test amplitude, one line per unroll length."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = [(a, s) for s in SETTING_TITLES for a in SERIES if ((per_amp.arch == a) & (per_amp.setting == s)).any()]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.75 * len(panels) + 0.3, 2.9), squeeze=False)
    for ax, (arch, setting) in zip(axes[0], panels):
        d = per_amp[(per_amp.arch == arch) & (per_amp.setting == setting)]
        col = headline(setting)
        _style(ax)
        for N, color in UNROLL_RAMP.items():
            dn = d[d.N == N]
            if dn.empty:
                continue
            g = dn.groupby("amplitude")[col]
            ax.fill_between(g.min().index, g.min().values, g.max().values, color=color, alpha=0.12, lw=0, zorder=2)
            ax.plot(g.median().index, g.median().values, color=color, lw=2, marker="o", ms=4.5, mec="white",
                    mew=0.7, zorder=3, solid_capstyle="round")
        _ratio_ticks(ax, *_limits(d[col]))
        ax.set_xlim(0.42, 1.58)
        ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5], ["0.5", "0.75", "1", "1.25", "1.5"])
        ax.set_xlabel("Test amplitude", fontsize=8.5, color=INK_2)
        ax.set_title(f"{ARCH_NAMES[arch]}\n{SETTING_TITLES[setting]}", fontsize=8.5, color=INK, loc="left")
    axes[0][0].set_ylabel("Network error ÷ teacher error", fontsize=8.5, color=INK_2)
    handles = [Line2D([], [], color=c, lw=2, marker="o", ms=5.5, mec="white", mew=1.2,
                      label=f"{N} unrolled step{'s' if N > 1 else ''}") for N, c in UNROLL_RAMP.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), labelcolor=INK)
    fig.suptitle("Ratio at each test amplitude (line: median over seeds; band: all seeds)", fontsize=10,
                 color=INK, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    _save(fig, "fig_ampmix_by_amplitude")
    plt.close(fig)


def figure_burgers_steps(steps: pd.DataFrame, horizon: int = 20):
    """Burgers: the ratio at every rollout step, averaged (geometrically) over the test amplitudes."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    d = steps[(steps.setting == "burgers") & (steps.time_step <= horizon)]
    if d.empty:
        return
    per_seed = (d.assign(log_ratio=np.log(d.ratio)).groupby(["N", "seed", "time_step"]).log_ratio.mean()
                .pipe(np.exp).rename("ratio").reset_index())
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    _style(ax)
    for N, color in UNROLL_RAMP.items():
        dn = per_seed[per_seed.N == N]
        if dn.empty:
            continue
        g = dn.groupby("time_step").ratio
        ax.fill_between(g.min().index, g.min().values, g.max().values, color=color, alpha=0.12, lw=0, zorder=2)
        ax.plot(g.median().index, g.median().values, color=color, lw=2, zorder=3, solid_capstyle="round")
    _ratio_ticks(ax, *_limits(per_seed.ratio))
    ax.set_xlim(0.5, horizon + 0.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Rollout step", fontsize=8.5, color=INK_2)
    ax.set_ylabel("Network error ÷ teacher error\n(average over test amplitudes)", fontsize=8.5, color=INK_2)
    n = per_seed.groupby("N").seed.nunique()
    seeds_text = (f"{n.min()} seed{'s' if n.min() > 1 else ''}" if n.min() == n.max()
                  else f"{n.min()} to {n.max()} seeds")
    ax.set_title(f"Burgers U-Net: ratio at each rollout step\n{seeds_text}; line: median, band: all seeds",
                 fontsize=9, color=INK, loc="left")
    handles = [Line2D([], [], color=c, lw=2, label=f"{N} unrolled step{'s' if N > 1 else ''}")
               for N, c in UNROLL_RAMP.items() if (per_seed.N == N).any()]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    _save(fig, "fig_ampmix_burgers_steps")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    per_amp, steps, missing = load(args.seeds)
    if per_amp.empty:
        print("no complete runs yet")
        return
    per_run = per_run_table(per_amp)
    per_cell = per_cell_table(per_amp, per_run)
    os.makedirs(OUT_DIR, exist_ok=True)
    per_amp.to_csv(os.path.join(OUT_DIR, "per_run_amplitude.csv"), index=False)
    per_run.to_csv(os.path.join(OUT_DIR, "per_run.csv"), index=False)
    per_cell.to_csv(os.path.join(OUT_DIR, "per_cell.csv"), index=False)
    text = results_markdown(per_cell, per_run, missing, args.seeds)
    with open(os.path.join(OUT_DIR, "RESULTS.md"), "w") as f:
        f.write(text)
    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["pdf.fonttype"] = 42
        figure_unrolling(per_run)
        figure_by_amplitude(per_amp)
        figure_burgers_steps(steps)
    bad = per_run[~per_run.finite]
    if len(bad):
        print(f"WARNING: {len(bad)} runs have non-finite ratios:\n{bad[['arch', 'setting', 'N', 'seed']]}")
    print(text)


if __name__ == "__main__":
    main()
