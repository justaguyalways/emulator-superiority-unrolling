"""Regenerate all figures of reports/final_report.pdf from archived results (no training, no JAX).

    python src/plot_final_report.py

Figure 1  advection_mechanism.pdf   midway cohort, results/runs and results/eval_amplitude.csv
Figure 2  burgers_cost.pdf          results/burgers_joint and results/burgers_cost_accuracy
Figure 3  flow_vorticity_errors.pdf results/turbulence_joint
The script also prints every midway number quoted in the report (advection_numbers).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
RESULTS = ROOT / "results"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00a888", "#6a4ce2"
INK, GREY, GRID = "#191919", "#777777", "#e4e4e4"
UNIT, VARIED = "ind;1;True", "indamp;1;0.5;1.5"


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def style(ax, title):
    ax.set_title(title, loc="left")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# ------------------------------------------------------------------ midway advection cohort
def midway_runs():
    """One row per advection run of the midway cohort; the whole-window ratio R100 comes from metrics.csv."""
    rows = []
    for path in sorted((RESULTS / "runs").glob("adv*/summary.json")):
        c = json.loads(path.read_text())["config"]
        if c["ic_test"] != UNIT or c["ic_train"] not in (UNIT, VARIED):
            continue
        n = c["num_unrolled_steps"]
        h = c["temporal_horizon_train"]
        m = pd.read_csv(path.parent / "metrics.csv")
        first = m[m.time_step <= 100]
        rows.append(dict(arch=c["network"].split(";")[0], teacher="explicit" if c["linear_difficulties"][1] == -0.9
                         else "implicit", mode=c["train_mode"], N=n, H=n if h in (-1, None) else h,
                         data="unit" if c["ic_train"] == UNIT else "varied", seed=c["seed_init"],
                         R100=first.error_emulator.sum() / first.error_solver.sum(),
                         s50=m[m.time_step == 50].superiority.iloc[0],
                         s100=m[m.time_step == 100].superiority.iloc[0], path=path.parent))
    keys = ["arch", "teacher", "mode", "N", "H", "data", "seed"]
    return pd.DataFrame(rows).drop_duplicates(keys).reset_index(drop=True)


def advection_numbers(runs):
    table = runs[runs.H == runs.N].groupby(["arch", "teacher", "data", "mode", "N"])[["R100", "s50", "s100"]].agg(
        ["count", "median", "min", "max"])
    with pd.option_context("display.max_rows", 200, "display.width", 250):
        print(table.round(3).to_string())


def advection(runs):
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 2.85), layout="constrained")
    (a, b), (c, d) = axes
    fno = runs[(runs.arch == "FNO") & (runs["mode"] == "sup") & (runs.H == runs.N)]

    for teacher, color, marker in (("explicit", BLUE, "o"), ("implicit", ORANGE, "s")):
        for data, ls, face in (("unit", "-", color), ("varied", "--", "white")):
            g = fno[(fno.teacher == teacher) & (fno.data == data)].groupby("N").R100.agg(["median", "min", "max"])
            a.plot(g.index, g["median"], ls=ls, marker=marker, color=color, mfc=face)
            a.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.12, lw=0)
    a.axhline(1, color=INK, lw=0.8, ls=(0, (1, 1.5)))
    a.set(xscale="log", yscale="log", xlim=(0.9, 11), ylim=(0.1, 3), xlabel="Unroll length $N$ in training",
          ylabel="Error ratio $R_{100}$")
    a.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    a.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    a.xaxis.set_minor_locator(NullLocator()), a.yaxis.set_minor_locator(NullLocator())
    for text, xy, color in (("implicit teacher", (1.0, 1.75), ORANGE), ("explicit teacher", (1.0, 0.185), BLUE)):
        a.plot(xy[0]*1.02, xy[1]*1.03, marker="s" if color == ORANGE else "o", color=color)
        a.annotate(text, xy, xytext=(8, 0), textcoords="offset points", fontsize=7, va="center")
    style(a, "(a) Unrolled training")

    exp = fno[fno.teacher == "explicit"]
    series = [("unit", 1, BLUE, "o", "-", BLUE, "unit data, $N=1$"),
              ("unit", 5, VIOLET, "^", "-", VIOLET, "unit data, $N=5$"),
              ("varied", 1, AQUA, "D", "--", "white", "varied data, $N=1$")]
    for k, (data, n, color, marker, ls, face, label) in enumerate(series):
        folders = list(exp[(exp.data == data) & (exp.N == n)].path)
        rolls = np.stack([pd.read_csv(f / "mode_rollout.csv").amp_emulator for f in folders])
        gains = [pd.read_csv(f / "symbol_amp.csv").query("k == 1 and amplitude >= 0.9") for f in folders]
        amps, gains = gains[0].amplitude.to_numpy(), np.stack([g.gain for g in gains])
        roll = pd.read_csv(folders[0] / "mode_rollout.csv")
        b.plot(roll.time_step, np.median(rolls, 0), color=color, ls=ls, marker=marker, mfc=face,
               markevery=(10 + 3*k, 20), label=label)
        b.fill_between(roll.time_step, rolls.min(0), rolls.max(0), color=color, alpha=0.12, lw=0)
        c.plot(amps, np.median(gains, 0), color=color, ls=ls, marker=marker, mfc=face, label=label)
        c.fill_between(amps, gains.min(0), gains.max(0), color=color, alpha=0.12, lw=0)
        folder = folders[0]
    b.plot(roll.time_step, roll.amp_solver, color=GREY, ls=":", lw=1.6)
    b.axhline(1, color=INK, lw=0.8, ls=(0, (1, 1.5)))
    b.annotate("exact", (99, 1), xytext=(0, 1.5), textcoords="offset points", ha="right", va="bottom", fontsize=7)
    b.annotate("teacher", (62, 0.9885), xytext=(2, 1), textcoords="offset points", ha="left", va="bottom", fontsize=7,
               color=GREY)
    b.set(xlabel="Forecast step", ylabel="Wave amplitude", xlim=(0, 100), ylim=(0.972, 1.0035))
    b.legend(loc="lower left", frameon=False, handlelength=1.8, labelspacing=0.3)
    style(b, "(b) Amplitude during the forecast")

    symbol = pd.read_csv(folder / "symbol.csv").query("k == 1").iloc[0]
    c.axhline(symbol.gain_solver, color=GREY, ls=":", lw=1.4)
    c.axhline(1, color=INK, lw=0.8, ls=(0, (1, 1.5)))
    c.set(xlabel="Input amplitude (training: 1)", ylabel="One-step gain", xlim=(0.897, 1.002), ylim=(0.9965, 1.0185))
    c.set_yticks([1.0, 1.005, 1.01, 1.015])
    c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    c.annotate("teacher", (0.957, symbol.gain_solver), xytext=(0, -2.5), textcoords="offset points", va="top",
               fontsize=7, color=GREY)
    style(c, "(c) Response to unseen amplitudes")

    test = pd.read_csv(RESULTS / "eval_amplitude.csv")
    test = test[(test.arch == "FNO") & (test.gamma_1 == -0.9) & (test["mode"] == "sup") & (test.N == 1) & (test.H == 1)]
    for data, color, marker, ls, face in ((UNIT, BLUE, "o", "-", BLUE), (VARIED, AQUA, "D", "--", "white")):
        g = test[test.ic_train == data].groupby("amplitude")["sup@100"].agg(["median", "min", "max"])
        d.plot(g.index, g["median"], color=color, marker=marker, ls=ls, mfc=face)
        d.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.12, lw=0)
    d.axhline(1, color=INK, lw=0.8, ls=(0, (1, 1.5)))
    d.set(yscale="log", ylim=(0.1, 100), xlabel="Test amplitude (training: 1)", ylabel="Error ratio at step 100")
    d.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    d.yaxis.set_minor_locator(NullLocator())
    style(d, "(d) Sensitivity to the test amplitude")
    save(fig, "advection_mechanism.pdf")


# ------------------------------------------------------------------ Burgers: accuracy against cost
def burgers():
    acc = pd.read_csv(RESULTS / "burgers_cost_accuracy" / "accuracy.csv").set_index("iterations").rollout20_ratio
    scores = pd.read_csv(RESULTS / "burgers_joint" / "results.csv").groupby("method").rollout20_ratio.median()
    times = pd.read_csv(RESULTS / "burgers_cost_accuracy" / "timing_jax0.4.38.csv")
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.65), layout="constrained", sharey=True)
    for ax, size, title in zip(axes, (1, 64), ("(a) One wave at a time", "(b) Batch of 64 waves")):
        t = times[times.batch == size].groupby(["method", "iterations"]).rollout20_ms.median()
        for method, color, marker, label in (("dense_picard", ORANGE, "s", "Picard, dense solve (as in the teacher)"),
                                             ("tridiagonal_picard", AQUA, "o", "Picard, tridiagonal solve")):
            k = t[method].index
            ax.plot(t[method], acc[k], color=color, marker=marker, label=label)
            for i in (1, 13):
                ax.annotate(f"{i}", (t[method][i], acc[i]), xytext=(5, 1) if i == 1 else (-5, -1), fontsize=7,
                            textcoords="offset points", ha="left" if i == 1 else "right", va="center", color=INK)
        for method, marker, label in (("correction_only", "v", "corrector only"), ("emulator_only", "^", "U-Net only"),
                                      ("joint", "*", "joint")):
            ax.plot(t[method][0], scores[method], color=BLUE, marker=marker, ls="none", ms=8 if marker == "*" else 5,
                    label=label)
        ax.axhline(scores["joint"], color=GREY, lw=0.7, ls=":")
        ax.set(xscale="log", yscale="log", ylim=(0.02, 1.7), xlabel="Time per 20-step forecast (ms)")
        ax.set_yticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        style(ax, title)
    axes[0].set_ylabel("Error ratio $R_{20}$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.4)
    save(fig, "burgers_cost.pdf")


# ------------------------------------------------------------------ 2D vorticity
def flow():
    path = RESULTS / "turbulence_joint"
    # Fixed example: first held-out flow, last primary step, first model seed.
    start = (0, 19, 0)
    with np.load(path / "test" / "reference.npz") as data:
        truth = data["resolved"][start]
    with np.load(path / "test" / "coarse.npz") as data:
        teacher = data["teacher"][start]
    fields = []
    for folder in ("eval_joint_seed0", "eval_space48_seed-1"):
        with np.load(path / folder / "predictions.npz") as data:
            fields.append(data["primary"][start])
    errors = [prediction - truth for prediction in (teacher, *fields)]
    magnitude = max(np.abs(error).max() for error in errors)
    fig = plt.figure(figsize=(5.5, 1.42), layout="constrained")
    grid = fig.add_gridspec(1, 7, width_ratios=[1, 0.05, 0.08, 1, 1, 1, 0.05])
    titles = ["Reference", "Teacher error", "Joint model error", r"$48^2$ solver error"]
    for i, (field, title) in enumerate(zip([truth, *errors], titles)):
        ax = fig.add_subplot(grid[0, (0, 3, 4, 5)[i]])
        scale = magnitude if i else np.abs(truth).max()
        im = ax.imshow(field.T, cmap="RdBu_r", norm=Normalize(-scale, scale), interpolation="nearest", origin="lower",
                       extent=(0, 2*np.pi, 0, 2*np.pi))
        ax.set_title(title)
        ax.set(xticks=[], yticks=[])
        if i in (0, 3):
            bar = fig.colorbar(im, cax=fig.add_subplot(grid[0, 1 if i == 0 else 6]), ticks=[-scale, 0, scale])
            bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.0f}"))
    save(fig, "flow_vorticity_errors.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "lines.linewidth": 1.4,
                         "lines.markersize": 3.6, "axes.linewidth": 0.7, "axes.edgecolor": "#555555",
                         "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})
    runs = midway_runs()
    advection_numbers(runs)
    advection(runs)
    burgers()
    flow()
