"""Build presentation-sized figures from archived results; no training required.

Run from the repository root: .venv/bin/python src/plot_presentation.py
The final report and its figures are left untouched.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullLocator

from plot_final_report import midway_runs, UNIT, VARIED

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "reports" / "presentation_figures"
BLUE, ORANGE, TEAL, VIOLET = "#257de0", "#d96b27", "#008b80", "#7252be"
INK, GREY = "#172b46", "#677587"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5eaf0", lw=0.65)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def unrolling(runs):
    fig, ax = plt.subplots(figsize=(5.6, 3.3), layout="constrained")
    data = runs[(runs.arch == "FNO") & (runs["mode"] == "sup")
                & (runs.H == runs.N) & (runs.data == "unit")]
    for teacher, color, marker in (("explicit", BLUE, "o"), ("implicit", ORANGE, "s")):
        g = data[data.teacher == teacher].groupby("N").R100.agg(["median", "min", "max"])
        ax.plot(g.index, g["median"], color=color, marker=marker, label=f"{teacher.capitalize()} teacher")
        ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.13, lw=0)
    ax.axhline(1, color=INK, ls=":", lw=1)
    ax.set(xscale="log", yscale="log", xlim=(0.9, 11), ylim=(0.1, 3),
           xlabel="Training unroll length $N$", ylabel="Forecast error ratio $R_{100}$")
    ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    save(fig, "midway_unrolling.pdf")


def locking(runs):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.0), layout="constrained")
    data = runs[(runs.arch == "FNO") & (runs.teacher == "explicit")
                & (runs["mode"] == "sup") & (runs.H == runs.N)]
    for kind, n, color, label in (("unit", 1, BLUE, "$N=1$, unit data"),
                                 ("unit", 5, VIOLET, "$N=5$, unit data"),
                                 ("varied", 1, TEAL, "$N=1$, varied data")):
        folders = list(data[(data.data == kind) & (data.N == n)].path)
        rolls = [pd.read_csv(f / "mode_rollout.csv") for f in folders]
        amps = np.stack([r.amp_emulator for r in rolls])
        time = rolls[0].time_step
        ls = "--" if kind == "varied" else "-"
        a.plot(time, np.median(amps, axis=0), color=color, ls=ls, label=label)
        a.fill_between(time, amps.min(0), amps.max(0), color=color, alpha=0.12, lw=0)
        gains = [pd.read_csv(f / "symbol_amp.csv").query("k == 1 and amplitude >= 0.9") for f in folders]
        values = np.stack([g.gain for g in gains])
        b.plot(gains[0].amplitude, np.median(values, axis=0), color=color, ls=ls)
        b.fill_between(gains[0].amplitude, values.min(0), values.max(0), color=color, alpha=0.12, lw=0)
    a.plot(time, rolls[0].amp_solver, color=GREY, ls=":", label="Teacher")
    a.axhline(1, color=INK, ls=":", lw=1)
    a.text(99, 1.0005, "Exact", ha="right", va="bottom", fontsize=10)
    a.set(xlim=(0, 100), ylim=(0.972, 1.004), xlabel="Forecast step", ylabel="Wave amplitude")
    a.legend(frameon=False, fontsize=9, loc="lower left")
    b.axhline(1, color=INK, ls=":", lw=1)
    symbol = pd.read_csv(folders[0] / "symbol.csv").query("k == 1").iloc[0]
    b.axhline(symbol.gain_solver, color=GREY, ls="--", lw=1)
    b.set(xlim=(0.9, 1.001), ylim=(0.9965, 1.0185), xlabel="Input amplitude (training: 1)", ylabel="One-step gain")
    b.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3f}"))
    for ax in (a, b):
        style(ax)
    save(fig, "midway_locking.pdf")


def amplitude():
    fig, ax = plt.subplots(figsize=(5.7, 3.4), layout="constrained")
    data = pd.read_csv(RESULTS / "eval_amplitude.csv")
    data = data[(data.arch == "FNO") & (data.gamma_1 == -0.9)
                & (data["mode"] == "sup") & (data.N == 1) & (data.H == 1)]
    for kind, color, label in ((UNIT, BLUE, "Unit-amplitude training"), (VARIED, TEAL, "Varied-amplitude training")):
        g = data[data.ic_train == kind].groupby("amplitude")["sup@100"].agg(["median", "min", "max"])
        ax.plot(g.index, g["median"], color=color, marker="o", label=label)
        ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.13, lw=0)
    ax.axhline(1, color=INK, ls=":", lw=1)
    ax.axvline(1, color=GREY, ls=":", lw=0.8)
    ax.set(yscale="log", ylim=(0.1, 100), xlabel="Test amplitude", ylabel="Step-100 error ratio $s(100)$")
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    style(ax)
    save(fig, "midway_amplitude.pdf")


def burgers_ablation():
    data = pd.read_csv(RESULTS / "burgers_joint" / "results.csv")
    methods = ["P1", "previous_pair", "correction_only", "emulator_only", "joint"]
    labels = ["Teacher", "Frozen pair", "Corrector only", "U-Net only", "Joint"]
    fig, ax = plt.subplots(figsize=(9.0, 3.0), layout="constrained")
    for i, (method, label, color) in enumerate(zip(methods, labels, [GREY, VIOLET, ORANGE, BLUE, TEAL])):
        v = data[data.method == method].rollout20_ratio
        median = v.median()
        ax.barh(i, median, color=color, height=0.56, zorder=2)
        ax.errorbar(median, i, xerr=[[median-v.min()], [v.max()-median]], fmt="none",
                    ecolor=INK, capsize=4, lw=1.3, zorder=3)
        ax.text(max(v.max(), median)+0.026, i, f"{median:.3f}", va="center", fontsize=12, color=INK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.16), xlabel="20-step error / teacher error  (lower is better)")
    ax.axvline(1, color=GREY, ls=":", lw=1)
    style(ax)
    save(fig, "burgers_ablation.pdf")


def cost():
    acc = pd.read_csv(RESULTS / "burgers_cost_accuracy" / "accuracy.csv").set_index("iterations").rollout20_ratio
    scores = pd.read_csv(RESULTS / "burgers_joint" / "results.csv").groupby("method").rollout20_ratio.median()
    times = pd.read_csv(RESULTS / "burgers_cost_accuracy" / "timing_jax0.4.38.csv")
    times = times[times.batch == 1].groupby(["method", "iterations"]).rollout20_ms.median()
    fig, ax = plt.subplots(figsize=(6.7, 3.4), layout="constrained")
    for method, color, marker, label in (("dense_picard", ORANGE, "s", "Dense Picard"),
                                        ("tridiagonal_picard", TEAL, "o", "Tridiagonal Picard")):
        k = times[method].index
        ax.plot(times[method], acc[k], color=color, marker=marker, label=label)
        for n in [1, 13]:
            ax.annotate(str(n), (times[method][n], acc[n]), xytext=(0, 8), textcoords="offset points",
                        ha="center", color=color, fontsize=10)
    ax.scatter(times["joint"][0], scores["joint"], marker="*", s=190, color=BLUE, label="Joint model", zorder=5)
    ax.axhline(scores["joint"], color=GREY, ls=":", lw=1)
    ax.set(xscale="log", yscale="log", ylim=(0.02, 1.6),
           xlabel="Time per 20-step forecast (ms)", ylabel="Error ratio $R_{20}$")
    ax.set_yticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    style(ax)
    save(fig, "burgers_cost.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelsize": 11, "legend.fontsize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": GREY, "ytick.color": GREY,
                         "lines.linewidth": 2, "lines.markersize": 5,
                         "pdf.fonttype": 42})
    runs = midway_runs()
    unrolling(runs)
    locking(runs)
    amplitude()
    burgers_ablation()
    cost()
    print(f"Wrote five presentation figures to {OUT}")
