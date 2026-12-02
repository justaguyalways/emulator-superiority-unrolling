"""Figures for the final presentation, drawn from archived results; no training, no JAX.

    python src/plot_talk.py [OUTPUT_FOLDER]      (default: talk_figures/ in this repository)

The slides live in https://github.com/justaguyalways/emulator-superiority-final-presentation ;
pass its figures/ folder as OUTPUT_FOLDER (its Makefile does this with `make figures`).

Every figure uses one colour per role: teacher (cheap solver) orange, network blue, exact answer black,
a better solver green. Labels are written for a general audience. Numbers match reports/final_report.pdf.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, NullLocator

from plot_final_report import midway_runs, UNIT, VARIED

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "talk_figures"
TEACHER, NETWORK, GOOD, MIXED, PURPLE = "#d9661f", "#2563c9", "#178a5b", "#0f9aa8", "#7a4fc4"
INK, GREY, LIGHT = "#1b2a41", "#6b7685", "#e6eaef"


def setup_fonts():
    """Use Fira Sans (the slide font) when TeX Live provides it, otherwise DejaVu Sans."""
    fira = sorted(Path("/usr/local/texlive").glob("*/texmf-dist/fonts/opentype/public/fira"))
    family, fonttype = "DejaVu Sans", 42
    if fira:
        for name in ("FiraSans-Regular.otf", "FiraSans-Medium.otf", "FiraSans-SemiBold.otf"):
            font_manager.fontManager.addfont(str(fira[-1] / name))
        family, fonttype = "Fira Sans", 3  # Type 3 embeds the CFF outlines cleanly
    plt.rcParams.update({
        "font.family": family, "pdf.fonttype": fonttype, "font.size": 9.5, "axes.labelsize": 9.5,
        "axes.titlesize": 10, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY, "axes.linewidth": 0.8,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "lines.linewidth": 2.0, "lines.markersize": 5.5, "mathtext.fontset": "dejavusans"})


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def grid(ax):
    ax.grid(color=LIGHT, lw=0.8)
    ax.set_axisbelow(True)


def win_band(ax, x0, x1, label_x, label_y=0.5, text="network wins"):
    """Shade the region below ratio 1, where the network beats its teacher."""
    ax.axhspan(1e-3, 1, color=NETWORK, alpha=0.06, lw=0, zorder=0)
    ax.axhline(1, color=INK, lw=1.1, ls=(0, (2, 2)), zorder=1)
    ax.text(label_x, label_y, text, color=NETWORK, fontsize=8.5, ha="left", va="center", style="italic")


# ---------------------------------------------------------------- roadmap: the three test problems
def problems():
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 1.12), layout="constrained")
    x = np.linspace(0, 2 * np.pi, 400)
    a = axes[0]
    a.plot(x, np.sin(x), color=INK, lw=2)
    a.plot(x, 0.93 * np.sin(x - 0.9), color=INK, lw=2, ls=(0, (2, 1.5)), alpha=0.55)
    a.annotate("", xy=(2.55, 1.05), xytext=(1.45, 1.05), arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
    a.set_title("1  Moving wave", loc="left", fontweight="semibold")
    with np.load(RESULTS / "burgers_joint" / "evaluation.npz") as data:
        wave = data["truth_rollout"][24, 2]  # a wave three steps in, when its front is steepest
        start = data["initial"][24]
    xi = np.linspace(0, 2 * np.pi, wave.shape[-1], endpoint=False)
    b = axes[1]
    b.plot(xi, start, color=INK, lw=2, alpha=0.55, ls=(0, (2, 1.5)))
    b.plot(xi, wave, color=INK, lw=2)
    b.set_title("2  Steepening wave", loc="left", fontweight="semibold")
    with np.load(RESULTS / "turbulence_joint" / "test" / "reference.npz") as data:
        flow = data["resolved"][0, 19, 0]
    c = axes[2]
    scale = np.abs(flow).max()
    c.imshow(flow.T, cmap="RdBu_r", norm=Normalize(-scale, scale), origin="lower", interpolation="bilinear")
    c.set_title("3  Swirling 2D flow", loc="left", fontweight="semibold")
    c.set_aspect("equal")
    for ax in axes:
        ax.set(xticks=[], yticks=[])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(ax is c)
        if ax is c:
            ax.spines[["top", "right"]].set_visible(True)
    save(fig, "problems.pdf")


# ---------------------------------------------------------------- Q1: advection
def unroll(runs):
    fig, ax = plt.subplots(figsize=(3.15, 1.8), layout="constrained")
    fno = runs[(runs.arch == "FNO") & (runs["mode"] == "sup") & (runs.H == runs.N) & (runs.data == "unit")]
    for teacher, color, marker, name, y in (("explicit", NETWORK, "o", "vs. teacher A", 0.115),
                                           ("implicit", PURPLE, "s", "vs. teacher B", 2.05)):
        g = fno[fno.teacher == teacher].groupby("N").R100.agg(["median", "min", "max"])
        ax.fill_between(g.index, g["min"], g["max"].clip(upper=3), color=color, alpha=0.13, lw=0)
        ax.plot(g.index, g["median"], color=color, marker=marker)
        ax.annotate(name, (10, g["median"].iloc[-1]), xytext=(0, 8), textcoords="offset points", ha="right",
                    color=color, fontsize=8.5, fontweight="semibold")
    for n, v, dx, dy in ((1, 0.362, 0, 7), (5, 0.144, 10, -9)):
        ax.annotate(f"{v:.2f}", (n, v), xytext=(dx, dy), textcoords="offset points", ha="center",
                    color=NETWORK, fontsize=9, fontweight="semibold")
    win_band(ax, 0.9, 11, 0.95, 0.115)
    ax.set(xscale="log", yscale="log", xlim=(0.85, 11.5), ylim=(0.09, 3),
           xlabel="Steps the network is trained to forecast", ylabel="Score")
    ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    ax.set_yticks([0.1, 0.3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.xaxis.set_minor_locator(NullLocator()), ax.yaxis.set_minor_locator(NullLocator())
    grid(ax)
    save(fig, "unroll.pdf")


def explicit_unit_and_varied(runs):
    data = runs[(runs.arch == "FNO") & (runs.teacher == "explicit") & (runs["mode"] == "sup") & (runs.H == runs.N)]
    return {key: list(data[(data.data == key) & (data.N == 1)].path) for key in ("unit", "varied")}


def lock(runs):
    folders = explicit_unit_and_varied(runs)
    fig, ax = plt.subplots(figsize=(2.9, 1.78), layout="constrained")
    roll = pd.read_csv(folders["unit"][0] / "mode_rollout.csv")
    t = np.r_[0, roll.time_step]
    ax.axhline(1, color=INK, lw=2, ls=(0, (2, 2)), label="exact answer (no fading)")
    ax.plot(t, np.r_[1, roll.amp_solver], color=TEACHER, lw=2.6, label="teacher")
    for key, color, ls, label in (("unit", NETWORK, "-", "network, trained on height 1"),
                                  ("varied", MIXED, (0, (5, 2)), "network, trained on mixed heights")):
        amps = np.stack([pd.read_csv(f / "mode_rollout.csv").amp_emulator for f in folders[key]])
        amps = np.c_[np.ones(len(amps)), amps]
        ax.fill_between(t, amps.min(0), amps.max(0), color=color, alpha=0.13, lw=0)
        ax.plot(t, np.median(amps, 0), color=color, ls=ls, label=label)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[1:], ["teacher", "network, trained on height 1", "network, trained on mixed heights"],
              frameon=False, loc="lower left", fontsize=8, handlelength=2.0, borderaxespad=0.15, labelspacing=0.25)
    ax.text(3, 1.0015, "exact answer: no fading", fontsize=8.5, va="bottom", color=INK, fontweight="semibold")
    ax.set(xlim=(0, 101), ylim=(0.9655, 1.0052), xlabel="Forecast step", ylabel="Wave height")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.set_yticks([0.97, 0.98, 0.99, 1.00])
    grid(ax)
    save(fig, "lock.pdf")


def gain(runs):
    folders = explicit_unit_and_varied(runs)
    fig, ax = plt.subplots(figsize=(2.9, 2.2), layout="constrained")
    for key, color, ls, text in (("unit", NETWORK, "-", "trained on height 1"),
                                 ("varied", MIXED, (0, (5, 2)), "trained on mixed heights")):
        g = [pd.read_csv(f / "symbol_amp.csv").query("k == 1 and amplitude >= 0.9") for f in folders[key]]
        v = np.stack([x.gain for x in g])
        ax.fill_between(g[0].amplitude, v.min(0), v.max(0), color=color, alpha=0.13, lw=0)
        ax.plot(g[0].amplitude, np.median(v, 0), color=color, ls=ls, marker="o", ms=4, label=text)
    solver = pd.read_csv(folders["unit"][0] / "symbol.csv").query("k == 1").iloc[0].gain_solver
    ax.axhline(1, color=INK, lw=1.5, ls=(0, (2, 2)), label="exact: keeps 100%")
    ax.axhline(solver, color=TEACHER, lw=2, label="teacher: keeps 99.982%")
    ax.set(xlim=(0.9, 1.002), ylim=(0.9975, 1.0062), xlabel="Height of the input wave (training: 1)",
           ylabel="Height kept by one step")
    ax.set_yticks([0.998, 1.0, 1.002, 1.004])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.1f}%"))
    ax.legend(frameon=False, loc="upper right", fontsize=8, borderaxespad=0.1, handlelength=2)
    grid(ax)
    save(fig, "gain.pdf")


def amplitude():
    fig, ax = plt.subplots(figsize=(2.9, 1.85), layout="constrained")
    data = pd.read_csv(RESULTS / "eval_amplitude.csv")
    data = data[(data.arch == "FNO") & (data.gamma_1 == -0.9) & (data["mode"] == "sup") & (data.N == 1)
                & (data.H == 1) & (data.amplitude.between(0.8, 1.2))]
    for kind, color, ls, marker in ((UNIT, NETWORK, "-", "o"), (VARIED, MIXED, (0, (5, 2)), "D")):
        g = data[data.ic_train == kind].groupby("amplitude")["sup@100"].agg(["median", "min", "max"])
        ax.fill_between(g.index, g["min"], g["max"], color=color, alpha=0.13, lw=0)
        ax.plot(g.index, g["median"], color=color, ls=ls, marker=marker, ms=6)
    for x, v, dx, dy in ((1.0, 0.233, 16, -3), (0.95, 2.806, -4, 9), (1.05, 2.896, 4, 9)):
        ax.annotate(f"{v:.2g}" if v > 1 else f"{v:.2f}", (x, v), xytext=(dx, dy),
                    textcoords="offset points", ha="center", color=NETWORK, fontsize=9, fontweight="semibold")
    ax.text(0.85, 22, "trained on height 1", color=NETWORK, fontsize=8.5, fontweight="semibold")
    ax.text(0.785, 0.15, "trained on mixed heights", color=MIXED, fontsize=8, fontweight="semibold")
    win_band(ax, 0.8, 1.2, 1.055, 0.45)
    ax.set(yscale="log", xlim=(0.78, 1.12), ylim=(0.1, 40), xlabel="Height of the test wave",
           ylabel="Score at step 100")
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.yaxis.set_minor_locator(NullLocator())
    grid(ax)
    save(fig, "amplitude.pdf")


# ---------------------------------------------------------------- Q2, Q3: Burgers flow
def burgers_copy():
    runs = pd.read_csv(RESULTS / "extension_2026_11_22" / "per_run_results.csv")
    runs = runs[(runs.group == "UNet Burgers") & (runs["mode"] == "sup")]
    fig, ax = plt.subplots(figsize=(2.75, 1.85), layout="constrained")
    for i, n in enumerate((1, 2, 5)):
        v = runs[runs.N == n].primary.to_numpy()
        ax.bar(i, np.median(v), width=0.58, color=NETWORK, alpha=0.85, zorder=2)
        ax.scatter(np.full(len(v), i) + np.array([-0.12, 0, 0.12]), v, s=16, color=INK, zorder=3)
        ax.text(i, max(v.max(), np.median(v)) + 0.06, f"{np.median(v):.2f}", ha="center", fontsize=9.5,
                fontweight="semibold", color=NETWORK)
    ax.axhline(1, color=INK, lw=1.2, ls=(0, (2, 2)), zorder=4)
    ax.text(2.33, 1.03, "teacher", ha="left", va="bottom", fontsize=8.5, color=TEACHER, fontweight="semibold")
    ax.set_xticks([0, 1, 2], ["1 step", "2 steps", "5 steps"])
    ax.set(ylim=(0, 2.2), xlim=(-0.5, 2.95), xlabel="Steps the network is trained to forecast", ylabel="Score over 20 steps")
    grid(ax)
    ax.grid(axis="x", visible=False)
    save(fig, "burgers_copy.pdf")


def burgers_fix():
    data = pd.read_csv(RESULTS / "burgers_joint" / "results.csv")
    copy = pd.read_csv(RESULTS / "extension_2026_11_22" / "per_run_results.csv")
    copy = copy[(copy.group == "UNet Burgers") & (copy["mode"] == "sup") & (copy.N == 5)].primary
    rows = [("Teacher (one round)", np.array([1.0]), TEACHER),
            ("Best copying network", copy.to_numpy(), GREY),
            ("Equation-trained: fixer only", data[data.method == "correction_only"].rollout20_ratio.to_numpy(), MIXED),
            ("Equation-trained: main network only", data[data.method == "emulator_only"].rollout20_ratio.to_numpy(),
             MIXED),
            ("Equation-trained: both together", data[data.method == "joint"].rollout20_ratio.to_numpy(), NETWORK)]
    fig, ax = plt.subplots(figsize=(4.5, 1.6), layout="constrained")
    for i, (label, v, color) in enumerate(rows):
        m = np.median(v)
        ax.barh(i, m, height=0.62, color=color, zorder=2)
        if len(v) > 1:
            ax.errorbar(m, i, xerr=[[m - v.min()], [v.max() - m]], fmt="none", ecolor=INK, capsize=3, lw=1.2,
                        zorder=3)
        ax.text(max(v.max(), m) + 0.025, i, f"{m:.3f}" if m < 0.1 else f"{m:.2f}", va="center", fontsize=9.5,
                fontweight="semibold", color=color if color != GREY else INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.axvline(1, color=INK, lw=1.1, ls=(0, (2, 2)))
    ax.set(xlim=(0, 1.2), xlabel="Score over 20 steps (lower is better)")
    ax.xaxis.set_label_coords(0.42, -0.24)
    grid(ax)
    ax.grid(axis="y", visible=False)
    save(fig, "burgers_fix.pdf")


def cost():
    acc = pd.read_csv(RESULTS / "burgers_cost_accuracy" / "accuracy.csv").set_index("iterations").rollout20_ratio
    joint = pd.read_csv(RESULTS / "burgers_joint" / "results.csv").query("method == 'joint'").rollout20_ratio.median()
    t = pd.read_csv(RESULTS / "burgers_cost_accuracy" / "timing_jax0.4.38.csv")
    t = t[t.batch == 1].groupby(["method", "iterations"]).rollout20_ms.median()
    fig, ax = plt.subplots(figsize=(2.96, 1.95), layout="constrained")
    for method, color, marker, label, ypos in (
            ("dense_picard", TEACHER, "s", "teacher's solver,\nmore rounds", 0.55),
            ("tridiagonal_picard", GOOD, "o", "same rounds, solver\nthat uses the structure", 0.55)):
        k = t[method].index
        ax.plot(t[method], acc[k], color=color, marker=marker, ms=5)
        ax.annotate("1 round", (t[method][1], acc[1]), xytext=(6, 6), textcoords="offset points",
                    fontsize=8.5, color=color)
        ax.annotate("13", (t[method][13], acc[13]), xytext=(0, -15), textcoords="offset points",
                    fontsize=8.5, color=color, ha="center")
    ax.text(1.6, 0.3, "solver using\nthe structure", color=GOOD, fontsize=8.5, ha="left", va="center",
            fontweight="semibold", linespacing=1.05)
    ax.text(60, 0.3, "teacher's\nsolver", color=TEACHER, fontsize=8.5, ha="left", va="center",
            fontweight="semibold", linespacing=1.05)
    ax.scatter(t["joint"][0], joint, marker="*", s=180, color=NETWORK, zorder=5, edgecolor="white", lw=0.8)
    ax.annotate("network", (t["joint"][0], joint), xytext=(0, 11), textcoords="offset points", ha="center",
                color=NETWORK, fontsize=8.5, fontweight="semibold")
    ax.axhline(joint, color=GREY, lw=1, ls=(0, (2, 2)))
    ax.set(xscale="log", yscale="log", ylim=(0.02, 1.8), xlim=(0.15, 450),
           xlabel="Time per 20-step forecast (ms)", ylabel="Score over 20 steps")
    ax.set_yticks([0.03, 0.1, 0.3, 1], ["0.03", "0.1", "0.3", "1"])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    grid(ax)
    save(fig, "cost.pdf")


# ---------------------------------------------------------------- Q4: 2D flow
def flow():
    path = RESULTS / "turbulence_joint"
    start = (0, 19, 0)  # first held-out flow, step 20, first model seed (as in the report)
    with np.load(path / "test" / "reference.npz") as data:
        truth = data["resolved"][start]
    with np.load(path / "test" / "coarse.npz") as data:
        teacher = data["teacher"][start]
    fields = []
    for folder in ("eval_joint_seed0", "eval_space48_seed-1"):
        with np.load(path / folder / "predictions.npz") as data:
            fields.append(data["primary"][start])
    errors = [p - truth for p in (teacher, *fields)]
    scale = max(np.abs(e).max() for e in errors)
    fig, axes = plt.subplots(1, 4, figsize=(4.8, 1.38), layout="constrained")
    titles = [("True flow", INK), ("Teacher's error", TEACHER), ("Network's error", NETWORK),
              ("Finer-grid error", GOOD)]
    for ax, field, (title, color), s in zip(axes, [truth, *errors], titles, [np.abs(truth).max()] + [scale] * 3):
        ax.imshow(field.T, cmap="RdBu_r", norm=Normalize(-s, s), origin="lower", interpolation="nearest")
        ax.set_title(title, color=color, fontweight="semibold", fontsize=9.5)
        ax.set(xticks=[], yticks=[])
        ax.spines[["top", "right"]].set_visible(True)
    save(fig, "flow.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    runs = midway_runs()
    problems()
    unroll(runs)
    lock(runs)
    gain(runs)
    amplitude()
    burgers_copy()
    burgers_fix()
    cost()
    flow()
    print(f"Wrote talk figures to {OUT}")
