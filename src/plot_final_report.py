"""Regenerate the two final-report figures from archived held-out evaluations."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
RESULTS = ROOT / "results"
BLUE = "#20639a"
ORANGE = "#b75425"


def save(fig, name):
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def burgers():
    path = RESULTS / "burgers_joint"
    scores = pd.read_csv(path / "results.csv")
    times = pd.read_csv(path / "timing.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.65, 2.5), layout="constrained")
    labels = ["Frozen pair (8k)", "Corrector only", "U-Net only", "Joint"]
    methods = ["previous_pair", "correction_only", "emulator_only", "joint"]
    paired = scores.pivot(index="method", columns="seed", values="rollout20_ratio")
    for seed in (0, 1, 2):
        left.plot(paired.loc[methods, seed], range(4), color="#8697a1", lw=0.8,
                  alpha=0.72, marker="o", markersize=3)
    left.scatter(paired.loc[methods, [0, 1, 2]].median(axis=1), range(4),
                 color=BLUE, marker="D", s=21, label="Median", zorder=4)
    left.axvline(1, color="#555555", ls="--", lw=1)
    left.set(xscale="log", xlim=(0.031, 1.22), ylim=(3.5, -0.6), yticks=range(4),
             yticklabels=labels, xlabel="20-step error / teacher error")
    left.set_xticks([0.04, 0.1, 0.3, 1], labels=["0.04", "0.1", "0.3", "1"])
    left.minorticks_off()
    left.legend(loc="lower right", frameon=False)
    left.set_title("(a) Forecast error by training seed", loc="left")
    for offset, column, color, label in [
        (-0.18, "one_step_ms", BLUE, "One step"),
        (0.18, "rollout20_ms", ORANGE, "20 steps"),
    ]:
        teacher = times.query("method == 'P1'").set_index("batch")[column]
        joint = times.query("method == 'joint'").copy()
        joint["speedup"] = joint.batch.map(teacher) / joint[column]
        heights = joint.groupby("batch").speedup.median().loc[[1, 64]]
        bars = right.bar(np.arange(2) + offset, heights, width=0.33,
                         color=color, label=label)
        right.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    right.axhline(1, color="#555555", ls="--", lw=1)
    right.set(xticks=[0, 1], xticklabels=["1 wave", "64 waves"], ylim=(0, 2.5),
              ylabel="Teacher time / joint time")
    right.legend(loc="upper right", frameon=False, ncol=2, columnspacing=0.8)
    right.set_title("(b) Inference speedup on CPU", loc="left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "burgers_accuracy_speed.pdf")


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
    fig = plt.figure(figsize=(6.65, 2.35), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 0.055], hspace=0.05)
    titles = ["Reference", "Teacher error", "Joint error", "48-grid error"]
    for i, (field, title) in enumerate(zip([truth, *errors], titles)):
        ax = fig.add_subplot(grid[0, i])
        scale = magnitude if i else np.abs(truth).max()
        im = ax.imshow(field.T, cmap="RdBu_r", norm=Normalize(-scale, scale),
                       interpolation="nearest", origin="lower", extent=(0, 2*np.pi, 0, 2*np.pi))
        ax.set_title(title)
        ax.set(xticks=[], yticks=[])
        if i in (0, 3):
            cax = fig.add_subplot(grid[1, 0] if i == 0 else grid[1, 1:])
            bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-scale, 0, scale])
            bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:.1f}"))
            bar.set_label("Vorticity" if i == 0 else "Signed error (shared scale)")
    save(fig, "flow_vorticity_errors.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "legend.fontsize": 8, "pdf.fonttype": 42})
    burgers()
    flow()
