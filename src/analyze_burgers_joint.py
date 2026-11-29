"""Report the matched-update joint-training experiment."""
import json
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/emusup-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from burgers_joint import OUT,ROOT,sha


def cell(values):
    return f"{values.median():.4f}" if len(values)==1 else f"{values.median():.4f} [{values.min():.4f}, {values.max():.4f}]"


def main():
    d=pd.read_csv(OUT/"results.csv")
    times=pd.read_csv(OUT/"timing.csv")
    curves=pd.read_csv(OUT/"rollout_curves.csv")
    names=[("P1","Original solver"),("P2","Two solver iterations"),("P4","Four solver iterations"),
           ("previous_pair","Previous frozen-base pair, 8k updates"),
           ("correction_only","Correction only, 16k total"),
           ("emulator_only","Emulator only, 16k total"),
           ("joint","Joint training, 16k total")]
    rows=[]
    for method,name in names:
        g=d[d.method==method]
        t=times[(times.method==method)&(times.batch==1)]
        rows.append(f"| {name} | {cell(g.one_step_ratio)} | {cell(g.rollout20_ratio)} | {t.one_step_ms.median():.3f} |")
    paired=[]
    for seed in (0,1,2):
        j=d[(d.method=="joint")&(d.seed==seed)].iloc[0]
        for other in ("previous_pair","correction_only","emulator_only"):
            b=d[(d.method==other)&(d.seed==seed)].iloc[0]
            paired.append(dict(seed=seed,comparison=other,one_step_joint_relative=j.one_step_ratio/b.one_step_ratio,
                               rollout_joint_relative=j.rollout20_ratio/b.rollout20_ratio))
    pd.DataFrame(paired).to_csv(OUT/"paired_comparisons.csv",index=False)
    per=[]
    for method in ("joint","correction_only","emulator_only"):
        for seed in (0,1,2):
            g=d[(d.method==method)&(d.seed==seed)].iloc[0]
            per.append(f"| {method} | {seed} | {g.one_step_ratio:.4f} | {g.rollout20_ratio:.4f} | {int(g.one_step_wins)}/200 | {int(g.rollout20_wins)}/100 |")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    colors={"joint":"#2563eb","correction_only":"#f59e0b","emulator_only":"#10b981"}
    for arm in colors:
        for seed in (0,1,2):
            h=pd.read_csv(OUT/f"{arm}_seed{seed}/history.csv")
            axes[0].semilogy(h.step,h.validation_loss,color=colors[arm],alpha=.65,
                             label=arm.replace("_"," ") if seed==0 else None)
        g=curves[curves.method==arm].groupby("step")[["error","teacher_error"]].median()
        axes[2].plot(g.index,g.error/g.teacher_error,label=arm.replace("_"," "),color=colors[arm])
    axes[0].set(title="Equation-based validation",xlabel="New updates",ylabel="Equation mismatch")
    axes[0].legend(frameon=False,fontsize=8)
    methods=("P1","P2","previous_pair","correction_only","emulator_only","joint")
    labels=("Solver","Two iterations","Previous pair","Correction only","Emulator only","Joint")
    pos=np.arange(len(methods))
    axes[1].bar(pos-.18,[d[d.method==m].one_step_ratio.median() for m in methods],.36,label="One step")
    axes[1].bar(pos+.18,[d[d.method==m].rollout20_ratio.median() for m in methods],.36,label="20 steps")
    axes[1].set_xticks(pos,labels,rotation=35,ha="right")
    axes[1].axhline(1,color="gray",lw=.8)
    axes[1].set(title="Fresh-wave error ratios",ylabel="RMSE / solver RMSE")
    axes[1].legend(frameon=False)
    axes[2].axhline(1,color="gray",lw=.8)
    axes[2].set(title="Median forecast error curves",xlabel="Step",ylabel="RMSE / solver RMSE")
    axes[2].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"results.png",dpi=180)
    plt.close(fig)
    speed=[]
    for size in (1,64):
        base=times[(times.method=="P1")&(times.batch==size)].iloc[0]
        for arm in ("joint","correction_only","emulator_only"):
            g=times[(times.method==arm)&(times.batch==size)]
            speed.append(f"| {arm} | {size} | {cell(base.one_step_ms/g.one_step_ms)} | {cell(base.rollout20_ms/g.rollout20_ms)} |")
    joint=d[d.method=="joint"]
    base=d[d.method=="correction_only"]
    bare=d[d.method=="emulator_only"]
    train=[json.loads(p.read_text()) for p in sorted(OUT.glob("*/training.json"))]
    training_seconds=sum(m["training_seconds"] for m in train)
    report=f"""# Jointly training the Burgers emulator and correction network

Joint training achieved median one-step and 20-step error ratios of {joint.one_step_ratio.median():.4f} and {joint.rollout20_ratio.median():.4f} relative to the original solver. Continuing correction-only training achieved {base.one_step_ratio.median():.4f} and {base.rollout20_ratio.median():.4f}. Training the emulator alone with the equation-based objective achieved {bare.one_step_ratio.median():.4f} and {bare.rollout20_ratio.median():.4f}.

## Fixed comparison

The joint and correction-only arms start from identical original UNets and the previously trained 8,000-update correction checkpoints. The joint arm updates both networks for another 8,000 updates. The correction-only arm updates only the correction for the same additional budget. This paired comparison isolates the effect of allowing the base emulator to change during continuation.

The emulator-only arm starts from the same original pretrained UNet and receives 16,000 equation-based updates. Thus all main arms have 16,000 cumulative equation-based updates, batch size 64, identical state distributions, three paired initialization seeds, and the same equation-based validation criterion. The two-stage and single-stage learning-rate schedules differ. Shared original teacher-imitation pretraining is additional and common to all arms. Update counts match; wall-clock training costs and trainable parameter counts differ. The pair has 33,626 parameters; the bare emulator has 27,193.

The original offline dataset supplies 10,000 states from 500 teacher trajectories (seed 310), and validation supplies 2,000 states from 100 trajectories (seed 311). Training minimizes the squared nonlinear implicit Burgers equation residual. Fine-reference labels supply zero training targets. Adam uses norm-one gradient clipping, a 300-update warmup and cosine decay. The base peak learning rate is 0.0001, and the correction peak is 0.0003. Validation is checked every 500 updates; the minimum validation-residual checkpoint is selected. Joint predictions pass through the emulator and correction, with full gradients through both. A separate check verifies that correction-only base weights remain exactly unchanged.

All nine prescribed new runs are retained. Training took {training_seconds:.1f} seconds in total, including compilation, checkpointing and validation. Prior 8,000-update correction training and original emulator pretraining are additional.

## Fresh-wave accuracy and timing

Test seed 20261202 was fixed before evaluation. One-step tests use 200 fresh waves, and 20-step forecasts use the first 100. Every method follows its own previous predictions through the forecast. The scoring target is a double-precision converged solution of the same 60-point implicit discrete equation. Primary scores use mean absolute RMSE, divided by the corresponding original-solver mean. Ranges across the three models are descriptive. Bootstrap intervals in results.csv resample waves conditional on each frozen trained model.

| Method | One-step ratio, median [range] | 20-step ratio, median [range] | Single-wave step, ms |
|---|---:|---:|---:|
{chr(10).join(rows)}

![Training and fresh-wave results](results.png)

The previous-pair row evaluates the earlier models on the same new waves. Comparing joint training to continued correction-only training addresses the additional-training-budget confound. Comparing to the emulator-only row addresses how much the equation objective can achieve without a correction network.

| Arm | Seed | One-step ratio | 20-step ratio | Winning steps | Winning forecasts |
|---|---:|---:|---:|---:|---:|
{chr(10).join(per)}

## Inference speed

Each timing is the median of 31 warmed, synchronized calls on this CPU. Network predictions contain zero numerical solver calls. For forecasts, every method is compiled into a 20-step scan. A speedup above one indicates faster inference than the original solver. The table reports medians and ranges across initialization seeds. Batch size 64 exposes throughput behavior that differs from single-wave latency.

| Arm | Batch size | Step speedup | 20-step speedup |
|---|---:|---:|---:|
{chr(10).join(speed)}

The speed comparison uses the project's current dense linear-solve implementation. Optimizing the numerical solver or changing hardware could change the comparison. These timings exclude optional certificates and host transfers.

## Scope and reproducibility

The study tests the existing Burgers parameter setting and first-Fourier-mode-plus-offset initial distribution, with later teacher-generated states available in training. Spatial refinement toward continuum truth, broader inputs and different equation parameters remain untested. Lower test error is an empirical result for the specified distribution. A guarantee for every input would require additional certification. Novelty of this particular two-network procedure remains unestablished. Related work includes [Physics-Informed Neural Operators](https://arxiv.org/abs/2111.03794).

Source hashes, data hashes, checkpoint histories, optimizer checkpoints, predictions, per-wave scores and timing measurements are retained. Joint base weights were checked to change during training, and correction-only base weights were checked to remain unchanged. All comparisons use the same inference functions and evaluation reference.

```sh
.venv/bin/python src/burgers_joint.py
.venv/bin/python src/analyze_burgers_joint.py
```

[Detailed scores](results.csv) · [Matched-seed comparisons](paired_comparisons.csv) · [Timings](timing.csv) · [Audit](audit.json) · [Verification](verification.json) · [Training and evaluation code](../../src/burgers_joint.py)
"""
    (OUT/"RESULTS.md").write_text(report)
    manifest={str(p.relative_to(ROOT)):sha(p) for p in [
        ROOT/"src/burgers_joint.py",ROOT/"src/analyze_burgers_joint.py",OUT/"evaluation.npz",OUT/"source_before_freeze_fix.py",
        ROOT/"src/verify_burgers_joint.py",*OUT.glob("*/model.eqx")]}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(d.to_string(index=False))


if __name__=="__main__":
    main()
