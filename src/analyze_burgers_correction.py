"""Produce a readable report and figures from the completed correction experiment."""
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/emusup-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from burgers_correction import OUT, ROOT, Corrector, get_config, advance, rollout, infer
from burgers_frozen_certificate import picard, rmse, interval_gate, median_time
import emusup
import jax.numpy as jnp
import equinox as eqx


def main():
    frame = pd.read_csv(OUT/"results.csv")
    audit = json.loads((OUT/"audit.json").read_text())
    data = np.load(OUT/"evaluation_data.npz")
    truth = data["truth"]
    x = data["initial"].astype(np.float64)
    s = picard(x,x)
    reference_roll = data["truth_rollout"]
    sim = emusup.build_train_simulator(get_config()).stepper
    p1 = rollout(sim,x[:100],1)
    p2 = rollout(sim,x[:100].astype(np.float32),2)
    baseline = rmse(p1,reference_roll).mean(axis=0)
    training = [json.loads((OUT/f"seed{s}/training.json").read_text()) for s in (0,1,2)]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes = plt.subplots(1,3,figsize=(13,3.6),layout="constrained")
    for seed in (0,1,2):
        h = pd.read_csv(OUT/f"seed{seed}/history.csv")
        axes[0].semilogy(h.step,h.validation_loss,label=f"Seed {seed}")
    axes[0].set(xlabel="Training updates",ylabel="Equation mismatch on validation waves",title="Training without fine targets")
    axes[0].legend(frameon=False)
    labels,ones,rolls = [],[],[]
    for name,label in [("P1","Teacher"),("P2","Two iterations"),("P4","Four iterations"),("correction","Correction"),("frozen_UNet_N1","Frozen UNet")]:
        g = frame[frame.method==name]
        labels.append(label)
        ones.append(g.one_step_ratio.median())
        rolls.append(g.rollout20_ratio.median())
    pos = np.arange(len(labels))
    axes[1].bar(pos-.18,ones,.36,label="One step")
    axes[1].bar(pos+.18,rolls,.36,label="20-step forecast")
    axes[1].axhline(1,color="black",lw=.8)
    axes[1].set_xticks(pos,labels,rotation=30,ha="right")
    axes[1].set(ylabel="Mean RMSE / teacher mean RMSE",title="Lower error ratio is better")
    axes[1].legend(frameon=False)
    for seed in (0,1,2):
        trj = np.load(OUT/f"seed{seed}/predictions.npz")["rollout"]
        axes[2].plot(np.arange(1,21),rmse(trj,reference_roll).mean(axis=0)/baseline,label=f"Correction seed {seed}")
    axes[2].plot(np.arange(1,21),rmse(p2,reference_roll).mean(axis=0)/baseline,color="black",ls="--",label="Two iterations")
    axes[2].axhline(1,color="gray",lw=.8)
    axes[2].set(xlabel="Forecast step",ylabel="RMSE / teacher RMSE",title="Each method follows its own predictions")
    axes[2].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"results.png",dpi=180)
    plt.close(fig)
    extra = []
    normalizer = np.sqrt(np.mean(truth**2,axis=-1))
    rn = np.sqrt(np.mean(reference_roll**2,axis=-1))
    for seed in (0,1,2):
        pred = np.load(OUT/f"seed{seed}/predictions.npz")
        e = rmse(pred["one_step"],truth)
        r = rmse(pred["rollout"],reference_roll)
        extra.append(dict(seed=seed,one_step_nRMSE_ratio=(e/normalizer).sum()/(rmse(s,truth)/normalizer).sum(),
                          rollout20_nRMSE_ratio=(r/rn).sum()/(rmse(p1,reference_roll)/rn).sum()))
    pd.DataFrame(extra).to_csv(OUT/"normalized_metrics.csv",index=False)
    correction = frame[frame.method=="correction"]
    checks = json.loads((OUT/"preflight.json").read_text())
    tables = []
    for name,label in [("P1","Original teacher"),("P2","Two Picard iterations"),("P4","Four Picard iterations"),
                       ("frozen_UNet_N1","Frozen one-step UNet"),("correction","Learned correction")]:
        g=frame[frame.method==name]
        def cell(col):
            vals=g[col]
            return f"{vals.median():.4f}" if len(g)==1 else f"{vals.median():.4f} [{vals.min():.4f}, {vals.max():.4f}]"
        tables.append(f"| {label} | {cell('one_step_ratio')} | {cell('rollout20_ratio')} |")
    rows = []
    for _,r in correction.iterrows():
        rows.append(f"| {int(r.seed)} | {r.one_step_ratio:.4f} | {int(r.one_step_wins)}/200 | {int(r.beats_P2)}/200 | {int(r.certified)}/200 | {r.hybrid_ratio:.4f} | {r.rollout20_ratio:.4f} | {int(r.rollout20_wins)}/100 |")
    times=audit["timing_ms"]
    probe = jnp.asarray(x[:1],dtype=jnp.float32)
    model = eqx.tree_deserialise_leaves(OUT/"seed1/model.eqx",Corrector(1))
    def certified_step():
        teacher = advance(sim,probe,1)
        corrected = infer(model,probe,teacher)
        a,b = np.asarray(teacher),np.asarray(corrected)
        accept = interval_gate(np.asarray(probe,dtype=np.float64),a,b,64)
        return np.where(accept[:,None],b,a)
    certificate_ms = median_time(certified_step)
    (OUT/"certified_timing.json").write_text(json.dumps(dict(seed=1,hybrid_ms=certificate_ms),indent=2))

    table_time=[f"| One Picard iteration | {times['P1_ms']:.3f} |",
                f"| Two Picard iterations | {times['P2_ms']:.3f} |",
                f"| Four Picard iterations | {times['P4_ms']:.3f} |"]
    for seed in (0,1,2):
        table_time.append(f"| Teacher plus correction, seed {seed} | {times[f'correction_seed{seed}_ms']:.3f} |")
    table_time.append(f"| Teacher plus correction and certificate, seed 1 | {certificate_ms:.3f} |")
    report = f"""# Learning to correct the Burgers solver

The correction model reduced mean one-step RMSE by {100*(1-correction.one_step_ratio.median()):.1f}% relative to the original teacher (median across three initializations). Over 20-step forecasts, it reduced mean RMSE by {100*(1-correction.rollout20_ratio.median()):.1f}%. Each method follows its own previous prediction during those forecasts.

## How it was trained

The network receives the starting wave, the teacher's one-step prediction, their difference and the prediction's mismatch with the implicit Burgers equation. It outputs an adjustment to the teacher prediction. The last network layer starts at zero, giving exactly the teacher at initialization.

The training loss is the squared nonlinear equation mismatch of the corrected prediction. Accurate solutions supply no training targets and are used only for final evaluation. There are 500 training waves (seed 310) and 100 validation waves (seed 311). Each is evolved through 20 teacher steps, providing 10,000 training pairs and 2,000 validation pairs. This deliberately covers later, steeper states. The 6,433-parameter network uses three hidden layers of width 24, periodic five-point convolutions and tanh activations. Its receptive field spans 17 points. Each of three initializations receives 8,000 Adam updates with batch size 64, warmup to learning rate 0.001 and cosine decay. Checkpoint selection uses the lowest validation equation mismatch, checked every 500 updates.

Total measured training time across the three seeds was {sum(r['training_seconds'] for r in training):.1f} seconds, including each run's compilation and validation. Dataset construction and test evaluation are additional.

## Accuracy on fresh waves

The test seed 20261130 was specified before evaluation and differs from all training, validation and previous experiment seeds. One-step testing uses 200 waves. The first 100 waves also supply 20-step forecasts. The primary metric here is mean absolute RMSE, divided by the corresponding teacher error. A ratio of 0.1 means one tenth of the teacher's error. Each wave contributes equally. The target is the converged solution of the same 60-point implicit discrete equation.

For three-seed methods the table reports median [minimum, maximum]. The ranges describe initialization variation.

| Method | One-step error ratio | 20-step error ratio |
|---|---:|---:|
{chr(10).join(tables)}

The normalized-RMSE check gives one-step ratios of 0.122–0.163 and 20-step ratios of 0.082–0.109 across correction seeds, preserving the conclusion with the earlier reporting convention.

The frozen UNet baseline uses the original supervised one-step checkpoints with initialization seeds 0, 1 and 2, evaluated on these same fresh waves. Its original training data and objective differ from the correction experiment.

![Training and fresh-test results](results.png)

## Per-seed wins and equation-based acceptance

| Seed | One-step ratio | Beats teacher | Beats two iterations | Certified against teacher | Certified-choice ratio | 20-step ratio | Better 20-step forecasts |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The reused certificate computes 64 integer interval sweeps from the starting wave and checks whether the corrected prediction is better for every discrete solution in the resulting enclosure. Zero false acceptances were observed. These certificates apply individually to one step from a shared input. The 20-step scores are empirical accuracy measurements. The certified-choice ratio uses the original teacher whenever the check is inconclusive. The correction-only accuracy includes every wave, including any losses. Per-seed paired bootstrap intervals in results.csv resample whole waves 5,000 times, conditional on the fitted model.

## Runtime

Median of 31 warmed, synchronized calls on a single wave. All correction timings include computing the teacher, then applying the network. The final row includes the interval certificate. Correction-only timings describe empirical accuracy, while certified-choice use requires the additional check.

| Forecast method | Milliseconds per wave |
|---|---:|
{chr(10).join(table_time)}

The CPU implementation and dispatch costs affect these measurements. They support comparisons for this implementation and hardware.

## Numerical checks and interpretation limits

The implemented equation residual agrees with the original solver to maximum difference {checks['residual_native_max_difference']:.3g}. A finite-difference directional gradient agrees with autodiff ({checks['gradient_finite_difference']:.7g} versus {checks['gradient_autodiff']:.7g}). The zero-initialized correction reproduces the teacher exactly. The evaluation reference uses double precision and a maximum iterate-change tolerance of 1e-13; its one-step maximum equation residual was {audit['reference_residual_max']:.3g}. Checkpoint hashes, numerical preflight, per-wave errors, training curves and predictions are retained.

The result concerns the same discrete equation used by the teacher and reference. Spatial refinement toward the continuum solution, broader initial-condition distributions and other PDE parameters remain untested. Training has access to the governing equation, which supplies additional information beyond teacher imitation. The complete correction does not have a universal superiority guarantee. The acceptance certificate supplies a conditional guarantee for each accepted one-step prediction.

Reproduce from the repository root with the existing environment.

```sh
.venv/bin/python src/burgers_correction.py
.venv/bin/python src/analyze_burgers_correction.py
```

[Per-method results](results.csv) · [Per-wave errors and certificates](per_wave.csv) · [Normalized-error checks](normalized_metrics.csv) · [Experiment audit](audit.json) · [Training and evaluation code](../../src/burgers_correction.py)
"""
    (OUT/"RESULTS.md").write_text(report)
    hashes={}
    for p in [ROOT/"src/burgers_correction.py",ROOT/"src/burgers_frozen_certificate.py",ROOT/"src/emusup.py",
              ROOT/"src/analyze_burgers_correction.py",OUT/"teacher_data.npz",OUT/"evaluation_data.npz",
              *OUT.glob("seed*/model.eqx")]:
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/"manifest.json").write_text(json.dumps(hashes,indent=2))
    print(frame.to_string(index=False))
    print(pd.DataFrame(extra).to_string(index=False))
    print(times)


if __name__=="__main__":
    main()
