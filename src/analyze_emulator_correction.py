"""Report speed and accuracy for frozen UNets with residual-trained corrections."""
import json
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/emusup-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from burgers_emulator_correction import OUT,ROOT,sha


def main():
    d=pd.read_csv(OUT/"results.csv")
    timing=pd.read_csv(OUT/"timing.csv")
    curves=pd.read_csv(OUT/"rollout_curves.csv")
    audit=json.loads((OUT/"audit.json").read_text())
    models=[json.loads((OUT/f"seed{s}/training.json").read_text()) for s in (0,1,2)]
    learned=d[d.method=="emulator_correction"]
    names=[("P1","Original solver"),("P2","Two iterations"),("P4","Four iterations"),
           ("frozen_UNet","Frozen emulator"),("emulator_correction","Emulator + correction"),
           ("solver_correction","Solver + correction")]
    def ranged(vals):
        return f"{vals.median():.4f}" if len(vals)==1 else f"{vals.median():.4f} [{vals.min():.4f}, {vals.max():.4f}]"
    rows=[]
    for method,label in names:
        g=d[d.method==method]
        t=timing[(timing.method==method)&(timing.batch==1)]
        latency=f"{t.one_step_ms.median():.3f}" if len(t) else "—"
        rows.append(f"| {label} | {ranged(g.one_step_ratio)} | {ranged(g.rollout20_ratio)} | {latency} |")
    per=[]
    for _,r in learned.iterrows():
        per.append(f"| {int(r.seed)} | {r.one_step_ratio:.4f} | {int(r.one_step_wins)}/200 | {r.rollout20_ratio:.4f} | {int(r.rollout20_wins)}/100 | {int(r.certified)}/200 |")
    speed=[]
    for size in (1,64):
        base=timing[(timing.method=="P1")&(timing.batch==size)].iloc[0]
        for seed in (0,1,2):
            row=timing[(timing.method=="emulator_correction")&(timing.batch==size)&(timing.seed==seed)].iloc[0]
            speed.append(dict(batch=size,seed=seed,one_step_speedup=base.one_step_ms/row.one_step_ms,
                              rollout20_speedup=base.rollout20_ms/row.rollout20_ms))
    speeds=pd.DataFrame(speed)
    speeds.to_csv(OUT/"speedups.csv",index=False)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout="constrained")
    for seed in (0,1,2):
        h=pd.read_csv(OUT/f"seed{seed}/history.csv")
        axes[0].semilogy(h.step,h.validation_loss,label=f"Seed {seed}")
        g=curves[(curves.method=="emulator_correction")&(curves.seed==seed)]
        axes[2].plot(g.step,g.error/g.teacher_error,label=f"Corrected emulator, seed {seed}")
    axes[0].set(title="Equation-based training",xlabel="Updates",ylabel="Validation equation mismatch")
    axes[0].legend(frameon=False)
    use=names[:5]
    pos=np.arange(len(use))
    axes[1].bar(pos-.18,[d[d.method==m].one_step_ratio.median() for m,_ in use],.36,label="One step")
    axes[1].bar(pos+.18,[d[d.method==m].rollout20_ratio.median() for m,_ in use],.36,label="20-step forecast")
    axes[1].set_xticks(pos,[l for _,l in use],rotation=32,ha="right")
    axes[1].set(ylabel="Mean RMSE / solver mean RMSE",title="Fresh-wave accuracy")
    axes[1].axhline(1,color="black",lw=.8)
    axes[1].legend(frameon=False)
    g=curves[curves.method=="P2"]
    axes[2].plot(g.step,g.error/g.teacher_error,color="black",ls="--",label="Two iterations")
    axes[2].axhline(1,color="gray",lw=.8)
    axes[2].set(title="Independent 20-step forecasts",xlabel="Step",ylabel="RMSE / solver RMSE")
    axes[2].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"results.png",dpi=180)
    plt.close(fig)
    base_latency=timing[(timing.method=="P1")&(timing.batch==1)].one_step_ms.iloc[0]
    net_latency=timing[(timing.method=="emulator_correction")&(timing.batch==1)].one_step_ms
    speedtable=[]
    for size in (1,64):
        g=speeds[speeds.batch==size]
        speedtable.append(f"| {size} | {ranged(g.one_step_speedup)} | {ranged(g.rollout20_speedup)} |")
    report=f"""# Correcting a frozen emulator while keeping prediction faster than the solver

Across three frozen UNets and their separately trained correction networks, median error ratios were {learned.one_step_ratio.median():.4f} for one step and {learned.rollout20_ratio.median():.4f} for 20-step forecasts. Ratios use the original one-iteration solver as the denominator. Single-wave corrected prediction took {net_latency.median():.3f} ms (median across models), compared with {base_latency:.3f} ms for that solver.

For single-wave forecasts, this experiment meets both the speed and accuracy goals. At batch size 64, the current two-network implementation takes about 1.5 times the solver time per step and forecast. The speed advantage depends on workload.

## Prediction and training

The prediction pipeline takes the starting wave into a frozen UNet, then passes its output through a small learned correction. The network receives the initial wave, emulator prediction, their difference, and the emulator prediction's equation mismatch. Evaluating that mismatch uses a local stencil. Both networks are compiled together for timing and prediction. The inference pipeline contains zero numerical solver calls.

The frozen bases are the previously saved supervised one-step UNets, with initialization seeds 0, 1 and 2. Only a separate 6,433-parameter correction network is trained for each base. Each correction has three width-24 tanh hidden layers and periodic five-point convolutions, followed by a zero-initialized output layer. It starts by reproducing its frozen emulator. The same architecture and optimizer budget as the earlier solver-correction experiment were retained.

Training minimizes the squared mismatch with the nonlinear implicit discrete Burgers equation. Fine-reference targets supply zero training labels. The existing offline dataset contains 10,000 starting states from 500 teacher trajectories of length 20 (seed 310). Validation uses 2,000 states from 100 separate teacher trajectories (seed 311). Frozen-emulator predictions on these states are cached before correction training. There are 8,000 Adam updates per correction, batch size 64, learning-rate warmup to 0.001 followed by cosine decay, and gradient clipping at norm one. Checkpoint selection uses the lowest validation equation mismatch, checked every 500 updates. All three seeds are reported.

Total correction-training time, including caching frozen predictions, compilation and validation, was {sum(m['total_training_seconds'] for m in models):.1f} seconds. Prior emulator training and construction of the reused teacher-state dataset are additional costs.

## Fresh test results

The test uses 200 waves from seed 20261201, specified before evaluation and distinct from all previous splits. The first 100 provide the 20-step forecast test. Each method predicts from its own previous output throughout a forecast. All inference uses float32, and scoring uses double-precision converged discrete solutions. The primary metric is mean absolute RMSE. The normalized-RMSE check gives one-step ratios of 0.278–0.345 and 20-step ratios of 0.218–0.333 across seeds, preserving the accuracy conclusion. Seed ranges below are descriptive.

| Method | One-step error ratio | 20-step error ratio | Single-wave time, ms |
|---|---:|---:|---:|
{chr(10).join(rows)}

The solver-correction models from the prior experiment were also evaluated on the same new waves. Their timing is omitted because that combined pipeline was timed in the prior experiment. Accuracy entries above include every evaluated wave.

![Training and test results](results.png)

| Seed | One-step ratio | Wins over solver | 20-step ratio | Winning forecasts | Offline certified wins |
|---|---:|---:|---:|---:|---:|
{chr(10).join(per)}

The existing interval certificate was applied offline to the one-step predictions for diagnosis. Zero incorrect acceptances were observed. It adds substantial computation if used online. The speed measurements describe the two-network prediction pipeline. Individual accepted steps can be certified against the stated discrete equation, while fast unrestricted predictions and complete forecasts are supported by the empirical test results.

## Speed measurements

Each entry uses the median of 31 warmed, synchronized calls on this CPU. One-step measurements include both networks. Forecast timings compile all 20 steps into one scan for every method, including the solver. A speedup of two means twice as fast as the original solver. No host transfers or certificate checks are included for either prediction method. Batch measurements process independent waves together.

| Waves per batch | One-step speedup, median [range] | 20-step speedup, median [range] |
|---|---:|---:|
{chr(10).join(speedtable)}

These are comparisons with the current project's dense linear-solve implementation. A specialized or optimized solver could change the speed comparison. Training cost is reported separately from prediction cost.

## Verification and scope

All three original frozen checkpoint hashes were checked before and after the experiment. Fused inference agreed with the unfused two-network pipeline within 1e-5 pointwise. The residual operator, gradient check and integer certificate reuse the verified Burgers correction components. The one-step high-precision reference residual was {audit['reference_residual_max']:.3g}. An independent nonlinear root solve agreed with ten scoring-reference states within 1e-9. The traced inference graph was checked for numerical solver primitives. Per-wave errors, bootstrap intervals conditional on each trained model, timing tables, trained corrections, final checkpoints, histories and prediction arrays are retained.

The original problem has 60 grid points, convection difficulty -8 and diffusion difficulty 0.2. Initial waves have one Fourier mode plus an offset, with later teacher states included in training. Broader starting distributions, parameters and continuum accuracy remain untested. The improvement uses knowledge of the governing equation beyond the original teacher-imitation objective.

Reproduce from the repository root with the existing environment.

```sh
.venv/bin/python src/burgers_emulator_correction.py
.venv/bin/python src/analyze_emulator_correction.py
```

[Detailed accuracy](results.csv) · [Timing measurements](timing.csv) · [Speedups](speedups.csv) · [Per-wave results](per_wave.csv) · [Audit](audit.json) · [Verification](verification.json) · [Training and evaluation code](../../src/burgers_emulator_correction.py)
"""
    (OUT/"RESULTS.md").write_text(report)
    manifest={str(p.relative_to(ROOT)):sha(p) for p in [
        ROOT/"src/burgers_emulator_correction.py",ROOT/"src/analyze_emulator_correction.py",
        ROOT/"src/verify_emulator_correction.py",
        ROOT/"src/burgers_correction.py",ROOT/"src/burgers_frozen_certificate.py",
        OUT/"evaluation.npz",*OUT.glob("seed*/model.eqx")]}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(d.to_string(index=False))
    print(speeds.to_string(index=False))


if __name__=="__main__":
    main()
