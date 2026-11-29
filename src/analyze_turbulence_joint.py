"""Report the direct transfer of equation-based joint training to forced 2D flow."""
import json
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/emusup-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from turbulence_joint import OUT,ROOT,OLD,sha,PHASE_UPDATES


def summarize(values):
    if len(values)==1:
        return f"{values.iloc[0]:.4f}"
    return f"{values.median():.4f} [{values.min():.4f}, {values.max():.4f}]"


def main():
    d=pd.read_csv(OUT/"results.csv")
    timing=pd.read_csv(OUT/"timing.csv")
    curves=pd.read_csv(OUT/"curves.csv")
    audit=json.loads((OUT/"audit.json").read_text())
    numerical=json.loads((OUT/"test/audit.json").read_text())
    preflight=json.loads((OUT/"preflight.json").read_text())
    names=[("teacher","Original 32-grid solver"),("space48","48-grid solver"),
           ("original","Original FNO"),("pre","Frozen FNO + correction, 2k"),
           ("correction_only","Correction only, 4k total"),
           ("emulator_only","FNO only, 4k total"),("joint","Joint training, 4k total"),
           ("damped_teacher95","Fixed 0.95 teacher scaling"),("zero","Zero field")]
    table=[]
    for method,label in names:
        g=d[d.method==method]
        t=timing[(timing.method==method)&(timing.batch==1)]
        ms=f"{t.step_ms.median():.3f}" if len(t) else "—"
        table.append(f"| {label} | {summarize(g.R20)} | {summarize(g.velocity_R20)} | {summarize(g.full_field_R20)} | {ms} |")
    detail=[]
    for method in ("original","pre","joint","correction_only","emulator_only"):
        for seed in (0,1,2):
            g=d[(d.method==method)&(d.seed==seed)].iloc[0]
            detail.append(f"| {method} | {seed} | {g.R20:.4f} | {int(g.wins)}/32 | {100*g.energy_relative_bias:.2f}% | {100*g.enstrophy_relative_bias:.2f}% | {g.long_first8_R100:.4f} |")
    pairs=[]
    for seed in (0,1,2):
        j=d[(d.method=="joint")&(d.seed==seed)].iloc[0]
        for method in ("original","pre","correction_only","emulator_only"):
            g=d[(d.method==method)&(d.seed==seed)].iloc[0]
            pairs.append(dict(seed=seed,comparison=method,joint_R20_relative=j.R20/g.R20,
                               R20_difference=j.R20-g.R20))
    pd.DataFrame(pairs).to_csv(OUT/"paired_comparisons.csv",index=False)
    speed=[]
    for batch in (1,8):
        base=timing[(timing.method=="teacher")&(timing.batch==batch)].iloc[0]
        for method in ("original","joint","correction_only","emulator_only"):
            g=timing[(timing.method==method)&(timing.batch==batch)]
            speed.append(f"| {method} | {batch} | {summarize(base.step_ms/g.step_ms)} | {summarize(base.forecast20_ms/g.forecast20_ms)} |")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10})
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout="constrained")
    colors={"joint":"#2563eb","correction_only":"#f59e0b","emulator_only":"#10b981"}
    for method in colors:
        for seed in (0,1,2):
            h=pd.read_csv(OUT/f"{method}_seed{seed}/history.csv")
            axes[0].semilogy(h.step,h.validation_loss,color=colors[method],alpha=.7,
                label=method.replace("_"," ") if seed==0 else None)
        g=curves[curves.method==method].groupby("step")[["error","teacher_error"]].median()
        axes[2].plot(g.index,g.error/g.teacher_error,label=method.replace("_"," "),color=colors[method])
    axes[0].set(title="Validation equation mismatch",xlabel="New updates",ylabel="Normalized collocation residual MSE")
    axes[0].legend(frameon=False,fontsize=8)
    chosen=("original","pre","correction_only","emulator_only","joint")
    for i,method in enumerate(chosen):
        values=d[d.method==method].R20.to_numpy()
        axes[1].scatter(np.full(3,i)+np.array([-.08,0,.08]),values,s=30)
    axes[1].axhline(1,color="black",lw=1,label="Solver")
    axes[1].set_xticks(range(5),["Original","Frozen + correction","Correction only","FNO only","Joint"],rotation=32,ha="right")
    axes[1].set(title="All three model initializations",ylabel="Primary 20-step error / solver error")
    axes[1].legend(frameon=False,fontsize=8)
    g=curves[curves.method=="original"].groupby("step")[["error","teacher_error"]].median()
    axes[2].plot(g.index,g.error/g.teacher_error,color="gray",ls="--",label="Original FNO")
    axes[2].axhline(1,color="black",lw=.8)
    axes[2].set(title="Fresh-flow forecast errors",xlabel="Step",ylabel="Vorticity nRMSE / solver nRMSE")
    axes[2].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"results.png",dpi=180)
    plt.close(fig)
    joint=d[d.method=="joint"]
    original=d[d.method=="original"]
    additional=100*(1-joint.R20.median()/original.R20.median())
    interleaved=pd.read_csv(OUT/"interleaved_timing.csv")
    paired_timing=interleaved.pivot(index=["seed","batch"],columns="method",values=["step_ms","forecast20_ms"])
    single=paired_timing.xs(1,level="batch")
    slower_step=float((single["step_ms"]["joint"]/single["step_ms"]["teacher"]).median())
    slower_forecast=float((single["forecast20_ms"]["joint"]/single["forecast20_ms"]["teacher"]).median())
    trained=list(OUT.glob("*/training.json"))
    seconds=sum(json.loads(p.read_text())["seconds"] for p in trained)
    report=f"""# Joint-training transfer to forced 2D flow

The joint models' median primary error ratio was {joint.R20.median():.4f}, compared with {original.R20.median():.4f} for the original FNOs. Ratios below one indicate smaller errors than the rough solver. All three initialization outcomes and all comparison arms are retained.

## Main interpretation

Joint training lowered the original FNO's median primary error by {additional:.2f}%, but its remaining error was {100*(joint.R20.median()-1):.2f}% above the teacher. Each seed improved slightly over its original FNO. All three primary conditional bootstrap intervals remain above equality with the teacher. FNO-only adaptation beat joint adaptation in two of the three paired seeds, so this experiment provides no consistent benefit from adding the correction network over equation-based FNO training alone.

The independent timing check found the joint pipeline about {slower_step:.2f} times slower per single-flow prediction and {slower_forecast:.2f} times slower per 20-step forecast than the teacher. The experiment therefore falls short of the combined speed-and-accuracy goal in this 2D setting.

The 48-grid numerical control reduced primary resolved-vorticity error by about 88%, while the median adaptation improvements were below 1%. Joint models retained mean kinetic energy within 1% of the fine reference. Their primary disadvantage accompanies physically energetic predictions. The separate 100-step scores on eight flows were worse after joint adaptation than for the original FNOs. These observations apply to the tested architecture, coarse-grid objective and bounded adaptation budget.

## What was tested

This experiment transfers the Burgers idea to the project's existing periodic 2D Kolmogorov-flow problem. The rough grid has 32 points per axis, viscosity 0.01, scalar drag -0.1, forcing wavenumber 4, and recorded time step 0.2. The existing teacher takes ten ETDRK2 substeps. The original width-16, four-block FNOs were trained on coarse trajectories from training dataset 1101. Seeds 0, 1 and 2 are reused. This focused transfer study uses one training dataset, while the earlier broad 2D study used two.

The new loss measures the Navier-Stokes equation mismatch of predicted endpoints. A fourth-order Hermite-Simpson collocation formula reconstructs a midpoint from the two endpoints and their spatial derivatives, then checks the integrated PDE over the recorded step. It evaluates the same mean-zero, dealiased 32-grid spatial operator as the teacher. Its time discretization differs from the teacher's ETDRK method, and has a measurable approximation error. It uses the known equation and rough starting states, with zero fine-reference labels.

A 953-parameter periodic convolutional correction receives the starting vorticity, original FNO prediction, their difference and the fixed forcing, normalized by the original training-set RMS. It has two width-eight tanh hidden layers and three-by-three kernels. The output starts at zero and is added to the FNO prediction. Mean-zero and spectral projections apply to every output. Inference evaluates the networks directly, with zero numerical time-stepper calls.

## Matched comparison

For each of three existing FNOs, the correction is first trained for 2,000 updates with the FNO frozen. Two continuations start from that same pair. Joint continuation updates both networks for another 2,000 updates; correction-only continuation updates only the correction for another 2,000. The FNO-only arm starts from the same original FNO and receives 4,000 equation-based updates. The main arms therefore receive 4,000 cumulative equation-based updates, with batch size four. The phase schedules and parameter counts differ, and update counts are matched rather than wall-clock cost.

The rough training set contains 128 flows with eight teacher steps, providing 1,024 starting states. Validation uses 256 starting states from 32 independent rough flows. Adam has norm-one clipping, a 100-update warmup and cosine decay, with peak learning rates 0.0001 for FNO parameters and 0.0003 for correction parameters. Validation equation mismatch is checked every 200 updates and selects checkpoints. Fine fields supply no checkpoint selection information. All 12 runs, including three correction pretraining runs, completed their fixed budgets. Summed training-run time was {seconds:.1f} seconds, including compilation and validation. Two workers overlapped parts of training.

## Fresh-flow evaluation

New test seed {audit['test_seed']} supplies 32 independent multimode flows after the original rough-solver warmup. The primary score covers steps 1–20. A secondary 100-step forecast uses only the fixed first eight flows. The 96-grid ETDRK4 reference is independently checked against 128-grid, finer-time results on all 32 primary flows. Every fine solve starts from the same Fourier-interpolated coarse initial field. The refinement difference is {100*numerical['refinement_fraction_of_teacher_gap']:.3f}% of the primary teacher-reference gap.

The primary score sums mean resolved-vorticity normalized RMSE over the 20 steps, divided by the teacher's corresponding total. Velocity and full-fine-field scores are secondary. The full-field score includes reference power outside the coarse representable band. Each model sees the same 32 test flows. Bootstrap intervals in results.csv resample whole flows, conditional on each trained model. Three-model ranges describe limited initialization variability.

| Method | Vorticity R20, median [range] | Velocity R20 | Full-field R20 | Single-flow step, ms |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

![Training and primary test results](results.png)

## Individual models and physical diagnostics

| Method | Seed | Primary R20 | Winning flows | Energy bias | Enstrophy bias | R100, first eight only |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(detail)}

Kinetic-energy and enstrophy biases compare window means to the full fine reference. Spectra, correlations, per-flow primary errors and all prediction fields are retained. The fixed 0.95 scaling control was specified from earlier exploratory results and evaluated here without refitting. The zero-field control exposes long-horizon scores that reward losing physical structure. The 48-grid numerical control identifies whether retaining additional spatial information is more effective than adapting the emulator on the coarse equation.

## Speed

Timings use the median of 11 warmed and synchronized calls after all training workers exit. Both direct one-step and fully compiled 20-step forecasts are measured at batch sizes one and eight. Speedup above one means faster than the existing rough solver on this CPU.

| Method | Batch | One-step speedup | 20-step forecast speedup |
|---|---:|---:|---:|
{chr(10).join(speed)}

A second benchmark used 21 interleaved solver/network repetitions for each seed and batch size, alternating order to check temporal benchmark variability. Its [paired measurements](interleaved_timing.csv) confirm the slowdown. The numerical baseline is the project's current spectral implementation. Hardware and implementation changes could alter these speed comparisons. The fine reference and 48-grid solver provide separate accuracy-cost comparisons.

## Numerical checks and limits

The new spatial PDE implementation agrees with the existing Exponax implementation within {preflight['rhs_native_max_difference']:.3g} pointwise on pilot flows. An analytic forced shear-flow check gives collocation residual RMS {preflight['analytic_shear_residual_RMS']:.3g}. A gradient-direction finite difference agrees with autodiff ({preflight['directional_finite_difference']:.6g} versus {preflight['gradient_norm']:.6g}). On pilot flows, teacher endpoint residual RMS is {preflight['teacher_collocation_residual_RMS']:.6g}, and the time-refined coarse endpoint residual is {preflight['refined_time_collocation_residual_RMS']:.6g}. Thus the endpoint objective retains collocation approximation error even for accurate coarse trajectories.

The earlier 2D numerical controls located the dominant discrepancy in spatial truncation. This training objective enforces the coarse spatial equation and preserves its bandwidth. It cannot impose the unresolved evolution of the finer problem. A change in equation mismatch therefore needs direct verification against the fine reference, as reported above. Improvements in imitating coarse dynamics and improvements over the teacher are separate empirical questions in this experiment.

This is one FNO architecture, one small correction architecture, one training dataset, one parameter setting and a bounded adaptation budget. The references are converged numerical approximations. Superiority for all flows and continuum accuracy require further evidence.

```sh
.venv/bin/python src/turbulence_joint.py preflight
# For each seed 0, 1, 2, run pre, then joint, correction_only and emulator_only.
.venv/bin/python src/turbulence_joint.py train --arm pre --seed 0
.venv/bin/python src/turbulence_joint.py train --arm joint --seed 0
.venv/bin/python src/turbulence_joint.py train --arm correction_only --seed 0
.venv/bin/python src/turbulence_joint.py train --arm emulator_only --seed 0
.venv/bin/python src/turbulence_joint.py test-data
.venv/bin/python src/turbulence_joint.py evaluate
.venv/bin/python src/analyze_turbulence_joint.py
```

[All scores](results.csv) · [Per-flow errors](per_flow.csv) · [Matched-seed comparisons](paired_comparisons.csv) · [Timings](timing.csv) · [Audit](audit.json) · [Verification](verification.json) · [Training code](../../src/turbulence_joint.py)
"""
    (OUT/"RESULTS.md").write_text(report)
    files=[ROOT/"src/turbulence_joint.py",ROOT/"src/analyze_turbulence_joint.py",
           OUT/"test/coarse.npz",OUT/"test/reference.npz",ROOT/"src/verify_turbulence_joint.py",
           ROOT/"src/benchmark_turbulence_joint.py",*OUT.glob("*/model.eqx")]
    (OUT/"manifest.json").write_text(json.dumps({str(p.relative_to(ROOT)):sha(p) for p in files},indent=2))
    print(d.to_string(index=False))


if __name__=="__main__":
    main()
