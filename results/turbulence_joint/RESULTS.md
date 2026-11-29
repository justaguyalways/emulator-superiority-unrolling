# Joint-training transfer to forced 2D flow

The joint models' median primary error ratio was 1.1447, compared with 1.1531 for the original FNOs. Ratios below one indicate smaller errors than the rough solver. All three initialization outcomes and all comparison arms are retained.

## Main interpretation

Joint training lowered the original FNO's median primary error by 0.73%, but its remaining error was 14.47% above the teacher. Each seed improved slightly over its original FNO. All three primary conditional bootstrap intervals remain above equality with the teacher. FNO-only adaptation beat joint adaptation in two of the three paired seeds, so this experiment provides no consistent benefit from adding the correction network over equation-based FNO training alone.

The independent timing check found the joint pipeline about 2.48 times slower per single-flow prediction and 3.16 times slower per 20-step forecast than the teacher. The experiment therefore falls short of the combined speed-and-accuracy goal in this 2D setting.

The 48-grid numerical control reduced primary resolved-vorticity error by about 88%, while the median adaptation improvements were below 1%. Joint models retained mean kinetic energy within 1% of the fine reference. Their primary disadvantage accompanies physically energetic predictions. The separate 100-step scores on eight flows were worse after joint adaptation than for the original FNOs. These observations apply to the tested architecture, coarse-grid objective and bounded adaptation budget.

## What was tested

This experiment transfers the Burgers idea to the project's existing periodic 2D Kolmogorov-flow problem. The rough grid has 32 points per axis, viscosity 0.01, scalar drag -0.1, forcing wavenumber 4, and recorded time step 0.2. The existing teacher takes ten ETDRK2 substeps. The original width-16, four-block FNOs were trained on coarse trajectories from training dataset 1101. Seeds 0, 1 and 2 are reused. This focused transfer study uses one training dataset, while the earlier broad 2D study used two.

The new loss measures the Navier-Stokes equation mismatch of predicted endpoints. A fourth-order Hermite-Simpson collocation formula reconstructs a midpoint from the two endpoints and their spatial derivatives, then checks the integrated PDE over the recorded step. It evaluates the same mean-zero, dealiased 32-grid spatial operator as the teacher. Its time discretization differs from the teacher's ETDRK method, and has a measurable approximation error. It uses the known equation and rough starting states, with zero fine-reference labels.

A 953-parameter periodic convolutional correction receives the starting vorticity, original FNO prediction, their difference and the fixed forcing, normalized by the original training-set RMS. It has two width-eight tanh hidden layers and three-by-three kernels. The output starts at zero and is added to the FNO prediction. Mean-zero and spectral projections apply to every output. Inference evaluates the networks directly, with zero numerical time-stepper calls.

## Matched comparison

For each of three existing FNOs, the correction is first trained for 2,000 updates with the FNO frozen. Two continuations start from that same pair. Joint continuation updates both networks for another 2,000 updates; correction-only continuation updates only the correction for another 2,000. The FNO-only arm starts from the same original FNO and receives 4,000 equation-based updates. The main arms therefore receive 4,000 cumulative equation-based updates, with batch size four. The phase schedules and parameter counts differ, and update counts are matched rather than wall-clock cost.

The rough training set contains 128 flows with eight teacher steps, providing 1,024 starting states. Validation uses 256 starting states from 32 independent rough flows. Adam has norm-one clipping, a 100-update warmup and cosine decay, with peak learning rates 0.0001 for FNO parameters and 0.0003 for correction parameters. Validation equation mismatch is checked every 200 updates and selects checkpoints. Fine fields supply no checkpoint selection information. All 12 runs, including three correction pretraining runs, completed their fixed budgets. Summed training-run time was 229.0 seconds, including compilation and validation. Two workers overlapped parts of training.

## Fresh-flow evaluation

New test seed 20261203 supplies 32 independent multimode flows after the original rough-solver warmup. The primary score covers steps 1–20. A secondary 100-step forecast uses only the fixed first eight flows. The 96-grid ETDRK4 reference is independently checked against 128-grid, finer-time results on all 32 primary flows. Every fine solve starts from the same Fourier-interpolated coarse initial field. The refinement difference is 0.073% of the primary teacher-reference gap.

The primary score sums mean resolved-vorticity normalized RMSE over the 20 steps, divided by the teacher's corresponding total. Velocity and full-fine-field scores are secondary. The full-field score includes reference power outside the coarse representable band. Each model sees the same 32 test flows. Bootstrap intervals in results.csv resample whole flows, conditional on each trained model. Three-model ranges describe limited initialization variability.

| Method | Vorticity R20, median [range] | Velocity R20 | Full-field R20 | Single-flow step, ms |
|---|---:|---:|---:|---:|
| Original 32-grid solver | 1.0000 | 1.0000 | 1.0000 | 0.482 |
| 48-grid solver | 0.1226 | 0.1208 | 0.4784 | 3.010 |
| Original FNO | 1.1531 [1.1246, 1.1745] | 1.2348 [1.1927, 1.2825] | 1.1237 [1.1006, 1.1407] | 0.883 |
| Frozen FNO + correction, 2k | 1.1509 [1.1210, 1.1713] | 1.2338 [1.1900, 1.2781] | 1.1220 [1.0977, 1.1381] | 1.176 |
| Correction only, 4k total | 1.1499 [1.1201, 1.1714] | 1.2327 [1.1885, 1.2780] | 1.1212 [1.0970, 1.1382] | 1.196 |
| FNO only, 4k total | 1.1454 [1.1178, 1.1617] | 1.2265 [1.1860, 1.2637] | 1.1175 [1.0950, 1.1302] | 0.891 |
| Joint training, 4k total | 1.1447 [1.1196, 1.1635] | 1.2267 [1.1882, 1.2665] | 1.1171 [1.0966, 1.1318] | 1.183 |
| Fixed 0.95 teacher scaling | 0.9878 | 1.0618 | 0.9891 | — |
| Zero field | 4.1988 | 7.1347 | 3.6797 | — |

![Training and primary test results](results.png)

## Individual models and physical diagnostics

| Method | Seed | Primary R20 | Winning flows | Energy bias | Enstrophy bias | R100, first eight only |
|---|---:|---:|---:|---:|---:|---:|
| original | 0 | 1.1745 | 1/32 | -0.27% | 1.89% | 1.0819 |
| original | 1 | 1.1246 | 3/32 | 0.02% | 1.62% | 1.0241 |
| original | 2 | 1.1531 | 1/32 | -0.08% | 1.92% | 1.0596 |
| pre | 0 | 1.1713 | 1/32 | -0.19% | 1.94% | 1.0818 |
| pre | 1 | 1.1210 | 3/32 | -0.02% | 1.72% | 1.0283 |
| pre | 2 | 1.1509 | 1/32 | -0.18% | 1.95% | 1.0720 |
| joint | 0 | 1.1635 | 2/32 | -0.58% | 2.09% | 1.0908 |
| joint | 1 | 1.1196 | 3/32 | -0.54% | 1.85% | 1.0555 |
| joint | 2 | 1.1447 | 2/32 | -0.58% | 1.99% | 1.0820 |
| correction_only | 0 | 1.1714 | 1/32 | -0.10% | 2.00% | 1.0890 |
| correction_only | 1 | 1.1201 | 3/32 | -0.01% | 1.76% | 1.0263 |
| correction_only | 2 | 1.1499 | 1/32 | -0.21% | 1.90% | 1.0734 |
| emulator_only | 0 | 1.1617 | 2/32 | -0.54% | 2.10% | 1.0903 |
| emulator_only | 1 | 1.1178 | 3/32 | -0.55% | 1.76% | 1.0394 |
| emulator_only | 2 | 1.1454 | 2/32 | -0.56% | 1.93% | 1.0673 |

Kinetic-energy and enstrophy biases compare window means to the full fine reference. Spectra, correlations, per-flow primary errors and all prediction fields are retained. The fixed 0.95 scaling control was specified from earlier exploratory results and evaluated here without refitting. The zero-field control exposes long-horizon scores that reward losing physical structure. The 48-grid numerical control identifies whether retaining additional spatial information is more effective than adapting the emulator on the coarse equation.

## Speed

Timings use the median of 11 warmed and synchronized calls after all training workers exit. Both direct one-step and fully compiled 20-step forecasts are measured at batch sizes one and eight. Speedup above one means faster than the existing rough solver on this CPU.

| Method | Batch | One-step speedup | 20-step forecast speedup |
|---|---:|---:|---:|
| original | 1 | 0.5461 [0.5369, 0.5547] | 0.4181 [0.4119, 0.4309] |
| joint | 1 | 0.4074 [0.2863, 0.4107] | 0.3153 [0.2375, 0.3300] |
| correction_only | 1 | 0.4031 [0.3985, 0.4094] | 0.3279 [0.3198, 0.3281] |
| emulator_only | 1 | 0.5408 [0.5227, 0.5468] | 0.4219 [0.4208, 0.4223] |
| original | 8 | 0.6204 [0.6090, 0.6312] | 0.4970 [0.4933, 0.5025] |
| joint | 8 | 0.4148 [0.3372, 0.4471] | 0.3182 [0.2906, 0.3683] |
| correction_only | 8 | 0.4579 [0.4559, 0.4608] | 0.3852 [0.3831, 0.3863] |
| emulator_only | 8 | 0.6248 [0.6213, 0.6249] | 0.4961 [0.4961, 0.4965] |

A second benchmark used 21 interleaved solver/network repetitions for each seed and batch size, alternating order to check temporal benchmark variability. Its [paired measurements](interleaved_timing.csv) confirm the slowdown. The numerical baseline is the project's current spectral implementation. Hardware and implementation changes could alter these speed comparisons. The fine reference and 48-grid solver provide separate accuracy-cost comparisons.

## Numerical checks and limits

The new spatial PDE implementation agrees with the existing Exponax implementation within 9.54e-06 pointwise on pilot flows. An analytic forced shear-flow check gives collocation residual RMS 1.47e-07. A gradient-direction finite difference agrees with autodiff (0.00514854 versus 0.00514936). On pilot flows, teacher endpoint residual RMS is 0.00474315, and the time-refined coarse endpoint residual is 0.00335018. Thus the endpoint objective retains collocation approximation error even for accurate coarse trajectories.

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
