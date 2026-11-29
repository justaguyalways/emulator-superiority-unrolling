# Can we recognize when a frozen Burgers emulator beats its teacher?

On 100 fresh starting waves, an equation-based check identified all 541 occasions on which one of 12 frozen UNets beat the one-iteration solver. It made zero incorrect acceptances. Choosing the emulator only on those occasions reduced mean one-step error by **0.17%**. Giving the solver one extra Picard iteration reduced the same error by **52.33%** and took less time than the certified selection. The check establishes that individual wins can be recognized. The available gains from the existing model predictions are small.

## What was measured

Each method predicted one step from the same 60-point starting field. The primary set used 100 fresh waves (generator seed 20261129) drawn from the original first-mode-plus-offset distribution. A replication used the prior 100 test waves (seed 20). All 12 checkpoints were included: three initializations for each of supervised training at one, two and five steps, and two-step solver-in-the-loop training with gradients. All weights were frozen. No correction model was fitted.

The target is the converged solution of the existing implicit **discrete** Burgers equation. Each wave's error is the grid root-mean-square error (RMSE). The error ratio divides the mean RMSE of a method by the mean RMSE of the one-iteration teacher. Each model contributes equally to the model averages. The 12 models share each wave. The 95% intervals below resample whole waves 10,000 times, keeping the frozen models together. They describe uncertainty across waves drawn from this generator.

| Method | Fresh error ratio [95% interval] | Earlier test set | Single-wave CPU time |
|---|---:|---:|---:|
| Teacher, one Picard iteration | 1.0000 | 1.0000 | 0.57 ms |
| Frozen UNet alone | 1.0008 [1.0003, 1.0015] | 1.0028 | 0.21 ms |
| Certified choice, 64 sweeps | 0.9983 [0.9980, 0.9985] | 0.9983 | 4.08 ms |
| Solver, two Picard iterations | 0.4767 [0.4516, 0.4998] | 0.4731 | 0.90 ms |
| Hindsight choice between each UNet and the teacher | 0.9983 | 0.9983 | Requires the reference |

The hindsight row is a ceiling on the benefit of *selecting between the two fixed predictions for each model and wave*. It says nothing about how accurate a newly trained prediction could be. A second Picard iteration beat the teacher on all 200 waves. It also beat every UNet on every tested wave. Timings are medians of 31 warmed, synchronized single-wave calls on this CPU. The hybrid includes the teacher, one UNet, transfers to NumPy, interval computation and selection. An optimized compiled interval implementation could have different timing.

| One-step comparison | Fresh waves | Earlier test waves |
|---|---:|---:|
| Times a UNet actually beat the teacher | 541 / 1,200 | 554 / 1,200 |
| Wins recognized by the global contraction test | 0 | 0 |
| Wins recognized after 1, 4 or 16 interval sweeps | 0 at each budget | 0 at each budget |
| Wins recognized after 64 interval sweeps | 541 / 541 | 553 / 554 |
| Incorrect acceptances after 64 sweeps | 0 | 0 |

## How a win can be certified

**Intuition.** Start by bounding each of the 60 unknown values in the next wave between the smallest and largest values in the starting wave. The implicit equation says that each new value is a weighted average of the old value at its location and the two new neighboring values. That information narrows the allowable range at each location. After enough passes, ask whether the emulator is closer than the teacher for *every* solution still inside those ranges. If so, accept the emulator. Otherwise, use the teacher. The decision uses the starting field, both candidate predictions and the stencil. The separately converged solution is used to grade the outcome.

**Why the original proposed test was inconclusive.** Let \(G_x(v)=A(v)^{-1}x\) be one Picard update for a fixed input \(x\). The frozen matrix has nonpositive off-diagonal entries, row sum one and a strictly dominant diagonal. Its inverse preserves constants and is nonnegative. Thus its induced infinity norm is one, and every entry of \(G_x(v)\) lies in the range of \(x\). Subtracting two frozen equations gives a global Lipschitz upper bound \(q=16(\max x-\min x)\) in the infinity norm: each of the two wind coefficients varies by at most eight times the change in the wind field, and each neighboring difference in the solved field is at most the range of \(x\). This sufficient bound was below one on zero fresh waves and one historical wave. On that historical wave the two-sided residual bounds, with the infinity-to-Euclidean norm conversion, accepted no model. A bound greater than one is inconclusive about whether a sharper contraction estimate exists.

**Why the interval test works.** For the project's viscosity and convection settings, define the two weights at grid point \(i\) by

\[
a=0.1+4\max(y_i+y_{i-1},0),\qquad
b=0.1+4\max(-y_i-y_{i+1},0).
\]

The implicit equation at that location is

\[
y_i=\frac{x_i+a y_{i-1}+b y_{i+1}}{1+a+b}.
\]

All weights are nonnegative and grid indices wrap periodically. At the global maximum or minimum of a solution this weighted-average identity gives the initial enclosure. For each subsequent sweep, enclose both weights using the current boxes. For fixed weights the expression increases with both neighbors. For fixed neighbors and one fixed weight it is monotone or constant in the other weight. The four corner combinations of the weight intervals therefore enclose all possible values, even when the neighbors and the weights are correlated. Intersect with the preceding box and repeat. Induction preserves every solution of the stated discrete equation.

For teacher \(s\), emulator \(m\), and any enclosed solution \(y\), the difference in squared errors is \(\sum_i(s_i-m_i)(s_i+m_i-2y_i)\). Bound each product from below over its intervals. A strictly positive lower bound guarantees smaller RMSE for the emulator. The implementation uses outward rounding to a grid of spacing \(2^{-24}\), integer arithmetic for the four weight corners, and exact integer comparisons. Inputs and candidate magnitudes are checked against 1.5 before conversion. The stencil numerator and summed gap products fit in signed 64-bit integers at the tested grid size (60). This guarantee concerns the specified real-arithmetic discrete equation and compares the actual stored floating-point predictions as inputs.

## Verification and reproduction

The scoring reference used a separate double-precision Picard solve from the original input, stopping at a maximum iterate change below \(10^{-13}\). On both sets the maximum nonlinear residual was below \(3.3\times10^{-13}\). Independent stencil calculations agreed with the project's float32 teacher and two-iteration implementation to within \(6\times10^{-7}\) pointwise. Every retained interval enclosed the high-precision reference to the validation tolerance. Evaluating against the original reference implementation changed zero win labels. The historical UNet first-step errors reproduced the archived per-example normalized errors within \(10^{-5}\).

Run from the repository root with the existing project environment:

```sh
.venv/bin/python src/burgers_frozen_certificate.py
```

[Per-model results](per_model.csv) · [All model–wave comparisons](one_step_pairs.csv) · [Validation, timings and model hashes](audit.json) · [Experiment code](../../src/burgers_frozen_certificate.py)
