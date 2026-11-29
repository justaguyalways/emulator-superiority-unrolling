# Learning to correct the Burgers solver

The correction model reduced mean one-step RMSE by 83.9% relative to the original teacher (median across three initializations). Over 20-step forecasts, it reduced mean RMSE by 92.5%. Each method follows its own previous prediction during those forecasts.

## How it was trained

The network receives the starting wave, the teacher's one-step prediction, their difference and the prediction's mismatch with the implicit Burgers equation. It outputs an adjustment to the teacher prediction. The last network layer starts at zero, giving exactly the teacher at initialization.

The training loss is the squared nonlinear equation mismatch of the corrected prediction. Accurate solutions supply no training targets and are used only for final evaluation. There are 500 training waves (seed 310) and 100 validation waves (seed 311). Each is evolved through 20 teacher steps, providing 10,000 training pairs and 2,000 validation pairs. This deliberately covers later, steeper states. The 6,433-parameter network uses three hidden layers of width 24, periodic five-point convolutions and tanh activations. Its receptive field spans 17 points. Each of three initializations receives 8,000 Adam updates with batch size 64, warmup to learning rate 0.001 and cosine decay. Checkpoint selection uses the lowest validation equation mismatch, checked every 500 updates.

Total measured training time across the three seeds was 78.8 seconds, including each run's compilation and validation. Dataset construction and test evaluation are additional.

## Accuracy on fresh waves

The test seed 20261130 was specified before evaluation and differs from all training, validation and previous experiment seeds. One-step testing uses 200 waves. The first 100 waves also supply 20-step forecasts. The primary metric here is mean absolute RMSE, divided by the corresponding teacher error. A ratio of 0.1 means one tenth of the teacher's error. Each wave contributes equally. The target is the converged solution of the same 60-point implicit discrete equation.

For three-seed methods the table reports median [minimum, maximum]. The ranges describe initialization variation.

| Method | One-step error ratio | 20-step error ratio |
|---|---:|---:|
| Original teacher | 1.0000 | 1.0000 |
| Two Picard iterations | 0.4706 | 0.7444 |
| Four Picard iterations | 0.2162 | 0.4397 |
| Frozen one-step UNet | 1.0004 [1.0002, 1.0009] | 1.5826 [1.0765, 1.6286] |
| Learned correction | 0.1614 [0.1226, 0.1634] | 0.0747 [0.0712, 0.0906] |

The normalized-RMSE check gives one-step ratios of 0.122–0.163 and 20-step ratios of 0.082–0.109 across correction seeds, preserving the conclusion with the earlier reporting convention.

The frozen UNet baseline uses the original supervised one-step checkpoints with initialization seeds 0, 1 and 2, evaluated on these same fresh waves. Its original training data and objective differ from the correction experiment.

![Training and fresh-test results](results.png)

## Per-seed wins and equation-based acceptance

| Seed | One-step ratio | Beats teacher | Beats two iterations | Certified against teacher | Certified-choice ratio | 20-step ratio | Better 20-step forecasts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.1226 | 197/200 | 183/200 | 196/200 | 0.1224 | 0.0747 | 99/100 |
| 1 | 0.1634 | 198/200 | 182/200 | 198/200 | 0.1634 | 0.0906 | 99/100 |
| 2 | 0.1614 | 198/200 | 183/200 | 198/200 | 0.1614 | 0.0712 | 99/100 |

The reused certificate computes 64 integer interval sweeps from the starting wave and checks whether the corrected prediction is better for every discrete solution in the resulting enclosure. Zero false acceptances were observed. These certificates apply individually to one step from a shared input. The 20-step scores are empirical accuracy measurements. The certified-choice ratio uses the original teacher whenever the check is inconclusive. The correction-only accuracy includes every wave, including any losses. Per-seed paired bootstrap intervals in results.csv resample whole waves 5,000 times, conditional on the fitted model.

## Runtime

Median of 31 warmed, synchronized calls on a single wave. All correction timings include computing the teacher, then applying the network. The final row includes the interval certificate. Correction-only timings describe empirical accuracy, while certified-choice use requires the additional check.

| Forecast method | Milliseconds per wave |
|---|---:|
| One Picard iteration | 0.585 |
| Two Picard iterations | 0.869 |
| Four Picard iterations | 1.374 |
| Teacher plus correction, seed 0 | 0.735 |
| Teacher plus correction, seed 1 | 0.719 |
| Teacher plus correction, seed 2 | 0.706 |
| Teacher plus correction and certificate, seed 1 | 3.852 |

The CPU implementation and dispatch costs affect these measurements. They support comparisons for this implementation and hardware.

## Numerical checks and interpretation limits

The implemented equation residual agrees with the original solver to maximum difference 4.47e-08. A finite-difference directional gradient agrees with autodiff (-0.02229586 versus -0.02229223). The zero-initialized correction reproduces the teacher exactly. The evaluation reference uses double precision and a maximum iterate-change tolerance of 1e-13; its one-step maximum equation residual was 3.23e-13. Checkpoint hashes, numerical preflight, per-wave errors, training curves and predictions are retained.

The result concerns the same discrete equation used by the teacher and reference. Spatial refinement toward the continuum solution, broader initial-condition distributions and other PDE parameters remain untested. Training has access to the governing equation, which supplies additional information beyond teacher imitation. The complete correction does not have a universal superiority guarantee. The acceptance certificate supplies a conditional guarantee for each accepted one-step prediction.

Reproduce from the repository root with the existing environment.

```sh
.venv/bin/python src/burgers_correction.py
.venv/bin/python src/analyze_burgers_correction.py
```

[Per-method results](results.csv) · [Per-wave errors and certificates](per_wave.csv) · [Normalized-error checks](normalized_metrics.csv) · [Experiment audit](audit.json) · [Training and evaluation code](../../src/burgers_correction.py)
