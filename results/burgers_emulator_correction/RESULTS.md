# Correcting a frozen emulator while keeping prediction faster than the solver

Across three frozen UNets and their separately trained correction networks, median error ratios were 0.2957 for one step and 0.2940 for 20-step forecasts. Ratios use the original one-iteration solver as the denominator. Single-wave corrected prediction took 0.302 ms (median across models), compared with 0.551 ms for that solver.

For single-wave forecasts, this experiment meets both the speed and accuracy goals. At batch size 64, the current two-network implementation takes about 1.5 times the solver time per step and forecast. The speed advantage depends on workload.

## Prediction and training

The prediction pipeline takes the starting wave into a frozen UNet, then passes its output through a small learned correction. The network receives the initial wave, emulator prediction, their difference, and the emulator prediction's equation mismatch. Evaluating that mismatch uses a local stencil. Both networks are compiled together for timing and prediction. The inference pipeline contains zero numerical solver calls.

The frozen bases are the previously saved supervised one-step UNets, with initialization seeds 0, 1 and 2. Only a separate 6,433-parameter correction network is trained for each base. Each correction has three width-24 tanh hidden layers and periodic five-point convolutions, followed by a zero-initialized output layer. It starts by reproducing its frozen emulator. The same architecture and optimizer budget as the earlier solver-correction experiment were retained.

Training minimizes the squared mismatch with the nonlinear implicit discrete Burgers equation. Fine-reference targets supply zero training labels. The existing offline dataset contains 10,000 starting states from 500 teacher trajectories of length 20 (seed 310). Validation uses 2,000 states from 100 separate teacher trajectories (seed 311). Frozen-emulator predictions on these states are cached before correction training. There are 8,000 Adam updates per correction, batch size 64, learning-rate warmup to 0.001 followed by cosine decay, and gradient clipping at norm one. Checkpoint selection uses the lowest validation equation mismatch, checked every 500 updates. All three seeds are reported.

Total correction-training time, including caching frozen predictions, compilation and validation, was 79.0 seconds. Prior emulator training and construction of the reused teacher-state dataset are additional costs.

## Fresh test results

The test uses 200 waves from seed 20261201, specified before evaluation and distinct from all previous splits. The first 100 provide the 20-step forecast test. Each method predicts from its own previous output throughout a forecast. All inference uses float32, and scoring uses double-precision converged discrete solutions. The primary metric is mean absolute RMSE. The normalized-RMSE check gives one-step ratios of 0.278–0.345 and 20-step ratios of 0.218–0.333 across seeds, preserving the accuracy conclusion. Seed ranges below are descriptive.

| Method | One-step error ratio | 20-step error ratio | Single-wave time, ms |
|---|---:|---:|---:|
| Original solver | 1.0000 | 1.0000 | 0.551 |
| Two iterations | 0.4690 | 0.7482 | 0.819 |
| Four iterations | 0.2133 | 0.4310 | 1.346 |
| Frozen emulator | 1.0011 [1.0009, 1.0011] | 1.6017 [1.1050, 1.6294] | 0.261 |
| Emulator + correction | 0.2957 [0.2775, 0.3458] | 0.2940 [0.1842, 0.3032] | 0.302 |
| Solver + correction | 0.1559 [0.1194, 0.1569] | 0.0755 [0.0724, 0.0947] | — |

The solver-correction models from the prior experiment were also evaluated on the same new waves. Their timing is omitted because that combined pipeline was timed in the prior experiment. Accuracy entries above include every evaluated wave.

![Training and test results](results.png)

| Seed | One-step ratio | Wins over solver | 20-step ratio | Winning forecasts | Offline certified wins |
|---|---:|---:|---:|---:|---:|
| 0 | 0.2957 | 192/200 | 0.1842 | 91/100 | 191/200 |
| 1 | 0.2775 | 197/200 | 0.2940 | 97/100 | 197/200 |
| 2 | 0.3458 | 197/200 | 0.3032 | 94/100 | 197/200 |

The existing interval certificate was applied offline to the one-step predictions for diagnosis. Zero incorrect acceptances were observed. It adds substantial computation if used online. The speed measurements describe the two-network prediction pipeline. Individual accepted steps can be certified against the stated discrete equation, while fast unrestricted predictions and complete forecasts are supported by the empirical test results.

## Speed measurements

Each entry uses the median of 31 warmed, synchronized calls on this CPU. One-step measurements include both networks. Forecast timings compile all 20 steps into one scan for every method, including the solver. A speedup of two means twice as fast as the original solver. No host transfers or certificate checks are included for either prediction method. Batch measurements process independent waves together.

| Waves per batch | One-step speedup, median [range] | 20-step speedup, median [range] |
|---|---:|---:|
| 1 | 1.8227 [1.8182, 1.8318] | 1.7635 [1.7633, 1.7636] |
| 64 | 0.6784 [0.6773, 0.6806] | 0.6453 [0.6449, 0.6466] |

These are comparisons with the current project's dense linear-solve implementation. A specialized or optimized solver could change the speed comparison. Training cost is reported separately from prediction cost.

## Verification and scope

All three original frozen checkpoint hashes were checked before and after the experiment. Fused inference agreed with the unfused two-network pipeline within 1e-5 pointwise. The residual operator, gradient check and integer certificate reuse the verified Burgers correction components. The one-step high-precision reference residual was 3.04e-13. An independent nonlinear root solve agreed with ten scoring-reference states within 1e-9. The traced inference graph was checked for numerical solver primitives. Per-wave errors, bootstrap intervals conditional on each trained model, timing tables, trained corrections, final checkpoints, histories and prediction arrays are retained.

The original problem has 60 grid points, convection difficulty -8 and diffusion difficulty 0.2. Initial waves have one Fourier mode plus an offset, with later teacher states included in training. Broader starting distributions, parameters and continuum accuracy remain untested. The improvement uses knowledge of the governing equation beyond the original teacher-imitation objective.

Reproduce from the repository root with the existing environment.

```sh
.venv/bin/python src/burgers_emulator_correction.py
.venv/bin/python src/analyze_emulator_correction.py
```

[Detailed accuracy](results.csv) · [Timing measurements](timing.csv) · [Speedups](speedups.csv) · [Per-wave results](per_wave.csv) · [Audit](audit.json) · [Verification](verification.json) · [Training and evaluation code](../../src/burgers_emulator_correction.py)
