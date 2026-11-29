# Jointly training the Burgers emulator and correction network

Joint training achieved median one-step and 20-step error ratios of 0.0383 and 0.0466 relative to the original solver. Continuing correction-only training achieved 0.2651 and 0.2308. Training the emulator alone with the equation-based objective achieved 0.1069 and 0.1105.

## Fixed comparison

The joint and correction-only arms start from identical original UNets and the previously trained 8,000-update correction checkpoints. The joint arm updates both networks for another 8,000 updates. The correction-only arm updates only the correction for the same additional budget. This paired comparison isolates the effect of allowing the base emulator to change during continuation.

The emulator-only arm starts from the same original pretrained UNet and receives 16,000 equation-based updates. Thus all main arms have 16,000 cumulative equation-based updates, batch size 64, identical state distributions, three paired initialization seeds, and the same equation-based validation criterion. The two-stage and single-stage learning-rate schedules differ. Shared original teacher-imitation pretraining is additional and common to all arms. Update counts match; wall-clock training costs and trainable parameter counts differ. The pair has 33,626 parameters; the bare emulator has 27,193.

The original offline dataset supplies 10,000 states from 500 teacher trajectories (seed 310), and validation supplies 2,000 states from 100 trajectories (seed 311). Training minimizes the squared nonlinear implicit Burgers equation residual. Fine-reference labels supply zero training targets. Adam uses norm-one gradient clipping, a 300-update warmup and cosine decay. The base peak learning rate is 0.0001, and the correction peak is 0.0003. Validation is checked every 500 updates; the minimum validation-residual checkpoint is selected. Joint predictions pass through the emulator and correction, with full gradients through both. A separate check verifies that correction-only base weights remain exactly unchanged.

All nine prescribed new runs are retained. Training took 1332.3 seconds in total, including compilation, checkpointing and validation. Prior 8,000-update correction training and original emulator pretraining are additional.

## Fresh-wave accuracy and timing

Test seed 20261202 was fixed before evaluation. One-step tests use 200 fresh waves, and 20-step forecasts use the first 100. Every method follows its own previous predictions through the forecast. The scoring target is a double-precision converged solution of the same 60-point implicit discrete equation. Primary scores use mean absolute RMSE, divided by the corresponding original-solver mean. Ranges across the three models are descriptive. Bootstrap intervals in results.csv resample waves conditional on each frozen trained model.

| Method | One-step ratio, median [range] | 20-step ratio, median [range] | Single-wave step, ms |
|---|---:|---:|---:|
| Original solver | 1.0000 | 1.0000 | 0.562 |
| Two solver iterations | 0.4622 | 0.7086 | 0.817 |
| Four solver iterations | 0.2106 | 0.4134 | 1.346 |
| Previous frozen-base pair, 8k updates | 0.3062 [0.2858, 0.3516] | 0.2778 [0.2171, 0.3062] | 0.323 |
| Correction only, 16k total | 0.2651 [0.2503, 0.2875] | 0.2308 [0.1769, 0.2337] | 0.302 |
| Emulator only, 16k total | 0.1069 [0.1010, 0.1135] | 0.1105 [0.1064, 0.1228] | 0.208 |
| Joint training, 16k total | 0.0383 [0.0367, 0.0399] | 0.0466 [0.0437, 0.0503] | 0.301 |

![Training and fresh-wave results](results.png)

The previous-pair row evaluates the earlier models on the same new waves. Comparing joint training to continued correction-only training addresses the additional-training-budget confound. Comparing to the emulator-only row addresses how much the equation objective can achieve without a correction network.

| Arm | Seed | One-step ratio | 20-step ratio | Winning steps | Winning forecasts |
|---|---:|---:|---:|---:|---:|
| joint | 0 | 0.0383 | 0.0437 | 198/200 | 99/100 |
| joint | 1 | 0.0399 | 0.0503 | 198/200 | 96/100 |
| joint | 2 | 0.0367 | 0.0466 | 197/200 | 96/100 |
| correction_only | 0 | 0.2651 | 0.1769 | 193/200 | 90/100 |
| correction_only | 1 | 0.2503 | 0.2308 | 195/200 | 96/100 |
| correction_only | 2 | 0.2875 | 0.2337 | 195/200 | 95/100 |
| emulator_only | 0 | 0.1135 | 0.1064 | 195/200 | 93/100 |
| emulator_only | 1 | 0.1069 | 0.1105 | 197/200 | 94/100 |
| emulator_only | 2 | 0.1010 | 0.1228 | 191/200 | 94/100 |

## Inference speed

Each timing is the median of 31 warmed, synchronized calls on this CPU. Network predictions contain zero numerical solver calls. For forecasts, every method is compiled into a 20-step scan. A speedup above one indicates faster inference than the original solver. The table reports medians and ranges across initialization seeds. Batch size 64 exposes throughput behavior that differs from single-wave latency.

| Arm | Batch size | Step speedup | 20-step speedup |
|---|---:|---:|---:|
| joint | 1 | 1.8694 [1.8566, 1.8814] | 1.7621 [1.7602, 1.7626] |
| correction_only | 1 | 1.8637 [1.8124, 1.8728] | 1.7591 [1.7585, 1.7633] |
| emulator_only | 1 | 2.7014 [2.6869, 2.7014] | 3.2638 [3.2135, 3.2640] |
| joint | 64 | 0.6793 [0.6792, 0.6847] | 0.6496 [0.6460, 0.6555] |
| correction_only | 64 | 0.6864 [0.6847, 0.6893] | 0.6567 [0.6539, 0.6591] |
| emulator_only | 64 | 1.0906 [1.0883, 1.1024] | 1.0446 [1.0446, 1.0473] |

The speed comparison uses the project's current dense linear-solve implementation. Optimizing the numerical solver or changing hardware could change the comparison. These timings exclude optional certificates and host transfers.

## Scope and reproducibility

The study tests the existing Burgers parameter setting and first-Fourier-mode-plus-offset initial distribution, with later teacher-generated states available in training. Spatial refinement toward continuum truth, broader inputs and different equation parameters remain untested. Lower test error is an empirical result for the specified distribution. A guarantee for every input would require additional certification. Novelty of this particular two-network procedure remains unestablished. Related work includes [Physics-Informed Neural Operators](https://arxiv.org/abs/2111.03794).

Source hashes, data hashes, checkpoint histories, optimizer checkpoints, predictions, per-wave scores and timing measurements are retained. Joint base weights were checked to change during training, and correction-only base weights were checked to remain unchanged. All comparisons use the same inference functions and evaluation reference.

```sh
.venv/bin/python src/burgers_joint.py
.venv/bin/python src/analyze_burgers_joint.py
```

[Detailed scores](results.csv) · [Matched-seed comparisons](paired_comparisons.csv) · [Timings](timing.csv) · [Audit](audit.json) · [Verification](verification.json) · [Training and evaluation code](../../src/burgers_joint.py)
