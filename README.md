# When can a neural emulator beat its teacher? Unrolling and correcting PDE forecasts

CMU 10-749 "AI for Scientific Computing" (Fall 2026), course project.
Abhinav Raghuvanshi (`araghuva`) and Poornash Anandan Sangeetha (`aanandan`).

[Final report (PDF)](reports/final_report.pdf) · [LaTeX source](reports/final_report.tex) ·
[final presentation (slides and study guide)](https://github.com/justaguyalways/emulator-superiority-final-presentation) · [midway report](reports/midway_report_story.pdf)

Reproduction and extension of Koehler & Thuerey, *Neural Emulator Superiority: When Machine Learning for PDEs
Surpasses its Training Data* (NeurIPS 2025, arXiv:2510.23111).

**Question.** An emulator trained only on a cheap, inaccurate solver (its *teacher*) can be more accurate than
that solver. When does this happen, and can one rely on it?

**Answer in five lines.**

1. *Linear advection.* Superiority survives unrolled and solver-in-the-loop training. It comes from inputs that the
   training data never show (other wave amplitudes), and a 5 % amplitude change turns it into a disadvantage.
2. *Burgers flow, imitation.* Better imitation brings the error to the teacher's level, not below. A proved
   per-input certificate recognizes individual wins, but selecting them lowers the error by only 0.17 %.
3. *Burgers flow, equation training.* Training on the teacher's discrete equation, without accurate labels, reaches
   4.7 % of the teacher's 20-step error.
4. *Cost.* At equal accuracy this is faster than the teacher's dense solver, but slower than a tridiagonal one.
5. *2D forced flow.* The same method fails (ratio 1.14), because the teacher's main error, its coarse grid, is
   invisible to the coarse equation.

## Where each result of the final report comes from

Run every command from the repository root inside the environment described below. Nothing in this table retrains
a network; the archived data are included in the repository.

| Item in the report | Command | Archived data |
|---|---|---|
| Section 4.1, reproduction | `python src/analyze.py` (needs the authors' repository) | `results/summary.md` |
| Table 2, Figure 1 | `python src/plot_final_report.py` (also prints the table values) | `results/runs/`, `results/eval_amplitude.csv` |
| Section 4.1, locking check | `python src/advection_lock.py` | `results/advection_lock/` (weights and `lock.csv`) |
| Section 4.1, amplitude-only prediction | `python src/analyze.py` | `results/mechanism_table.csv` |
| Table 3, shared trajectories, same-weight scaling | `python src/analyze_extension.py` | `results/extension_2026_11_22/` |
| Section 4.2, Burgers imitation | `python src/analyze_extension.py` | `results/extension_2026_11_22/` |
| Section 4.2, certificate | `python src/burgers_frozen_certificate.py` | `results/burgers_frozen_certificate/` |
| Table 4, learned methods | `python src/burgers_joint.py && python src/analyze_burgers_joint.py` | `results/burgers_joint/` |
| Table 4, Picard 9/13 and teacher + corrector; Figure 2 | `python src/burgers_cost_accuracy.py`, then `python src/plot_final_report.py` | `results/burgers_cost_accuracy/` |
| Section 4.4, 2D imitation | `python src/evaluate_turbulence.py && python src/analyze_turbulence.py` | `results/turbulence_2d_2026_11_23/` |
| Section 4.4, 2D residual training; Figure 3 | `python src/turbulence_joint.py evaluate && python src/analyze_turbulence_joint.py`, then `python src/plot_final_report.py` | `results/turbulence_joint/` |
| Table 5, 2D adaptation arms and secondary metrics | `python src/analyze_turbulence_joint.py` | `results/turbulence_joint/results.csv` |
| Appendices A--B, discrete solves, certificate and residual-training protocols | See the certificate, joint-training and 2D commands above | `src/burgers_frozen_certificate.py`, `src/burgers_joint.py`, `src/turbulence_joint.py` and their result archives |
| The PDF | `cd reports && latexmk -pdf final_report.tex` | `reports/figures/`, `reports/neurips_2026.sty` |
| Final presentation: slides and study guide | In the [presentation repository](https://github.com/justaguyalways/emulator-superiority-final-presentation): `make figures` (runs `src/plot_talk.py` here), then `make` | The archives above |

`results/burgers_cost_accuracy/` holds timings for two JAX versions on one Apple M1 CPU, because the ranking of the
methods depends on the software: `timing_jax0.4.38.csv` is the pinned environment (Figure 2) and
`timing_jax0.11.2.csv` the newer one quoted in the text. Accuracies agree with the archive to about 1e-8 in both.

## Environment

Python 3.12 and the pinned dependencies. The authors' repository has no licence and is not redistributed here; it is
used only for its initial-condition generator and solver parser.

```bash
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-extension.txt
mkdir -p repos
git clone https://github.com/tum-pbs/emulator-superiority repos/emulator-superiority
git -C repos/emulator-superiority checkout 461eb07d2714c958d43d4821abc78f2d31efff97
```

The midway cohort (`results/runs/`, 137 runs) was trained with JAX 0.11.2; all later studies use the pinned
environment (JAX 0.4.38). The two cohorts are never pooled. No data need to be downloaded: the scripts generate all
training and test data from fixed seeds.

## Layout

| path | what |
|---|---|
| `src/emusup.py`, `src/run_sweep.py`, `run_grid.sh` | midway runner, experiment grids and launcher |
| `src/analyze.py`, `src/eval_amplitude.py`, `src/advection_lock.py` | advection tables, rescaled-test evaluation, locking diagnostic |
| `src/extension_study.py`, `src/analyze_extension.py`, `src/homogeneity_control.py` | follow-up advection controls and Burgers imitation |
| `src/burgers_frozen_certificate.py` | per-input certificate |
| `src/burgers_correction.py`, `src/burgers_emulator_correction.py`, `src/burgers_joint.py` | residual-trained correction and joint training |
| `src/burgers_cost_accuracy.py` | cost at equal accuracy, dense and tridiagonal solvers |
| `src/turbulence_*.py`, `src/train_turbulence.py`, `src/evaluate_turbulence.py` | 2D forced flow |
| `src/plot_final_report.py` | all figures of the final report |
| `results/` | archived per-run results, trained models and audits |
| `figures/`, `src/fig_report.py`, `src/fig_story.py` | midway diagnostics and figures |
| `EXPERIMENT_PLAN.md`, `TURBULENCE_EXPERIMENT_PLAN.md` | protocols written before the follow-up results |

The midway cohort is stored as summaries, per-step metrics and gain diagnostics. Its trajectories and most weights
are not included; the weights needed for the locking diagnostic are in `results/advection_lock/`. The follow-up
studies include weights, optimizer states and data.

# Detailed records

## Retraining the midway cohort

```bash
python src/run_sweep.py --grid midterm_fno --dry-run   # list configurations
./run_grid.sh midterm_fno                              # run (cached by name)
python src/analyze.py && python src/eval_amplitude.py
```

## Midway protocol (paper's Sec. 4.1 unless stated)

* 1D linear advection on 100 periodic points; explicit first-order upwind at CFL 0.9 or
  implicit first-order upwind at CFL 3.0; reference: exact ETDRK solution.
* Training data: 300 single-mode initial conditions of amplitude exactly 1, rolled out N
  steps by the low-fidelity solver. Adam, 10 000 steps, warm-up-cosine schedule, batch 32.
* Emulators: ConvNet (31.8k parameters) and FNO (32.5k), as in the paper.
* Recipes: one-step (N = 1); data-unrolled `sup;N`; solver-in-the-loop `div;N` without (NOG)
  and with (WIG) gradients through the solver; N in {2, 5, 10}; 3 seeds per cell.
* Metric: superiority(t) = RMSE(emulator rollout)(t) / RMSE(solver rollout)(t), both
  against the exact solution, 10 test initial conditions, 200 steps.
* Controls: knife-edge test (test amplitude rescaled), random-amplitude training
  (U(0.5, 1.5)), one-step training on 10-step trajectories, multi-mode test, Burgers.

## November 22 extension (completed)

The focused extension is specified in [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md).
All 66 primary configurations completed their full budgets with finite rollouts;
the separate calibration brings the fresh total to 67. The completion,
source hashes, unchanged historical summaries, and common teacher baselines are
verified in `results/extension_2026_11_22/audit.json`.
It runs 36 ConvNet amplitude-control cells, 18 FNO cells using the same five-step
teacher trajectories, and 12 UNet Burgers cells. Each comparison uses three
initialization seeds. One additional FNO calibration is retained separately.
All primary baselines are freshly trained: historical and new environments are
not numerically interchangeable and their results are not pooled.

Use Python 3.12 and the pinned dependencies in `requirements-extension.txt`.
The authors' dependency is pinned to commit
`461eb07d2714c958d43d4821abc78f2d31efff97` under the existing ignored `repos/`
directory. The current execution uses CPU JAX; workers are independent processes.
Run one pool at a time. Completed cells are skipped; unfinished cells resume their
saved weights **and Adam state** if configuration and source hashes match.

```bash
.venv/bin/python -m pip install -r requirements-extension.txt
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/validate_extension.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/run_extension_pool.py --workers 6
.venv/bin/python src/study_status.py

# Frozen-model diagnostics after training; these never select checkpoints.
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/homogeneity_control.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/common_teacher_fit.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/burgers_metric_sensitivity.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/diagnose_teacher_coverage.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/analyze_extension.py
.venv/bin/python src/audit_extension.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/export_extension_report.py
```

[Extension results](results/extension_2026_11_22/RESULTS.md) contain the complete
tables, figures, interpretation, and report-ready paragraphs.
The [extension PDF](results/extension_2026_11_22/Experiment_Results.pdf) and
[original midway report](reports/midway_report_story.pdf) are included.
The final PDF exporter also requires a reviewed `DISCUSSION.json` and all
prescribed outcomes. Seed ranges are descriptive, and conditional test-example
bootstrap intervals do not replace variability across training seeds.

Configurations, metrics, binned training curves, frozen-model diagnostics,
per-example errors, and numerical-validation records are retained with the
extension results. Full weights, optimizer checkpoints, trajectories, loss arrays,
and execution logs for all 67 fresh runs are included in the repository. The
cached numerical results suffice to regenerate the tables and figures; the saved
weights support reevaluation on new inputs. See the plan for the distinctions between total-error
ratios, individual rollout-step ratios, and the converged discrete Burgers
reference.

The exact numerical sources executed for the fresh runs are preserved in
`results/extension_2026_11_22/source_snapshot/`. After training finished, the live
runner received a serialization-only fix for nested nonfinite JSON values;
it does not change training or evaluation. Existing results retain their original
source hashes. Interrupted workers resumed saved Adam state; the resume check
in `validation.json` agrees exactly with uninterrupted updates.

## 2D forced-flow extension (completed November 24)

The fixed protocol is in [TURBULENCE_EXPERIMENT_PLAN.md](TURBULENCE_EXPERIMENT_PLAN.md).
All 12 prescribed FNO models completed 12,000 updates each with finite 100-step
forecasts: two independent 128-flow training datasets, three initialization seeds,
and supervised one-step versus four-step training on shared eight-step trajectories.
Training, warmup, and validation use only the rough solver. Testing uses 64 held-out
flows and an independently refined numerical reference.

The physical problem is periodic 2D incompressible Navier-Stokes with Kolmogorov
forcing, viscosity 0.01, scalar drag -0.1, and forcing-based Re=100. The rough
solver uses 32x32 points; references use 96x96 and 128x128. The initial fields have
multiple modes and naturally varying heights. This is a modest-Re forced-flow
study, without a claim to a developed inertial range or high-Re turbulence.

**Finding:** no model beats its teacher on the predefined 20-step score. Median
error ratios are 1.127 (one-step training) and 1.160 (four-step). The 48-grid
numerical control gives 0.121, while time refinement on the same 32-grid gives
0.999, indicating a dominant spatial-resolution effect in this comparison.
A zero-field control scores 0.885 in the later window despite zero energy,
demonstrating a limitation of long-horizon pointwise superiority metrics.

The [2D report](results/turbulence_2d_2026_11_23/Turbulence_2D_Results.pdf) and
[complete results](results/turbulence_2d_2026_11_23/RESULTS.md) include seed and
dataset ranges, conditional trajectory bootstraps, field and velocity errors,
energy/enstrophy/spectrum checks, fixed-example plots, and error decomposition.
The 2D implementation is independent of the authors' unlicensed repository.

```bash
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/turbulence_data.py coarse
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/turbulence_data.py reference
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/validate_turbulence.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/run_turbulence_pool.py --workers 3
.venv/bin/python src/turbulence_status.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/evaluate_turbulence.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/turbulence_long_reference.py
# Benchmark after training workers have finished.
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/benchmark_turbulence.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/audit_turbulence.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/analyze_turbulence.py
MPLCONFIGDIR=/tmp/emusup-mpl .venv/bin/python src/export_turbulence_report.py
```

Use the pinned dependencies in `requirements-extension.txt`. Numerical validation
caught a doubled-drag convention in Exponax 0.1.0; the 2D subclass applies the
declared scalar drag once and passes analytic decay and forcing checks. All main
data were regenerated after that preflight correction. Earlier preflight artifacts
are quarantined separately and are excluded from main results.

`results/turbulence_2d_2026_11_23/audit.json` verifies the full grid, budgets,
source/data/model hashes, score reconstruction, full-field projection identity,
and spectral energy consistency. Final weights, optimizer checkpoints, data,
losses, per-example metrics, and the executed numerical sources are retained.
Checkpoint resumption was validated against uninterrupted Adam updates.


## Correction and joint-training experiments

The [six-page report](reports/Emulator_Correction_Experiments.pdf) explains the
intuition, equations, experimental setup and results of the five follow-up studies.

| Study | Results |
|---|---|
| Certifying frozen Burgers predictions | [Results and certificate](results/burgers_frozen_certificate/RESULTS.md) |
| Correcting the Burgers solver | [Results](results/burgers_correction/RESULTS.md) |
| Correcting a frozen Burgers emulator | [Results](results/burgers_emulator_correction/RESULTS.md) |
| Jointly training the Burgers emulator and correction | [Matched comparisons](results/burgers_joint/RESULTS.md) |
| Transferring joint training to 2D forced flow | [Results and limits](results/turbulence_joint/RESULTS.md) |

Each study retains its trained weights, predictions, numerical checks and timing
records. The experiment scripts and report exporters are in `src/`. The combined
report can be rebuilt with `.venv/bin/python src/export_correction_report.py`.


### Reproducing the final report's correction results

Use a fresh clone for reevaluation. The scripts write measurements into the
corresponding results directories, and CPU timings depend on the machine.
Set up the environment as described above.

The [Burgers](results/burgers_joint/results.csv) and
[2D](results/turbulence_joint/results.csv) tables contain one row per method and
seed. The headline learned scores for the two joint-training experiments are medians over the three
seed rows for the named method. For new measurements from the archived models:

```sh
python src/burgers_joint.py
python src/verify_burgers_joint.py
python src/analyze_burgers_joint.py

python src/turbulence_joint.py evaluate
python src/benchmark_turbulence_joint.py
python src/verify_turbulence_joint.py
python src/analyze_turbulence_joint.py
```

The Burgers runner reuses completed training checkpoints. To reproduce the
experimental sequence, use the 1D and 2D pretraining commands above, followed
by the commands in the five linked study records. The Burgers correction runner
generates the training and validation states from seeds 310 and 311 when its
teacher-data cache is absent. The 2D transfer runner provides `test-data` for
the fresh-flow reference set and `train --arm ... --seed ...` for each training
phase. The records identify which checkpoints initialize each arm. Data,
weights and recorded machine timings for both joint comparisons are included in
the repository.
