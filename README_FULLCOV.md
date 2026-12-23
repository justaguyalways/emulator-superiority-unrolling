# Full-coverage training and testing: the Dilated ResNet (December 2026)

Branch `full-coverage-dilated-resnet`, built on `amplitude-mixing-unrolling` (and through it on the October
commit `8f066af` only). Code written and tested with small tests; **the experiment itself has not been run.**

## What this adds

The paper's strongest network, the Dilated ResNet (`Dil;2;32;2;relu`, the authors' setting), trained and
tested on data that varies along every axis on which the states of these problems differ. Training and
test waves are drawn from one generator (different seeds).

| Axis | How it is varied | Advection | Burgers |
|---|---|---|---|
| Size | amplitude uniform on a range | 0.5 to 1.5 | 0.5 to 1.5 |
| Which modes are present | a random non-empty subset of modes 1..kmax; the number of active modes is 1..kmax with equal chance | kmax = 5 | kmax = 1 (first mode only, see below) |
| Strength of each active mode | uniform in (-1, 1), as in the paper's multi-mode generator | yes | yes |
| Position (phase) of each mode | uniform in (0, 2 pi) | yes | yes |
| Mean | offset uniform in a range, before normalising | 0 (zero mean) | -0.5 to 0.5 |
| Shape over time | the teacher's own rollout states of every training wave, for the whole tested horizon, are training inputs | 100 steps | 20 steps |
| Number of training waves | | 600 | 2000 |
| Number of test waves | | 200 | 200 |

The paper's wave families are special cases of the generator (`fullcov;<lo>;<hi>;<kmax>;<offset>`): with all
modes active it reproduces exponax's multi-mode wave sample for sample; with kmax = 1 and offset 0.5 it
reproduces the paper's Burgers wave sample for sample; with kmax = 1 and offset 0 it is the single-mode
advection family.

**Why Burgers starts from first-mode waves only.** With richer starting waves the reference solver (implicit
upwind, Picard iteration, tolerance 1e-5) stops converging at the top of the amplitude range. Checked on 200
waves at amplitude 1.5 over 20 rollout steps (4,000 visited states):

| Modes allowed | States reaching the cap of 100 iterations | Still not converged with a cap of 400 | Largest change of the reference between the two caps |
|---|---|---|---|
| 1 | 0 (at most 76 iterations) | 0 | 0 |
| 2 | 4 | 2 | 1e-4 |
| 3 | 21 | 17 | 4e-2 |
| 4 | 46 | 37 | 5e-2 |

A reference that is not converged is not a ground truth, so the Burgers starting waves keep the paper's
first-mode family. Higher modes still enter the Burgers training set through the teacher's rollout states,
which steepen as they roll forward. The generator itself supports any kmax.

Everything else is the paper's: problems, teachers, reference solvers, optimiser and number of updates
(10,000 for advection, 100,000 for Burgers). Unrolled steps 1, 2 and 5; seeds change only the network's
starting weights, as in the other studies.

## What is measured for every run

1. **Same-distribution test.** Network error / teacher error on 200 test waves drawn like the training
   waves: pooled over the waves, and for every wave separately (median ratio, share of waves the network wins).
2. **Paper-family sweep.** The paper's own test waves at the eight amplitudes of the amplitude-mixing study
   (identical test waves, so the numbers are comparable with the other networks).
3. **Imitation.** (network vs teacher) / (teacher vs reference). A ratio near 1 in (1) or (2) shows the
   absence of superiority only if the network did learn its teacher; a badly trained network also scores
   above 1. Read this number first.
4. **Coverage of the network's own rollout states** by the training set.

Headline step, as in the amplitude-mixing study: advection at rollout step 100; Burgers summed over rollout
steps 1 to 10.

## Coverage of the test states by the training set (no training needed)

`python src/fullcov.py coverage --setting <setting>` follows the teacher's and the reference's rollouts from
both test sets and reports the share of visited states that lie inside the training inputs' range for each
of four descriptors (max |u|; mean; share of non-mean energy in modes 2 and above; share above kmax), and
the share that fall in a cell of a 10 x 10 grid (size x shape, size x mean) holding at least 5 training
inputs.

Result with the default settings (computed 2026-12-22; files `results/fullcov/coverage_<setting>.csv`).
Every visited test state is inside the training range of each single descriptor, except 0.12% of the
Burgers paper-family states for the mean. The joint checks:

| Setting | Training inputs | Test set | Rollout followed | Size x shape | Size x mean |
|---|---|---|---|---|---|
| Advection, explicit teacher | 60,000 | drawn like training | teacher | 99.2% | 100% |
| | | drawn like training | reference | 98.0% | 100% |
| | | paper's waves, eight amplitudes | teacher / reference | 100% / 100% | 100% / 100% |
| Advection, implicit teacher | 60,000 | drawn like training | teacher | 99.96% | 100% |
| | | drawn like training | reference | 97.0% | 100% |
| | | paper's waves, eight amplitudes | teacher / reference | 100% / 100% | 100% / 100% |
| Burgers | 40,000 | drawn like training | teacher | 99.7% | 100% |
| | | drawn like training | reference | 99.3% | 100% |
| | | paper's waves, eight amplitudes | teacher / reference | 99.8% / 98.9% | 99.9% / 99.8% |

The network steps from its own states, which follow the teacher's rollout if it has learned its teacher, so
the teacher rows are the relevant ones (99.2% to 100%). The reference rows are lower for the implicit
advection teacher because the exact solution keeps its size and its higher modes for all 100 steps, while
the teacher (and the training inputs) lose them. After training, each run also stores the coverage of the
states the trained network actually stepped from (`network_states_covered_*` in `fullcov_summary.json`).

For comparison, a training set like the paper's (unit-size first-mode waves, starting waves only) covers
under 30% of the test states in the size x shape check (checked on a reduced configuration in
`tests/test_fullcov_coverage.py`).

## Files

| File | Purpose |
|---|---|
| `src/fullcov.py` | wave generator, configurations, coverage report, evaluation, one run, a short benchmark |
| `src/fullcov_queue.py` | queue entry point; reuses the queue and memory guard of `ampmix_queue.py` |
| `src/fullcov_analyze.py` | tables (`results/fullcov/`) and one figure per network (`figures/fullcov/`) |
| `fullcov_start.sh`, `fullcov_stop.sh` | start and stop in the background |
| `tests/test_fullcov_*.py` | 44 tests (below) |

No existing file was changed.

## Running (later, not while the amplitude-mixing study runs)

`ampmix_local.env` must also define where this study's runs and logs go:

```sh
export FULLCOV_RUNS_DIR=<folder for the runs>
export FULLCOV_LOG_DIR=<folder for logs>
```

```sh
./fullcov_start.sh 3 2            # seeds 0 to 2, two runs at a time, Dilated ResNet
./fullcov_start.sh 3 2 Dil Conv   # the same regime for more networks (Dil, Conv, FNO, UNet)
./fullcov_stop.sh                 # stop; runs continue from their checkpoints at the next start
cat "$FULLCOV_LOG_DIR/status.txt"
source ampmix_local.env && EMUSUP_RUNS_DIR=$FULLCOV_RUNS_DIR $AMPMIX_PYTHON src/fullcov_analyze.py --seeds 3
```

`fullcov_start.sh` refuses to start while the amplitude-mixing queue or one of its runs is alive, and the
queue checks again itself. The two studies' start/stop scripts cannot signal each other's processes.

## Expected cost on this laptop

Measured on 30 updates each (2026-12-22, laptop lightly loaded, nothing else training):

| Run | Measured | Per run at the paper's number of updates | Peak memory |
|---|---|---|---|
| Dilated ResNet, advection, 1 unrolled step | 105 ms per update | 17 minutes (10,000 updates) | 0.7 GB |
| Dilated ResNet, Burgers, 1 unrolled step | 114 ms per update | 3.2 hours (100,000 updates) | 0.6 GB |

Not measured: 2 and 5 unrolled steps. If the cost grows in proportion to the number of unrolled steps (the
ConvNet's did in October; the U-Net's 5-step run cost 3.8 times its 1-step run), one seed is about 4.5 hours
for the two advection teachers and 20 to 26 hours for Burgers, so three seeds are roughly 75 to 90 hours of
computing, or about two days with two runs at a time and no pauses. The Burgers runs are the expensive part;
a GPU, fewer seeds, or dropping the 5-step Burgers run are the ways to shorten it.

## Tests

Run one file at a time (each loads JAX once; the largest peaks near 0.95 GB and takes under two minutes):

```sh
source ampmix_local.env
$AMPMIX_PYTHON -m unittest tests.test_fullcov_waves -v
$AMPMIX_PYTHON -m unittest tests.test_fullcov_eval -v
$AMPMIX_PYTHON -m unittest tests.test_fullcov_coverage -v
$AMPMIX_PYTHON -m unittest tests.test_fullcov_run -v
$AMPMIX_PYTHON -m unittest tests.test_fullcov_queue -v      # no JAX
$AMPMIX_PYTHON -m unittest tests.test_fullcov_analyze -v    # no JAX
```

What they establish (44 tests, all passing on 2026-12-22):

- **Waves** (`test_fullcov_waves`, 17 tests): with kmax = 1 and offset 0.5 the generator reproduces the
  paper's Burgers waves sample for sample; with all modes active it reproduces exponax's five-mode wave
  sample for sample; kmax = 1 without offset is the single-mode family with uniform position; amplitudes are
  uniform on 0.5 to 1.5; 1 to kmax active modes are equally likely, every mode and every pure single-mode
  wave occurs, nothing above kmax; strengths vary; means are zero for advection and symmetric for Burgers;
  deterministic; bad settings are rejected. The Dilated ResNet setting is the authors' string. Run names
  are unique and do not collide with the amplitude-mixing study, whose names are unchanged. Only the data
  fields differ from that study's configurations. Windows are consecutive teacher steps and cover every
  step that is tested.
- **Evaluation** (`test_fullcov_eval`, 6 tests): per-wave errors average to the pooled error; the teacher
  scores exactly 1 and copies itself (imitation 0); the reference scores 0 and its imitation ratio is 1; the
  pooled per-step errors equal emusup's standard evaluation; summary numbers on known errors; the
  paper-family sweep uses exactly the amplitude-mixing study's test waves.
- **Coverage and reference** (`test_fullcov_coverage`, 4 tests): descriptors of known states; shares on
  known sets; the report is high for this regime and low for a paper-like training set; the Burgers
  reference is converged on the regime's waves at amplitude 1.5.
- **End to end** (`test_fullcov_run`, 2 tests): a 40-update Dilated ResNet run on advection and on Burgers
  trains through the checkpointed loop, saves, evaluates and reloads; its pooled ratio equals the one
  emusup stored; the checkpoint is removed; a second call reuses everything.
- **Queue** (`test_fullcov_queue`, 9 tests): listing and run commands; refusal while the other study runs;
  neither study's stop script can match the other's processes; order, limits, pausing and the stop file
  with stand-in processes.
- **Analysis** (`test_fullcov_analyze`, 6 tests): tables on known numbers, the text, the figure.

Not verified: a full-length training run (by design, none was run), so there is no evidence yet on how
closely the Dilated ResNet copies its teacher in this regime with the paper's number of updates.
