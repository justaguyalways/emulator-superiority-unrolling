# Amplitude-mixed training and testing, with unrolling (December 2026)

Branch `amplitude-mixing-unrolling`, built on the October commit `8f066af` only.

## The experiment

One rule for every run: the training waves have a random amplitude between 0.5 and 1.5, and the trained
network is tested on the test waves rescaled to eight amplitudes (0.5, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.5).
On top of that, each network is trained with 1, 2 and 5 unrolled steps (1 means no unrolling).

| Network | Problem | Teachers | What is new compared with October |
|---|---|---|---|
| FNO | linear advection | explicit (CFL 0.9), implicit (CFL 3.0) | more seeds (the October configurations, unchanged) |
| ConvNet | linear advection | explicit, implicit | unrolled steps 2 and 5, more seeds |
| U-Net | Burgers | one Picard iteration | everything: amplitude-mixed starting waves, and the teacher's next 20 states of every training wave are training inputs ("shape mixing"), so the training set is the same for every unroll length |

The ratio reported everywhere is network error / teacher error (below 1: the network beats its teacher).

Seeds follow the October convention: the seed changes the network's starting weights; the training waves,
the test waves and the batch order are the same for every seed.

## Files

| File | Purpose |
|---|---|
| `src/ampmix.py` | the configurations, the starting-wave generator with random amplitude, the amplitude sweep, checkpointed training |
| `src/ampmix_queue.py` | runs everything in the background, one process per run, with a memory guard |
| `src/ampmix_import_october.py` | copies the identical October runs instead of training them again |
| `src/ampmix_analyze.py` | tables (`results/ampmix/`) and figures (`figures/ampmix/`) |
| `src/ampmix_bench.py` | speed and memory of one configuration on this machine |
| `tests/test_ampmix*.py` | 58 tests (see below) |
| `src/emusup.py` | October code; two small changes: paths can be set from the environment, and the training routine called by `run()` is a module-level name so the checkpointed loop can be substituted |

## Running

Paths are read from `ampmix_local.env` (not committed). It must define:

```sh
export AMPMIX_PYTHON=<python of the project environment>
export EMUSUP_AUTHORS_EXP=<authors' repository>/code/experiments
export EMUSUP_RUNS_DIR=<folder for the runs>
export AMPMIX_LOG_DIR=<folder for logs>
export AMPMIX_OCTOBER_RUNS=<October results/runs folder>          # optional: reuse and regression tests
export AMPMIX_OCTOBER_SWEEP=<October results/eval_amplitude.csv>  # optional: regression tests
```

```sh
./ampmix_start.sh 5 2        # seeds 0 to 4, two runs at a time, in the background
./ampmix_stop.sh             # stop everything; runs continue from their checkpoints at the next start
cat "$AMPMIX_LOG_DIR/status.txt"                                   # progress and memory
source ampmix_local.env && $AMPMIX_PYTHON src/ampmix_analyze.py --seeds 5    # tables and figures so far
```

The queue starts a run only when macOS reports normal memory pressure, pauses all but one run at
"warning", pauses every run at "critical", and kills any run above 3 GB. With `--keep-awake` (used by
`ampmix_start.sh`) the laptop does not idle-sleep while the queue runs on mains power.

## Tests

```sh
source ampmix_local.env
$AMPMIX_PYTHON -m unittest discover -s tests            # about 10 minutes, peaks near 2.3 GB of memory
AMPMIX_SLOW=1 $AMPMIX_PYTHON -m unittest discover -s tests   # also retrains two October configurations
```

What they establish:

- The starting waves: amplitudes uniform on 0.5 to 1.5, same shapes as the paper's waves, identical to the
  October generator for advection.
- The configurations: names (and hashes) equal the October run folders; only the intended fields differ
  from the October Burgers setting.
- The training data: every window is consecutive teacher steps; the Burgers set contains steepened shapes.
- The amplitude sweep: the teacher scores exactly 1, the reference scores 0, a linear teacher's error
  scales with amplitude, amplitude 1 equals the standard evaluation, and a network that is right only at
  amplitude 1 is exposed.
- The Burgers reference solver is converged at every test amplitude (at most 76 of 100 iterations at 1.5).
- Agreement with October: the new sweep applied to the October networks reproduces the October amplitude
  table; retraining an October configuration reproduces its stored errors to 5e-8.
- Checkpointed training equals the single-pass training exactly, and a resumed run equals an
  uninterrupted one exactly.
- The queue: limits, pausing and resuming under memory pressure, the memory cap, the stop file.
- The analysis: averages, and the October averages (ConvNet 1.102 / 1.002, FNO 1.187 / 1.073).
