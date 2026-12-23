#!/bin/bash
# Start (or continue) the full-coverage (Dilated ResNet) queue on a cloud machine:
#     bash cloud/remote_start_fullcov.sh [seeds] [cores spec] [extra longer-trained runs]
# Longest runs first, every run pinned to cores of its own; the cores spec gives the long Burgers runs
# several cores each (default below), everything else one core. Measured on a 16-core c7a.4xlarge, Dilated
# ResNet: Burgers 1 unrolled step takes 363, 209, 161, 136 minutes on 1, 2, 3, 4 cores; Burgers 2 and 5 steps
# take 11 and 25.5 hours on one core; advection takes 48 minutes (1 step) to 3.5 hours (5 steps).
# The two shortest seed-0 runs start first as an early check of the whole set-up.
# Also starts the watchdog that stops the machine some hours after the queue has ended.
cd "$(dirname "$0")/.." || exit 1
source ./ampmix_local.env
mkdir -p "$FULLCOV_LOG_DIR" "$FULLCOV_RUNS_DIR"
if pgrep -f "fullcov_queue.py" > /dev/null; then
  echo "the full-coverage queue is already running"; exit 0
fi
nohup "$AMPMIX_PYTHON" src/fullcov_queue.py --seeds "${1:-3}" --workers 16 --archs Dil --order longest \
  --calm 1 --poll 10 --pin --cores "${2:-burgers:5=3}" \
  --first "explicit_cfl0.9:1:0,implicit_cfl3.0:1:0" --extra "${3:-}" >> "$FULLCOV_LOG_DIR/queue.out" 2>&1 &
echo "full-coverage queue started (pid $!)"
if ! pgrep -f "remote_watchdog.sh" > /dev/null; then
  WATCH_PATTERN="fullcov_queue.py" WATCH_LOG_DIR="$FULLCOV_LOG_DIR" \
    nohup bash cloud/remote_watchdog.sh 3 48 >> "$FULLCOV_LOG_DIR/watchdog.out" 2>&1 &
  echo "watchdog started (pid $!)"
fi
