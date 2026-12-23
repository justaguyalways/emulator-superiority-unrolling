#!/bin/bash
# Start (or continue) the full-coverage (Dilated ResNet) queue on a cloud machine:
#     bash cloud/remote_start_fullcov.sh [seeds] [cores spec]
# Longest runs first, every run pinned to cores of its own; the cores spec gives the long Burgers runs
# several cores each (default below), everything else one core.
# Also starts the watchdog that stops the machine some hours after the queue has ended.
cd "$(dirname "$0")/.." || exit 1
source ./ampmix_local.env
mkdir -p "$FULLCOV_LOG_DIR" "$FULLCOV_RUNS_DIR"
if pgrep -f "fullcov_queue.py" > /dev/null; then
  echo "the full-coverage queue is already running"; exit 0
fi
nohup "$AMPMIX_PYTHON" src/fullcov_queue.py --seeds "${1:-3}" --workers 16 --archs Dil --order longest \
  --calm 1 --poll 10 --pin --cores "${2:-burgers:5=3,burgers:2=2}" >> "$FULLCOV_LOG_DIR/queue.out" 2>&1 &
echo "full-coverage queue started (pid $!)"
if ! pgrep -f "remote_watchdog.sh" > /dev/null; then
  WATCH_PATTERN="fullcov_queue.py" WATCH_LOG_DIR="$FULLCOV_LOG_DIR" \
    nohup bash cloud/remote_watchdog.sh 3 48 >> "$FULLCOV_LOG_DIR/watchdog.out" 2>&1 &
  echo "watchdog started (pid $!)"
fi
