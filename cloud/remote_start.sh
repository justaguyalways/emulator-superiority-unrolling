#!/bin/bash
# Start (or continue) the queue on the cloud machine:  bash cloud/remote_start.sh [seeds] [runs at a time]
# Longest runs first, every run pinned to one core of its own (measured on a 16-core c7a.4xlarge: one run
# pinned to 1, 2, 3, 4 cores takes 65, 43, 32, 25 ms per U-Net update, so 16 one-core runs do the most work
# per hour; unpinned, 16 runs each start 80 threads and fight over the cores).
# Also starts the watchdog that stops the machine some hours after the queue has ended.
cd "$(dirname "$0")/.." || exit 1
source ./ampmix_local.env
mkdir -p "$AMPMIX_LOG_DIR" "$EMUSUP_RUNS_DIR"
if pgrep -f "ampmix_queue.py" > /dev/null; then
  echo "the queue is already running"; exit 0
fi
nohup "$AMPMIX_PYTHON" src/ampmix_queue.py --seeds "${1:-5}" --workers "${2:-16}" --order longest \
  --calm 1 --poll 10 --cores-per-run 1 >> "$AMPMIX_LOG_DIR/queue.out" 2>&1 &
echo "queue started (pid $!)"
if ! pgrep -f "remote_watchdog.sh" > /dev/null; then
  nohup bash cloud/remote_watchdog.sh >> "$AMPMIX_LOG_DIR/watchdog.out" 2>&1 &
  echo "watchdog started (pid $!)"
fi
