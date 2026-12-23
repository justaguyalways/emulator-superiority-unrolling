#!/bin/bash
# Start (or continue) the amplitude-mixing queue in the background.
#     ./ampmix_start.sh [seeds] [runs at a time]        default: 5 seeds, 2 at a time
# Finished runs are skipped and an interrupted run continues from its checkpoint, so this is safe to repeat.
# Paths come from ampmix_local.env (see README_AMPMIX.md). Progress: $AMPMIX_LOG_DIR/status.txt
cd "$(dirname "$0")" || exit 1
source ./ampmix_local.env
mkdir -p "$AMPMIX_LOG_DIR" "$EMUSUP_RUNS_DIR"
if pgrep -f "ampmix_queue.py" > /dev/null; then
  echo "the queue is already running (pid $(pgrep -f ampmix_queue.py | head -1))"; exit 0
fi
nohup "$AMPMIX_PYTHON" src/ampmix_queue.py --seeds "${1:-5}" --workers "${2:-2}" --keep-awake \
  >> "$AMPMIX_LOG_DIR/queue.out" 2>&1 &
echo "queue started (pid $!); progress: $AMPMIX_LOG_DIR/status.txt"
