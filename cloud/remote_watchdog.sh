#!/bin/bash
# Cost guard for the cloud machine. Stops the machine (its disk and results are kept) either
#   GRACE_HOURS after the queue has ended, or
#   MAX_HOURS after this script started, whichever comes first.
# A file named KEEP_RUNNING in the log folder disables it.
# WATCH_PATTERN (the queue's process name) and WATCH_LOG_DIR choose which study is watched.
GRACE_HOURS=${1:-3}
MAX_HOURS=${2:-30}
source "$(dirname "$0")/../ampmix_local.env"
PATTERN=${WATCH_PATTERN:-ampmix_queue.py}
LOG_DIR=${WATCH_LOG_DIR:-$AMPMIX_LOG_DIR}
start=$(date +%s)
hours_since() { echo $(( ($(date +%s) - $1) / 3600 )); }
sleep 120
while pgrep -f "$PATTERN" > /dev/null; do
  if [ "$(hours_since "$start")" -ge "$MAX_HOURS" ]; then
    echo "$(date) time limit of $MAX_HOURS hours reached; stopping the machine (runs keep their checkpoints)"
    [ -f "$LOG_DIR/KEEP_RUNNING" ] || sudo shutdown -h now
    exit 0
  fi
  sleep 60
done
ended=$(date +%s)
echo "$(date) queue ended; the machine stops in $GRACE_HOURS hours unless the queue is started again"
while [ "$(hours_since "$ended")" -lt "$GRACE_HOURS" ]; do
  pgrep -f "$PATTERN" > /dev/null && exec bash "$0" "$GRACE_HOURS" "$MAX_HOURS"
  sleep 60
done
[ -f "$LOG_DIR/KEEP_RUNNING" ] && { echo "$(date) KEEP_RUNNING present; not stopping"; exit 0; }
echo "$(date) stopping the machine"
sudo shutdown -h now
