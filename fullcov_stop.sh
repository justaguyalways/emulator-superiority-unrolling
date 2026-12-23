#!/bin/bash
# Stop the full-coverage queue and every run it started. Finished runs are kept; a run in progress continues
# from its last checkpoint the next time ./fullcov_start.sh is used. Touches nothing of the other study.
cd "$(dirname "$0")" || exit 1
source ./ampmix_local.env
: "${FULLCOV_LOG_DIR:?set FULLCOV_LOG_DIR in ampmix_local.env}"
mkdir -p "$FULLCOV_LOG_DIR"
touch "$FULLCOV_LOG_DIR/STOP"
for i in $(seq 1 45); do pgrep -f "fullcov_queue.py" > /dev/null || break; sleep 1; done
# fallback if the queue itself was killed earlier and left runs behind (possibly paused)
pkill -CONT -f "src/fullcov.py run" 2>/dev/null
pkill -TERM -f "fullcov_queue.py" 2>/dev/null
pkill -TERM -f "src/fullcov.py run" 2>/dev/null
sleep 1
pgrep -fl "fullcov_queue.py|src/fullcov.py run" || echo "nothing from the full-coverage study is running"
