#!/bin/bash
# Stop the amplitude-mixing queue and every run it started. Finished runs are kept; a run in progress
# continues from its last checkpoint the next time ./ampmix_start.sh is used.
cd "$(dirname "$0")" || exit 1
source ./ampmix_local.env
touch "$AMPMIX_LOG_DIR/STOP"
for i in $(seq 1 45); do pgrep -f "ampmix_queue.py" > /dev/null || break; sleep 1; done
# fallback if the queue itself was killed earlier and left runs behind (possibly paused)
pkill -CONT -f "src/ampmix.py run" 2>/dev/null
pkill -TERM -f "ampmix_queue.py" 2>/dev/null
pkill -TERM -f "src/ampmix.py run" 2>/dev/null
sleep 1
pgrep -fl "ampmix_queue.py|src/ampmix.py run" || echo "nothing from the amplitude-mixing study is running"
