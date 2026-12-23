#!/bin/bash
# Start (or continue) the full-coverage queue in the background.
#     ./fullcov_start.sh [seeds] [runs at a time] [networks...]      default: 3 seeds, 2 at a time, Dil
# Finished runs are skipped and an interrupted run continues from its checkpoint.
# It will not start while the amplitude-mixing study is running: the two must not share this laptop.
cd "$(dirname "$0")" || exit 1
source ./ampmix_local.env
: "${FULLCOV_RUNS_DIR:?set FULLCOV_RUNS_DIR in ampmix_local.env}"
: "${FULLCOV_LOG_DIR:?set FULLCOV_LOG_DIR in ampmix_local.env}"
if pgrep -f "ampmix_queue.py" > /dev/null || pgrep -f "src/ampmix.py run" > /dev/null; then
  echo "the amplitude-mixing study is still running; not starting (wait for it, or stop it with ./ampmix_stop.sh)"
  exit 1
fi
if pgrep -f "fullcov_queue.py" > /dev/null; then
  echo "the full-coverage queue is already running (pid $(pgrep -f fullcov_queue.py | head -1))"; exit 0
fi
mkdir -p "$FULLCOV_LOG_DIR" "$FULLCOV_RUNS_DIR"
seeds="${1:-3}"; workers="${2:-2}"
if [ $# -gt 2 ]; then shift 2; archs=("$@"); else archs=(Dil); fi
nohup "$AMPMIX_PYTHON" src/fullcov_queue.py --seeds "$seeds" --workers "$workers" --archs "${archs[@]}" --keep-awake \
  >> "$FULLCOV_LOG_DIR/queue.out" 2>&1 &
echo "full-coverage queue started (pid $!); progress: $FULLCOV_LOG_DIR/status.txt"
