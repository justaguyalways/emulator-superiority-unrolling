#!/bin/bash
# Runs next to the budget queue. When the queue has ended (or after MAX_HOURS): score every snapshot, copy
# everything to S3 one last time, leave a DONE marker there, and shut the machine down (which deletes it when
# it was launched with shutdown behaviour "terminate"). A file KEEP_RUNNING in the log folder prevents the
# shutdown.
EXTRA="$1"
MAX_HOURS=${2:-12}
cd "$(dirname "$0")/.." || exit 1
source ./ampmix_local.env
ROOT=$(dirname "$FULLCOV_RUNS_DIR")
AWS="$HOME/emusup-venv/bin/aws"
start=$(date +%s)
sleep 180
while pgrep -f "fullcov_queue.py" > /dev/null; do
  [ $(( ($(date +%s) - start) / 3600 )) -ge "$MAX_HOURS" ] && { echo "$(date) time limit reached"; break; }
  sleep 60
done
echo "$(date) queue ended; scoring snapshots"
export EMUSUP_RUNS_DIR=$FULLCOV_RUNS_DIR
echo "$EXTRA" | tr ',' '\n' | while IFS=: read -r arch setting steps seed updates; do
  [ -n "$arch" ] && echo "--arch $arch --setting $setting --N $steps --seed $seed --updates $updates"
done | xargs -P 8 -L 1 "$AMPMIX_PYTHON" src/fullcov_training_curve.py score >> "$FULLCOV_LOG_DIR/score.out" 2>&1
echo "$(date) scoring ended; last copy to S3"
touch "$FULLCOV_LOG_DIR/S3_SYNC_STOP"
sleep 5
cp "$FULLCOV_LOG_DIR/finish.out" "$FULLCOV_LOG_DIR/finish_copy.out" 2>/dev/null
ok=1
"$AWS" s3 sync "$ROOT/" "$EMUSUP_S3/" --exclude "*.tmp" --only-show-errors || ok=0
"$AWS" s3 sync "$ROOT/" "$EMUSUP_S3/" --exclude "*.tmp" --only-show-errors || ok=0
if [ "$ok" = 1 ]; then
  n=$(ls "$FULLCOV_RUNS_DIR"/*/fullcov_summary.json 2>/dev/null | wc -l)
  echo "finished $(date -u +%FT%TZ): $n runs complete" > "$ROOT/DONE"
  "$AWS" s3 cp "$ROOT/DONE" "$EMUSUP_S3/DONE" --only-show-errors || ok=0
fi
if [ "$ok" != 1 ]; then echo "$(date) COPY TO S3 FAILED; not shutting down"; exit 1; fi
[ -f "$FULLCOV_LOG_DIR/KEEP_RUNNING" ] && { echo "$(date) KEEP_RUNNING present; not shutting down"; exit 0; }
echo "$(date) all copied; shutting down"
sudo shutdown -h now
