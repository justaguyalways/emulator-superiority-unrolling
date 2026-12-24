#!/bin/bash
# Training-budget job on a cloud machine: the same run at several multiples of the paper's training updates.
#     bash cloud/remote_start_budget.sh "<extra spec>" [cores per run]
# e.g. "Dil:explicit_cfl0.9:1:0:2,Dil:explicit_cfl0.9:1:0:3,..."  (arch:setting:unrolled steps:seed:multiple)
# Longest runs first, every run pinned to its own cores, weights kept every 10,000 updates.
# Also starts (1) a loop that copies everything to S3 every 5 minutes and (2) the finisher that, once the queue
# has ended, scores the snapshots, makes a last copy and shuts the machine down. Needs EMUSUP_S3 in
# ampmix_local.env (the S3 folder) and an instance role that may write there.
cd "$(dirname "$0")/.." || exit 1
source ./ampmix_local.env
: "${EMUSUP_S3:?set EMUSUP_S3 in ampmix_local.env}"
mkdir -p "$FULLCOV_LOG_DIR" "$FULLCOV_RUNS_DIR"
export FULLCOV_SNAPSHOT_EVERY=${FULLCOV_SNAPSHOT_EVERY:-10000}
if ! pgrep -f "fullcov_queue.py" > /dev/null; then
  nohup "$AMPMIX_PYTHON" src/fullcov_queue.py --seeds 0 --workers 32 --archs Dil --order longest --calm 1 --poll 10 \
    --pin --cores "explicit_cfl0.9:1=${2:-2},implicit_cfl3.0:1=${2:-2}" --extra "$1" >> "$FULLCOV_LOG_DIR/queue.out" 2>&1 &
  echo "budget queue started (pid $!)"
fi
pgrep -f "remote_s3_sync.sh" > /dev/null || { nohup bash cloud/remote_s3_sync.sh >> "$FULLCOV_LOG_DIR/s3_sync.out" 2>&1 & echo "S3 copy loop started"; }
pgrep -f "remote_budget_finish.sh" > /dev/null || { nohup bash cloud/remote_budget_finish.sh "$1" >> "$FULLCOV_LOG_DIR/finish.out" 2>&1 & echo "finisher started"; }
