#!/bin/bash
# Copies runs, checkpoints, snapshots and logs to S3 every 5 minutes (never deletes anything there), so that
# nothing is lost if the machine is reclaimed. Stops when the file S3_SYNC_STOP appears in the log folder.
source "$(dirname "$0")/../ampmix_local.env"
ROOT=$(dirname "$FULLCOV_RUNS_DIR")
while [ ! -f "$FULLCOV_LOG_DIR/S3_SYNC_STOP" ]; do
  "$HOME/emusup-venv/bin/aws" s3 sync "$ROOT/" "$EMUSUP_S3/" --exclude "*.tmp" --only-show-errors \
    && echo "$(date -u +%FT%TZ) copied" || echo "$(date -u +%FT%TZ) COPY FAILED"
  sleep 300
done
