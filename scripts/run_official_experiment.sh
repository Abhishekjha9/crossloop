#!/bin/bash
# Runs the official, optimized-config training + evaluation experiment to
# completion, retrying with backoff on failure (e.g. daily quota exhaustion)
# without any extra diagnostic calls that would themselves burn quota.
# Safe to re-run: everything downstream is idempotent (checkpoint-resumable).
set -uo pipefail
cd /Users/abhisk/Desktop/crossloop

RUN_ID="${RUN_ID:-official-run-1}"
EVAL_RUN_ID="${EVAL_RUN_ID:-official-eval-1}"
TRAINING_DATES="2026-12-14,2026-12-15,2026-12-16,2026-12-17,2026-12-18"
EVAL_DATES="2026-12-20,2026-12-22,2027-01-01"
SUBMISSION_DATE="2027-01-02"
RETRY_WAIT_SECONDS=1800  # 30 min between failed-attempt retries
MAX_WAIT_SECONDS=$((12 * 3600))

training_status() {
  uv run python -c "
import json
try:
    print(json.load(open('data/runs/$RUN_ID/checkpoint.json'))['status'])
except FileNotFoundError:
    print('missing')
" 2>/dev/null | tail -1
}

eval_status() {
  uv run python -c "
import json
try:
    print(json.load(open('data/evaluations/$EVAL_RUN_ID/checkpoint.json'))['status'])
except FileNotFoundError:
    print('missing')
" 2>/dev/null | tail -1
}

echo "=== $(date -u +%FT%TZ) starting official experiment run_id=$RUN_ID eval_run_id=$EVAL_RUN_ID ==="

elapsed=0
while [ "$(training_status)" != "completed" ]; do
  if [ "$elapsed" -ge "$MAX_WAIT_SECONDS" ]; then
    echo "=== $(date -u +%FT%TZ) giving up after ${MAX_WAIT_SECONDS}s; training not completed ==="
    exit 1
  fi
  resume_flag=""
  [ "$(training_status)" != "missing" ] && resume_flag="--resume"
  echo "=== $(date -u +%FT%TZ) attempting run-training $resume_flag ==="
  uv run crossloop run-training --dates "$TRAINING_DATES" --run-id "$RUN_ID" $resume_flag
  code=$?
  echo "=== $(date -u +%FT%TZ) run-training exited $code; checkpoint status=$(training_status) ==="
  if [ "$(training_status)" != "completed" ]; then
    echo "=== $(date -u +%FT%TZ) sleeping ${RETRY_WAIT_SECONDS}s before retry ==="
    sleep "$RETRY_WAIT_SECONDS"
    elapsed=$((elapsed + RETRY_WAIT_SECONDS))
  fi
done

echo "=== $(date -u +%FT%TZ) training completed; starting evaluation ==="

elapsed=0
while [ "$(eval_status)" != "completed" ]; do
  if [ "$elapsed" -ge "$MAX_WAIT_SECONDS" ]; then
    echo "=== $(date -u +%FT%TZ) giving up after ${MAX_WAIT_SECONDS}s; evaluation not completed ==="
    exit 1
  fi
  resume_flag=""
  [ "$(eval_status)" != "missing" ] && resume_flag="--resume"
  echo "=== $(date -u +%FT%TZ) attempting evaluate $resume_flag ==="
  uv run crossloop evaluate --training-run "$RUN_ID" --dates "$EVAL_DATES" \
    --submission-date "$SUBMISSION_DATE" --run-id "$EVAL_RUN_ID" $resume_flag
  code=$?
  echo "=== $(date -u +%FT%TZ) evaluate exited $code; checkpoint status=$(eval_status) ==="
  if [ "$(eval_status)" != "completed" ]; then
    echo "=== $(date -u +%FT%TZ) sleeping ${RETRY_WAIT_SECONDS}s before retry ==="
    sleep "$RETRY_WAIT_SECONDS"
    elapsed=$((elapsed + RETRY_WAIT_SECONDS))
  fi
done

echo "=== $(date -u +%FT%TZ) ALL DONE: official experiment training + evaluation completed ==="
