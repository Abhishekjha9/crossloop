#!/bin/bash
# Runs the official, optimized-config training + evaluation experiment to
# completion. On a genuine provider quota exhaustion (exit code 2,
# "QUOTA_PAUSED retry_after_seconds=N" printed by the CLI), sleeps exactly
# the provider's own stated reset time before retrying -- never a blind
# guess. Any other failure falls back to a fixed-interval retry. Safe to
# re-run: everything downstream (round/date checkpoints, per-batch clue
# checkpoints) is idempotent.
set -uo pipefail
cd /Users/abhisk/Desktop/crossloop

RUN_ID="${RUN_ID:-official-run-1}"
EVAL_RUN_ID="${EVAL_RUN_ID:-official-eval-1}"
TRAINING_DATES="2026-12-14,2026-12-15,2026-12-16,2026-12-17,2026-12-18"
EVAL_DATES="2026-12-20,2026-12-22,2027-01-01"
SUBMISSION_DATE="2027-01-02"
FALLBACK_WAIT_SECONDS=1800   # used only when no quota-reset time was parseable
MAX_QUOTA_WAIT_SECONDS=$((23 * 3600))  # sanity cap on a single parsed reset
MAX_WAIT_SECONDS=$((30 * 3600))
QUOTA_BUFFER_SECONDS=15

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

# Runs "$@", returns the exit code. If it was a quota pause (2), echoes the
# number of seconds to sleep on stdout; otherwise echoes $FALLBACK_WAIT_SECONDS.
run_and_get_wait() {
  local out
  out=$("$@" 2>&1)
  local code=$?
  echo "$out"
  if [ "$code" -eq 2 ]; then
    local seconds
    seconds=$(echo "$out" | grep -oE 'retry_after_seconds=[0-9.]+' | tail -1 | cut -d= -f2)
    if [ -n "$seconds" ]; then
      seconds=${seconds%.*}
      [ "$seconds" -gt "$MAX_QUOTA_WAIT_SECONDS" ] && seconds="$MAX_QUOTA_WAIT_SECONDS"
      echo "WAITSECONDS:$((seconds + QUOTA_BUFFER_SECONDS))"
      return
    fi
  fi
  echo "WAITSECONDS:$FALLBACK_WAIT_SECONDS"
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
  output=$(run_and_get_wait uv run crossloop run-training --dates "$TRAINING_DATES" --run-id "$RUN_ID" $resume_flag)
  echo "$output" | grep -v '^WAITSECONDS:'
  wait_seconds=$(echo "$output" | grep -oE 'WAITSECONDS:[0-9]+' | tail -1 | cut -d: -f2)
  echo "=== $(date -u +%FT%TZ) run-training attempt done; checkpoint status=$(training_status) ==="
  if [ "$(training_status)" != "completed" ]; then
    echo "=== $(date -u +%FT%TZ) sleeping ${wait_seconds}s before retry ==="
    sleep "$wait_seconds"
    elapsed=$((elapsed + wait_seconds))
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
  output=$(run_and_get_wait uv run crossloop evaluate --training-run "$RUN_ID" --dates "$EVAL_DATES" \
    --submission-date "$SUBMISSION_DATE" --run-id "$EVAL_RUN_ID" $resume_flag)
  echo "$output" | grep -v '^WAITSECONDS:'
  wait_seconds=$(echo "$output" | grep -oE 'WAITSECONDS:[0-9]+' | tail -1 | cut -d: -f2)
  echo "=== $(date -u +%FT%TZ) evaluate attempt done; checkpoint status=$(eval_status) ==="
  if [ "$(eval_status)" != "completed" ]; then
    echo "=== $(date -u +%FT%TZ) sleeping ${wait_seconds}s before retry ==="
    sleep "$wait_seconds"
    elapsed=$((elapsed + wait_seconds))
  fi
done

echo "=== $(date -u +%FT%TZ) ALL DONE: official experiment training + evaluation completed ==="
