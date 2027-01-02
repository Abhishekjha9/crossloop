#!/bin/bash
# Waits for Gemini free-tier daily quota to free up, then resumes main-run
# training and, on success, runs the held-out evaluation. Safe to re-run:
# everything downstream is idempotent (checkpoint-resumable).
set -uo pipefail
cd /Users/abhisk/Desktop/crossloop

PROBE_INTERVAL=600  # 10 min between quota probes; each probe costs 1 request
MAX_WAIT_SECONDS=$((6 * 3600))
TRAINING_DATES="2026-12-14,2026-12-15,2026-12-16,2026-12-17,2026-12-18"
EVAL_DATES="2026-12-20,2026-12-22,2027-01-01"
SUBMISSION_DATE="2027-01-02"

probe_quota() {
  uv run python -c "
import asyncio, httpx
from crossloop.config import get_settings

async def main():
    s = get_settings()
    url = f'https://generativelanguage.googleapis.com/v1beta/models/{s.model_name}:generateContent'
    body = {'contents':[{'role':'user','parts':[{'text':'hi'}]}]}
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(url, json=body, headers={'x-goog-api-key': s.api_key, 'Content-Type':'application/json'})
        print(r.status_code)

asyncio.run(main())
" 2>/dev/null | tail -1
}

run_training() {
  CROSSLOOP_LLM_MIN_REQUEST_INTERVAL_SECONDS=8 CROSSLOOP_LLM_MAX_RETRIES=4 CROSSLOOP_LLM_RETRY_BASE_DELAY_SECONDS=3 \
    uv run crossloop run-training --dates "$TRAINING_DATES" --run-id main-run --resume
}

run_evaluate() {
  CROSSLOOP_LLM_MIN_REQUEST_INTERVAL_SECONDS=8 CROSSLOOP_LLM_MAX_RETRIES=4 CROSSLOOP_LLM_RETRY_BASE_DELAY_SECONDS=3 \
    uv run crossloop evaluate --training-run main-run --dates "$EVAL_DATES" \
      --submission-date "$SUBMISSION_DATE" --run-id main-eval --resume
}

training_status() {
  uv run python -c "
import json
try:
    print(json.load(open('data/runs/main-run/checkpoint.json'))['status'])
except FileNotFoundError:
    print('missing')
" 2>/dev/null | tail -1
}

eval_status() {
  uv run python -c "
import json
try:
    print(json.load(open('data/evaluations/main-eval/checkpoint.json'))['status'])
except FileNotFoundError:
    print('missing')
" 2>/dev/null | tail -1
}

echo "=== $(date -u +%FT%TZ) starting wait/resume loop ==="

elapsed=0
while [ "$(training_status)" != "completed" ]; do
  if [ "$elapsed" -ge "$MAX_WAIT_SECONDS" ]; then
    echo "=== $(date -u +%FT%TZ) giving up after ${MAX_WAIT_SECONDS}s of waiting; training still not completed ==="
    exit 1
  fi
  code=$(probe_quota)
  echo "$(date -u +%FT%TZ) quota probe status=$code"
  if [ "$code" = "200" ]; then
    echo "=== $(date -u +%FT%TZ) quota available; resuming training ==="
    run_training
    echo "=== $(date -u +%FT%TZ) run-training exited $?; checkpoint status=$(training_status) ==="
  else
    sleep "$PROBE_INTERVAL"
    elapsed=$((elapsed + PROBE_INTERVAL))
  fi
done

echo "=== $(date -u +%FT%TZ) training completed; starting evaluation loop ==="

elapsed=0
while [ "$(eval_status)" != "completed" ]; do
  if [ "$elapsed" -ge "$MAX_WAIT_SECONDS" ]; then
    echo "=== $(date -u +%FT%TZ) giving up after ${MAX_WAIT_SECONDS}s of waiting; evaluation still not completed ==="
    exit 1
  fi
  code=$(probe_quota)
  echo "$(date -u +%FT%TZ) quota probe status=$code"
  if [ "$code" = "200" ]; then
    echo "=== $(date -u +%FT%TZ) quota available; resuming evaluation ==="
    run_evaluate
    echo "=== $(date -u +%FT%TZ) evaluate exited $?; checkpoint status=$(eval_status) ==="
  else
    sleep "$PROBE_INTERVAL"
    elapsed=$((elapsed + PROBE_INTERVAL))
  fi
done

echo "=== $(date -u +%FT%TZ) ALL DONE: training and evaluation both completed ==="
