"""Shared retry/backoff helper for LLM HTTP calls."""

from __future__ import annotations

import asyncio
import logging
import time

import httpx

from crossloop.llm.base import LLMQuotaExhaustedError, LLMRequestError
from crossloop.llm.rate_limit import parse_rate_limit_signal

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


async def post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    json_body: dict,
    headers: dict,
    max_retries: int,
    base_delay_seconds: float,
) -> tuple[httpx.Response, float, int]:
    """POST with bounded exponential-backoff retries on timeouts/429/5xx.

    A 429/5xx carrying a genuine quota-exhaustion signal (see
    `llm.rate_limit`) raises `LLMQuotaExhaustedError` immediately instead of
    exhausting the retry budget against an empty quota -- callers should
    pause for `retry_after_seconds` and retry afresh. A short transient
    throttle uses the provider's own stated reset delay instead of a blind
    exponential guess when one is available.

    Returns (response, total_latency_seconds, attempts_made).
    """
    start = time.monotonic()
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 2):
        try:
            response = await client.post(url, json=json_body, headers=headers)
        except httpx.TimeoutException as exc:
            last_exc = exc
            logger.warning("LLM request timeout (attempt %d): %s", attempt, exc)
            delay = base_delay_seconds * (2 ** (attempt - 1))
        else:
            if response.status_code not in _RETRYABLE_STATUS:
                return response, time.monotonic() - start, attempt

            signal = parse_rate_limit_signal(dict(response.headers), response.text)
            if signal is not None and signal.is_quota_exhausted:
                raise LLMQuotaExhaustedError(
                    f"quota exhausted (HTTP {response.status_code}); "
                    f"reset in {signal.retry_after_seconds:.1f}s",
                    retry_after_seconds=signal.retry_after_seconds,
                )
            logger.warning(
                "LLM request got retryable status %d (attempt %d)", response.status_code, attempt
            )
            last_exc = LLMRequestError(f"retryable HTTP status {response.status_code}")
            delay = (
                signal.retry_after_seconds
                if signal is not None
                else base_delay_seconds * (2 ** (attempt - 1))
            )

        if attempt <= max_retries:
            await asyncio.sleep(delay)

    raise LLMRequestError(
        f"LLM request failed after {max_retries + 1} attempts: {last_exc}"
    ) from last_exc
