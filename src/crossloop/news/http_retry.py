"""Synchronous HTTP retry/backoff for ingestion requests (archive pages,
article pages). Mirrors `crossloop.llm.retry` but for a sync `httpx.Client`,
since ingestion runs synchronously.
"""

from __future__ import annotations

import logging
import time

import httpx

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def get_with_retries(
    client: httpx.Client,
    url: str,
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 2.0,
    **kwargs,
) -> httpx.Response:
    """GET with bounded exponential backoff on 429/5xx (honors Retry-After)."""
    last_response: httpx.Response | None = None
    last_exc: httpx.HTTPError | None = None
    for attempt in range(1, max_retries + 2):
        try:
            response = client.get(url, **kwargs)
        except httpx.HTTPError as exc:
            last_exc = exc
            logger.warning("GET %s failed (attempt %d): %s", url, attempt, exc)
        else:
            if response.status_code not in _RETRYABLE_STATUS:
                return response
            last_response = response
            logger.warning(
                "GET %s got retryable status %d (attempt %d)", url, response.status_code, attempt
            )

        if attempt <= max_retries:
            delay = base_delay_seconds * (2 ** (attempt - 1))
            if last_response is not None:
                retry_after = last_response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            time.sleep(delay)

    if last_response is not None:
        return last_response
    raise last_exc  # type: ignore[misc]
