"""Parses provider rate-limit signals (response headers and/or error body
text) so retry logic can distinguish a short transient throttle (worth
retrying within seconds) from a genuine quota exhaustion with a known reset
time (worth pausing for, not hammering with blind exponential backoff).

Covers two real signal shapes observed against live providers:
  * Groq (OpenAI-compatible): `x-ratelimit-remaining-requests` /
    `x-ratelimit-reset-requests` (daily request pool) and
    `x-ratelimit-remaining-tokens` / `x-ratelimit-reset-tokens` (per-minute
    token pool), durations like "16h47m59.999s" or "690ms".
  * Gemini: no headers, but a RESOURCE_EXHAUSTED body with
    "...Please retry in 9h27m14.734248249s." for a daily free-tier cap.
"""

from __future__ import annotations

import re
from typing import NamedTuple

# A reset duration at or above this is treated as genuine quota exhaustion
# (daily/hourly scale) rather than a short per-minute throttle.
QUOTA_EXHAUSTION_THRESHOLD_SECONDS = 300.0

_DURATION_RE = re.compile(r"([\d.]+)\s*(ms|h|m|s)(?![a-zA-Z])")


def _parse_duration(text: str | None) -> float | None:
    """Parses "16h47m59.999s", "690ms", "28.29s", "9h27m14.7s" etc."""
    if not text:
        return None
    total = 0.0
    found = False
    for value, unit in _DURATION_RE.findall(text):
        found = True
        seconds = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}[unit]
        total += float(value) * seconds
    return total if found else None


class RateLimitSignal(NamedTuple):
    retry_after_seconds: float
    is_quota_exhausted: bool


def parse_rate_limit_signal(headers: dict, body_text: str) -> RateLimitSignal | None:
    """Returns the most specific rate-limit signal found, or None if the
    response carries no parseable rate-limit information at all (callers
    should fall back to blind exponential backoff in that case)."""
    retry_after = headers.get("retry-after")
    if retry_after:
        try:
            seconds = float(retry_after)
            return RateLimitSignal(seconds, seconds >= QUOTA_EXHAUSTION_THRESHOLD_SECONDS)
        except ValueError:
            pass

    # The requests-pool reset window is daily-scale by nature (e.g. "16h47m"),
    # so its *duration* says nothing about exhaustion -- only a near-zero
    # remaining count does.
    remaining_requests = headers.get("x-ratelimit-remaining-requests")
    reset_requests = _parse_duration(headers.get("x-ratelimit-reset-requests"))
    if (
        reset_requests is not None
        and remaining_requests is not None
        and remaining_requests.strip().isdigit()
        and int(remaining_requests) <= 0
    ):
        return RateLimitSignal(reset_requests, True)

    reset_tokens = _parse_duration(headers.get("x-ratelimit-reset-tokens"))
    if reset_tokens is not None:
        return RateLimitSignal(reset_tokens, reset_tokens >= QUOTA_EXHAUSTION_THRESHOLD_SECONDS)

    match = re.search(r"retry in\s+((?:[\d.]+\s*(?:h|m|s|ms)\s*)+)", body_text or "", re.IGNORECASE)
    if match:
        seconds = _parse_duration(match.group(1))
        if seconds is not None:
            # Every body-text quota message observed in practice (Gemini's
            # RESOURCE_EXHAUSTED) has been a genuine daily-scale exhaustion.
            return RateLimitSignal(seconds, True)

    return None
