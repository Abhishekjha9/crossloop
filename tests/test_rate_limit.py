from crossloop.llm.rate_limit import parse_rate_limit_signal


def test_standard_retry_after_header_short_is_not_quota_exhausted():
    signal = parse_rate_limit_signal({"retry-after": "5"}, "")
    assert signal.retry_after_seconds == 5.0
    assert signal.is_quota_exhausted is False


def test_standard_retry_after_header_long_is_quota_exhausted():
    signal = parse_rate_limit_signal({"retry-after": "3600"}, "")
    assert signal.retry_after_seconds == 3600.0
    assert signal.is_quota_exhausted is True


def test_groq_daily_requests_exhausted_detected_from_remaining_zero():
    headers = {
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": "16h47m59.999s",
        "x-ratelimit-remaining-tokens": "7908",
        "x-ratelimit-reset-tokens": "690ms",
    }
    signal = parse_rate_limit_signal(headers, "")
    assert signal.is_quota_exhausted is True
    assert signal.retry_after_seconds > 3600 * 16


def test_groq_short_token_throttle_is_not_quota_exhausted():
    headers = {
        "x-ratelimit-remaining-requests": "30",
        "x-ratelimit-reset-requests": "16h47m59.999s",
        "x-ratelimit-remaining-tokens": "0",
        "x-ratelimit-reset-tokens": "28.29s",
    }
    signal = parse_rate_limit_signal(headers, "")
    assert signal.is_quota_exhausted is False
    assert signal.retry_after_seconds == 28.29


def test_gemini_body_text_daily_exhaustion_is_detected():
    body = (
        '{"error":{"code":429,"message":"You exceeded your current quota... '
        'Please retry in 9h27m14.734248249s.","status":"RESOURCE_EXHAUSTED"}}'
    )
    signal = parse_rate_limit_signal({}, body)
    assert signal is not None
    assert signal.is_quota_exhausted is True
    assert signal.retry_after_seconds > 9 * 3600


def test_no_signal_returns_none():
    assert parse_rate_limit_signal({}, "plain error, no rate limit info") is None
