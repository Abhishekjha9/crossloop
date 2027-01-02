import httpx
import pytest
import respx

from crossloop.llm.base import LLMMessage, LLMQuotaExhaustedError
from crossloop.llm.openai_compatible import OpenAICompatibleProvider

MESSAGES = [LLMMessage(role="user", content="hi")]
URL = "https://api.groq.com/openai/v1/chat/completions"


@respx.mock
async def test_quota_exhausted_raises_immediately_without_exhausting_retries():
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            429,
            headers={
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "16h47m59.999s",
            },
            json={"error": "daily quota exhausted"},
        )
    )
    provider = OpenAICompatibleProvider(
        model_name="openai/gpt-oss-20b",
        api_key="k",
        api_base_url="https://api.groq.com/openai/v1",
        max_retries=5,
        retry_base_delay_seconds=0.01,
    )
    with pytest.raises(LLMQuotaExhaustedError) as exc_info:
        await provider.complete(MESSAGES)
    assert exc_info.value.retry_after_seconds > 3600 * 16
    assert route.call_count == 1  # never retried against an exhausted quota


@respx.mock
async def test_transient_throttle_uses_providers_own_reset_delay_then_succeeds():
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(
                429,
                headers={
                    "x-ratelimit-remaining-requests": "30",
                    "x-ratelimit-reset-requests": "16h0m0s",
                    "x-ratelimit-remaining-tokens": "0",
                    "x-ratelimit-reset-tokens": "0.02s",
                },
                json={"error": "rate limited"},
            ),
            httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}}),
        ]
    )
    provider = OpenAICompatibleProvider(
        model_name="openai/gpt-oss-20b",
        api_key="k",
        api_base_url="https://api.groq.com/openai/v1",
        max_retries=2,
        retry_base_delay_seconds=5.0,  # would be far too slow if actually used
    )
    response = await provider.complete(MESSAGES)
    assert response.text == "ok"
    assert route.call_count == 2
