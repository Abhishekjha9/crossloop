import httpx
import pytest
import respx

from crossloop.llm.base import LLMMessage, LLMRequestError, LLMResponseError
from crossloop.llm.gemini import GeminiProvider
from crossloop.llm.openai_compatible import OpenAICompatibleProvider

MESSAGES = [LLMMessage(role="system", content="be helpful"), LLMMessage(role="user", content="hi")]


@respx.mock
async def test_gemini_success_parses_text_and_usage():
    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 15,
                },
            },
        )
    )
    provider = GeminiProvider(model_name="gemini-2.0-flash", api_key="k")
    response = await provider.complete(MESSAGES, json_mode=True)
    assert response.text == '{"ok": true}'
    assert response.usage.total_tokens == 15
    assert response.attempts == 1
    assert route.called


@respx.mock
async def test_gemini_retries_on_429_then_succeeds():
    route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    ).mock(
        side_effect=[
            httpx.Response(429, json={"error": "rate limited"}),
            httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
        ]
    )
    provider = GeminiProvider(
        model_name="gemini-2.0-flash", api_key="k", max_retries=2, retry_base_delay_seconds=0.01
    )
    response = await provider.complete(MESSAGES)
    assert response.text == "ok"
    assert response.attempts == 2
    assert route.call_count == 2


@respx.mock
async def test_gemini_raises_after_exhausting_retries():
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    ).mock(return_value=httpx.Response(503))
    provider = GeminiProvider(
        model_name="gemini-2.0-flash", api_key="k", max_retries=1, retry_base_delay_seconds=0.01
    )
    with pytest.raises(LLMRequestError):
        await provider.complete(MESSAGES)


@respx.mock
async def test_gemini_raises_on_malformed_response_shape():
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    ).mock(return_value=httpx.Response(200, json={"unexpected": "shape"}))
    provider = GeminiProvider(model_name="gemini-2.0-flash", api_key="k")
    with pytest.raises(LLMResponseError):
        await provider.complete(MESSAGES)


@respx.mock
async def test_openai_compatible_success():
    respx.post("https://api.groq.com/openai/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
        )
    )
    provider = OpenAICompatibleProvider(
        model_name="llama-3.3-70b-versatile",
        api_key="k",
        api_base_url="https://api.groq.com/openai/v1",
    )
    response = await provider.complete(MESSAGES, json_mode=True)
    assert response.text == "hello"
    assert response.usage.total_tokens == 5


@respx.mock
async def test_openai_compatible_timeout_raises_after_retries():
    respx.post("https://api.openai.com/v1/chat/completions").mock(
        side_effect=httpx.TimeoutException("timed out")
    )
    provider = OpenAICompatibleProvider(
        model_name="gpt-4o-mini", api_key="k", max_retries=1, retry_base_delay_seconds=0.01
    )
    with pytest.raises(LLMRequestError):
        await provider.complete(MESSAGES)
