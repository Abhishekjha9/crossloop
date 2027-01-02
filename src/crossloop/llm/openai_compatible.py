"""OpenAI-compatible chat-completions provider (OpenAI, Groq, etc.)."""

from __future__ import annotations

import logging

import httpx

from crossloop.llm.base import LLMMessage, LLMProvider, LLMResponse, LLMResponseError, LLMUsage
from crossloop.llm.retry import post_with_retries

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatibleProvider(LLMProvider):
    """Any provider exposing an OpenAI-style /chat/completions endpoint.

    Works unmodified against OpenAI and Groq (and anything else that
    implements the same wire format) -- only `api_base_url` and
    `model_name` need to change.

    `max_tokens`/`reasoning_effort` are optional and only sent when set
    (default: unset, i.e. identical request body to before they existed).
    They matter for reasoning models on Groq's free tier: with no
    `max_tokens`, a batched JSON response can be truncated mid-document by
    the model's own chain-of-thought tokens before it ever writes the
    answer, which the server then rejects outright (400
    `json_validate_failed`) rather than returning a parseable partial body.
    """

    def __init__(
        self,
        *,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def _url(self) -> str:
        base = self.api_base_url or DEFAULT_BASE_URL
        return f"{base.rstrip('/')}/chat/completions"

    def _body(self, messages: list[LLMMessage], json_mode: bool) -> dict:
        body: dict = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    async def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        await self._throttle()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response, latency, attempts = await post_with_retries(
                client,
                self._url(),
                json_body=self._body(messages, json_mode),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                max_retries=self.max_retries,
                base_delay_seconds=self.retry_base_delay_seconds,
            )
        if response.status_code != 200:
            raise LLMResponseError(
                f"{self.model_name} provider returned {response.status_code}: {response.text[:500]}"
            )

        data = response.json()
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMResponseError(f"unexpected chat-completions response shape: {data}") from exc

        usage_data = data.get("usage", {})
        usage = LLMUsage(
            prompt_tokens=usage_data.get("prompt_tokens"),
            completion_tokens=usage_data.get("completion_tokens"),
            total_tokens=usage_data.get("total_tokens"),
        )
        logger.info(
            "openai-compatible request model=%s attempts=%d latency=%.2fs tokens=%s",
            self.model_name,
            attempts,
            latency,
            usage.total_tokens,
        )
        return LLMResponse(
            text=text,
            model=self.model_name,
            usage=usage,
            latency_seconds=latency,
            attempts=attempts,
        )
