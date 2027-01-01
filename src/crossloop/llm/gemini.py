"""Gemini LLM provider."""

from __future__ import annotations

import logging

import httpx

from crossloop.llm.base import LLMMessage, LLMProvider, LLMResponse, LLMResponseError, LLMUsage
from crossloop.llm.retry import post_with_retries

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"


class GeminiProvider(LLMProvider):
    """Google Gemini, via the generateContent REST endpoint."""

    def _url(self) -> str:
        base = self.api_base_url or DEFAULT_BASE_URL
        return f"{base.rstrip('/')}/v1beta/models/{self.model_name}:generateContent"

    def _body(self, messages: list[LLMMessage], json_mode: bool) -> dict:
        system_parts = [m.content for m in messages if m.role == "system"]
        turns = [m for m in messages if m.role != "system"]
        body: dict = {
            "contents": [
                {
                    "role": "model" if m.role == "assistant" else "user",
                    "parts": [{"text": m.content}],
                }
                for m in turns
            ],
            "generationConfig": {
                "responseMimeType": "application/json" if json_mode else "text/plain"
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return body

    async def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        await self._throttle()
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response, latency, attempts = await post_with_retries(
                client,
                self._url(),
                json_body=self._body(messages, json_mode),
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                max_retries=self.max_retries,
                base_delay_seconds=self.retry_base_delay_seconds,
            )
        if response.status_code != 200:
            raise LLMResponseError(f"Gemini returned {response.status_code}: {response.text[:500]}")

        data = response.json()
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as exc:
            raise LLMResponseError(f"unexpected Gemini response shape: {data}") from exc

        usage_meta = data.get("usageMetadata", {})
        usage = LLMUsage(
            prompt_tokens=usage_meta.get("promptTokenCount"),
            completion_tokens=usage_meta.get("candidatesTokenCount"),
            total_tokens=usage_meta.get("totalTokenCount"),
        )
        logger.info(
            "gemini request model=%s attempts=%d latency=%.2fs tokens=%s",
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
