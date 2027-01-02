"""Provider-agnostic LLM interface.

Concrete providers (Gemini, OpenAI-compatible) subclass `LLMProvider` and
are selected via dependency injection (`crossloop.llm.factory`) based on
`Settings.llm_provider` -- callers never hardcode a provider class.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    """One turn in a chat-style LLM request."""

    role: str = Field(description="'system', 'user' or 'assistant'")
    content: str


class LLMUsage(BaseModel):
    """Token usage for one request, where the provider reports it."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMResponse(BaseModel):
    """Normalized response shape, independent of provider wire format."""

    text: str
    model: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    latency_seconds: float = 0.0
    attempts: int = 1


class LLMError(Exception):
    """Base class for LLM-provider failures."""


class LLMRequestError(LLMError):
    """Request failed after exhausting retries (timeout, rate limit, HTTP error)."""


class LLMResponseError(LLMError):
    """Request succeeded but the response body could not be parsed as expected."""


class LLMQuotaExhaustedError(LLMError):
    """A genuine quota exhaustion (daily/hourly scale) with a known reset
    time, as opposed to a short transient rate limit -- callers should pause
    for `retry_after_seconds` and retry rather than treating this as a
    content-level failure or burning further retry attempts against an
    empty quota."""

    def __init__(self, message: str, retry_after_seconds: float) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class LLMProvider(ABC):
    """Contract every concrete LLM backend must implement."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        api_base_url: str = "",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_base_delay_seconds: float = 1.0,
        min_request_interval_seconds: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.api_base_url = api_base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_delay_seconds = retry_base_delay_seconds
        self.min_request_interval_seconds = min_request_interval_seconds
        self._last_request_monotonic: float = 0.0

    async def _throttle(self) -> None:
        """Proactively space out requests, independent of post-hoc 429 retries."""
        if self.min_request_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        remaining = self.min_request_interval_seconds - elapsed
        if remaining > 0:
            await asyncio.sleep(remaining)
        self._last_request_monotonic = time.monotonic()

    @abstractmethod
    async def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        """Send messages to the provider and return a normalized response.

        When `json_mode` is True, the provider must request a structured
        JSON response from the underlying API (not just prompt for JSON).
        """
        raise NotImplementedError
