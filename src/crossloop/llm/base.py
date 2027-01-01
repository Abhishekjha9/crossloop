"""Provider-agnostic LLM interface.

Phase 1 defines the contract only; no real provider calls are implemented
yet. Concrete providers (Gemini, OpenAI-compatible) will subclass
`LLMProvider` and are selected via dependency injection based on
`Settings.llm_provider`, never hardcoded into callers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    """One turn in a chat-style LLM request."""

    role: str = Field(description="'system', 'user' or 'assistant'")
    content: str


class LLMResponse(BaseModel):
    """Normalized response shape, independent of provider wire format."""

    text: str
    model: str
    raw: dict = Field(default_factory=dict, description="Provider-native response, for debugging")


class LLMProvider(ABC):
    """Contract every concrete LLM backend must implement."""

    def __init__(self, model_name: str, api_key: str, api_base_url: str = "") -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.api_base_url = api_base_url

    @abstractmethod
    async def complete(self, messages: list[LLMMessage]) -> LLMResponse:
        """Send messages to the provider and return a normalized response."""
        raise NotImplementedError
