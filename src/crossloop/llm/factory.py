"""Dependency-injection factory for LLM providers.

Phase 1: registry + selection logic only, no provider implementations yet.
Phase 2 will register `GeminiProvider` / `OpenAICompatibleProvider` here.
"""

from __future__ import annotations

from crossloop.config import Settings
from crossloop.llm.base import LLMProvider

_PROVIDERS: dict[str, type[LLMProvider]] = {}


def register_provider(name: str, provider_cls: type[LLMProvider]) -> None:
    _PROVIDERS[name] = provider_cls


def create_provider(settings: Settings) -> LLMProvider:
    try:
        provider_cls = _PROVIDERS[settings.llm_provider]
    except KeyError as exc:
        raise ValueError(
            f"no LLM provider registered for {settings.llm_provider!r}; "
            f"available: {sorted(_PROVIDERS)}"
        ) from exc
    return provider_cls(
        model_name=settings.model_name,
        api_key=settings.api_key,
        api_base_url=settings.api_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        retry_base_delay_seconds=settings.llm_retry_base_delay_seconds,
        min_request_interval_seconds=settings.llm_min_request_interval_seconds,
    )
