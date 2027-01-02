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


def _build(provider_name: str, **kwargs) -> LLMProvider:
    try:
        provider_cls = _PROVIDERS[provider_name]
    except KeyError as exc:
        raise ValueError(
            f"no LLM provider registered for {provider_name!r}; available: {sorted(_PROVIDERS)}"
        ) from exc
    return provider_cls(**kwargs)


def create_provider(settings: Settings) -> LLMProvider:
    return _build(
        settings.llm_provider,
        model_name=settings.model_name,
        api_key=settings.api_key,
        api_base_url=settings.api_base_url,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        retry_base_delay_seconds=settings.llm_retry_base_delay_seconds,
        min_request_interval_seconds=settings.llm_min_request_interval_seconds,
    )


_COMPONENTS = ("extraction", "generation", "verification", "player")


def create_component_provider(component: str, settings: Settings) -> LLMProvider:
    """Per-pipeline-component provider, falling back to the generic
    `llm_provider`/`model_name`/`api_key`/`api_base_url` fields when a
    component override is empty -- so a default `Settings()` reproduces the
    original single-provider behavior for every component.

    `verification` defaults to Groq (via the OpenAI-compatible wire format)
    with its own pacing/retry profile; the other three components default
    to Gemini's `llm_*` pacing/retry settings.
    """
    if component not in _COMPONENTS:
        raise ValueError(f"unknown pipeline component {component!r}; expected {_COMPONENTS}")

    provider_name = getattr(settings, f"{component}_llm_provider") or settings.llm_provider
    model_name = getattr(settings, f"{component}_model_name") or settings.model_name
    api_key = getattr(settings, f"{component}_api_key") or settings.api_key
    api_base_url = getattr(settings, f"{component}_api_base_url") or settings.api_base_url

    if component == "verification":
        pacing = dict(
            timeout_seconds=settings.groq_timeout_seconds,
            max_retries=settings.groq_max_retries,
            retry_base_delay_seconds=settings.groq_retry_base_delay_seconds,
            min_request_interval_seconds=settings.groq_min_request_interval_seconds,
        )
    else:
        pacing = dict(
            timeout_seconds=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            retry_base_delay_seconds=settings.llm_retry_base_delay_seconds,
            min_request_interval_seconds=settings.llm_min_request_interval_seconds,
        )

    extra: dict = {}
    if component == "verification" and provider_name == "openai_compatible":
        extra = dict(
            max_tokens=settings.verification_max_tokens,
            reasoning_effort=settings.verification_reasoning_effort,
        )

    return _build(
        provider_name,
        model_name=model_name,
        api_key=api_key,
        api_base_url=api_base_url,
        **pacing,
        **extra,
    )
