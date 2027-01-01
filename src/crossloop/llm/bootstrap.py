"""Registers built-in LLM providers. Import this (not the concrete modules)
at application entry points so `llm/factory.py` stays provider-agnostic.
"""

from __future__ import annotations

from crossloop.llm.factory import register_provider
from crossloop.llm.gemini import GeminiProvider
from crossloop.llm.openai_compatible import OpenAICompatibleProvider


def register_default_providers() -> None:
    register_provider("gemini", GeminiProvider)
    register_provider("openai_compatible", OpenAICompatibleProvider)
