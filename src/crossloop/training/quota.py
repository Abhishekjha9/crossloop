"""Quota-aware preflight estimate -- pure arithmetic, no network/LLM calls.

Numbers are derived from configured caps (`Settings`) plus the one genuine
reference data point this project has: the real Phase 5 live simulation
(8 LLM requests per persona for one 8-word puzzle, documented in the
README), not invented constants. Request counts account for per-component
batching (`extraction_batch_max_items` etc.) and are split by provider
(Gemini vs. Groq) since each has its own separate daily quota.
"""

from __future__ import annotations

import math

from crossloop.config import Settings

_WORDS_PER_PUZZLE = 8
_PERSONAS = 3
_REQUESTS_PER_WORD_PER_PERSONA = 1  # observed in the real Phase 5 dev-date run

# Chars-per-token proxy consistent with the rest of the codebase's existing
# char-based token-cost controls (e.g. `clue_prompt_max_source_chars`) --
# not a literal tokenizer, just a documented approximation for estimation.
_CHARS_PER_TOKEN = 4
_RESPONSE_TOKENS_PER_ITEM = 60  # rough allowance for one verification verdict


def _is_groq(settings: Settings) -> bool:
    return settings.verification_llm_provider == "openai_compatible"


def estimate_training_quota(num_rounds: int, settings: Settings) -> dict:
    articles_per_round = settings.news_topic_acquisition_target * 3  # 3 primary topics
    facts_per_round = settings.clue_max_facts_per_day
    regen_rounds = settings.clue_max_regenerations_per_fact

    extraction_calls = math.ceil(articles_per_round / settings.extraction_batch_max_items)
    generation_calls = math.ceil(facts_per_round / settings.generation_batch_max_items) * (
        1 + regen_rounds
    )
    verification_calls = math.ceil(facts_per_round / settings.verification_batch_max_items) * (
        1 + regen_rounds
    )
    simulation_calls = _WORDS_PER_PUZZLE * _PERSONAS * _REQUESTS_PER_WORD_PER_PERSONA

    gemini_per_round = extraction_calls + generation_calls + simulation_calls
    groq_per_round = verification_calls if _is_groq(settings) else 0
    if not _is_groq(settings):
        gemini_per_round += verification_calls

    verification_tokens_per_round = (
        verification_calls
        * settings.verification_batch_max_items
        * (settings.clue_prompt_max_source_chars // _CHARS_PER_TOKEN + _RESPONSE_TOKENS_PER_ITEM)
    )

    rounds_per_reset = (
        settings.gemini_daily_request_quota // gemini_per_round if gemini_per_round else None
    )
    groq_tokens = verification_tokens_per_round if _is_groq(settings) else 0

    return {
        "rounds": num_rounds,
        "gemini": {
            "per_round_estimated_requests": gemini_per_round,
            "total_estimated_requests": gemini_per_round * num_rounds,
            "daily_request_quota": settings.gemini_daily_request_quota,
            "rounds_per_quota_reset": rounds_per_reset,
        },
        "groq": {
            "per_round_estimated_requests": groq_per_round,
            "total_estimated_requests": groq_per_round * num_rounds,
            "per_round_estimated_tokens": groq_tokens,
            "daily_request_quota": settings.groq_daily_request_quota,
            "daily_token_quota": settings.groq_daily_token_quota,
        },
        "breakdown_per_round": {
            "fact_extraction": extraction_calls,
            "clue_generation": generation_calls,
            "semantic_verification": verification_calls,
            "persona_simulation": simulation_calls,
        },
        "note": (
            "counts already account for configured batch sizes; worst-case parse "
            "retries are not included, so actual usage may be somewhat higher"
        ),
    }
