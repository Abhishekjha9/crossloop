"""Quota-aware preflight estimate for `crossloop evaluate`. Pure arithmetic,
no network/LLM calls -- mirrors `crossloop.training.quota`, split by
provider (Gemini vs. Groq) since each has its own separate daily quota.
"""

from __future__ import annotations

import math

from crossloop.config import Settings

_WORDS_PER_PUZZLE = 8
_PERSONAS = 3
_VARIANTS = 2  # baseline + trained
_REQUESTS_PER_WORD_PER_PERSONA = 1  # observed in the real Phase 5 dev-date run

_CHARS_PER_TOKEN = 4
_RESPONSE_TOKENS_PER_ITEM = 60


def _is_groq(settings: Settings) -> bool:
    return settings.verification_llm_provider == "openai_compatible"


def estimate_evaluation_quota(num_dates: int, settings: Settings) -> dict:
    articles_per_date = settings.news_topic_acquisition_target * 3  # shared across both variants
    facts_per_date = settings.clue_max_facts_per_day
    regen_rounds = settings.clue_max_regenerations_per_fact

    extraction_calls = math.ceil(articles_per_date / settings.extraction_batch_max_items)
    generation_calls = math.ceil(facts_per_date / settings.generation_batch_max_items) * (
        1 + regen_rounds
    )
    verification_calls = math.ceil(facts_per_date / settings.verification_batch_max_items) * (
        1 + regen_rounds
    )
    simulation_calls = _WORDS_PER_PUZZLE * _PERSONAS * _REQUESTS_PER_WORD_PER_PERSONA * _VARIANTS

    gemini_per_date = extraction_calls + generation_calls + simulation_calls
    groq_per_date = verification_calls if _is_groq(settings) else 0
    if not _is_groq(settings):
        gemini_per_date += verification_calls

    verification_tokens_per_date = (
        verification_calls
        * settings.verification_batch_max_items
        * (settings.clue_prompt_max_source_chars // _CHARS_PER_TOKEN + _RESPONSE_TOKENS_PER_ITEM)
    )

    return {
        "dates": num_dates,
        "gemini": {
            "per_date_estimated_requests": gemini_per_date,
            "total_estimated_requests": gemini_per_date * num_dates,
            "daily_request_quota": settings.gemini_daily_request_quota,
        },
        "groq": {
            "per_date_estimated_requests": groq_per_date,
            "total_estimated_requests": groq_per_date * num_dates,
            "per_date_estimated_tokens": verification_tokens_per_date if _is_groq(settings) else 0,
            "daily_request_quota": settings.groq_daily_request_quota,
            "daily_token_quota": settings.groq_daily_token_quota,
        },
        "breakdown_per_date": {
            "fact_extraction_shared_across_variants": extraction_calls,
            "clue_generation_shared_across_variants": generation_calls,
            "semantic_verification_shared_across_variants": verification_calls,
            "persona_simulation_both_variants": simulation_calls,
        },
        "note": (
            "news/fact/clue generation is shared between the baseline and trained "
            "variant for a given date (identical snapshot); only persona simulation "
            "is duplicated across the two variants. Counts already account for "
            "configured batch sizes; worst-case parse retries are not included."
        ),
    }
