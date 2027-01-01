"""Quota-aware preflight estimate for `crossloop evaluate`. Pure arithmetic,
no network/LLM calls -- mirrors `crossloop.training.quota`."""

from __future__ import annotations

from crossloop.config import Settings

_WORDS_PER_PUZZLE = 8
_PERSONAS = 3
_VARIANTS = 2  # baseline + trained
_REQUESTS_PER_WORD_PER_PERSONA = 1  # observed in the real Phase 5 dev-date run


def estimate_evaluation_quota(num_dates: int, settings: Settings) -> dict:
    articles_per_date = settings.news_topic_acquisition_target * 3
    fact_extraction_calls = articles_per_date  # shared across both variants
    clue_calls = settings.clue_max_facts_per_day * (2 + settings.clue_max_regenerations_per_fact)
    simulation_calls = _WORDS_PER_PUZZLE * _PERSONAS * _REQUESTS_PER_WORD_PER_PERSONA * _VARIANTS

    per_date = fact_extraction_calls + clue_calls + simulation_calls
    return {
        "dates": num_dates,
        "per_date_estimated_llm_requests": per_date,
        "total_estimated_llm_requests": per_date * num_dates,
        "breakdown_per_date": {
            "fact_extraction_shared_across_variants": fact_extraction_calls,
            "clue_generation_and_verification_shared_across_variants": clue_calls,
            "persona_simulation_both_variants": simulation_calls,
        },
        "note": (
            "news/fact/clue generation is shared between the baseline and trained "
            "variant for a given date (identical snapshot); only persona simulation "
            "is duplicated across the two variants"
        ),
    }
