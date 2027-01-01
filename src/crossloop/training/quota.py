"""Quota-aware preflight estimate -- pure arithmetic, no network/LLM calls.

Numbers are derived from configured caps (`Settings`) plus the one genuine
reference data point this project has: the real Phase 5 live simulation
(8 LLM requests per persona for one 8-word puzzle, documented in the
README), not invented constants.
"""

from __future__ import annotations

from crossloop.config import Settings

_WORDS_PER_PUZZLE = 8
_PERSONAS = 3
_REQUESTS_PER_WORD_PER_PERSONA = 1  # observed in the real Phase 5 dev-date run


def estimate_training_quota(num_rounds: int, settings: Settings) -> dict:
    articles_per_round = settings.news_topic_acquisition_target * 3  # 3 primary topics
    fact_extraction_calls = articles_per_round  # one extraction call per article

    # generation + bounded regenerations + one verification call per fact
    clue_calls = settings.clue_max_facts_per_day * (2 + settings.clue_max_regenerations_per_fact)

    simulation_calls = _WORDS_PER_PUZZLE * _PERSONAS * _REQUESTS_PER_WORD_PER_PERSONA

    per_round = fact_extraction_calls + clue_calls + simulation_calls
    return {
        "rounds": num_rounds,
        "per_round_estimated_llm_requests": per_round,
        "total_estimated_llm_requests": per_round * num_rounds,
        "breakdown_per_round": {
            "fact_extraction": fact_extraction_calls,
            "clue_generation_and_verification": clue_calls,
            "persona_simulation": simulation_calls,
        },
        "note": "worst-case retries/regenerations not included; actual usage is typically lower",
    }
