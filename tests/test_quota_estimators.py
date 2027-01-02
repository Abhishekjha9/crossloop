from crossloop.config import Settings
from crossloop.held_out_eval.quota import estimate_evaluation_quota
from crossloop.training.quota import estimate_training_quota


def _settings(**overrides) -> Settings:
    base = dict(
        news_topic_acquisition_target=10,
        clue_max_facts_per_day=50,
        clue_max_regenerations_per_fact=1,
        extraction_batch_max_items=1,
        generation_batch_max_items=1,
        verification_batch_max_items=1,
        verification_llm_provider="openai_compatible",
        gemini_daily_request_quota=500,
        groq_daily_request_quota=100,
        groq_daily_token_quota=500_000,
    )
    base.update(overrides)
    return Settings(**base)


def test_batching_reduces_request_counts():
    unbatched = estimate_training_quota(5, _settings())
    batched = estimate_training_quota(
        5,
        _settings(
            extraction_batch_max_items=10,
            generation_batch_max_items=10,
            verification_batch_max_items=10,
            extraction_batch_max_chars=100_000,
            generation_batch_max_chars=100_000,
            verification_batch_max_chars=100_000,
        ),
    )
    batched_gemini = batched["gemini"]["total_estimated_requests"]
    unbatched_gemini = unbatched["gemini"]["total_estimated_requests"]
    batched_groq = batched["groq"]["total_estimated_requests"]
    unbatched_groq = unbatched["groq"]["total_estimated_requests"]
    assert batched_gemini < unbatched_gemini
    assert batched_groq < unbatched_groq


def test_verification_on_groq_is_excluded_from_gemini_count():
    settings = _settings(verification_llm_provider="openai_compatible")
    estimate = estimate_training_quota(1, settings)
    assert estimate["groq"]["per_round_estimated_requests"] > 0
    breakdown = estimate["breakdown_per_round"]
    gemini_only = (
        breakdown["fact_extraction"]
        + breakdown["clue_generation"]
        + breakdown["persona_simulation"]
    )
    assert estimate["gemini"]["per_round_estimated_requests"] == gemini_only


def test_verification_on_gemini_folds_into_gemini_count():
    settings = _settings(verification_llm_provider="gemini")
    estimate = estimate_training_quota(1, settings)
    assert estimate["groq"]["per_round_estimated_requests"] == 0
    breakdown = estimate["breakdown_per_round"]
    assert estimate["gemini"]["per_round_estimated_requests"] == sum(breakdown.values())


def test_evaluation_estimate_doubles_simulation_not_extraction():
    settings = _settings()
    estimate = estimate_evaluation_quota(3, settings)
    breakdown = estimate["breakdown_per_date"]
    training_estimate = estimate_training_quota(1, settings)
    # extraction/generation/verification shared across variants -> same per-date
    # counts as one training round's per-round counts.
    assert (
        breakdown["fact_extraction_shared_across_variants"]
        == (training_estimate["breakdown_per_round"]["fact_extraction"])
    )
    # simulation is doubled (baseline + trained)
    assert (
        breakdown["persona_simulation_both_variants"]
        == 2 * (training_estimate["breakdown_per_round"]["persona_simulation"])
    )


def test_rounds_per_quota_reset_is_reported():
    settings = _settings(
        extraction_batch_max_items=10, generation_batch_max_items=10,
        verification_batch_max_items=10, extraction_batch_max_chars=100_000,
        generation_batch_max_chars=100_000, verification_batch_max_chars=100_000,
    )  # fmt: skip
    estimate = estimate_training_quota(5, settings)
    assert estimate["gemini"]["rounds_per_quota_reset"] >= 1
