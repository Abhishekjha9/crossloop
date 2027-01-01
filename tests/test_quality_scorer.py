from datetime import date

from crossloop.creator.clue_validator import StagedCandidate
from crossloop.creator.quality_scorer import score_candidate
from crossloop.creator.semantic_verifier import VerificationResult
from crossloop.schemas.news import NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


def _fact(**overrides) -> NewsFact:
    base = dict(
        fact_id="f1",
        article_id="a1",
        topic="sports",
        statement="Scott Williams defeated Michael van Gerwen in the world championship",
        answer="WILLIAMS",
        original_text="Scott Williams",
        answer_type="person",
        depth="article",
        evidence="Scott Williams defeated Michael van Gerwen",
        answer_length=8,
    )
    base.update(overrides)
    return NewsFact.model_validate(base)


def _article() -> NewsArticle:
    return NewsArticle.model_validate(
        dict(
            article_id="a1",
            title="Williams shocks Van Gerwen",
            url="https://example.com/a1",
            source_name="Example",
            published_date=NEWS_DATE,
            topic="sports",
            body="Scott Williams defeated Michael van Gerwen in the world "
            "championship 5-3 on Monday.",
            full_text_available=True,
        )
    )


def _staged(clue: str, evidence: str) -> StagedCandidate:
    return StagedCandidate(
        fact=_fact(), article=_article(), style="direct", clue=clue, evidence=evidence
    )


def _passing_verification() -> VerificationResult:
    return VerificationResult(
        style="direct",
        factually_grounded=True,
        answer_identifiable=True,
        clear=True,
        natural=True,
        depth_correct=True,
        notes="",
    )


def _failing_verification() -> VerificationResult:
    return VerificationResult(
        style="direct",
        factually_grounded=False,
        answer_identifiable=False,
        clear=False,
        natural=False,
        depth_correct=False,
        notes="weak",
    )


def test_all_components_in_range():
    staged = _staged(
        "Player who beat Van Gerwen 5-3 on Monday night",
        "Scott Williams defeated Michael van Gerwen",
    )
    score = score_candidate(staged, _article().body, _passing_verification())
    for value in (
        score.grounding,
        score.clarity,
        score.specificity,
        score.relevance,
        score.naturalness,
        score.total,
    ):
        assert 0.0 <= value <= 1.0


def test_passing_verification_scores_higher_than_failing():
    staged = _staged(
        "Player who beat Van Gerwen 5-3 on Monday night",
        "Scott Williams defeated Michael van Gerwen",
    )
    good = score_candidate(staged, _article().body, _passing_verification())
    bad = score_candidate(staged, _article().body, _failing_verification())
    assert good.total > bad.total
    assert good.grounding > bad.grounding
    assert good.naturalness > bad.naturalness


def test_grounding_penalizes_evidence_not_in_source_text():
    staged = _staged("A vague clue", "a fact never mentioned anywhere")
    score = score_candidate(staged, _article().body, _passing_verification())
    assert score.grounding < 1.0


def test_naturalness_penalizes_llm_artifact_phrases():
    staged = _staged(
        "This refers to the player who won", "Scott Williams defeated Michael van Gerwen"
    )
    score_with_artifact = score_candidate(staged, _article().body, None)
    staged_clean = _staged(
        "Player who beat Van Gerwen 5-3 on Monday night",
        "Scott Williams defeated Michael van Gerwen",
    )
    score_clean = score_candidate(staged_clean, _article().body, None)
    assert score_with_artifact.naturalness < score_clean.naturalness


def test_specificity_rewards_concrete_details():
    vague = _staged("A player who won a match", "Scott Williams defeated Michael van Gerwen")
    specific = _staged(
        "Player who won 5-3 against Van Gerwen", "Scott Williams defeated Michael van Gerwen"
    )
    vague_score = score_candidate(vague, _article().body, None)
    specific_score = score_candidate(specific, _article().body, None)
    assert specific_score.specificity >= vague_score.specificity
