from datetime import date

from crossloop.creator.clue_generator import RawClue
from crossloop.creator.clue_validator import ClueValidator
from crossloop.schemas.news import NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


def _fact(**overrides) -> NewsFact:
    base = dict(
        fact_id="f1",
        article_id="a1",
        topic="sports",
        statement="The team won the cricket world cup.",
        answer="CRICKET",
        original_text="cricket",
        answer_type="event",
        depth="article",
        evidence="cricket world cup",
        answer_length=7,
    )
    base.update(overrides)
    return NewsFact.model_validate(base)


def _article(**overrides) -> NewsArticle:
    base = dict(
        article_id="a1",
        title="Team wins the cricket world cup",
        url="https://example.com/a1",
        source_name="Example",
        published_date=NEWS_DATE,
        topic="sports",
        body="The national team wins the cricket world cup after a thrilling final today.",
        full_text_available=True,
    )
    base.update(overrides)
    return NewsArticle.model_validate(base)


def test_accepts_valid_clue():
    raw = RawClue(style="direct", clue="A sport decided in a final match", evidence_used="final")
    verdict = ClueValidator().validate(raw, _fact(), _article(), NEWS_DATE)
    assert verdict.staged is not None
    assert verdict.rejection_reason is None


def test_rejects_answer_leakage():
    raw = RawClue(style="direct", clue="This cricket match was thrilling", evidence_used="cricket")
    verdict = ClueValidator().validate(raw, _fact(), _article(), NEWS_DATE)
    assert verdict.staged is None
    assert verdict.rejection_reason == "answer_leakage"


def test_rejects_unsupported_claim():
    raw = RawClue(
        style="direct", clue="A sport with a trophy ceremony", evidence_used="a claim never made"
    )
    verdict = ClueValidator().validate(raw, _fact(), _article(), NEWS_DATE)
    assert verdict.rejection_reason == "unsupported_claim"


def test_rejects_invalid_source_date():
    raw = RawClue(style="direct", clue="A sport decided in a final match", evidence_used="final")
    stale_article = _article(published_date=date(2024, 1, 2))
    verdict = ClueValidator().validate(raw, _fact(), stale_article, NEWS_DATE)
    assert verdict.rejection_reason == "invalid_source_date"


def test_rejects_misleading_depth_label():
    # "thrilling final" is only in the body, not the headline -- a fact
    # claiming "headline" depth but relying on body-only evidence is mislabeled.
    raw = RawClue(
        style="direct",
        clue="A sport decided in a thrilling finish",
        evidence_used="thrilling final",
    )
    headline_fact = _fact(depth="headline")
    verdict = ClueValidator().validate(raw, headline_fact, _article(), NEWS_DATE)
    assert verdict.rejection_reason == "misleading_depth_label"


def test_accepts_headline_depth_when_evidence_in_headline():
    raw = RawClue(
        style="direct",
        clue="A sport decided after a big win",
        evidence_used="wins the cricket world cup",
    )
    headline_fact = _fact(depth="headline")
    verdict = ClueValidator().validate(raw, headline_fact, _article(), NEWS_DATE)
    assert verdict.staged is not None


def test_rejects_empty_clue():
    raw = RawClue(style="direct", clue="", evidence_used="final")
    verdict = ClueValidator().validate(raw, _fact(), _article(), NEWS_DATE)
    assert verdict.rejection_reason == "malformed_clue"


def test_rejects_invalid_answer_format():
    # NewsFact itself rejects bad answers on construction; simulate a
    # corrupted/deserialized fact to test this validator's own defense-in-depth.
    raw = RawClue(style="direct", clue="A sport decided in a final match", evidence_used="final")
    bad_fact = NewsFact.model_construct(
        **{**_fact().model_dump(), "answer": "ab", "answer_length": 2}
    )
    verdict = ClueValidator().validate(raw, bad_fact, _article(), NEWS_DATE)
    assert verdict.rejection_reason == "invalid_answer_format"
