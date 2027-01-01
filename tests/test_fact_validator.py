from datetime import date

from crossloop.news.validator import FactValidator
from crossloop.schemas.news import NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


def _article(**overrides) -> NewsArticle:
    base = dict(
        article_id="a1",
        title="Team wins the cricket world cup",
        url="https://example.com/story",
        source_name="Example News",
        published_date="2024-01-01",
        topic="sports",
        body="The national team wins the cricket world cup after a thrilling final chase.",
        full_text_available=True,
    )
    base.update(overrides)
    return NewsArticle.model_validate(base)


def _fact(**overrides) -> NewsFact:
    base = dict(
        fact_id="a1-0",
        article_id="a1",
        topic="sports",
        statement="The team won the cricket world cup.",
        answer="CRICKET",
        original_text="cricket",
        answer_type="event",
        depth="article",
        evidence="cricket world cup",
        answer_length=7,
        confidence=0.9,
    )
    base.update(overrides)
    return NewsFact.model_validate(base)


def test_accepts_grounded_fact():
    article = _article()
    outcome = FactValidator().validate([_fact()], {"a1": article}, NEWS_DATE)
    assert len(outcome.accepted) == 1
    assert not outcome.rejections


def test_rejects_unsupported_evidence():
    article = _article()
    fact = _fact(evidence="a claim never made in the source", original_text="nonexistent")
    outcome = FactValidator().validate([fact], {"a1": article}, NEWS_DATE)
    assert not outcome.accepted
    assert outcome.rejections[0].reason == "unsupported"


def test_rejects_date_mismatch():
    article = _article(published_date="2024-01-02")
    outcome = FactValidator().validate([_fact()], {"a1": article}, NEWS_DATE)
    assert not outcome.accepted
    assert outcome.rejections[0].reason == "date_mismatch"


def test_rejects_unknown_article():
    outcome = FactValidator().validate([_fact()], {}, NEWS_DATE)
    assert not outcome.accepted
    assert outcome.rejections[0].reason == "unknown_article"


def test_headline_depth_fact_must_be_supported_by_headline_not_body_only():
    article = _article(
        title="Short headline",
        body="The cricket world cup win is described only deep in the article body.",
    )
    fact = _fact(depth="headline", evidence="cricket world cup win")
    outcome = FactValidator().validate([fact], {"a1": article}, NEWS_DATE)
    assert not outcome.accepted
    assert outcome.rejections[0].reason == "unsupported"


def test_headline_depth_fact_accepted_when_in_headline():
    article = _article(title="Team wins the cricket world cup today")
    fact = _fact(depth="headline", evidence="wins the cricket world cup")
    outcome = FactValidator().validate([fact], {"a1": article}, NEWS_DATE)
    assert len(outcome.accepted) == 1


def test_rejects_common_filler_word_as_answer():
    article = _article(body="The match was for the win, and that was clear.")
    fact = _fact(answer="FOR", original_text="for", evidence="for the win", answer_length=3)
    outcome = FactValidator().validate([fact], {"a1": article}, NEWS_DATE)
    assert not outcome.accepted
    assert outcome.rejections[0].reason == "filler_word"


def test_duplicate_answers_become_alternates_not_dropped():
    article = _article()
    strong = _fact(fact_id="a1-0", confidence=0.95)
    weak_duplicate = _fact(fact_id="a1-1", confidence=0.5)
    outcome = FactValidator().validate([weak_duplicate, strong], {"a1": article}, NEWS_DATE)
    assert len(outcome.accepted) == 1
    assert outcome.accepted[0].fact_id == "a1-0"
    assert len(outcome.alternates) == 1
    assert outcome.alternates[0].fact_id == "a1-1"
