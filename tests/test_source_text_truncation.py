from datetime import date

from crossloop.creator.clue_generator import source_text_for
from crossloop.schemas.news import NewsArticle, NewsFact

NEWS_DATE = date(2024, 1, 1)


def _fact(depth: str) -> NewsFact:
    return NewsFact.model_validate(
        dict(
            fact_id="f1",
            article_id="a1",
            topic="sports",
            statement="x happened",
            answer="CRICKET",
            original_text="cricket",
            answer_type="event",
            depth=depth,
            evidence="x",
            answer_length=7,
        )
    )


def _article(body: str) -> NewsArticle:
    return NewsArticle.model_validate(
        dict(
            article_id="a1",
            title="Headline",
            url="https://example.com/a1",
            source_name="Example",
            published_date=NEWS_DATE,
            topic="sports",
            body=body,
            full_text_available=True,
        )
    )


def test_no_truncation_by_default():
    long_body = "A" * 5000
    text = source_text_for(_fact("article"), _article(long_body))
    assert len(text) > 5000


def test_truncates_body_when_max_chars_set():
    long_body = "A" * 5000
    text = source_text_for(_fact("article"), _article(long_body), max_chars=3000)
    assert len(text) <= 3000 + len("Headline\n")


def test_does_not_truncate_short_body():
    short_body = "short article body"
    text = source_text_for(_fact("article"), _article(short_body), max_chars=3000)
    assert text == f"Headline\n{short_body}"


def test_headline_depth_ignores_max_chars():
    long_body = "A" * 5000
    text = source_text_for(_fact("headline"), _article(long_body), max_chars=10)
    assert text == "Headline"
