from crossloop.news.processing import (
    ArticleProcessor,
    classify_topic,
    is_junk_body,
    normalize_url,
    validate_body,
)
from crossloop.schemas.news import NewsArticle


def _article(**overrides) -> NewsArticle:
    base = dict(
        article_id="a1",
        title="Team wins championship",
        url="https://example.com/sports/story",
        source_name="Example News",
        published_date="2024-01-01",
        topic="sports",
        body="A" * 500,
        full_text_available=True,
    )
    base.update(overrides)
    return NewsArticle.model_validate(base)


def test_normalize_url_strips_tracking_params_and_trailing_slash():
    assert (
        normalize_url("https://Example.com/Story/?utm_source=x&id=1")
        == "https://example.com/Story?id=1"
    )


def test_normalize_url_strips_fragment():
    assert normalize_url("https://example.com/story#section") == "https://example.com/story"


def test_classify_topic_mapping():
    assert classify_topic("Sports") == "sports"
    assert classify_topic("Arts and culture") == "entertainment"
    assert classify_topic("Business and economy") == "current_affairs"
    assert classify_topic("Politics and elections") == "current_affairs"
    assert classify_topic("Something unmapped") == "other"


def test_is_junk_body_detects_interstitials():
    assert is_junk_body("Please enable JavaScript and cookies to continue")
    assert is_junk_body("Just a moment...")
    assert not is_junk_body("A real article about the economy grows steadily.")


def test_validate_body_rejects_short_and_junk():
    assert validate_body("A" * 500, min_full_text_chars=400)
    assert not validate_body("too short", min_full_text_chars=400)
    assert not validate_body("Enable JavaScript" + "A" * 500, min_full_text_chars=400)


def test_dedupe_drops_exact_url_duplicate():
    a1 = _article(article_id="a1", url="https://example.com/story")
    a2 = _article(article_id="a2", url="https://example.com/story?utm_source=x")
    kept, reasons = ArticleProcessor().dedupe([a1, a2])
    assert len(kept) == 1
    assert any("duplicate url" in r for r in reasons)


def test_dedupe_drops_near_duplicate_titles_same_topic():
    a1 = _article(article_id="a1", title="Team wins the championship final", url="https://x.com/1")
    a2 = _article(article_id="a2", title="Team wins the championship final!", url="https://x.com/2")
    kept, reasons = ArticleProcessor().dedupe([a1, a2])
    assert len(kept) == 1
    assert any("near-duplicate" in r for r in reasons)


def test_dedupe_keeps_similar_titles_in_different_topics():
    a1 = _article(article_id="a1", title="Big win today", topic="sports", url="https://x.com/1")
    a2 = _article(
        article_id="a2", title="Big win today", topic="entertainment", url="https://x.com/2"
    )
    kept, _ = ArticleProcessor().dedupe([a1, a2])
    assert len(kept) == 2
