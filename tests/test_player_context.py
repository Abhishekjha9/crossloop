from datetime import date

from crossloop.player.context import build_persona_news_view
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PERSONAS

NEWS_DATE = date(2024, 1, 1)


def _article(aid: str, topic: str, body: str = "x" * 500, full: bool = True) -> NewsArticle:
    return NewsArticle(
        article_id=aid,
        title=f"Headline for {aid}",
        url=f"https://example.com/{aid}",
        source_name="Example",
        published_date=NEWS_DATE,
        topic=topic,
        body=body,
        full_text_available=full,
    )


def test_persona_gets_full_text_for_own_topic():
    persona = PERSONAS["sports_fan"]
    articles = [_article("a1", "sports", body="UNIQUE_SPORTS_BODY_TEXT")]
    view = build_persona_news_view(persona, articles)
    assert "UNIQUE_SPORTS_BODY_TEXT" in view


def test_persona_gets_headline_only_for_other_topics():
    persona = PERSONAS["sports_fan"]
    articles = [_article("a1", "entertainment", body="SECRET_ENTERTAINMENT_BODY")]
    view = build_persona_news_view(persona, articles)
    assert "SECRET_ENTERTAINMENT_BODY" not in view
    assert "Headline for a1" in view


def test_all_three_personas_get_full_text_only_on_their_own_topic():
    articles = [
        _article("sp", "sports", body="SPORTS_FULL_TEXT"),
        _article("en", "entertainment", body="ENTERTAINMENT_FULL_TEXT"),
        _article("ca", "current_affairs", body="CURRENT_AFFAIRS_FULL_TEXT"),
    ]
    for name, persona in PERSONAS.items():
        view = build_persona_news_view(persona, articles)
        own_topic = persona.full_article_topics[0]
        for article in articles:
            marker = article.body
            if article.topic == own_topic:
                assert marker in view, f"{name} should see full text for {article.topic}"
            else:
                assert marker not in view, f"{name} must not see full text for {article.topic}"


def test_headline_only_article_never_shows_body_even_on_own_topic():
    persona = PERSONAS["sports_fan"]
    articles = [_article("a1", "sports", body="SHOULD_NOT_APPEAR", full=False)]
    view = build_persona_news_view(persona, articles)
    assert "SHOULD_NOT_APPEAR" not in view


def test_deterministic_truncation_per_article():
    persona = PERSONAS["sports_fan"]
    long_body = "A" * 5000
    articles = [_article("a1", "sports", body=long_body)]
    view = build_persona_news_view(persona, articles, max_chars_per_article=100)
    assert "A" * 100 in view
    assert "A" * 101 not in view


def test_cumulative_full_text_budget_degrades_to_headline():
    persona = PERSONAS["sports_fan"]
    articles = [
        _article("a1", "sports", body="B" * 50),
        _article("a2", "sports", body="C" * 50),
    ]
    view = build_persona_news_view(
        persona, articles, max_chars_per_article=50, max_total_full_chars=50
    )
    assert "B" * 50 in view  # first article fits within budget
    assert "C" * 50 not in view  # second degrades to headline once budget is spent
    assert "Headline for a2" in view


def test_deterministic_given_same_input():
    persona = PERSONAS["entertainment_fan"]
    articles = [_article("a1", "entertainment"), _article("a2", "sports")]
    assert build_persona_news_view(persona, articles) == build_persona_news_view(persona, articles)
