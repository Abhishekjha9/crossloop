from datetime import date

from crossloop.news.wikipedia_source import (
    _parse_wikitext_citations,
    _portal_page_title,
    build_article_from_extraction,
)
from crossloop.schemas.news import NewsArticle, SkippedArticle

NEWS_DATE = date(2024, 1, 1)


def _extracted(**overrides) -> dict:
    base = dict(title="Real headline", date="2024-01-01", text="A" * 500, sitename="Example News")
    base.update(overrides)
    return base


def test_portal_page_title_format():
    assert _portal_page_title(date(2024, 1, 1)) == "Portal:Current events/2024 January 1"
    assert _portal_page_title(date(2024, 12, 30)) == "Portal:Current events/2024 December 30"


def test_parse_wikitext_citations_extracts_heading_url_label():
    wikitext = (
        "'''Sports'''\n"
        "*A team wins. [https://example.com/a (Reuters)]\n"
        "'''Arts and culture'''\n"
        "**A film premieres. [https://example.com/b (AP)]\n"
    )
    citations = _parse_wikitext_citations(wikitext)
    assert citations == [
        ("Sports", "https://example.com/a", "Reuters"),
        ("Arts and culture", "https://example.com/b", "AP"),
    ]


def test_parse_wikitext_citations_dedupes_repeated_url():
    wikitext = (
        "'''Sports'''\n"
        "*First mention. [https://example.com/a (Reuters)]\n"
        "*Second mention same link. [https://example.com/a (Reuters)]\n"
    )
    assert len(_parse_wikitext_citations(wikitext)) == 1


def test_build_article_accepts_matching_full_text():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=_extracted(),
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, NewsArticle)
    assert result.full_text_available is True
    assert result.published_date == NEWS_DATE


def test_build_article_headline_only_when_body_too_short():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=_extracted(text="short teaser"),
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, NewsArticle)
    assert result.full_text_available is False


def test_build_article_rejects_date_mismatch():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=_extracted(date="2024-01-02"),
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, SkippedArticle)
    assert "published_date" in result.reason


def test_build_article_rejects_missing_date():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=_extracted(date=None),
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, SkippedArticle)
    assert "not verifiable" in result.reason


def test_build_article_rejects_blocked_interstitial():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=_extracted(title="Just a moment..."),
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, SkippedArticle)


def test_build_article_rejects_no_metadata():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=None,
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, SkippedArticle)


def test_build_article_distinguishes_updated_from_published_date():
    result = build_article_from_extraction(
        url="https://example.com/a",
        topic="sports",
        news_date=NEWS_DATE,
        extracted=_extracted(modified="2024-01-03"),
        fallback_source_name="Fallback",
        min_full_text_chars=400,
    )
    assert isinstance(result, NewsArticle)
    assert result.published_date == NEWS_DATE
    assert result.updated_date is not None
    assert result.updated_date != result.published_date
