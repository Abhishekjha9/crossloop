"""Shared article-extraction pipeline, used by every NewsIngestor.

Turns whatever `trafilatura` extracted from one publisher page into either a
grounded `NewsArticle` or a `SkippedArticle` with a reason -- never a
fabricated headline or date. Kept provider-agnostic (no HTTP/network code
here) so it can be unit tested with canned metadata and reused unchanged by
`WikipediaCurrentEventsSource`, `GuardianArchiveProvider`, and any future
source.
"""

from __future__ import annotations

import hashlib
from datetime import date
from urllib.parse import urlsplit

from crossloop.news.processing import is_junk_body, validate_body
from crossloop.schemas.news import NewsArticle, SkippedArticle

BLOCKED_TITLES = {"just a moment...", "attention required!", "access denied"}


def article_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]


def build_article_from_extraction(
    *,
    url: str,
    topic: str,
    news_date: date,
    extracted: dict | None,
    fallback_source_name: str,
    min_full_text_chars: int,
) -> NewsArticle | SkippedArticle:
    """Pure function: turn trafilatura's extracted metadata into a verdict.

    Kept separate from the network/HTTP layer so it can be unit tested with
    canned `extracted` dicts and no real fetch.
    """
    if not extracted:
        return SkippedArticle(url=url, reason="no extractable metadata")

    title = (extracted.get("title") or "").strip()
    if not title or title.lower() in BLOCKED_TITLES:
        return SkippedArticle(url=url, reason="blocked or interstitial page")

    text = extracted.get("text") or ""
    if is_junk_body(text) and is_junk_body(title):
        return SkippedArticle(url=url, reason="blocked or interstitial page")

    date_str = extracted.get("date")
    if not date_str:
        return SkippedArticle(url=url, reason="publication date not verifiable")
    try:
        published_date = date.fromisoformat(str(date_str)[:10])
    except ValueError:
        return SkippedArticle(url=url, reason="publication date not parseable")

    if published_date != news_date:
        return SkippedArticle(
            url=url, reason=f"published_date {published_date} != requested {news_date}"
        )

    updated_raw = extracted.get("updated_date") or extracted.get("modified")
    updated_date = None
    if updated_raw:
        try:
            candidate = date.fromisoformat(str(updated_raw)[:10])
            if candidate != published_date:
                updated_date = candidate
        except ValueError:
            updated_date = None

    source_name = extracted.get("sitename") or fallback_source_name or urlsplit(url).netloc
    full_text_available = validate_body(text, min_full_text_chars)

    return NewsArticle(
        article_id=article_id(url),
        title=title,
        url=url,
        source_name=source_name,
        published_date=published_date,
        updated_date=updated_date,
        topic=topic,
        body=text if not is_junk_body(text) else "",
        full_text_available=full_text_available,
    )
