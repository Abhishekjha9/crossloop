"""Wikipedia Current Events Portal -> publisher archives news source.

Why this provider: Wikipedia's "Portal:Current events" pages are maintained
by editors who cite the original publisher article for every item, across
all the topics we need (sports, entertainment/arts, politics, business,
tech, etc.), going back years, for free and without an API key. We treat
the portal page purely as an *index* into real publisher URLs ("publisher
archives"); the portal's own summary text is never stored as article
content. Every `NewsArticle` this source returns is built strictly from
metadata (title, date, body) we actually retrieved from the publisher's own
page via `trafilatura`.

As of Phase 2.1 this is a **supplementary** source -- `GuardianArchiveProvider`
is primary for sports/entertainment/current_affairs, since it yields a much
higher full-text success rate and lets us target per-topic coverage
directly. Wikipedia still covers breadth/diversity gaps Guardian's 10
sections don't reach.

Known limitations (document per the assignment):
- Coverage is editorial, not exhaustive: Wikipedia volunteers choose what
  makes the page, so minor stories are under-represented, and the mix is
  skewed toward "current_affairs"-coded categories (armed conflicts,
  politics, disasters) on most days -- the reason Guardian is now primary.
- Many publishers block automated fetches (Cloudflare challenges, 401/403)
  or paywall the body. When that happens we drop the candidate entirely
  rather than inventing a headline from Wikipedia's own paraphrase -- we
  have observed roughly 40-65% of cited publisher URLs to be fetchable in
  practice; the rest are recorded in `skipped_articles` with a reason.
- A portal page may not exist for very recent or very old dates; in that
  case this source returns an empty result rather than fabricating one.
- "Original publication date" is trafilatura/htmldate's best-effort
  extraction of `article:published_time`-style metadata (configured with
  `original_date=True` to prefer the original date over an update
  timestamp); we additionally record any distinct modified timestamp we
  can find as `updated_date`. When no date can be extracted at all, the
  candidate is rejected ("publication date not verifiable").
"""

from __future__ import annotations

import json
import logging
import re
from calendar import month_name
from datetime import date

import httpx
import trafilatura

from crossloop.news.extraction import build_article_from_extraction
from crossloop.news.http_retry import get_with_retries
from crossloop.news.ingestion import NewsIngestor
from crossloop.news.processing import ArticleProcessor, classify_topic
from crossloop.schemas.news import (
    AcquisitionStats,
    NewsAcquisitionResult,
    NewsArticle,
    SkippedArticle,
)

logger = logging.getLogger(__name__)

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"

_HEADING_RE = re.compile(r"^'''(.+?)'''\s*$")
_BULLET_RE = re.compile(r"^\*+\s*(.*)$")
_CITATION_RE = re.compile(r"\[(https?://[^\s\]]+)\s*([^\]]*)\]")

__all__ = [
    "WikipediaCurrentEventsSource",
    "build_article_from_extraction",  # re-exported for test/back-compat use
]


def _portal_page_title(news_date: date) -> str:
    return f"Portal:Current events/{news_date.year} {month_name[news_date.month]} {news_date.day}"


def _parse_wikitext_citations(wikitext: str) -> list[tuple[str, str, str]]:
    """Return (heading, url, label) for every citation link in the page."""
    heading = "other"
    out: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for line in wikitext.splitlines():
        heading_match = _HEADING_RE.match(line.strip())
        if heading_match:
            heading = heading_match.group(1)
            continue
        bullet_match = _BULLET_RE.match(line.strip())
        if not bullet_match:
            continue
        for url, label in _CITATION_RE.findall(bullet_match.group(1)):
            if url in seen:
                continue
            seen.add(url)
            out.append((heading, url, label.strip().strip("()'")))
    return out


class WikipediaCurrentEventsSource(NewsIngestor):
    """Concrete NewsIngestor: Wikipedia Current Events portal as an index,
    publisher pages as the actual source of article content.
    """

    def __init__(
        self,
        user_agent: str,
        request_timeout_seconds: float = 15.0,
        min_full_text_chars: int = 400,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.request_timeout_seconds = request_timeout_seconds
        self.min_full_text_chars = min_full_text_chars
        self._client = http_client or httpx.Client(
            timeout=request_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )
        self._processor = ArticleProcessor(min_full_text_chars=min_full_text_chars)

    def _fetch_wikitext(self, news_date: date) -> str | None:
        title = _portal_page_title(news_date)
        resp = get_with_retries(
            self._client,
            WIKIPEDIA_API_URL,
            params={"action": "parse", "page": title, "format": "json", "prop": "wikitext"},
        )
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            logger.warning("no Current Events portal page for %s: %s", news_date, data["error"])
            return None
        return data["parse"]["wikitext"]["*"]

    def _fetch_and_extract(self, url: str) -> dict | None:
        resp = get_with_retries(self._client, url)
        resp.raise_for_status()
        raw = trafilatura.extract(
            resp.text,
            output_format="json",
            with_metadata=True,
            date_extraction_params={"original_date": True},
        )
        return json.loads(raw) if raw else None

    def fetch(self, news_date: date) -> NewsAcquisitionResult:
        wikitext = self._fetch_wikitext(news_date)
        citations = _parse_wikitext_citations(wikitext) if wikitext else []

        articles: list[NewsArticle] = []
        skipped: list[SkippedArticle] = []

        for heading, url, label in citations:
            topic = classify_topic(heading)
            try:
                extracted = self._fetch_and_extract(url)
            except httpx.HTTPError as exc:
                skipped.append(SkippedArticle(url=url, reason=f"fetch error: {exc}"))
                continue
            verdict = build_article_from_extraction(
                url=url,
                topic=topic,
                news_date=news_date,
                extracted=extracted,
                fallback_source_name=label,
                min_full_text_chars=self.min_full_text_chars,
            )
            if isinstance(verdict, SkippedArticle):
                skipped.append(verdict)
            else:
                articles.append(verdict)

        kept, dedupe_reasons = self._processor.dedupe(articles)
        skipped.extend(SkippedArticle(url="", reason=r) for r in dedupe_reasons)

        by_topic: dict[str, int] = {}
        for a in kept:
            by_topic[a.topic] = by_topic.get(a.topic, 0) + 1

        stats = AcquisitionStats(
            news_date=news_date,
            candidates_found=len(citations),
            accepted_full_text=sum(1 for a in kept if a.full_text_available),
            accepted_headline_only=sum(1 for a in kept if not a.full_text_available),
            skipped=len(skipped),
            by_topic=by_topic,
        )
        return NewsAcquisitionResult(
            news_date=news_date, articles=kept, skipped_articles=skipped, stats=stats
        )
