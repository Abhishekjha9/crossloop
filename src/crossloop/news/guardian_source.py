"""The Guardian's dated category archive pages as a primary news source.

Archive URL pattern: https://www.theguardian.com/{section}/{year}/{month}/{day}/all
-- `{month}` must be a lowercase 3-letter English abbreviation (`jan`, `feb`,
...), not a zero-padded number: empirically, `.../2024/01/01/all` 404s while
`.../2024/jan/01/all` is the real archive URL. We use a fixed month-name
table rather than `strftime("%b")` so the URL never depends on the host's
locale.

Why Guardian, and why primary over Wikipedia: The Guardian exposes one
archive page per section per day, directly covering all three of our
primary topics through 10 named sections, and (unlike most publishers we
tested) does not bot-block or paywall ordinary fetches -- full-text
extraction succeeds far more often than through Wikipedia's mixed-publisher
citations. Wikipedia Current Events remains a supplementary source for
breadth once Guardian's sections are exhausted for a topic (see
`crossloop.news.acquisition.CategoryAcquirer`).

Known limitations:
- Single-publisher bias: every fact grounded here reflects one editorial
  voice. We mitigate this by keeping Wikipedia as a second, independent
  source, never the only one.
- Archive pages list a section's *UK output* for the day; very old dates
  (pre-archive, pre-2000s) or future dates return 404 -- handled as "no
  candidates for this section/date", not an error.
- The same article can appear multiple times on one archive page (e.g. a
  "most viewed" rail); we dedupe by canonical URL before fetching.
- Rate limiting / transient failures (429, 5xx) are retried with bounded
  exponential backoff (`crossloop.news.http_retry`); persistent failures are
  skipped and logged, never retried forever.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date

import httpx
import trafilatura

from crossloop.news.extraction import build_article_from_extraction
from crossloop.news.http_retry import get_with_retries
from crossloop.news.ingestion import NewsIngestor
from crossloop.news.processing import ArticleProcessor
from crossloop.schemas.news import (
    AcquisitionStats,
    NewsAcquisitionResult,
    NewsArticle,
    SkippedArticle,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://www.theguardian.com"

# Display name (as named in the assignment) -> Guardian URL section slug.
SECTIONS: dict[str, str] = {
    "Sport": "sport",
    "Football": "football",
    "Film": "film",
    "Music": "music",
    "Culture": "culture",
    "TV and Radio": "tv-and-radio",
    "Politics": "politics",
    "Business": "business",
    "Technology": "technology",
    "World": "world",
}

# Guardian section slug -> one of our 4 assignment topics.
SECTION_TOPIC: dict[str, str] = {
    "sport": "sports",
    "football": "sports",
    "film": "entertainment",
    "music": "entertainment",
    "culture": "entertainment",
    "tv-and-radio": "entertainment",
    "politics": "current_affairs",
    "business": "current_affairs",
    "technology": "current_affairs",
    "world": "current_affairs",
}

# Locale-independent month abbreviations for the archive URL -- deliberately
# not strftime("%b"), which depends on the host's locale.
_MONTH_ABBR = {
    1: "jan",
    2: "feb",
    3: "mar",
    4: "apr",
    5: "may",
    6: "jun",
    7: "jul",
    8: "aug",
    9: "sep",
    10: "oct",
    11: "nov",
    12: "dec",
}


def archive_url(section_slug: str, news_date: date) -> str:
    month = _MONTH_ABBR[news_date.month]
    return f"{BASE_URL}/{section_slug}/{news_date.year}/{month}/{news_date.day:02d}/all"


def _article_link_pattern(section_slug: str, news_date: date) -> re.Pattern[str]:
    month = _MONTH_ABBR[news_date.month]
    prefix = re.escape(f"/{section_slug}/{news_date.year}/{month}/{news_date.day:02d}/")
    return re.compile(rf'href="(?:{re.escape(BASE_URL)})?({prefix}[^"?#]+)"')


def parse_archive_article_urls(html: str, section_slug: str, news_date: date) -> list[str]:
    """Return unique, absolute article URLs for this exact section/date."""
    pattern = _article_link_pattern(section_slug, news_date)
    seen: list[str] = []
    seen_set: set[str] = set()
    for match in pattern.finditer(html):
        path = match.group(1)
        suffix = path.rstrip("/").rsplit("/", 1)[-1]
        if suffix in ("", f"{news_date.day:02d}", "all"):
            continue  # the archive page / self-link, not an article
        url = f"{BASE_URL}{path}"
        if url not in seen_set:
            seen_set.add(url)
            seen.append(url)
    return seen


class GuardianArchiveProvider(NewsIngestor):
    """Primary NewsIngestor: The Guardian's dated category archives."""

    def __init__(
        self,
        user_agent: str,
        request_timeout_seconds: float = 15.0,
        min_full_text_chars: int = 400,
        max_retries: int = 3,
        retry_base_delay_seconds: float = 2.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.request_timeout_seconds = request_timeout_seconds
        self.min_full_text_chars = min_full_text_chars
        self.max_retries = max_retries
        self.retry_base_delay_seconds = retry_base_delay_seconds
        self._client = http_client or httpx.Client(
            timeout=request_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": user_agent},
        )
        self._processor = ArticleProcessor(min_full_text_chars=min_full_text_chars)

    def _get(self, url: str) -> httpx.Response:
        return get_with_retries(
            self._client,
            url,
            max_retries=self.max_retries,
            base_delay_seconds=self.retry_base_delay_seconds,
        )

    def _fetch_and_extract(self, url: str) -> dict | None:
        resp = self._get(url)
        resp.raise_for_status()
        raw = trafilatura.extract(
            resp.text,
            output_format="json",
            with_metadata=True,
            date_extraction_params={"original_date": True},
        )
        return json.loads(raw) if raw else None

    def fetch_section(
        self, section_slug: str, news_date: date, limit: int | None = None
    ) -> tuple[list[NewsArticle], list[SkippedArticle]]:
        """Fetch up to `limit` articles from one section's archive for one date."""
        topic = SECTION_TOPIC[section_slug]
        url = archive_url(section_slug, news_date)
        try:
            resp = self._get(url)
        except httpx.HTTPError as exc:
            logger.warning("archive page unreachable %s: %s", url, exc)
            return [], []

        if resp.status_code == 404:
            logger.info("no Guardian archive for %s on %s", section_slug, news_date)
            return [], []
        if resp.status_code != 200:
            logger.warning("archive page %s returned %d", url, resp.status_code)
            return [], []

        candidate_urls = parse_archive_article_urls(resp.text, section_slug, news_date)
        if limit is not None:
            candidate_urls = candidate_urls[:limit]

        articles: list[NewsArticle] = []
        skipped: list[SkippedArticle] = []
        for article_url in candidate_urls:
            try:
                extracted = self._fetch_and_extract(article_url)
            except httpx.HTTPError as exc:
                skipped.append(SkippedArticle(url=article_url, reason=f"fetch error: {exc}"))
                continue
            verdict = build_article_from_extraction(
                url=article_url,
                topic=topic,
                news_date=news_date,
                extracted=extracted,
                fallback_source_name="The Guardian",
                min_full_text_chars=self.min_full_text_chars,
            )
            if isinstance(verdict, SkippedArticle):
                skipped.append(verdict)
            else:
                articles.append(verdict)
        return articles, skipped

    def fetch(self, news_date: date) -> NewsAcquisitionResult:
        all_articles: list[NewsArticle] = []
        all_skipped: list[SkippedArticle] = []
        candidates_found = 0

        for section_slug in SECTIONS.values():
            articles, skipped = self.fetch_section(section_slug, news_date)
            candidates_found += len(articles) + len(skipped)
            all_articles.extend(articles)
            all_skipped.extend(skipped)

        kept, dedupe_reasons = self._processor.dedupe(all_articles)
        all_skipped.extend(SkippedArticle(url="", reason=r) for r in dedupe_reasons)

        by_topic: dict[str, int] = {}
        for a in kept:
            by_topic[a.topic] = by_topic.get(a.topic, 0) + 1

        stats = AcquisitionStats(
            news_date=news_date,
            candidates_found=candidates_found,
            accepted_full_text=sum(1 for a in kept if a.full_text_available),
            accepted_headline_only=sum(1 for a in kept if not a.full_text_available),
            skipped=len(all_skipped),
            by_topic=by_topic,
        )
        return NewsAcquisitionResult(
            news_date=news_date, articles=kept, skipped_articles=all_skipped, stats=stats
        )
