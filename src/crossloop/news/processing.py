"""Article processing: URL normalization, dedup, topic mapping, body checks."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from urllib.parse import urlsplit, urlunsplit

from crossloop.schemas.news import NewsArticle

_TRACKING_PREFIXES = ("utm_", "fbclid", "gclid", "icid", "ito", "ref", "ref_src", "cmp")

_JUNK_BODY_MARKERS = (
    "enable javascript",
    "just a moment",
    "subscribe to continue",
    "accept cookies",
    "are you a robot",
)

_TOPIC_KEYWORDS: dict[str, str] = {
    "sport": "sports",
    "sports": "sports",
    "arts and culture": "entertainment",
    "arts and entertainment": "entertainment",
    "business and economy": "current_affairs",
    "politics and elections": "current_affairs",
    "law and crime": "current_affairs",
    "international relations": "current_affairs",
    "science and technology": "current_affairs",
    "health and environment": "current_affairs",
    "armed conflicts and attacks": "current_affairs",
    "disasters and accidents": "current_affairs",
}

TITLE_SIMILARITY_DUPLICATE_THRESHOLD = 0.9


def normalize_url(url: str) -> str:
    """Canonicalize a URL: lowercase scheme/host, strip tracking params/fragment."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/") or "/"
    query_pairs = [
        kv
        for kv in parts.query.split("&")
        if kv and not kv.split("=", 1)[0].lower().startswith(_TRACKING_PREFIXES)
    ]
    query = "&".join(query_pairs)
    return urlunsplit((scheme, netloc, path, query, ""))


def classify_topic(heading: str) -> str:
    """Map a Wikipedia Current-Events section heading to one of the 4 topics."""
    key = heading.strip().lower()
    return _TOPIC_KEYWORDS.get(key, "other")


def is_junk_body(text: str) -> bool:
    """True if `text` looks like a bot-block/interstitial page, not real content."""
    lowered = text.lower()
    return any(marker in lowered for marker in _JUNK_BODY_MARKERS)


def validate_body(text: str, min_full_text_chars: int) -> bool:
    """True iff `text` is long enough to count as a full article body."""
    return not is_junk_body(text) and len(text.strip()) >= min_full_text_chars


class ArticleProcessor:
    """Deduplicates and filters a batch of candidate NewsArticle objects."""

    def __init__(self, min_full_text_chars: int = 400) -> None:
        self.min_full_text_chars = min_full_text_chars

    def dedupe(self, articles: list[NewsArticle]) -> tuple[list[NewsArticle], list[str]]:
        """Drop exact canonical-URL duplicates and near-duplicate titles.

        Returns (kept, drop_reasons) where drop_reasons[i] explains the i-th
        dropped article (in original encounter order after the first keep).
        """
        kept: list[NewsArticle] = []
        dropped_reasons: list[str] = []
        seen_urls: set[str] = set()
        for article in articles:
            canon = normalize_url(str(article.url))
            if canon in seen_urls:
                dropped_reasons.append(f"duplicate url: {article.url}")
                continue
            if any(
                kept_article.topic == article.topic
                and _title_similarity(kept_article.title, article.title)
                >= TITLE_SIMILARITY_DUPLICATE_THRESHOLD
                for kept_article in kept
            ):
                dropped_reasons.append(f"near-duplicate title: {article.title!r}")
                continue
            seen_urls.add(canon)
            kept.append(article)
        return kept, dropped_reasons


def _normalize_title(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _title_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalize_title(a), _normalize_title(b)).ratio()
