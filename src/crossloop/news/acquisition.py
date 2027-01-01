"""Category-aware, multi-provider acquisition.

Guardian is primary (high full-text yield, direct per-topic sections);
Wikipedia Current Events is supplementary, used only when Guardian alone
doesn't reach a topic's target, so we don't pay for network/LLM work we
don't need. Coverage shortfalls are recorded explicitly in
`AcquisitionStats.coverage_gaps` -- never papered over by fabricating
articles.
"""

from __future__ import annotations

import logging
from datetime import date

from crossloop.news.guardian_source import SECTION_TOPIC, GuardianArchiveProvider
from crossloop.news.ingestion import NewsIngestor
from crossloop.news.processing import ArticleProcessor
from crossloop.news.wikipedia_source import WikipediaCurrentEventsSource
from crossloop.schemas.news import (
    AcquisitionStats,
    NewsAcquisitionResult,
    NewsArticle,
    SkippedArticle,
)

logger = logging.getLogger(__name__)

PRIMARY_TOPICS = ("sports", "entertainment", "current_affairs")

TOPIC_SECTIONS: dict[str, list[str]] = {}
for _slug, _topic in SECTION_TOPIC.items():
    TOPIC_SECTIONS.setdefault(_topic, []).append(_slug)


class CategoryAcquirer(NewsIngestor):
    """Primary (Guardian) + supplementary (Wikipedia) acquisition with
    configurable per-topic targets.
    """

    def __init__(
        self,
        guardian: GuardianArchiveProvider,
        wikipedia: WikipediaCurrentEventsSource,
        processor: ArticleProcessor | None = None,
        target_per_topic: int = 10,
    ) -> None:
        self.guardian = guardian
        self.wikipedia = wikipedia
        self.processor = processor or ArticleProcessor()
        self.target_per_topic = target_per_topic

    def fetch(self, news_date: date) -> NewsAcquisitionResult:
        all_articles: list[NewsArticle] = []
        all_skipped: list[SkippedArticle] = []
        candidates_found = 0
        coverage_gaps: dict[str, int] = {}
        targets_by_topic = dict.fromkeys(PRIMARY_TOPICS, self.target_per_topic)

        wikipedia_articles: list[NewsArticle] | None = None  # lazy, fetched at most once

        for topic in PRIMARY_TOPICS:
            collected: list[NewsArticle] = []
            seen_ids: set[str] = set()

            for section in TOPIC_SECTIONS.get(topic, []):
                if len(collected) >= self.target_per_topic:
                    break  # target already met: avoid retrieving excess articles
                remaining = self.target_per_topic - len(collected)
                articles, skipped = self.guardian.fetch_section(section, news_date, limit=remaining)
                candidates_found += len(articles) + len(skipped)
                all_skipped.extend(skipped)
                for article in articles:
                    if article.article_id not in seen_ids:
                        seen_ids.add(article.article_id)
                        collected.append(article)

            if len(collected) < self.target_per_topic:
                if wikipedia_articles is None:
                    logger.info(
                        "topic %r short of target after Guardian; falling back to Wikipedia",
                        topic,
                    )
                    wikipedia_result = self.wikipedia.fetch(news_date)
                    wikipedia_articles = wikipedia_result.articles
                    candidates_found += len(wikipedia_result.articles) + len(
                        wikipedia_result.skipped_articles
                    )
                    all_skipped.extend(wikipedia_result.skipped_articles)

                needed = self.target_per_topic - len(collected)
                for article in wikipedia_articles:
                    if needed <= 0:
                        break
                    if article.topic != topic or article.article_id in seen_ids:
                        continue
                    seen_ids.add(article.article_id)
                    collected.append(article)
                    needed -= 1

            if len(collected) < self.target_per_topic:
                coverage_gaps[topic] = self.target_per_topic - len(collected)
                logger.warning(
                    "coverage gap for %r on %s: got %d/%d, not fabricating the rest",
                    topic,
                    news_date,
                    len(collected),
                    self.target_per_topic,
                )

            all_articles.extend(collected)

        # Cross-provider dedup: Guardian and Wikipedia can both cite the same
        # story (different URL, similar title) or, rarely, the exact URL.
        kept, dedupe_reasons = self.processor.dedupe(all_articles)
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
            targets_by_topic=targets_by_topic,
            coverage_gaps=coverage_gaps,
        )
        return NewsAcquisitionResult(
            news_date=news_date, articles=kept, skipped_articles=all_skipped, stats=stats
        )
