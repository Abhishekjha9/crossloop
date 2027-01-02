"""Orchestrates ingestion -> extraction -> grounding -> storage for one date."""

from __future__ import annotations

from datetime import date

from crossloop.news.fact_extractor import FactExtractor
from crossloop.news.ingestion import NewsIngestor
from crossloop.news.validator import FactValidator
from crossloop.schemas.news import ExtractionStats, FactBank, NewsAcquisitionResult
from crossloop.storage.news_store import NewsStore


class NewsPipeline:
    """Phase 2 end-to-end pipeline: `prepare_news` runs all of it."""

    def __init__(
        self,
        source: NewsIngestor,
        store: NewsStore,
        validator: FactValidator,
        extractor: FactExtractor | None = None,
    ) -> None:
        self.source = source
        self.store = store
        self.validator = validator
        self.extractor = extractor

    def ingest(
        self, news_date: date, refresh: bool = False, *, allow_eval_access: bool = False
    ) -> NewsAcquisitionResult:
        if not refresh and self.store.has_articles(news_date):
            cached = self.store.load_acquisition(news_date, allow_eval_access=allow_eval_access)
            if cached is not None:
                return cached
        result = self.source.fetch(news_date)
        self.store.save_acquisition(result, allow_eval_access=allow_eval_access)
        return result

    async def extract_facts(
        self, news_date: date, refresh: bool = False, *, allow_eval_access: bool = False
    ) -> FactBank:
        if not refresh and self.store.has_facts(news_date):
            cached = self.store.load_fact_bank(news_date, allow_eval_access=allow_eval_access)
            if cached is not None:
                return cached
        if self.extractor is None:
            raise RuntimeError("extract_facts requires a FactExtractor (LLM provider configured)")

        acquisition = self.ingest(news_date, refresh=refresh, allow_eval_access=allow_eval_access)
        articles_by_id = {a.article_id: a for a in acquisition.articles}

        all_facts = []
        rejections = []
        llm_requests = 0
        total_latency = 0.0
        total_tokens = 0
        seen_responses: set[int] = set()
        for outcome in await self.extractor.extract_many(acquisition.articles):
            all_facts.extend(outcome.facts)
            rejections.extend(outcome.rejections)
            response = outcome.llm_response
            # A batched call's single LLMResponse is shared by every article
            # in that batch -- count each distinct response object once.
            if response is not None and id(response) not in seen_responses:
                seen_responses.add(id(response))
                llm_requests += 1
                total_latency += response.latency_seconds
                total_tokens += response.usage.total_tokens or 0

        validation = self.validator.validate(all_facts, articles_by_id, news_date)
        rejections.extend(validation.rejections)

        by_topic: dict[str, int] = {}
        for fact in validation.accepted:
            by_topic[fact.topic] = by_topic.get(fact.topic, 0) + 1

        stats = ExtractionStats(
            news_date=news_date,
            llm_requests=llm_requests,
            candidates_extracted=len(all_facts),
            accepted=len(validation.accepted),
            rejected=len(rejections),
            alternates=len(validation.alternates),
            by_topic=by_topic,
            total_latency_seconds=total_latency,
            total_tokens=total_tokens,
        )
        bank = FactBank(
            news_date=news_date,
            facts=validation.accepted,
            alternates=validation.alternates,
            rejections=rejections,
            stats=stats,
        )
        self.store.save_fact_bank(bank, allow_eval_access=allow_eval_access)
        return bank

    async def prepare_news(
        self, news_date: date, refresh: bool = False, *, allow_eval_access: bool = False
    ) -> FactBank:
        self.ingest(news_date, refresh=refresh, allow_eval_access=allow_eval_access)
        return await self.extract_facts(
            news_date, refresh=refresh, allow_eval_access=allow_eval_access
        )

    def inspect(self, news_date: date) -> dict:
        return {
            "acquisition": self.store.load_acquisition(news_date),
            "fact_bank": self.store.load_fact_bank(news_date),
        }
