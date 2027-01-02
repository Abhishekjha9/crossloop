"""Cache-aware orchestration: FactBank -> CandidatePool, mirroring
`crossloop.news.pipeline.NewsPipeline`'s cache pattern.
"""

from __future__ import annotations

from datetime import date

from crossloop.creator.clue_agent import ClueGenerationAgent
from crossloop.schemas.clue import CandidatePool
from crossloop.storage.news_store import NewsStore


class CluePipeline:
    def __init__(self, store: NewsStore, agent: ClueGenerationAgent) -> None:
        self.store = store
        self.agent = agent

    async def generate_clues(
        self, news_date: date, refresh: bool = False, *, allow_eval_access: bool = False
    ) -> CandidatePool:
        if not refresh and self.store.has_candidate_pool(news_date):
            cached = self.store.load_candidate_pool(news_date, allow_eval_access=allow_eval_access)
            if cached is not None:
                return cached

        fact_bank = self.store.load_fact_bank(news_date, allow_eval_access=allow_eval_access)
        if fact_bank is None:
            raise RuntimeError(f"no fact bank cached for {news_date}; run extract-facts first")

        acquisition = self.store.load_acquisition(news_date, allow_eval_access=allow_eval_access)
        if acquisition is None:
            raise RuntimeError(f"no ingested articles cached for {news_date}; run ingest first")
        articles_by_id = {a.article_id: a for a in acquisition.articles}

        checkpoint = self.store.load_clue_checkpoint(news_date, allow_eval_access=allow_eval_access)

        def _persist_checkpoint(cp) -> None:
            self.store.save_clue_checkpoint(cp, allow_eval_access=allow_eval_access)

        pool = await self.agent.generate_pool(
            fact_bank,
            articles_by_id,
            news_date,
            checkpoint=checkpoint,
            on_checkpoint=_persist_checkpoint,
        )
        self.store.save_candidate_pool(pool, allow_eval_access=allow_eval_access)
        self.store.clear_clue_checkpoint(news_date, allow_eval_access=allow_eval_access)
        return pool

    def inspect(self, news_date: date) -> CandidatePool | None:
        return self.store.load_candidate_pool(news_date)
