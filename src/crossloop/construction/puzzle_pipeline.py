"""Cache-aware orchestration: CandidatePool -> ConstructionResult, mirroring
`NewsPipeline`/`CluePipeline`'s cache pattern. No LLM calls -- reproducible
from cached candidates alone.
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

from crossloop.construction.solver import SearchConfig
from crossloop.schemas.construction import ConstructionResult
from crossloop.schemas.learning import LearningState
from crossloop.storage.news_store import NewsStore

if TYPE_CHECKING:
    from crossloop.creator.puzzle_agent import NewsCreatorAgent
    from crossloop.storage.learning_store import LearningStore


class PuzzlePipeline:
    def __init__(
        self,
        store: NewsStore,
        agent: NewsCreatorAgent,
        learning_store: LearningStore | None = None,
    ) -> None:
        self.store = store
        self.agent = agent
        self.learning_store = learning_store

    def generate_puzzle(
        self, news_date: date, *, refresh: bool = False, seed: int | None = None
    ) -> ConstructionResult:
        if not refresh and seed is None and self.store.has_puzzle_draft(news_date):
            cached = self.store.load_puzzle_draft(news_date)
            if cached is not None:
                return cached

        pool = self.store.load_candidate_pool(news_date)
        if pool is None:
            raise RuntimeError(f"no clue pool cached for {news_date}; run generate-clues first")

        acquisition = self.store.load_acquisition(news_date)
        if acquisition is None:
            raise RuntimeError(f"no ingested articles cached for {news_date}; run ingest first")

        if seed is not None:
            self.agent.search_config = SearchConfig(
                seed=seed,
                max_iterations=self.agent.search_config.max_iterations,
                max_backtracks=self.agent.search_config.max_backtracks,
                max_restarts=self.agent.search_config.max_restarts,
                max_layouts=self.agent.search_config.max_layouts,
            )

        learning_state = self.learning_store.load() if self.learning_store else LearningState()
        result = self.agent.create_puzzle(news_date, pool, acquisition.articles, learning_state)
        self.store.save_puzzle_draft(result)
        return result

    def inspect(self, news_date: date) -> ConstructionResult | None:
        return self.store.load_puzzle_draft(news_date)
