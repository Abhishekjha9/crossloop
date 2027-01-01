"""Concrete CreatorAgent: Phase 3 candidates -> Phase 4 constructed puzzle.

`update_from_round` is an explicit passthrough -- adaptive learning from
gameplay is Phase 5+ scope, not implemented or faked here.
"""

from __future__ import annotations

from datetime import date

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.creator.agent import CreatorAgent
from crossloop.schemas.clue import CandidatePool
from crossloop.schemas.construction import ConstructionResult
from crossloop.schemas.learning import LearningState
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.schemas.puzzle import CrosswordPuzzle


class NewsCreatorAgent(CreatorAgent):
    def __init__(self, constructor: PuzzleConstructor, search_config: SearchConfig) -> None:
        self.constructor = constructor
        self.search_config = search_config

    def create_puzzle(
        self,
        news_date: date,
        candidate_pool: CandidatePool,
        articles: list[NewsArticle],
        learning_state: LearningState,
    ) -> ConstructionResult:
        acquisition = NewsAcquisitionResult(
            news_date=news_date,
            articles=articles,
            skipped_articles=[],
            stats=AcquisitionStats(news_date=news_date),
        )
        puzzle_id = f"draft-{news_date.isoformat()}"
        return self.constructor.construct(
            news_date, candidate_pool, acquisition, puzzle_id, self.search_config
        )

    def update_from_round(
        self, learning_state: LearningState, puzzle: CrosswordPuzzle
    ) -> LearningState:
        """No-op: adaptive learning from gameplay is Phase 5+ scope."""
        return learning_state
