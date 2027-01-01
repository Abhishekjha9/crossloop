"""Concrete CreatorAgent: Phase 3 candidates -> Phase 4 constructed puzzle.

`update_from_round` delegates to `LearningEngine.apply_round` (Phase 6): a
genuine Bayesian difficulty update from real gameplay, atomic and
idempotent per round id (derived from `puzzle.puzzle_id` when not supplied
by the caller).
"""

from __future__ import annotations

from datetime import date

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.creator.agent import CreatorAgent
from crossloop.learning.bayesian_model import DifficultyModel
from crossloop.learning.engine import LearningEngine
from crossloop.learning.learned_scorer import LearnedPuzzleScorer
from crossloop.schemas.clue import CandidatePool
from crossloop.schemas.construction import ConstructionResult
from crossloop.schemas.gameplay import PlayTelemetry
from crossloop.schemas.learning import LearningState
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.schemas.persona import PERSONAS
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

        constructor = self.constructor
        if learning_state.difficulty_model.observations_by_round:
            # Only switch to learned scoring/policy once real gameplay has
            # actually been trained on -- an empty model has nothing to
            # predict from and would be indistinguishable from noise.
            model = DifficultyModel(learning_state.difficulty_model, tuple(PERSONAS))
            scorer = LearnedPuzzleScorer(self.constructor.scorer, model)
            constructor = PuzzleConstructor(scorer=scorer, policy=learning_state.policy)

        return constructor.construct(
            news_date, candidate_pool, acquisition, puzzle_id, self.search_config
        )

    def update_from_round(
        self,
        learning_state: LearningState,
        puzzle: CrosswordPuzzle,
        candidate_pool: CandidatePool | None = None,
        telemetry_by_persona: dict[str, PlayTelemetry] | None = None,
    ) -> LearningState:
        if candidate_pool is None:
            # No clue metadata available to derive depth/style/familiarity from
            # -- nothing safe to learn from, return unchanged rather than guess.
            return learning_state
        return LearningEngine().apply_round(
            learning_state,
            round_id=puzzle.puzzle_id,
            news_date=puzzle.news_date,
            puzzle=puzzle,
            pool=candidate_pool,
            telemetry_by_persona=telemetry_by_persona,
        )
