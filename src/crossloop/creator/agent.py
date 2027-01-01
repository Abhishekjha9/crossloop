"""Creator agent boundary.

The creator is the only party with access to NewsFact/ClueCandidate
provenance and to answers. It owns CrosswordPuzzle end-to-end and is
responsible for deriving the PublicPuzzle the player is allowed to see.

Phase 4: `create_puzzle` now takes the Phase 3 `CandidatePool` (the grid
constructor needs clue variants, not just raw articles) and returns a
`ConstructionResult`, since "no valid layout found" is an expected, honestly
reported outcome, not an exception. `update_from_round` remains a Phase 5+
concern (adaptive learning, out of scope here).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from crossloop.schemas.clue import CandidatePool
from crossloop.schemas.construction import ConstructionResult
from crossloop.schemas.gameplay import PlayTelemetry
from crossloop.schemas.learning import LearningState
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.puzzle import CrosswordPuzzle


class CreatorAgent(ABC):
    """Contract for turning a day's news + candidates into a puzzle."""

    @abstractmethod
    def create_puzzle(
        self,
        news_date: date,
        candidate_pool: CandidatePool,
        articles: list[NewsArticle],
        learning_state: LearningState,
    ) -> ConstructionResult:
        """Build (or honestly fail to build) a puzzle for `news_date`."""
        raise NotImplementedError

    @abstractmethod
    def update_from_round(
        self,
        learning_state: LearningState,
        puzzle: CrosswordPuzzle,
        candidate_pool: CandidatePool | None = None,
        telemetry_by_persona: dict[str, PlayTelemetry] | None = None,
    ) -> LearningState:
        """Derive the next LearningState from how personas played `puzzle`.

        `candidate_pool` and `telemetry_by_persona` are optional so the ABC
        contract stays satisfiable with only the official `puzzle.plays`
        shape; passing them enables richer clue-metadata features and the
        malformed-response exclusion described in the Phase 6 report.
        """
        raise NotImplementedError
