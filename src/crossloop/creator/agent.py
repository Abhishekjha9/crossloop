"""Creator agent boundary.

The creator is the only party with access to NewsFact/ClueCandidate
provenance and to answers. It owns CrosswordPuzzle end-to-end and is
responsible for deriving the PublicPuzzle the player is allowed to see.

Phase 1: interface only. Clue generation, grid construction and the
self-improvement loop are implemented in later phases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from crossloop.schemas.learning import LearningState
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.puzzle import CrosswordPuzzle


class CreatorAgent(ABC):
    """Contract for turning a day's news + learning state into a puzzle."""

    @abstractmethod
    def create_puzzle(
        self,
        news_date: date,
        articles: list[NewsArticle],
        learning_state: LearningState,
    ) -> CrosswordPuzzle:
        """Build a CrosswordPuzzle for `news_date`, informed by past rounds."""
        raise NotImplementedError

    @abstractmethod
    def update_from_round(
        self, learning_state: LearningState, puzzle: CrosswordPuzzle
    ) -> LearningState:
        """Derive the next LearningState from how personas played `puzzle`."""
        raise NotImplementedError
