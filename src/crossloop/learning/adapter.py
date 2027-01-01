"""Adaptive learning boundary.

Reads RoundResult history and decides what the creator should change for
the next round (e.g. difficulty_bias), using only how personas played --
never hand-edited between rounds.

Phase 1: interface only. The actual adjustment algorithm arrives later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from crossloop.schemas.learning import LearningState, RoundResult


class LearningAdapter(ABC):
    """Contract for deriving the next LearningState from round history."""

    @abstractmethod
    def adapt(self, state: LearningState, latest_round: RoundResult) -> LearningState:
        """Return the updated LearningState after `latest_round`."""
        raise NotImplementedError
