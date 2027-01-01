"""Evaluation boundary.

The referee: holds the answer key, validates guesses, and scores whether a
persona's PlayResult lands in the target 5-6 words solved range.

Phase 1: interface only. Scoring/validation logic arrives later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from crossloop.schemas.play import PlayResult
from crossloop.schemas.puzzle import CrosswordPuzzle

TARGET_SOLVED_RANGE = (5, 6)


class Evaluator(ABC):
    """Contract for validating guesses and scoring a round."""

    @abstractmethod
    def validate_guess(self, puzzle: CrosswordPuzzle, word_id: str, guess: str) -> bool:
        """Return True iff `guess` is the correct answer for `word_id`."""
        raise NotImplementedError

    @abstractmethod
    def in_target_range(self, result: PlayResult) -> bool:
        """Return True iff `result.words_solved` is within TARGET_SOLVED_RANGE."""
        raise NotImplementedError
