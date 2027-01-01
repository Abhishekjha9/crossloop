"""Crossword construction boundary.

Turns a pool of ClueCandidate objects into a connected 9x9, 8-word grid.
Phase 1: interface only. Grid-filling / connectivity search arrives later.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from crossloop.schemas.clue import ClueCandidate
from crossloop.schemas.puzzle import CrosswordWord


class GridBuilder(ABC):
    """Contract for placing candidates into a connected 9x9 grid."""

    @abstractmethod
    def build(self, candidates: list[ClueCandidate]) -> tuple[list[str], list[CrosswordWord]]:
        """Return (grid rows, placed words) for up to WORD_COUNT candidates."""
        raise NotImplementedError
