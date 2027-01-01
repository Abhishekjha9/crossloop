"""Player agent boundary.

The player only ever receives a PublicPuzzle plus news it is permitted to
read for its persona (full articles on its topics, headlines only on
everything else). It never sees answers, solution-grid letters, or
ClueCandidate/NewsFact provenance.

Phase 1: interface only. Persona simulation and gameplay are implemented
in a later phase.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PersonaConfig
from crossloop.schemas.play import PlayResult
from crossloop.schemas.puzzle import PublicPuzzle


class PlayerAgent(ABC):
    """Contract for playing a PublicPuzzle as a fixed persona."""

    @abstractmethod
    def play(
        self,
        puzzle: PublicPuzzle,
        persona: PersonaConfig,
        permitted_news: list[NewsArticle],
    ) -> PlayResult:
        """Attempt every word in `puzzle` as `persona`, stopping at its miss limit."""
        raise NotImplementedError
