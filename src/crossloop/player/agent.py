"""Player agent boundary.

The player only ever receives a PublicPuzzle plus news it is permitted to
read for its persona (full articles on its topics, headlines only on
everything else). It never sees answers, solution-grid letters, or
ClueCandidate/NewsFact provenance -- correctness is determined entirely by
the `referee` collaborator, which is the only party holding the solution.

Phase 5: `play` is async (LLM-backed) and takes a `RefereeSession` it
queries/reports to, rather than returning a bare `PlayResult` itself --
confidence/latency/token telemetry is internal and returned alongside, in
`PlayTelemetry`, never the official shape.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

from crossloop.evaluation.referee import RefereeSession
from crossloop.schemas.gameplay import PlayTelemetry
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PersonaConfig
from crossloop.schemas.play import PlayResult
from crossloop.schemas.puzzle import PublicPuzzle


class PlaySession(NamedTuple):
    result: PlayResult
    telemetry: PlayTelemetry


class PlayerAgent(ABC):
    """Contract for playing a PublicPuzzle as a fixed persona."""

    @abstractmethod
    async def play(
        self,
        puzzle: PublicPuzzle,
        persona: PersonaConfig,
        permitted_news: list[NewsArticle],
        referee: RefereeSession,
    ) -> PlaySession:
        """Attempt every word in `puzzle` as `persona`, stopping at its miss limit.

        Never decides correctness itself -- every guess is submitted to
        `referee`, which exclusively holds the solution.
        """
        raise NotImplementedError
