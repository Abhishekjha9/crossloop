"""Orchestrates persona playthroughs: per-persona caching, state reset
between personas/puzzles, and assembling the official `plays` list.
"""

from __future__ import annotations

import hashlib
import json

from crossloop.evaluation.referee import RefereeSession
from crossloop.player.agent import PlayerAgent, PlaySession
from crossloop.schemas.gameplay import PlayCacheEntry, PlayCacheKey, SimulationResult
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PERSONAS, PersonaConfig
from crossloop.schemas.puzzle import CrosswordPuzzle, PublicPuzzle
from crossloop.storage.news_store import NewsStore


def _hash_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def compute_cache_key(
    persona: PersonaConfig,
    articles: list[NewsArticle],
    public_puzzle: PublicPuzzle,
    model_name: str,
    prompt_version: str,
) -> PlayCacheKey:
    news_snapshot_hash = _hash_json(
        [{"id": a.article_id, "title": a.title, "topic": a.topic, "body": a.body} for a in articles]
    )
    public_puzzle_hash = _hash_json(json.loads(public_puzzle.model_dump_json()))
    return PlayCacheKey(
        persona=persona.name,
        news_date=public_puzzle.news_date,
        puzzle_id=public_puzzle.puzzle_id,
        news_snapshot_hash=news_snapshot_hash,
        public_puzzle_hash=public_puzzle_hash,
        model_name=model_name,
        prompt_version=prompt_version,
    )


async def run_persona(
    puzzle: CrosswordPuzzle,
    persona: PersonaConfig,
    articles: list[NewsArticle],
    player: PlayerAgent,
) -> PlaySession:
    """Fresh `PublicPuzzle` + fresh `RefereeSession` every call -- the player
    itself is stateless across calls, so this alone resets all gameplay
    state between personas and between puzzles.
    """
    public = PublicPuzzle.from_puzzle(puzzle)
    referee = RefereeSession(puzzle, persona)
    return await player.play(public, persona, articles, referee)


class GameSimulationPipeline:
    """Cache-aware orchestration across all three personas, mirroring
    `NewsPipeline`/`CluePipeline`/`PuzzlePipeline`'s cache pattern.
    """

    def __init__(
        self, store: NewsStore, player: PlayerAgent, model_name: str, prompt_version: str
    ) -> None:
        self.store = store
        self.player = player
        self.model_name = model_name
        self.prompt_version = prompt_version

    async def play_persona(
        self,
        puzzle: CrosswordPuzzle,
        persona_name: str,
        articles: list[NewsArticle],
        *,
        refresh: bool = False,
    ) -> PlaySession:
        persona = PERSONAS[persona_name]
        public = PublicPuzzle.from_puzzle(puzzle)
        key = compute_cache_key(persona, articles, public, self.model_name, self.prompt_version)

        if not refresh:
            cached = self.store.load_play_cache(puzzle.news_date, persona_name)
            if cached is not None and cached.key == key:
                return PlaySession(result=cached.result, telemetry=cached.telemetry)

        session = await run_persona(puzzle, persona, articles, self.player)
        self.store.save_play_cache(
            puzzle.news_date,
            persona_name,
            PlayCacheEntry(key=key, result=session.result, telemetry=session.telemetry),
        )
        return session

    async def simulate_all(
        self, puzzle: CrosswordPuzzle, articles: list[NewsArticle], *, refresh: bool = False
    ) -> SimulationResult:
        plays = []
        telemetry = []
        for persona_name in PERSONAS:
            session = await self.play_persona(puzzle, persona_name, articles, refresh=refresh)
            plays.append(session.result)
            telemetry.append(session.telemetry)

        final_puzzle = puzzle.model_copy(update={"plays": plays})
        self.store.save_final_puzzle(final_puzzle)
        return SimulationResult(
            news_date=puzzle.news_date, puzzle_id=puzzle.puzzle_id, plays=plays, telemetry=telemetry
        )
