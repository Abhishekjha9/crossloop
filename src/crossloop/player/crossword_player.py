"""LLM-powered player agent: one committed attempt per clue, per turn.

Provider errors get a bounded, same-turn retry (no attempt is committed
while retrying); if every retry fails, `PlayerExecutionError` is raised --
never silently recorded as a miss. A response that keeps failing to parse
(not a provider error) falls back to an empty guess on the first remaining
clue, deterministically, so one bad turn can't stall the whole game.
"""

from __future__ import annotations

import json
import logging

from crossloop.construction.grid import cells_of
from crossloop.evaluation.referee import RefereeSession
from crossloop.llm.base import LLMError, LLMResponse
from crossloop.player.agent import PlayerAgent, PlaySession
from crossloop.player.context import build_persona_news_view
from crossloop.player.exceptions import PlayerExecutionError
from crossloop.player.prompts import PROMPT_VERSION, build_turn_messages
from crossloop.schemas.gameplay import AttemptTelemetry, PlayTelemetry
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PersonaConfig
from crossloop.schemas.puzzle import PublicClue, PublicPuzzle

logger = logging.getLogger(__name__)


def _known_pattern(clue: PublicClue, known_letters: dict[str, str]) -> str:
    cells = cells_of("?" * clue.length, clue.row, clue.col, clue.direction)
    return "".join(known_letters.get(f"{r}_{c}", "_") for r, c in cells)


def _clue_line(clue: PublicClue, known_letters: dict[str, str]) -> str:
    pattern = _known_pattern(clue, known_letters)
    return (
        f"{clue.id} [{clue.direction}, {clue.length} letters, topic={clue.topic}] "
        f"pattern={pattern} :: {clue.clue}"
    )


def _parse_response(text: str, valid_ids: set[str]) -> tuple[str, str, float]:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    clue_id = str(data.get("clue_id", "")).strip()
    answer = str(data.get("answer", "")).strip().upper()
    confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    if clue_id not in valid_ids:
        raise ValueError(f"clue_id {clue_id!r} not among remaining clues")
    if answer and not answer.isalpha():
        raise ValueError(f"answer {answer!r} is not letters-only")
    return clue_id, answer, confidence


class CrosswordPlayerAgent(PlayerAgent):
    """Fixed across training/evaluation: same model, prompt, and rules
    every time `play` is called -- callers reset state by constructing a
    fresh `RefereeSession` per persona/puzzle, never by mutating this agent.
    """

    def __init__(
        self,
        llm,
        max_response_retries: int = 2,
        context_max_chars_per_article: int = 2000,
        context_max_total_full_chars: int = 12000,
    ) -> None:
        self.llm = llm
        self.max_response_retries = max_response_retries
        self.context_max_chars_per_article = context_max_chars_per_article
        self.context_max_total_full_chars = context_max_total_full_chars
        self.prompt_version = PROMPT_VERSION

    async def play(
        self,
        puzzle: PublicPuzzle,
        persona: PersonaConfig,
        permitted_news: list[NewsArticle],
        referee: RefereeSession,
    ) -> PlaySession:
        news_context = build_persona_news_view(
            persona,
            permitted_news,
            max_chars_per_article=self.context_max_chars_per_article,
            max_total_full_chars=self.context_max_total_full_chars,
        )
        clues_by_id = {c.id: c for c in puzzle.clues}
        steps: list[AttemptTelemetry] = []
        llm_requests = 0
        total_latency = 0.0
        total_tokens = 0
        attempt_order = 0

        while not referee.terminated and referee.remaining_word_ids():
            remaining_ids = referee.remaining_word_ids()
            known_letters = referee.known_letters()
            remaining_lines = [_clue_line(clues_by_id[wid], known_letters) for wid in remaining_ids]
            history_lines = [
                f"{a.word_id}: guessed {a.guess or 'EMPTY'} -> "
                f"{'HIT' if a.word_id in referee.solved else 'MISS'}"
                for a in referee.attempts
            ]
            messages = build_turn_messages(
                persona.name,
                news_context,
                remaining_lines,
                history_lines,
                referee.miss_streak,
                persona.miss_limit,
            )

            clue_id: str | None = None
            answer = ""
            confidence = 0.0
            parse_error: str | None = None
            response: LLMResponse | None = None
            last_exc: Exception | None = None
            any_response_received = False

            for attempt in range(self.max_response_retries + 1):
                try:
                    response = await self.llm.complete(messages, json_mode=True)
                except LLMError as exc:
                    last_exc = exc
                    logger.warning("player LLM call failed (attempt %d): %s", attempt + 1, exc)
                    continue

                any_response_received = True
                llm_requests += 1
                total_latency += response.latency_seconds
                total_tokens += response.usage.total_tokens or 0
                try:
                    clue_id, answer, confidence = _parse_response(response.text, set(remaining_ids))
                    parse_error = None
                    break
                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    parse_error = str(exc)
                    logger.warning(
                        "player response parse failure (attempt %d): %s", attempt + 1, exc
                    )
                    continue

            if not any_response_received:
                raise PlayerExecutionError(
                    f"LLM provider failed after {self.max_response_retries + 1} "
                    f"attempts: {last_exc}"
                )
            if clue_id is None:
                # got responses, but never a valid parse -- fall back to an
                # empty guess on the first remaining clue, deterministically
                clue_id = remaining_ids[0]
                answer = ""
                confidence = 0.0

            attempt_order += 1
            miss_streak_before = referee.miss_streak
            pattern_before = _known_pattern(clues_by_id[clue_id], known_letters)
            correct = referee.submit_attempt(clue_id, answer)

            steps.append(
                AttemptTelemetry(
                    word_id=clue_id,
                    attempt_order=attempt_order,
                    confidence=confidence,
                    guess=answer,
                    correct=correct,
                    miss_streak_before=miss_streak_before,
                    miss_streak_after=referee.miss_streak,
                    known_letters_pattern=pattern_before,
                    clue_topic=clues_by_id[clue_id].topic,
                    latency_seconds=response.latency_seconds if response else 0.0,
                    prompt_tokens=response.usage.prompt_tokens if response else None,
                    completion_tokens=response.usage.completion_tokens if response else None,
                    total_tokens=response.usage.total_tokens if response else None,
                    parse_error=parse_error,
                )
            )

        telemetry = PlayTelemetry(
            persona=persona.name,
            puzzle_id=puzzle.puzzle_id,
            news_date=puzzle.news_date,
            model_name=self.llm.model_name,
            prompt_version=self.prompt_version,
            steps=steps,
            llm_requests=llm_requests,
            total_latency_seconds=round(total_latency, 3),
            total_tokens=total_tokens,
        )
        return PlaySession(result=referee.result(), telemetry=telemetry)
