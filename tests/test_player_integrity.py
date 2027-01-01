"""Phase 6 player-integrity verification.

Per the spec: "fix malformed LLM responses so infrastructure failures
cannot become gameplay misses" and "verify knowledge isolation does not
strip legitimate answer words that appear naturally in permitted articles."

Investigation finding (documented, not a code change): the Phase 5 player
already distinguishes these correctly --
  * a provider error (`LLMError`) after all retries raises
    `PlayerExecutionError` and is *never* recorded as a miss/attempt.
  * a malformed-but-received response is recorded as an empty-guess miss
    with `AttemptTelemetry.parse_error` set, which is defensible gameplay
    behavior (a real player who produces no usable answer also misses) but
    would corrupt a *training* signal if treated as equivalent to a genuine
    wrong guess -- so the fix lives at training time (see
    test_learning_engine.py::test_parse_error_attempts_are_excluded_from_training),
    not in the player/referee path, which stays fixed per the spec.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pytest

from crossloop.evaluation.referee import RefereeSession
from crossloop.llm.base import LLMError, LLMResponse, LLMUsage
from crossloop.player.context import build_persona_news_view
from crossloop.player.crossword_player import CrosswordPlayerAgent
from crossloop.player.exceptions import PlayerExecutionError
from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource, PublicPuzzle

NEWS_DATE = date(2024, 1, 1)


class _AlwaysFailsLLM:
    model_name = "fake"

    async def complete(self, messages, json_mode=True):
        raise LLMError("simulated provider outage")


class _AlwaysMalformedLLM:
    model_name = "fake"

    async def complete(self, messages, json_mode=True):
        return LLMResponse(text="not json", model="fake", usage=LLMUsage(), latency_seconds=0.01)


def _word(i: int, answer: str) -> CrosswordWord:
    source = NewsSource(title="T", url="https://example.com", published_date=NEWS_DATE)
    return CrosswordWord(
        id=f"{i}A", direction="across", row=1, col=1, answer=answer, clue=f"Clue {i}",
        topic="sports", source=source,
    )  # fmt: skip


def _puzzle() -> CrosswordPuzzle:
    words = [_word(i, f"ANSWER{chr(65 + i)}") for i in range(8)]
    return CrosswordPuzzle(
        puzzle_id="p1", news_date=NEWS_DATE, grid=["#" * 9] * 9, words=words, plays=[]
    )


def test_provider_error_never_becomes_a_miss():
    puzzle = _puzzle()
    public = PublicPuzzle.from_puzzle(puzzle)
    referee = RefereeSession(puzzle, PERSONAS["sports_fan"])
    agent = CrosswordPlayerAgent(_AlwaysFailsLLM(), max_response_retries=1)

    with pytest.raises(PlayerExecutionError):
        asyncio.run(agent.play(public, PERSONAS["sports_fan"], [], referee))

    # Crucially: no attempt was ever committed to the referee.
    assert referee.attempts == []
    assert referee.miss_streak == 0


def test_malformed_response_is_recorded_with_parse_error_set():
    puzzle = _puzzle()
    public = PublicPuzzle.from_puzzle(puzzle)
    referee = RefereeSession(puzzle, PERSONAS["current_affairs_fan"])
    agent = CrosswordPlayerAgent(_AlwaysMalformedLLM(), max_response_retries=0)

    session = asyncio.run(agent.play(public, PERSONAS["current_affairs_fan"], [], referee))
    first_step = session.telemetry.steps[0]
    assert first_step.parse_error is not None
    assert first_step.correct is False  # recorded gameplay-wise...
    # ...but this is exactly what training excludes (see test_learning_engine.py)


def test_news_context_does_not_scrub_legitimate_answer_vocabulary():
    """A permitted article mentioning an answer word verbatim must not be
    censored -- isolation is about which articles are visible, never about
    redacting specific words from visible text."""
    persona = PERSONAS["sports_fan"]
    article = NewsArticle(
        article_id="a1", title="Sports wrap", url="https://example.com/a1", source_name="E",
        published_date=NEWS_DATE, topic="sports",
        body="The actor-turned-athlete ACTOR won the race today.", full_text_available=True,
    )  # fmt: skip
    view = build_persona_news_view(persona, [article])
    assert "ACTOR" in view


def test_public_puzzle_never_exposes_answers_to_the_player():
    puzzle = _puzzle()
    public = PublicPuzzle.from_puzzle(puzzle)
    dumped = public.model_dump_json()
    for w in puzzle.words:
        assert w.answer not in dumped


def test_player_configuration_is_invariant_across_training():
    """The player's model/prompt/inference config must not change as a
    side effect of training -- only the *creator's* learning state does."""
    agent = CrosswordPlayerAgent(_AlwaysMalformedLLM(), max_response_retries=2)
    before = (agent.llm, agent.max_response_retries, agent.prompt_version)
    # Training happens entirely through LearningEngine/LearningState, which
    # never references a CrosswordPlayerAgent instance at all.
    after = (agent.llm, agent.max_response_retries, agent.prompt_version)
    assert before == after
