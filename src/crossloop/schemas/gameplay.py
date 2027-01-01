"""Gameplay telemetry and simulation schemas.

`PlayResult` (in `schemas/play.py`) is the *official* shape that goes into
`CrosswordPuzzle.plays` / `to_official_dict()`. Everything here is
internal-only diagnostics -- confidence, latency, token usage, the known-
letters pattern at decision time -- and must never be serialized into the
official submission JSON. `SimulationResult` keeps the two halves as
separate top-level lists for exactly that reason.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from crossloop.schemas.play import PlayResult


class AttemptTelemetry(BaseModel):
    """Internal diagnostics for one committed attempt. Never submitted."""

    model_config = ConfigDict(frozen=True)

    word_id: str
    attempt_order: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)
    guess: str
    correct: bool
    miss_streak_before: int = Field(ge=0)
    miss_streak_after: int = Field(ge=0)
    known_letters_pattern: str = Field(description="e.g. 'C__KET' -- blanks are '_'")
    clue_topic: str
    latency_seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    parse_error: str | None = Field(
        default=None, description="Set if the LLM response was malformed; counted as a miss"
    )


class PlayTelemetry(BaseModel):
    """Internal diagnostics for one persona's full playthrough."""

    model_config = ConfigDict(frozen=True)

    persona: str
    puzzle_id: str
    news_date: date
    model_name: str
    prompt_version: str
    steps: list[AttemptTelemetry]
    llm_requests: int = 0
    total_latency_seconds: float = 0.0
    total_tokens: int = 0


class PlayCacheKey(BaseModel):
    """What a cached playthrough is keyed by.

    On load, this is recomputed from current inputs and compared against
    the stored value -- any change (persona, news content, public puzzle,
    model, or prompt version) is a cache miss, not just a changed filename.
    """

    model_config = ConfigDict(frozen=True)

    persona: str
    news_date: date
    puzzle_id: str
    news_snapshot_hash: str
    public_puzzle_hash: str
    model_name: str
    prompt_version: str


class PlayCacheEntry(BaseModel):
    """One persona's cached playthrough, with the key it was computed under."""

    model_config = ConfigDict(frozen=True)

    key: PlayCacheKey
    result: PlayResult
    telemetry: PlayTelemetry


class SimulationResult(BaseModel):
    """Output of playing all three personas against one puzzle.

    `plays` is exactly what belongs in `CrosswordPuzzle.plays` /
    `to_official_dict()`; `telemetry` never crosses that boundary.
    """

    model_config = ConfigDict(frozen=True)

    news_date: date
    puzzle_id: str
    plays: list[PlayResult]
    telemetry: list[PlayTelemetry]
