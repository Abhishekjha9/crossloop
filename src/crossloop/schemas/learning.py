"""Adaptive learning schemas: cross-round state the creator updates itself."""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class RoundResult(BaseModel):
    """Summary of one self-improvement round, for the improvement log."""

    model_config = ConfigDict(frozen=True)

    round_number: int = Field(ge=1)
    puzzle_id: str
    news_date: date
    words_solved_by_persona: dict[str, int]
    gave_up_by_persona: dict[str, bool]
    changes_made: str = Field(description="Human-readable description of what the creator changed")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LearningState(BaseModel):
    """Persistent, creator-owned state carried between rounds.

    `difficulty_bias` is a simple per-persona knob (e.g. target answer
    difficulty or topic-mix weight) the creator adjusts based on
    RoundResult history. The exact adjustment algorithm is implemented in
    the adaptive-learning package, not here.
    """

    round_number: int = Field(default=0, ge=0)
    difficulty_bias: dict[str, float] = Field(default_factory=dict)
    history: list[RoundResult] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
