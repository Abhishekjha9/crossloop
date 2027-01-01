"""Player attempt/result schemas, matching check_puzzle.py's `plays` shape."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crossloop.schemas.persona import PERSONAS


class PlayerAttempt(BaseModel):
    """A single guess at one word. Empty guess counts as a miss."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    word_id: str = Field(alias="word")
    guess: str = ""


class PlayResult(BaseModel):
    """One persona's full playthrough of one puzzle."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    persona: str
    attempts: list[PlayerAttempt]
    gave_up: bool
    words_solved: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate(self) -> PlayResult:
        if self.persona not in PERSONAS:
            raise ValueError(f"unknown persona {self.persona!r}")
        return self
