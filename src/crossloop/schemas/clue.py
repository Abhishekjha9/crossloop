"""Creator-internal candidate clues, before they are placed on a grid."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClueCandidate(BaseModel):
    """A candidate answer/clue pair the creator may place into the grid.

    Creator-only: carries provenance back to the NewsFact/NewsArticle so the
    creator can justify every clue, but this never reaches the player.
    """

    model_config = ConfigDict(frozen=True)

    candidate_id: str
    fact_id: str
    source_article_id: str
    answer: str = Field(min_length=3)
    clue: str
    topic: str
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("answer")
    @classmethod
    def answer_is_upper_alpha(cls, v: str) -> str:
        if not v.isalpha() or not v.isupper():
            raise ValueError("answer must be uppercase letters only (A-Z)")
        return v

    @field_validator("clue")
    @classmethod
    def clue_does_not_leak_answer(cls, v: str, info) -> str:
        answer = info.data.get("answer")
        if answer and answer.lower() in "".join(ch for ch in v.lower() if ch.isalpha()):
            raise ValueError("clue text must not contain the answer")
        return v
