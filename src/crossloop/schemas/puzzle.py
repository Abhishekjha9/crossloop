"""Crossword puzzle schemas.

CrosswordPuzzle is the creator/referee-side representation: it holds answers,
solution-grid letters and full source titles, and is the only model allowed
to cross the boundary into check_puzzle.py / the official submission JSON.

PublicPuzzle is what the player agent is allowed to see: masked grid shape,
clues without answers, and no answer-bearing source titles.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

from crossloop.schemas.play import PlayResult

GRID_SIZE = 9
WORD_COUNT = 8

_GRID_ROW_RE = re.compile(r"^[A-Z#]{9}$")
_WORD_ID_RE = re.compile(r"^\d+[AD]$")


class NewsSource(BaseModel):
    """Provenance for a single clue/answer. `title` may contain the answer."""

    model_config = ConfigDict(frozen=True)

    title: str
    url: HttpUrl
    published_date: date


class CrosswordWord(BaseModel):
    """One answer placed in the grid, with its clue and news provenance."""

    model_config = ConfigDict(frozen=True)

    id: str
    direction: str = Field(description='"across" or "down"')
    row: int = Field(ge=1, le=GRID_SIZE)
    col: int = Field(ge=1, le=GRID_SIZE)
    answer: str = Field(min_length=3)
    clue: str
    topic: str
    source: NewsSource

    depth: str | None = Field(
        default=None, description="Creator-internal: clue knowledge depth; never submitted"
    )
    style: str | None = Field(
        default=None, description="Creator-internal: clue style; never submitted"
    )
    familiarity: float | None = Field(
        default=None, description="Creator-internal: answer familiarity; never submitted"
    )

    @model_validator(mode="after")
    def _validate(self) -> CrosswordWord:
        if not _WORD_ID_RE.fullmatch(self.id):
            raise ValueError(f"word id {self.id!r} must look like '1A' or '12D'")
        if self.direction not in ("across", "down"):
            raise ValueError("direction must be 'across' or 'down'")
        if not self.answer.isalpha() or not self.answer.isupper():
            raise ValueError("answer must be uppercase letters only (A-Z)")
        if self.answer.lower() in re.sub(r"[^a-z]", "", self.clue.lower()):
            raise ValueError("clue text must not contain the answer")
        return self


class CrosswordPuzzle(BaseModel):
    """Full, creator/referee-side puzzle: the only model with answers.

    Extra creator-internal fields (e.g. `internal_notes`) may be added here
    for debugging/learning purposes, but `to_official_dict()` strips
    everything that is not part of the official submission schema.
    """

    model_config = ConfigDict(frozen=True)

    puzzle_id: str = Field(min_length=1)
    news_date: date
    grid: list[str]
    words: list[CrosswordWord]
    plays: list[PlayResult] = Field(default_factory=list)

    internal_notes: str | None = Field(
        default=None, description="Creator-only scratch notes; never submitted."
    )

    @model_validator(mode="after")
    def _validate(self) -> CrosswordPuzzle:
        if len(self.grid) != GRID_SIZE or any(not _GRID_ROW_RE.fullmatch(row) for row in self.grid):
            raise ValueError(f"grid must be {GRID_SIZE} rows of {GRID_SIZE} chars, A-Z or #")
        if len(self.words) != WORD_COUNT:
            raise ValueError(f"need exactly {WORD_COUNT} words")
        ids = {w.id for w in self.words}
        if len(ids) != WORD_COUNT:
            raise ValueError("word ids must be unique")
        answers = {w.answer for w in self.words}
        if len(answers) != WORD_COUNT:
            raise ValueError("duplicate answer")
        for w in self.words:
            if w.source.published_date != self.news_date:
                raise ValueError(f"{w.id}: source is not from news_date")
        return self

    def to_official_dict(self) -> dict:
        """Serialize to exactly the sample_puzzle.json / check_puzzle.py shape."""
        return {
            "puzzle_id": self.puzzle_id,
            "news_date": self.news_date.isoformat(),
            "grid": list(self.grid),
            "words": [
                {
                    "id": w.id,
                    "direction": w.direction,
                    "row": w.row,
                    "col": w.col,
                    "answer": w.answer,
                    "clue": w.clue,
                    "topic": w.topic,
                    "source": {
                        "title": w.source.title,
                        "url": str(w.source.url),
                        "published_date": w.source.published_date.isoformat(),
                    },
                }
                for w in self.words
            ],
            "plays": [
                {
                    "persona": p.persona,
                    "attempts": [{"word": a.word_id, "guess": a.guess} for a in p.attempts],
                    "gave_up": p.gave_up,
                    "words_solved": p.words_solved,
                }
                for p in self.plays
            ],
        }


class PublicClue(BaseModel):
    """A clue as the player agent sees it: no answer, no answer-bearing title."""

    model_config = ConfigDict(frozen=True)

    id: str
    direction: str
    row: int
    col: int
    length: int = Field(ge=3)
    clue: str
    topic: str


class PublicPuzzle(BaseModel):
    """Player-facing puzzle view.

    Never contains answers, solution-grid letters, or answer-bearing source
    titles. `grid_shape` only distinguishes open ("_") vs blocked ("#")
    cells. `revealed_letters` holds letters the player has already confirmed
    correct during play (initially empty).
    """

    model_config = ConfigDict(frozen=True)

    puzzle_id: str
    news_date: date
    grid_shape: list[str]
    clues: list[PublicClue]
    revealed_letters: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> PublicPuzzle:
        if len(self.grid_shape) != GRID_SIZE or any(
            len(row) != GRID_SIZE or set(row) - {"_", "#"} for row in self.grid_shape
        ):
            raise ValueError(f"grid_shape must be {GRID_SIZE} rows of '_'/'#' only")
        return self

    @classmethod
    def from_puzzle(cls, puzzle: CrosswordPuzzle) -> PublicPuzzle:
        """Derive the public view from a full CrosswordPuzzle, stripping answers."""
        grid_shape = ["".join("#" if ch == "#" else "_" for ch in row) for row in puzzle.grid]
        clues = [
            PublicClue(
                id=w.id,
                direction=w.direction,
                row=w.row,
                col=w.col,
                length=len(w.answer),
                clue=w.clue,
                topic=w.topic,
            )
            for w in puzzle.words
        ]
        return cls(
            puzzle_id=puzzle.puzzle_id,
            news_date=puzzle.news_date,
            grid_shape=grid_shape,
            clues=clues,
        )
