"""Grid-construction schemas: scoring, search diagnostics, and the
persisted construction result for one date.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from crossloop.schemas.puzzle import CrosswordPuzzle


class LayoutScore(BaseModel):
    """Explainable optimization score for one structurally valid layout.

    Each component is independently inspectable. Deliberately excludes any
    persona-specific solve-probability signal -- that is future
    (adaptive-learning) work; `PuzzleScorer` is pluggable precisely so a
    later phase can add such a component without changing this shape or
    the scoring interface.
    """

    model_config = ConfigDict(frozen=True)

    topic_diversity: float = Field(ge=0.0, le=1.0, description="Unique topics among the 8 words")
    clue_quality: float = Field(ge=0.0, le=1.0, description="Mean editorial QualityScore.total")
    source_diversity: float = Field(ge=0.0, le=1.0, description="Unique source articles among 8")
    intersections: float = Field(ge=0.0, le=1.0, description="Normalized crossing-pair count")
    balance: float = Field(ge=0.0, le=1.0, description="Across/down count balance")
    compactness: float = Field(ge=0.0, le=1.0, description="Smaller bounding box scores higher")
    total: float = Field(ge=0.0, le=1.0, description="Weighted average of the above")

    difficulty_fit: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Phase 6: how close predicted persona scores land to the 5-6 target band; "
        "None when no learned difficulty model was supplied",
    )
    predicted_scores: dict[str, float] | None = Field(
        default=None, description="Phase 6: predicted expected_solved per persona, diagnostic only"
    )


class ConstructionStats(BaseModel):
    """What happened during a successful construction search."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    seed: int
    unique_answers_available: int
    iterations: int = 0
    backtracks: int = 0
    seeds_tried: int = 1
    layouts_found: int = 0
    elapsed_seconds: float = 0.0
    topic_distribution: dict[str, int] = Field(default_factory=dict)
    direction_counts: dict[str, int] = Field(default_factory=dict)
    intersection_count: int = 0
    best_score: LayoutScore | None = None

    difficulty_limitation: str | None = Field(
        default=None,
        description="Phase 6: recorded honestly when the candidate pool could not satisfy the "
        "predicted difficulty target for one or more personas, no matter which layout was chosen",
    )


class ConstructionFailure(BaseModel):
    """Why construction did not produce a valid layout -- never fabricated."""

    model_config = ConfigDict(frozen=True)

    reason: str
    message: str
    unique_answers_available: int
    seeds_tried: int
    iterations: int
    backtracks: int
    deepest_progress: int = Field(description="Most words ever simultaneously placed, any attempt")


class ConstructionResult(BaseModel):
    """Persisted Phase 4 output: either a draft puzzle or a failure report,
    never both, and never a puzzle that failed independent validation.
    """

    model_config = ConfigDict(frozen=True)

    news_date: date
    puzzle: CrosswordPuzzle | None = None
    stats: ConstructionStats | None = None
    failure: ConstructionFailure | None = None
