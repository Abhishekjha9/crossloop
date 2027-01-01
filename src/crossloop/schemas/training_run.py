"""Phase 7 schemas: one autonomous, resumable five-round training run.

Deliberately separate from `schemas/learning.py`'s `LearningState` (the
creator's cross-round brain) -- a `TrainingCheckpoint` *carries* a
`LearningState` but also owns everything specific to one run: which dates,
which round succeeded/failed, and the human/machine-readable log.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

from crossloop.schemas.learning import AdaptivePolicy, LearningState, PolicyAdjustment

TARGET_LOW, TARGET_HIGH = 5, 6


def target_error(solved: int) -> float:
    """`max(5 - solved, solved - 6, 0)` -- 0 inside the target band, the
    distance outside it otherwise."""
    return float(max(TARGET_LOW - solved, solved - TARGET_HIGH, 0))


class RoundLogEntry(BaseModel):
    """One round's full improvement-log record: predicted/observed, policy
    before/after, and enough provenance to audit the round independently.
    """

    model_config = ConfigDict(frozen=True)

    round_number: int = Field(ge=1)
    news_date: date
    puzzle_id: str

    predicted_scores: dict[str, float] = Field(default_factory=dict)
    observed_scores: dict[str, int] = Field(default_factory=dict)
    gave_up: dict[str, bool] = Field(default_factory=dict)
    distance_from_target: dict[str, float] = Field(default_factory=dict)

    topic_distribution: dict[str, int] = Field(default_factory=dict)
    depth_distribution: dict[str, int] = Field(default_factory=dict)
    style_distribution: dict[str, int] = Field(default_factory=dict)

    posterior_summary: dict[str, float] = Field(
        default_factory=dict, description="Global bucket mean before/after this round's update"
    )
    policy_before: AdaptivePolicy
    policy_after: AdaptivePolicy
    policy_changes: list[PolicyAdjustment] = Field(default_factory=list)
    explanation: str

    source_article_count: int = 0
    total_latency_seconds: float = 0.0
    llm_requests: int = 0
    official_checker_passed: bool
    checker_errors: list[str] = Field(default_factory=list)

    timestamp: datetime = Field(default_factory=datetime.utcnow)


class RoundFailure(BaseModel):
    """Recorded honestly -- a failed round is never silently skipped."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    stage: str
    error: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TrainingRunManifest(BaseModel):
    """Immutable record of what this run was configured to do, written once."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    dates: list[date]
    model_name: str
    prompt_version: str
    player_config_hash: str
    random_seed: int
    created_at: datetime = Field(default_factory=datetime.utcnow)


class TrainingCheckpoint(BaseModel):
    """Full resumable state for one training run.

    `initial_policy` is written once and never updated by any round -- the
    immutable baseline for comparison. `learning_state` is the run-scoped,
    evolving state (distinct from the global `LearningStore`, so training
    runs never mix with development-date telemetry).
    """

    run_id: str
    dates: list[date]
    player_config_hash: str
    initial_policy: AdaptivePolicy
    learning_state: LearningState
    completed_dates: list[date] = Field(default_factory=list)
    log_entries: list[RoundLogEntry] = Field(default_factory=list)
    failure: RoundFailure | None = None
    status: str = Field(default="in_progress", description="in_progress/completed/failed")
    updated_at: datetime = Field(default_factory=datetime.utcnow)
