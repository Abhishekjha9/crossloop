"""Phase 8 schemas: controlled held-out comparison of the initial vs.
frozen trained creator policy, and the final submission export.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

from crossloop.schemas.learning import AdaptivePolicy
from crossloop.schemas.training_run import RoundFailure

VARIANTS = ("baseline", "trained")


class PuzzleRunRecord(BaseModel):
    """One variant's (baseline or trained) full outcome for one date."""

    model_config = ConfigDict(frozen=True)

    variant: str
    news_date: date
    puzzle_id: str
    observed_scores: dict[str, int] = Field(default_factory=dict)
    gave_up: dict[str, bool] = Field(default_factory=dict)
    target_errors: dict[str, float] = Field(default_factory=dict)
    official_checker_passed: bool
    checker_errors: list[str] = Field(default_factory=list)
    topic_distribution: dict[str, int] = Field(default_factory=dict)
    depth_distribution: dict[str, int] = Field(default_factory=dict)
    style_distribution: dict[str, int] = Field(default_factory=dict)
    unique_source_articles: int = 0
    construction_latency_seconds: float = 0.0
    simulation_llm_requests: int = 0
    simulation_latency_seconds: float = 0.0


class DateComparison(BaseModel):
    """Baseline vs. trained, side by side, for one held-out date."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    baseline: PuzzleRunRecord
    trained: PuzzleRunRecord
    candidate_selection_differences: int = Field(
        description="Number of answers for which the trained policy picked a "
        "different clue variant than the baseline (quality-only) selection would"
    )
    candidate_pool_note: str = ""


class EvaluationSummary(BaseModel):
    """Aggregate metrics across all held-out dates -- an honest, small-sample
    comparison, never a cherry-picked one."""

    model_config = ConfigDict(frozen=True)

    dates: list[date]
    baseline_pct_in_band: float
    trained_pct_in_band: float
    baseline_mean_target_error: float
    trained_mean_target_error: float
    improvement_mean_target_error: float = Field(
        description="baseline_mean_target_error - trained_mean_target_error; positive = improvement"
    )
    improvement_pct_in_band: float = Field(
        description="trained_pct_in_band - baseline_pct_in_band; positive = improvement"
    )
    baseline_give_up_rate: float
    trained_give_up_rate: float
    sample_size_note: str = (
        "3 held-out dates x 3 personas = 9 plays per variant; too small a "
        "sample to draw strong statistical conclusions from"
    )


class EvaluationRunManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    training_run_id: str
    dates: list[date]
    submission_date: date
    model_name: str
    prompt_version: str
    player_config_hash: str
    random_seed: int
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EvaluationCheckpoint(BaseModel):
    """Full resumable state for one evaluation run."""

    run_id: str
    training_run_id: str
    dates: list[date]
    submission_date: date
    initial_policy: AdaptivePolicy
    final_policy: AdaptivePolicy
    player_config_hash: str
    completed: dict[str, dict[str, bool]] = Field(
        default_factory=dict, description="{date_iso: {'baseline': bool, 'trained': bool}}"
    )
    comparisons: list[DateComparison] = Field(default_factory=list)
    summary: EvaluationSummary | None = None
    failure: RoundFailure | None = None
    status: str = Field(default="in_progress", description="in_progress/completed/failed")
    updated_at: datetime = Field(default_factory=datetime.utcnow)
