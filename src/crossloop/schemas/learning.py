"""Adaptive learning schemas: cross-round state the creator updates itself.

Phase 6 extends the Phase 1 placeholder (`round_number`, `difficulty_bias`,
`history`) with a real Bayesian difficulty model, an adaptive clue-selection
policy, and an auditable update log. The original fields are left untouched
so nothing built against them breaks.
"""

from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field

# Weak prior mean: the assignment's own target band (5-6 solved out of 8)
# implies an average per-clue solve probability of 5.5/8, which is a
# documented *design target*, not an empirical claim about any persona.
GLOBAL_PRIOR_MEAN = 5.5 / 8
GLOBAL_PRIOR_STRENGTH = 4.0
BACKOFF_STRENGTH = 4.0

TARGET_SOLVED_RANGE = (5.0, 6.0)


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


class ClueObservation(BaseModel):
    """One censored-or-not training observation derived from real gameplay.

    Only *attempted* clues with a genuine parse become observations --
    unattempted clues are never recorded here (they are censored, not
    incorrect), and attempts whose LLM response failed to parse are likewise
    excluded so infrastructure-adjacent failures cannot corrupt the
    difficulty signal.
    """

    model_config = ConfigDict(frozen=True)

    persona: str
    topic: str
    topic_accessible: bool = Field(description="Whether this topic is a full-article topic")
    depth: str
    style: str
    familiarity: float = Field(ge=0.0, le=1.0)
    answer_length: int
    intersections: int = Field(ge=0)
    correct: bool


class BetaBucket(BaseModel):
    """One node in the hierarchical Beta-Bernoulli backoff tree."""

    model_config = ConfigDict(frozen=True)

    key: str
    alpha: float = Field(gt=0.0)
    beta: float = Field(gt=0.0)
    successes: int = Field(ge=0)
    failures: int = Field(ge=0)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def n_observations(self) -> int:
        return self.successes + self.failures


class DifficultyModelState(BaseModel):
    """Raw, append-only observation log plus prior hyperparameters.

    Posteriors/buckets are *derived*, not stored incrementally -- this keeps
    updates trivially idempotent (a round_id is either present or not) and
    avoids incremental floating-point drift. `observations_by_round` is
    small (one round per puzzle date) so recomputing bucket means on demand
    is cheap.
    """

    global_prior_mean: float = Field(default=GLOBAL_PRIOR_MEAN, ge=0.0, le=1.0)
    global_prior_strength: float = Field(default=GLOBAL_PRIOR_STRENGTH, gt=0.0)
    backoff_strength: float = Field(default=BACKOFF_STRENGTH, gt=0.0)
    observations_by_round: dict[str, list[ClueObservation]] = Field(default_factory=dict)

    def all_observations(self) -> list[ClueObservation]:
        out: list[ClueObservation] = []
        for round_obs in self.observations_by_round.values():
            out.extend(round_obs)
        return out


class PredictedPersonaScore(BaseModel):
    """Creator-side prediction for one persona against one puzzle."""

    model_config = ConfigDict(frozen=True)

    persona: str
    expected_solved: float
    probability_in_target_band: float
    per_word_probability: dict[str, float] = Field(default_factory=dict)


class PolicyAdjustment(BaseModel):
    """One human-readable explanation of a policy parameter change."""

    model_config = ConfigDict(frozen=True)

    parameter: str
    previous_value: str
    new_value: str
    reason: str


class AdaptivePolicy(BaseModel):
    """Bounded knobs the creator uses to select clue variants/answers.

    `direction` / `prefer_styles` / `prefer_depth` / `familiarity_bias` never
    change clue wording or meaning -- they only change *which already-valid,
    already-verified candidate* gets picked for a given answer.
    """

    model_config = ConfigDict(frozen=True)

    version: int = Field(default=1, ge=1)
    direction: str = Field(
        default="neutral", description="increase_difficulty/decrease_difficulty/neutral"
    )
    prefer_styles: list[str] = Field(default_factory=lambda: ["direct", "descriptive", "indirect"])
    prefer_depth: str | None = Field(default=None, description="'headline' or 'article', or None")
    familiarity_bias: float = Field(default=0.0, ge=-1.0, le=1.0)
    frozen: bool = False


class LearningUpdateRecord(BaseModel):
    """Atomic, idempotent record of one training round applied to state."""

    model_config = ConfigDict(frozen=True)

    round_id: str
    news_date: date
    observations_added: int
    successes_added: int
    failures_added: int
    censored_count: int = Field(description="Unattempted clues, correctly excluded")
    parse_error_excluded_count: int = Field(
        description="Attempts excluded because the LLM response was malformed"
    )
    observed_scores: dict[str, int]
    predicted_scores_before: dict[str, float]
    policy_changes: list[PolicyAdjustment]
    explanation: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LearningState(BaseModel):
    """Persistent, creator-owned state carried between rounds.

    `difficulty_bias` / `history` are the original Phase 1 fields, untouched.
    `difficulty_model`, `policy`, and `update_history` are the Phase 6
    additions: the learned Bayesian model, the current adaptive policy, and
    an append-only, idempotent log of applied training rounds.
    """

    round_number: int = Field(default=0, ge=0)
    difficulty_bias: dict[str, float] = Field(default_factory=dict)
    history: list[RoundResult] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    difficulty_model: DifficultyModelState = Field(default_factory=DifficultyModelState)
    policy: AdaptivePolicy = Field(default_factory=AdaptivePolicy)
    update_history: list[LearningUpdateRecord] = Field(default_factory=list)

    def has_round(self, round_id: str) -> bool:
        return round_id in self.difficulty_model.observations_by_round
