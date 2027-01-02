"""Creator-internal candidate clues, before they are placed on a grid."""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, model_validator

from crossloop.schemas.news import ANSWER_TYPES, INFORMATION_DEPTHS, TOPICS

CLUE_STYLES = ("direct", "descriptive", "indirect")

_ANSWER_MIN_LEN = 3
_ANSWER_MAX_LEN = 9
_ANSWER_RE = re.compile(rf"^[A-Z]{{{_ANSWER_MIN_LEN},{_ANSWER_MAX_LEN}}}$")


class QualityScore(BaseModel):
    """Explainable editorial quality score: each component is independently
    inspectable, not a single opaque number.

    Deliberately *not* a persona-specific solve-probability prediction --
    that is future work (adaptive learning), kept separate on purpose.
    """

    model_config = ConfigDict(frozen=True)

    grounding: float = Field(ge=0.0, le=1.0, description="Evidence actually supports the clue")
    clarity: float = Field(ge=0.0, le=1.0, description="Clue is unambiguous and readable")
    specificity: float = Field(ge=0.0, le=1.0, description="Clue references a concrete detail")
    relevance: float = Field(ge=0.0, le=1.0, description="Clue matches its stated topic")
    naturalness: float = Field(ge=0.0, le=1.0, description="Reads like a human-written clue")
    total: float = Field(ge=0.0, le=1.0, description="Weighted average of the above")


class ClueCandidate(BaseModel):
    """One candidate clue for one answer, grounded in a single NewsFact.

    Creator-only: carries provenance back to the NewsFact/NewsArticle so the
    creator can justify every clue, but this never reaches the player.
    """

    model_config = ConfigDict(frozen=True)

    candidate_id: str
    fact_id: str
    answer: str = Field(description="Normalized crossword answer, A-Z only")
    clue: str = Field(min_length=1)
    topic: str
    depth: str = Field(description="Knowledge depth: 'headline' or 'article'")
    style: str = Field(description="Clue style: 'direct', 'descriptive', or 'indirect'")
    answer_type: str = Field(
        description="One of: person, place, organization, event, concept, other"
    )
    familiarity: float = Field(
        ge=0.0, le=1.0, description="Deterministic estimate: 0=obscure, 1=common"
    )
    answer_length: int
    source_article_id: str
    evidence: str = Field(min_length=1, description="Source text span grounding this clue")
    quality: QualityScore

    @model_validator(mode="after")
    def _validate(self) -> ClueCandidate:
        if not _ANSWER_RE.fullmatch(self.answer):
            raise ValueError(
                f"answer must be {_ANSWER_MIN_LEN}-{_ANSWER_MAX_LEN} uppercase A-Z characters"
            )
        if self.answer_length != len(self.answer):
            raise ValueError("answer_length must equal len(answer)")
        if self.topic not in TOPICS:
            raise ValueError(f"unknown topic {self.topic!r}")
        if self.depth not in INFORMATION_DEPTHS:
            raise ValueError(f"unknown depth {self.depth!r}")
        if self.style not in CLUE_STYLES:
            raise ValueError(f"unknown style {self.style!r}")
        if self.answer_type not in ANSWER_TYPES:
            raise ValueError(f"unknown answer_type {self.answer_type!r}")
        clue_letters = re.sub(r"[^a-z]", "", self.clue.lower())
        if self.answer.lower() in clue_letters:
            raise ValueError("clue text must not contain the answer (answer leakage)")
        return self


class ClueRejection(BaseModel):
    """A candidate that failed generation, validation, or verification."""

    model_config = ConfigDict(frozen=True)

    fact_id: str
    stage: str = Field(description="One of: generation, validation, verification")
    reason: str
    detail: str = ""


class GenerationStats(BaseModel):
    """Per-date clue-generation counters, model/prompt versions, and cost."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    model_name: str = ""
    prompt_version: str = ""
    facts_considered: int = 0
    facts_selected: int = 0
    llm_requests: int = 0
    regenerations: int = 0
    candidates_generated: int = 0
    candidates_rejected: int = 0
    candidates_accepted: int = 0
    unique_answers: int = 0
    by_topic: dict[str, int] = Field(default_factory=dict)
    by_style: dict[str, int] = Field(default_factory=dict)
    by_depth: dict[str, int] = Field(default_factory=dict)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    total_latency_seconds: float = 0.0
    total_tokens: int = 0


class CandidatePool(BaseModel):
    """The validated, reproducible daily clue-candidate pool."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    candidates: list[ClueCandidate]
    rejections: list[ClueRejection]
    stats: GenerationStats

    def by_answer(self) -> dict[str, list[ClueCandidate]]:
        """Group variants by answer, for future grid construction."""
        grouped: dict[str, list[ClueCandidate]] = {}
        for candidate in self.candidates:
            grouped.setdefault(candidate.answer, []).append(candidate)
        return grouped


class ClueCheckpoint(BaseModel):
    """Persisted, resumable progress for one date's in-flight clue
    generation run. A process restart (e.g. after a quota-exhaustion pause)
    loads this and only retries genuinely-unresolved facts -- a successful
    generation or verification response is never repeated.

    `staged_by_fact` holds already-generated, already-validated candidates
    (style/clue/evidence only -- the owning fact/article are reconstructed
    from the caller's own fact bank, never re-fetched) for facts that still
    need *verification* only, distinct from facts that need a full
    generate+validate+verify cycle.
    """

    news_date: date
    accepted: list[ClueCandidate] = Field(default_factory=list)
    rejections: list[ClueRejection] = Field(default_factory=list)
    resolved_fact_ids: list[str] = Field(default_factory=list)
    staged_by_fact: dict[str, list[dict]] = Field(default_factory=dict)
    content_attempts_by_fact: dict[str, int] = Field(default_factory=dict)
    infra_attempts_by_fact: dict[str, int] = Field(default_factory=dict)
    llm_requests: int = 0
    total_latency_seconds: float = 0.0
    total_tokens: int = 0
