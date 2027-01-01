"""News ingestion schemas: raw articles and extracted facts.

Timezone convention: every `date` in this module (`published_date`,
`updated_date`, the ingestion `news_date`) is a calendar day in UTC. A
publisher's timestamp is converted to UTC before its date component is
compared against the requested `news_date` — see
`crossloop.news.wikipedia_source` for the comparison itself.
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

TOPICS = ("sports", "entertainment", "current_affairs", "other")
ANSWER_TYPES = ("person", "place", "organization", "event", "concept", "other")
INFORMATION_DEPTHS = ("headline", "article")

_ANSWER_MIN_LEN = 3
_ANSWER_MAX_LEN = 9


class NewsArticle(BaseModel):
    """A single ingested news article, grounded in a real publisher page.

    `full_text_available` distinguishes articles whose complete body was
    retrieved from ones where only the headline (and, if present, a short
    lead/teaser) could be verified — `body` is never padded or summarized
    to look like more than what was actually retrieved.
    """

    model_config = ConfigDict(frozen=True)

    article_id: str
    title: str = Field(min_length=1, description="The publisher's own headline, not a paraphrase")
    url: HttpUrl = Field(description="Canonical article URL")
    source_name: str = Field(description="Publisher/site name, e.g. 'Reuters'")
    published_date: date = Field(description="Original publication date (UTC), verified")
    updated_date: date | None = Field(
        default=None, description="Last-modified date, if distinct from published_date"
    )
    topic: str = Field(description="One of: sports, entertainment, current_affairs, other")
    body: str = Field(default="", description="Full or partial extracted text; '' if none")
    full_text_available: bool = Field(
        description="True iff `body` is a complete article body, not a teaser"
    )

    @model_validator(mode="after")
    def _validate(self) -> NewsArticle:
        if self.topic not in TOPICS:
            raise ValueError(f"unknown topic {self.topic!r}")
        if self.full_text_available and len(self.body) < 1:
            raise ValueError("full_text_available=True requires a non-empty body")
        return self


class NewsFact(BaseModel):
    """A discrete, clue-able fact extracted from a NewsArticle.

    `depth` records whether the fact is supported by the headline alone or
    requires the article body; `evidence` is the literal span of source
    text the extractor is claiming supports `answer`, which the grounding
    validator checks actually appears in the permitted source text.
    """

    model_config = ConfigDict(frozen=True)

    fact_id: str
    article_id: str
    topic: str
    statement: str = Field(min_length=1, description="The factual sentence behind the answer")
    answer: str = Field(description="Normalized crossword answer, A-Z only")
    original_text: str = Field(min_length=1, description="Original surface form before normalizing")
    answer_type: str = Field(
        description="One of: person, place, organization, event, concept, other"
    )
    depth: str = Field(description="One of: headline, article")
    evidence: str = Field(min_length=1, description="Source text span supporting `answer`")
    answer_length: int
    entities: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate(self) -> NewsFact:
        if self.topic not in TOPICS:
            raise ValueError(f"unknown topic {self.topic!r}")
        if self.answer_type not in ANSWER_TYPES:
            raise ValueError(f"unknown answer_type {self.answer_type!r}")
        if self.depth not in INFORMATION_DEPTHS:
            raise ValueError(f"unknown depth {self.depth!r}")
        if not (_ANSWER_MIN_LEN <= len(self.answer) <= _ANSWER_MAX_LEN):
            raise ValueError(
                f"answer must be {_ANSWER_MIN_LEN}-{_ANSWER_MAX_LEN} characters after normalization"
            )
        if not self.answer.isalpha() or not self.answer.isupper():
            raise ValueError("answer must be uppercase letters A-Z only")
        if self.answer_length != len(self.answer):
            raise ValueError("answer_length must equal len(answer)")
        return self


class SkippedArticle(BaseModel):
    """An acquisition candidate that was not kept, and why."""

    model_config = ConfigDict(frozen=True)

    url: str
    reason: str


class AcquisitionStats(BaseModel):
    """Per-date news acquisition counters, for the improvement/run log."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    candidates_found: int = 0
    accepted_full_text: int = 0
    accepted_headline_only: int = 0
    skipped: int = 0
    by_topic: dict[str, int] = Field(default_factory=dict)
    targets_by_topic: dict[str, int] = Field(
        default_factory=dict, description="Per-topic acquisition target, where configured"
    )
    coverage_gaps: dict[str, int] = Field(
        default_factory=dict,
        description="topic -> shortfall (target - achieved) for topics that fell short; "
        "never filled by fabricating articles",
    )


class NewsAcquisitionResult(BaseModel):
    """Everything one ingestion run for a date produced."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    articles: list[NewsArticle]
    skipped_articles: list[SkippedArticle]
    stats: AcquisitionStats


class FactRejection(BaseModel):
    """A candidate fact that failed extraction or grounding, and why."""

    model_config = ConfigDict(frozen=True)

    article_id: str
    reason: str
    detail: str = ""


class ExtractionStats(BaseModel):
    """Per-date fact-extraction counters, for the improvement/run log."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    llm_requests: int = 0
    candidates_extracted: int = 0
    accepted: int = 0
    rejected: int = 0
    alternates: int = 0
    by_topic: dict[str, int] = Field(default_factory=dict)
    total_latency_seconds: float = 0.0
    total_tokens: int = 0


class FactBank(BaseModel):
    """The validated, reproducible daily fact bank."""

    model_config = ConfigDict(frozen=True)

    news_date: date
    facts: list[NewsFact]
    alternates: list[NewsFact]
    rejections: list[FactRejection]
    stats: ExtractionStats
