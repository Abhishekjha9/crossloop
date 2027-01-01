"""Live LLM validation: actually run fact extraction against a real
configured provider (Gemini/Groq/OpenAI-compatible) on a reserved
development date, and check the properties the assignment asks for.

If no API key is configured, this reports a blocker -- it never claims
success it did not actually observe.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, Field

from crossloop.config import Settings
from crossloop.news.pipeline import NewsPipeline
from crossloop.schemas.news import NewsFact

_ANSWER_RE = re.compile(r"^[A-Z]{3,9}$")


class LiveValidationReport(BaseModel):
    """What actually happened when we tried live fact extraction."""

    news_date: date
    blocked: bool
    blocker_reason: str = ""

    articles_tested: int = 0
    llm_requests: int = 0
    total_latency_seconds: float = 0.0
    total_tokens: int = 0

    structured_response_ok: bool = False
    answer_normalization_ok: bool = False

    facts_extracted: int = 0
    facts_accepted: int = 0
    facts_rejected: int = 0
    topics_seen: list[str] = Field(default_factory=list)
    depths_seen: list[str] = Field(default_factory=list)

    sample_facts: list[NewsFact] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def blocker_report(news_date: date, reason: str) -> LiveValidationReport:
    return LiveValidationReport(news_date=news_date, blocked=True, blocker_reason=reason)


async def run_live_validation(
    pipeline: NewsPipeline, settings: Settings, news_date: date
) -> LiveValidationReport:
    """Run one real `extract_facts` call and check its properties.

    Always bypasses the cache (`refresh=True`): the point is to observe a
    genuine LLM round trip, not a previously-cached result.
    """
    if not settings.api_key:
        return blocker_report(
            news_date,
            "no LLM API key configured (CROSSLOOP_API_KEY) -- live fact extraction was not run",
        )
    if pipeline.extractor is None:
        return blocker_report(news_date, "pipeline has no FactExtractor configured")

    acquisition = pipeline.ingest(news_date)
    if not acquisition.articles:
        return blocker_report(
            news_date, f"no ingested articles available for {news_date} to extract facts from"
        )

    bank = await pipeline.extract_facts(news_date, refresh=True)

    topics_seen = sorted({f.topic for f in bank.facts})
    depths_seen = sorted({f.depth for f in bank.facts})
    answer_normalization_ok = all(_ANSWER_RE.fullmatch(f.answer) for f in bank.facts)

    invalid_json_rejections = sum(
        1 for r in bank.rejections if r.reason in ("invalid_json", "llm_error")
    )
    structured_response_ok = bank.stats.llm_requests > 0 and invalid_json_rejections == 0

    notes: list[str] = []
    if len(topics_seen) < 2:
        notes.append(f"fact diversity is low: only topic(s) {topics_seen} produced accepted facts")
    if bank.stats.rejected > bank.stats.accepted:
        notes.append("more facts were rejected than accepted -- grounding may be too strict")

    return LiveValidationReport(
        news_date=news_date,
        blocked=False,
        articles_tested=len(acquisition.articles),
        llm_requests=bank.stats.llm_requests,
        total_latency_seconds=bank.stats.total_latency_seconds,
        total_tokens=bank.stats.total_tokens,
        structured_response_ok=structured_response_ok,
        answer_normalization_ok=answer_normalization_ok,
        facts_extracted=bank.stats.candidates_extracted,
        facts_accepted=bank.stats.accepted,
        facts_rejected=bank.stats.rejected,
        topics_seen=topics_seen,
        depths_seen=depths_seen,
        sample_facts=bank.facts[:5],
        notes=notes,
    )
