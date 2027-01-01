"""LLM-powered clue generation: up to 3 style variants per fact, in one
batched call. Bounded retries handle malformed JSON (separate from the
provider's own network-level retries); an in-session cache avoids a second
LLM call for a fact already generated during this run (e.g. if the
orchestrator inspects a fact twice before deciding to regenerate).
"""

from __future__ import annotations

import json
import logging
from typing import NamedTuple

from crossloop.creator.prompts import GENERATION_PROMPT_VERSION, build_generation_messages
from crossloop.llm.base import LLMError, LLMProvider, LLMResponse
from crossloop.schemas.clue import CLUE_STYLES
from crossloop.schemas.news import NewsArticle, NewsFact

logger = logging.getLogger(__name__)


class RawClue(NamedTuple):
    style: str
    clue: str
    evidence_used: str


class GenerationOutcome(NamedTuple):
    raw_candidates: list[RawClue]
    llm_response: LLMResponse | None
    attempts: int
    error: str | None


def source_text_for(fact: NewsFact, article: NewsArticle, max_chars: int | None = None) -> str:
    """Permitted source text for `fact`.

    `max_chars` caps only the *body* portion (token-cost control for LLM
    prompts) -- callers that validate or score against the real article
    (e.g. grounding checks) must omit it so truncation never hides evidence
    that genuinely exists in the full text.
    """
    if fact.depth == "headline":
        return article.title
    body = article.body
    if max_chars is not None and len(body) > max_chars:
        body = body[:max_chars]
    return f"{article.title}\n{body}"


def _parse_candidates(text: str) -> list[RawClue]:
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("expected a JSON array")
    cleaned: list[RawClue] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        style = item.get("style")
        clue = item.get("clue")
        if style not in CLUE_STYLES or not clue:
            continue
        cleaned.append(
            RawClue(
                style=style,
                clue=str(clue).strip(),
                evidence_used=str(item.get("evidence_used", "")).strip(),
            )
        )
    return cleaned


class ClueGenerator:
    """Generates up to 3 clue-style variants for one fact, via one LLM call."""

    def __init__(
        self, llm: LLMProvider, max_parse_retries: int = 2, max_source_chars: int | None = 3000
    ) -> None:
        self.llm = llm
        self.max_parse_retries = max_parse_retries
        self.max_source_chars = max_source_chars
        self.prompt_version = GENERATION_PROMPT_VERSION
        self._cache: dict[str, GenerationOutcome] = {}

    async def generate(self, fact: NewsFact, article: NewsArticle) -> GenerationOutcome:
        if fact.fact_id in self._cache:
            return self._cache[fact.fact_id]

        source_text = source_text_for(fact, article, max_chars=self.max_source_chars)
        messages = build_generation_messages(fact, source_text)

        last_response: LLMResponse | None = None
        for attempt in range(1, self.max_parse_retries + 2):
            try:
                response = await self.llm.complete(messages, json_mode=True)
            except LLMError as exc:
                logger.warning("clue generation LLM call failed for %s: %s", fact.fact_id, exc)
                outcome = GenerationOutcome(
                    raw_candidates=[],
                    llm_response=None,
                    attempts=attempt,
                    error=f"llm_error: {exc}",
                )
                self._cache[fact.fact_id] = outcome
                return outcome

            last_response = response
            try:
                candidates = _parse_candidates(response.text)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "clue generation parse failure for %s (attempt %d): %s",
                    fact.fact_id,
                    attempt,
                    exc,
                )
                continue

            if candidates:
                outcome = GenerationOutcome(
                    raw_candidates=candidates,
                    llm_response=response,
                    attempts=attempt,
                    error=None,
                )
                self._cache[fact.fact_id] = outcome
                return outcome

        outcome = GenerationOutcome(
            raw_candidates=[],
            llm_response=last_response,
            attempts=self.max_parse_retries + 1,
            error="invalid_or_empty_response_after_retries",
        )
        self._cache[fact.fact_id] = outcome
        return outcome
