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

from crossloop.creator.prompts import (
    GENERATION_PROMPT_VERSION,
    build_batch_generation_messages,
    build_generation_messages,
)
from crossloop.llm.base import LLMError, LLMProvider, LLMQuotaExhaustedError, LLMResponse
from crossloop.llm.batching import chunk_by_budget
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


def _parse_raw_clue_list(items: list) -> list[RawClue]:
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


def _parse_batch_candidates(text: str) -> dict[int, list[RawClue]]:
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("expected a JSON array")
    by_index: dict[int, list[RawClue]] = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("fact_index"), int):
            by_index[item["fact_index"]] = _parse_raw_clue_list(item.get("candidates", []))
    return by_index


def _parse_candidates(text: str) -> list[RawClue]:
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("expected a JSON array")
    return _parse_raw_clue_list(items)


class ClueGenerator:
    """Generates up to 3 clue-style variants for one fact, via one LLM call."""

    def __init__(
        self,
        llm: LLMProvider,
        max_parse_retries: int = 2,
        max_source_chars: int | None = 3000,
        batch_max_items: int = 1,
        batch_max_chars: int = 12000,
    ) -> None:
        self.llm = llm
        self.max_parse_retries = max_parse_retries
        self.max_source_chars = max_source_chars
        self.batch_max_items = batch_max_items
        self.batch_max_chars = batch_max_chars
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
            except LLMQuotaExhaustedError:
                raise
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

    async def generate_many(
        self, facts_and_articles: list[tuple[NewsFact, NewsArticle]]
    ) -> dict[str, GenerationOutcome]:
        """Batches facts into token-aware chunks, one LLM call per chunk.

        `batch_max_items <= 1` falls back to one `generate()` call per fact,
        reproducing the pre-batching behavior exactly. Cached facts (already
        generated this session) are served from cache without a call.
        """
        pending = [
            (fact, article)
            for fact, article in facts_and_articles
            if fact.fact_id not in self._cache
        ]
        results: dict[str, GenerationOutcome] = {
            fact.fact_id: self._cache[fact.fact_id]
            for fact, _ in facts_and_articles
            if fact.fact_id in self._cache
        }

        def _cost(pair: tuple[NewsFact, NewsArticle]) -> int:
            fact, article = pair
            return len(source_text_for(fact, article, max_chars=self.max_source_chars))

        for chunk in chunk_by_budget(
            pending, max_items=self.batch_max_items, max_chars=self.batch_max_chars, cost_fn=_cost
        ):
            if len(chunk) == 1:
                fact, article = chunk[0]
                results[fact.fact_id] = await self.generate(fact, article)
            else:
                results.update(await self._generate_batch(chunk))
        return results

    async def _generate_batch(
        self, chunk: list[tuple[NewsFact, NewsArticle]]
    ) -> dict[str, GenerationOutcome]:
        sources = [
            (fact, source_text_for(fact, article, max_chars=self.max_source_chars))
            for fact, article in chunk
        ]
        messages = build_batch_generation_messages(sources)

        last_response: LLMResponse | None = None
        for attempt in range(1, self.max_parse_retries + 2):
            try:
                response = await self.llm.complete(messages, json_mode=True)
            except LLMQuotaExhaustedError:
                raise
            except LLMError as exc:
                logger.warning("batched clue generation LLM call failed: %s", exc)
                outcomes = {
                    fact.fact_id: GenerationOutcome(
                        raw_candidates=[],
                        llm_response=None,
                        attempts=attempt,
                        error=f"llm_error: {exc}",
                    )
                    for fact, _ in chunk
                }
                for fact, _ in chunk:
                    self._cache[fact.fact_id] = outcomes[fact.fact_id]
                return outcomes

            last_response = response
            try:
                by_index = _parse_batch_candidates(response.text)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "batched clue generation parse failure (attempt %d): %s", attempt, exc
                )
                continue

            outcomes = {}
            for i, (fact, _) in enumerate(chunk):
                candidates = by_index.get(i, [])
                outcomes[fact.fact_id] = GenerationOutcome(
                    raw_candidates=candidates,
                    llm_response=response,
                    attempts=attempt,
                    error=None if candidates else "empty_response_for_fact",
                )
            for fact, _ in chunk:
                self._cache[fact.fact_id] = outcomes[fact.fact_id]
            return outcomes

        outcomes = {
            fact.fact_id: GenerationOutcome(
                raw_candidates=[],
                llm_response=last_response,
                attempts=self.max_parse_retries + 1,
                error="invalid_or_empty_response_after_retries",
            )
            for fact, _ in chunk
        }
        for fact, _ in chunk:
            self._cache[fact.fact_id] = outcomes[fact.fact_id]
        return outcomes
