"""LLM-powered structured semantic verification of staged clue candidates.

One batched call verifies every variant generated for a single fact (up to
3), rather than one call per candidate -- the same batching principle as
generation. A candidate only "passes" if all five dimensions check out;
failing candidates are eligible for one bounded regeneration pass by the
orchestrator.
"""

from __future__ import annotations

import json
import logging
from typing import NamedTuple

from crossloop.creator.clue_generator import source_text_for
from crossloop.creator.clue_validator import StagedCandidate
from crossloop.creator.prompts import (
    VERIFICATION_PROMPT_VERSION,
    build_batch_verification_messages,
    build_verification_messages,
)
from crossloop.llm.base import LLMError, LLMProvider, LLMQuotaExhaustedError, LLMResponse
from crossloop.llm.batching import chunk_by_budget

logger = logging.getLogger(__name__)


class VerificationResult(NamedTuple):
    style: str
    factually_grounded: bool
    answer_identifiable: bool
    clear: bool
    natural: bool
    depth_correct: bool
    notes: str

    @property
    def passes(self) -> bool:
        return (
            self.factually_grounded
            and self.answer_identifiable
            and self.clear
            and self.depth_correct
        )


class VerificationOutcome(NamedTuple):
    results_by_style: dict[str, VerificationResult]
    llm_response: LLMResponse | None
    error: str | None


def _parse_result_list(items: list, expected_styles: list[str]) -> dict[str, VerificationResult]:
    results: dict[str, VerificationResult] = {}
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        style = item.get("style")
        if style not in expected_styles:
            style = expected_styles[i] if i < len(expected_styles) else None
        if style is None or style in results:
            continue
        results[style] = VerificationResult(
            style=style,
            factually_grounded=bool(item.get("factually_grounded", False)),
            answer_identifiable=bool(item.get("answer_identifiable", False)),
            clear=bool(item.get("clear", False)),
            natural=bool(item.get("natural", False)),
            depth_correct=bool(item.get("depth_correct", False)),
            notes=str(item.get("notes", "")),
        )
    return results


def _parse_results(text: str, expected_styles: list[str]) -> dict[str, VerificationResult]:
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("expected a JSON array")
    return _parse_result_list(items, expected_styles)


def _parse_batch_results(
    text: str, expected_by_index: dict[int, list[str]]
) -> dict[int, dict[str, VerificationResult]]:
    items = json.loads(text)
    if not isinstance(items, list):
        raise ValueError("expected a JSON array")
    by_index: dict[int, dict[str, VerificationResult]] = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("fact_index"), int):
            idx = item["fact_index"]
            expected = expected_by_index.get(idx, [])
            by_index[idx] = _parse_result_list(item.get("results", []), expected)
    return by_index


class SemanticVerifier:
    def __init__(
        self,
        llm: LLMProvider,
        max_parse_retries: int = 1,
        max_source_chars: int | None = 3000,
        batch_max_items: int = 1,
        batch_max_chars: int = 12000,
    ) -> None:
        self.llm = llm
        self.max_parse_retries = max_parse_retries
        self.max_source_chars = max_source_chars
        self.batch_max_items = batch_max_items
        self.batch_max_chars = batch_max_chars
        self.prompt_version = VERIFICATION_PROMPT_VERSION

    async def verify_batch(self, candidates: list[StagedCandidate]) -> VerificationOutcome:
        if not candidates:
            return VerificationOutcome(results_by_style={}, llm_response=None, error=None)

        fact = candidates[0].fact
        article = candidates[0].article
        source_text = source_text_for(fact, article, max_chars=self.max_source_chars)
        styles = [c.style for c in candidates]
        payload = [{"style": c.style, "clue": c.clue} for c in candidates]
        messages = build_verification_messages(fact, payload, source_text)

        last_response: LLMResponse | None = None
        for attempt in range(1, self.max_parse_retries + 2):
            try:
                response = await self.llm.complete(messages, json_mode=True)
            except LLMQuotaExhaustedError:
                raise
            except LLMError as exc:
                logger.warning("verification LLM call failed for %s: %s", fact.fact_id, exc)
                return VerificationOutcome(
                    results_by_style={}, llm_response=None, error=f"llm_error: {exc}"
                )

            last_response = response
            try:
                results = _parse_results(response.text, styles)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "verification parse failure for %s (attempt %d): %s", fact.fact_id, attempt, exc
                )
                continue

            if results:
                return VerificationOutcome(
                    results_by_style=results, llm_response=response, error=None
                )

        return VerificationOutcome(
            results_by_style={},
            llm_response=last_response,
            error="invalid_or_empty_response_after_retries",
        )

    async def verify_many(self, groups: list[list[StagedCandidate]]) -> list[VerificationOutcome]:
        """Batches multiple facts' candidate groups into token-aware chunks,
        one LLM call per chunk. `batch_max_items <= 1` falls back to one
        `verify_batch()` call per group, reproducing pre-batching behavior.
        Empty groups are passed through unchanged (no call needed).
        """
        non_empty = [(i, g) for i, g in enumerate(groups) if g]
        results: list[VerificationOutcome | None] = [None] * len(groups)
        for i, g in enumerate(groups):
            if not g:
                results[i] = VerificationOutcome(results_by_style={}, llm_response=None, error=None)

        def _cost(pair: tuple[int, list[StagedCandidate]]) -> int:
            _, group = pair
            fact, article = group[0].fact, group[0].article
            return len(source_text_for(fact, article, max_chars=self.max_source_chars))

        for chunk in chunk_by_budget(
            non_empty, max_items=self.batch_max_items, max_chars=self.batch_max_chars, cost_fn=_cost
        ):
            if len(chunk) == 1:
                idx, group = chunk[0]
                results[idx] = await self.verify_batch(group)
            else:
                for idx, outcome in (await self._verify_batch_multi(chunk)).items():
                    results[idx] = outcome
        return results  # type: ignore[return-value]

    async def _verify_batch_multi(
        self, chunk: list[tuple[int, list[StagedCandidate]]]
    ) -> dict[int, VerificationOutcome]:
        items = []
        styles_by_index: dict[int, list[str]] = {}
        for i, (_, group) in enumerate(chunk):
            fact = group[0].fact
            article = group[0].article
            source_text = source_text_for(fact, article, max_chars=self.max_source_chars)
            payload = [{"style": c.style, "clue": c.clue} for c in group]
            items.append((fact, payload, source_text))
            styles_by_index[i] = [c.style for c in group]
        messages = build_batch_verification_messages(items)

        last_response: LLMResponse | None = None
        for attempt in range(1, self.max_parse_retries + 2):
            try:
                response = await self.llm.complete(messages, json_mode=True)
            except LLMQuotaExhaustedError:
                raise
            except LLMError as exc:
                logger.warning("batched verification LLM call failed: %s", exc)
                return {
                    orig_idx: VerificationOutcome(
                        results_by_style={}, llm_response=None, error=f"llm_error: {exc}"
                    )
                    for orig_idx, _ in chunk
                }

            last_response = response
            try:
                by_index = _parse_batch_results(response.text, styles_by_index)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("batched verification parse failure (attempt %d): %s", attempt, exc)
                continue

            return {
                orig_idx: VerificationOutcome(
                    results_by_style=by_index.get(i, {}),
                    llm_response=response,
                    error=None if i in by_index else "missing_from_batch_response",
                )
                for i, (orig_idx, _) in enumerate(chunk)
            }

        return {
            orig_idx: VerificationOutcome(
                results_by_style={},
                llm_response=last_response,
                error="invalid_or_empty_response_after_retries",
            )
            for orig_idx, _ in chunk
        }
