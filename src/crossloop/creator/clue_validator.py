"""Deterministic validation of raw generated clues, before the (costlier)
LLM semantic verification step. Everything checkable without another LLM
call happens here: answer format, answer leakage, evidence grounding, and
depth-label consistency (a 'headline'-depth clue must actually be
answerable from the headline alone -- the same kind of check Phase 2's
FactValidator applies to extracted facts).
"""

from __future__ import annotations

import re
from datetime import date
from typing import NamedTuple

from crossloop.creator.clue_generator import RawClue
from crossloop.schemas.clue import CLUE_STYLES
from crossloop.schemas.news import ANSWER_TYPES, NewsArticle, NewsFact

_ANSWER_RE = re.compile(r"^[A-Z]{3,9}$")
_MAX_CLUE_CHARS = 200


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_supported(source_text: str, *candidates: str) -> bool:
    haystack = _normalize_for_match(source_text)
    return any(_normalize_for_match(c) in haystack for c in candidates if c)


class StagedCandidate(NamedTuple):
    """A raw clue that passed deterministic validation, ready for scoring."""

    fact: NewsFact
    article: NewsArticle
    style: str
    clue: str
    evidence: str


class ValidationVerdict(NamedTuple):
    staged: StagedCandidate | None
    rejection_reason: str | None
    rejection_detail: str = ""


class ClueValidator:
    def validate(
        self, raw: RawClue, fact: NewsFact, article: NewsArticle, news_date: date
    ) -> ValidationVerdict:
        if not _ANSWER_RE.fullmatch(fact.answer):
            return ValidationVerdict(None, "invalid_answer_format", fact.answer)
        if fact.answer_type not in ANSWER_TYPES:
            return ValidationVerdict(None, "invalid_answer_type", fact.answer_type)
        if raw.style not in CLUE_STYLES:
            return ValidationVerdict(None, "invalid_style", raw.style)
        if not raw.clue or len(raw.clue) > _MAX_CLUE_CHARS:
            return ValidationVerdict(None, "malformed_clue", f"len={len(raw.clue)}")

        clue_letters = re.sub(r"[^a-z]", "", raw.clue.lower())
        if fact.answer.lower() in clue_letters:
            return ValidationVerdict(None, "answer_leakage", raw.clue)

        if article.published_date != news_date:
            return ValidationVerdict(
                None,
                "invalid_source_date",
                f"article dated {article.published_date}, expected {news_date}",
            )

        full_text = f"{article.title}\n{article.body}"
        if not _is_supported(full_text, raw.evidence_used, fact.statement):
            return ValidationVerdict(None, "unsupported_claim", raw.clue)

        if fact.depth == "headline" and not _is_supported(
            article.title, raw.evidence_used, fact.statement
        ):
            return ValidationVerdict(
                None,
                "misleading_depth_label",
                "claimed 'headline' depth but evidence only appears in the article body",
            )

        return ValidationVerdict(
            staged=StagedCandidate(
                fact=fact,
                article=article,
                style=raw.style,
                clue=raw.clue,
                evidence=raw.evidence_used or fact.statement,
            ),
            rejection_reason=None,
        )
