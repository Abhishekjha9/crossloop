"""Explainable editorial quality scoring.

Each component is independently computed and inspectable -- no single
opaque "quality" number. Deterministic, cost-free heuristics do most of the
work; the semantic verifier's booleans (already paid for during
verification) refine `grounding` and `naturalness` rather than requiring a
second LLM call purely for scoring.

This is editorial quality only -- a judgment about the clue itself, not a
prediction of whether any particular persona would solve it. That is
intentionally out of scope here (future adaptive-learning work).
"""

from __future__ import annotations

import re

from crossloop.creator.clue_validator import StagedCandidate
from crossloop.creator.semantic_verifier import VerificationResult
from crossloop.schemas.clue import QualityScore

_ARTIFACT_PHRASES = (
    "this refers to",
    "a term for",
    "think of",
    "refers to the",
    "word meaning",
)

_IDEAL_CLUE_LEN = 60.0  # characters
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for",
    "with", "is", "was", "were", "are", "has", "have", "had", "its", "it",
    "by", "as", "that", "this", "who", "after", "new",
}  # fmt: skip


def _tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOPWORDS}


def _clarity_heuristic(clue: str) -> float:
    length = len(clue)
    return max(0.0, 1.0 - min(1.0, abs(length - _IDEAL_CLUE_LEN) / _IDEAL_CLUE_LEN))


def _specificity_heuristic(clue: str) -> float:
    has_digit = any(ch.isdigit() for ch in clue)
    has_proper_noun = any(w[:1].isupper() for w in clue.split()[1:])
    has_quote = '"' in clue or "'" in clue
    signals = sum([has_digit, has_proper_noun, has_quote])
    return min(1.0, 0.35 + 0.35 * signals)


def _relevance_heuristic(clue: str, statement: str) -> float:
    clue_tokens = _tokenize(clue)
    statement_tokens = _tokenize(statement)
    if not clue_tokens or not statement_tokens:
        return 0.5
    overlap = len(clue_tokens & statement_tokens)
    return min(1.0, 0.3 + 0.7 * (overlap / max(1, min(len(clue_tokens), 4))))


def _naturalness_heuristic(clue: str) -> float:
    lowered = clue.lower()
    penalty = sum(1 for phrase in _ARTIFACT_PHRASES if phrase in lowered)
    return max(0.0, 1.0 - 0.5 * penalty)


def _grounding_heuristic(evidence: str, source_text: str) -> float:
    if not evidence:
        return 0.3
    normalized_evidence = re.sub(r"\s+", " ", evidence.strip().lower())
    normalized_source = re.sub(r"\s+", " ", source_text.strip().lower())
    return 1.0 if normalized_evidence in normalized_source else 0.3


def score_candidate(
    staged: StagedCandidate,
    source_text: str,
    verification: VerificationResult | None,
) -> QualityScore:
    grounding_det = _grounding_heuristic(staged.evidence, source_text)
    grounding_verifier = 1.0 if verification and verification.factually_grounded else 0.0
    grounding = 0.6 * grounding_det + 0.4 * grounding_verifier if verification else grounding_det

    clarity_det = _clarity_heuristic(staged.clue)
    clarity_verifier = 1.0 if verification and verification.clear else 0.0
    clarity = 0.5 * clarity_det + 0.5 * clarity_verifier if verification else clarity_det

    specificity = _specificity_heuristic(staged.clue)
    relevance = _relevance_heuristic(staged.clue, staged.fact.statement)

    naturalness_det = _naturalness_heuristic(staged.clue)
    naturalness_verifier = 1.0 if verification and verification.natural else 0.0
    naturalness = (
        0.3 * naturalness_det + 0.7 * naturalness_verifier if verification else naturalness_det
    )

    total = round(
        0.30 * grounding
        + 0.20 * clarity
        + 0.15 * specificity
        + 0.15 * relevance
        + 0.20 * naturalness,
        3,
    )

    return QualityScore(
        grounding=round(grounding, 3),
        clarity=round(clarity, 3),
        specificity=round(specificity, 3),
        relevance=round(relevance, 3),
        naturalness=round(naturalness, 3),
        total=min(1.0, total),
    )
