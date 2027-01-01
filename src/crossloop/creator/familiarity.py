"""Deterministic, cost-free estimate of how familiar an answer likely is to
a general solver. No LLM call, no external frequency corpus -- a documented
heuristic, not a ground truth.
"""

from __future__ import annotations

_VOWELS = set("AEIOU")

# Rough prior: concepts/common nouns tend to be more broadly recognizable
# out of context than a specific person's surname or an org acronym.
_TYPE_PRIOR = {
    "concept": 0.70,
    "event": 0.60,
    "other": 0.55,
    "organization": 0.45,
    "place": 0.45,
    "person": 0.35,
}

_IDEAL_VOWEL_RATIO = 0.40
_IDEAL_LENGTH = 6.0


def estimate_familiarity(answer: str, answer_type: str) -> float:
    """Return a 0 (obscure) - 1 (common) estimate for `answer`."""
    length = len(answer)
    vowel_ratio = sum(1 for ch in answer if ch in _VOWELS) / length if length else 0.0

    vowel_score = 1.0 - min(1.0, abs(vowel_ratio - _IDEAL_VOWEL_RATIO) / _IDEAL_VOWEL_RATIO)
    length_score = 1.0 - min(1.0, abs(length - _IDEAL_LENGTH) / _IDEAL_LENGTH)
    type_prior = _TYPE_PRIOR.get(answer_type, 0.5)

    score = 0.5 * type_prior + 0.3 * vowel_score + 0.2 * length_score
    return round(max(0.0, min(1.0, score)), 3)
