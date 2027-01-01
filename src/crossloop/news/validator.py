"""Grounding and validation for LLM-extracted facts.

Article content is untrusted: this module never trusts the LLM's claims at
face value -- every fact must have its evidence actually present in the
permitted source text (headline only, for headline-depth facts; headline
plus body, for article-depth facts), and must come from an article whose
publication date matches the requested news date.
"""

from __future__ import annotations

import re
from datetime import date
from typing import NamedTuple

from crossloop.schemas.news import FactRejection, NewsArticle, NewsFact

# Common English function words: never meaningful crossword answers on their
# own, regardless of what an LLM (or a crude heuristic) proposes.
FILLER_WORDS = {
    "THE", "AND", "FOR", "WHO", "WHAT", "THERE", "FROM", "THIS", "THAT",
    "WITH", "HAVE", "HAS", "HAD", "WERE", "WAS", "ARE", "NOT", "BUT",
    "ALSO", "INTO", "OVER", "THEN", "THAN", "WHEN", "WHERE", "WHICH",
    "WHILE", "THEIR", "THEY", "THEM", "ITS", "HIS", "HER", "OUR", "YOUR",
    "SOME", "MANY", "MUCH", "MORE", "MOST", "ONLY", "JUST", "EVEN",
    "ABOUT", "AFTER", "BEFORE", "BEEN", "BEING", "WILL", "WOULD", "COULD",
    "SHOULD", "EACH", "SUCH", "VERY", "NEW", "ONE", "TWO",
}  # fmt: skip


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_supported(source_text: str, *candidates: str) -> bool:
    haystack = _normalize_for_match(source_text)
    return any(_normalize_for_match(c) in haystack for c in candidates if c)


class ValidationOutcome(NamedTuple):
    accepted: list[NewsFact]
    alternates: list[NewsFact]
    rejections: list[FactRejection]


class FactValidator:
    """Grounds candidate facts against their source article and dedupes."""

    def validate(
        self,
        facts: list[NewsFact],
        articles_by_id: dict[str, NewsArticle],
        news_date: date,
    ) -> ValidationOutcome:
        grounded: list[NewsFact] = []
        rejections: list[FactRejection] = []

        for fact in facts:
            if fact.answer in FILLER_WORDS:
                rejections.append(
                    FactRejection(
                        article_id=fact.article_id,
                        reason="filler_word",
                        detail=f"{fact.answer} is a common function word, not a meaningful answer",
                    )
                )
                continue
            article = articles_by_id.get(fact.article_id)
            if article is None:
                rejections.append(
                    FactRejection(
                        article_id=fact.article_id, reason="unknown_article", detail=fact.fact_id
                    )
                )
                continue
            if article.published_date != news_date:
                rejections.append(
                    FactRejection(
                        article_id=fact.article_id,
                        reason="date_mismatch",
                        detail=f"article dated {article.published_date}, expected {news_date}",
                    )
                )
                continue

            if fact.depth == "headline":
                source_text = article.title
            else:
                source_text = f"{article.title}\n{article.body}"

            if not _is_supported(source_text, fact.evidence, fact.original_text):
                rejections.append(
                    FactRejection(
                        article_id=fact.article_id,
                        reason="unsupported",
                        detail=f"evidence not found in {fact.depth} text for {fact.fact_id}",
                    )
                )
                continue

            grounded.append(fact)

        # Dedup normalized answers, keeping the strongest candidate and
        # preserving the rest as alternates rather than discarding them.
        grounded.sort(key=lambda f: f.confidence, reverse=True)
        accepted: list[NewsFact] = []
        alternates: list[NewsFact] = []
        seen_answers: set[str] = set()
        for fact in grounded:
            if fact.answer in seen_answers:
                alternates.append(fact)
            else:
                seen_answers.add(fact.answer)
                accepted.append(fact)

        return ValidationOutcome(accepted=accepted, alternates=alternates, rejections=rejections)
