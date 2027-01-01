"""Builds the persona-isolated news view the player agent is allowed to see.

Isolation rule (exact assignment spec): a persona reads *full* articles only
for its own `full_article_topics`; every other topic is headline-only. This
module only ever reads `NewsArticle.title`/`.topic`/`.body` -- it has no
access to answer keys, solution-grid letters, fact banks, candidate pools,
learning state, or other personas' views.

Deterministic chunking: articles are processed in their original ingestion
order (the order `NewsAcquisitionResult.articles` was cached in). Each
permitted full article is truncated to the first `max_chars_per_article`
characters; once the cumulative full-article budget
(`max_total_full_chars`) is exhausted, any further same-topic articles
degrade to headline-only rather than being dropped or fabricated. This is
fully deterministic for a fixed article list and fixed budgets -- no
randomness, no summarization.
"""

from __future__ import annotations

from crossloop.schemas.news import NewsArticle
from crossloop.schemas.persona import PersonaConfig

DEFAULT_MAX_CHARS_PER_ARTICLE = 2000
DEFAULT_MAX_TOTAL_FULL_CHARS = 12000


def build_persona_news_view(
    persona: PersonaConfig,
    articles: list[NewsArticle],
    *,
    max_chars_per_article: int = DEFAULT_MAX_CHARS_PER_ARTICLE,
    max_total_full_chars: int = DEFAULT_MAX_TOTAL_FULL_CHARS,
) -> str:
    full_topics = set(persona.full_article_topics)
    full_sections: list[str] = []
    headline_lines: list[str] = []
    budget_used = 0

    for article in articles:
        if article.topic in full_topics and budget_used < max_total_full_chars:
            chunk = article.body[:max_chars_per_article] if article.full_text_available else ""
            if chunk:
                budget_used += len(chunk)
                full_sections.append(f"### {article.title}\n{chunk}")
                continue
        headline_lines.append(f"- [{article.topic}] {article.title}")

    parts = ["## Full articles (your topics)"]
    parts.extend(full_sections or ["(none available)"])
    parts.append("## Headlines only (everything else)")
    parts.extend(headline_lines or ["(none)"])
    return "\n\n".join(parts)
