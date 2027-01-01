"""Deterministic fact selection for clue generation.

Given a (potentially large) day's FactBank, picks a bounded, cost-efficient,
topic-balanced subset to expand into clue variants. Fully deterministic for
a fixed input bank -- same facts in, same selection out, every run.
"""

from __future__ import annotations

from crossloop.schemas.news import NewsFact


def select_facts_for_generation(facts: list[NewsFact], max_facts: int) -> list[NewsFact]:
    """Dedupe by answer (keep highest-confidence fact per answer), then
    round-robin across topics up to `max_facts`.
    """
    best_by_answer: dict[str, NewsFact] = {}
    for fact in facts:
        current = best_by_answer.get(fact.answer)
        if current is None or fact.confidence > current.confidence:
            best_by_answer[fact.answer] = fact

    unique_facts = sorted(
        best_by_answer.values(), key=lambda f: (f.topic, -f.confidence, f.fact_id)
    )

    by_topic: dict[str, list[NewsFact]] = {}
    for fact in unique_facts:
        by_topic.setdefault(fact.topic, []).append(fact)

    topics = sorted(by_topic)
    cursor = dict.fromkeys(topics, 0)
    selected: list[NewsFact] = []

    while len(selected) < max_facts and any(cursor[t] < len(by_topic[t]) for t in topics):
        for topic in topics:
            if len(selected) >= max_facts:
                break
            if cursor[topic] < len(by_topic[topic]):
                selected.append(by_topic[topic][cursor[topic]])
                cursor[topic] += 1

    return selected
