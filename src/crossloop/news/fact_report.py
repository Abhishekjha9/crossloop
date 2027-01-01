"""Fact-quality analysis report for one day's FactBank."""

from __future__ import annotations

from pydantic import BaseModel, Field

from crossloop.news.acquisition import PRIMARY_TOPICS
from crossloop.schemas.news import FactBank

EXAMPLES_PER_TOPIC = 5


class FactQualityReport(BaseModel):
    accepted_by_topic: dict[str, int] = Field(default_factory=dict)
    depth_distribution: dict[str, int] = Field(default_factory=dict)
    duplicate_answer_rate: float = 0.0
    rejection_rate: float = 0.0
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    answer_length_distribution: dict[str, int] = Field(default_factory=dict)
    examples_by_topic: dict[str, list[str]] = Field(
        default_factory=dict, description="Up to 5 'ANSWER <- statement' examples per primary topic"
    )


def build_fact_quality_report(bank: FactBank) -> FactQualityReport:
    accepted_by_topic: dict[str, int] = {}
    for fact in bank.facts:
        accepted_by_topic[fact.topic] = accepted_by_topic.get(fact.topic, 0) + 1

    depth_distribution: dict[str, int] = {}
    for fact in bank.facts:
        depth_distribution[fact.depth] = depth_distribution.get(fact.depth, 0) + 1

    total_candidates = len(bank.facts) + len(bank.alternates)
    duplicate_answer_rate = (len(bank.alternates) / total_candidates) if total_candidates else 0.0

    total_seen = len(bank.facts) + len(bank.alternates) + len(bank.rejections)
    rejection_rate = (len(bank.rejections) / total_seen) if total_seen else 0.0

    rejection_reasons: dict[str, int] = {}
    for rejection in bank.rejections:
        rejection_reasons[rejection.reason] = rejection_reasons.get(rejection.reason, 0) + 1

    answer_length_distribution: dict[str, int] = {}
    for fact in bank.facts:
        key = str(fact.answer_length)
        answer_length_distribution[key] = answer_length_distribution.get(key, 0) + 1

    examples_by_topic: dict[str, list[str]] = {}
    for topic in PRIMARY_TOPICS:
        topic_facts = [f for f in bank.facts if f.topic == topic][:EXAMPLES_PER_TOPIC]
        if topic_facts:
            examples_by_topic[topic] = [f"{f.answer} <- {f.statement}" for f in topic_facts]

    return FactQualityReport(
        accepted_by_topic=accepted_by_topic,
        depth_distribution=depth_distribution,
        duplicate_answer_rate=duplicate_answer_rate,
        rejection_rate=rejection_rate,
        rejection_reasons=rejection_reasons,
        answer_length_distribution=answer_length_distribution,
        examples_by_topic=examples_by_topic,
    )
