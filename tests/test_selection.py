from crossloop.creator.selection import select_facts_for_generation
from crossloop.schemas.news import NewsFact


def _fact(fact_id, topic, answer, confidence=1.0) -> NewsFact:
    return NewsFact.model_validate(
        dict(
            fact_id=fact_id,
            article_id=f"art-{fact_id}",
            topic=topic,
            statement=f"{answer} happened",
            answer=answer,
            original_text=answer.title(),
            answer_type="concept",
            depth="article",
            evidence=answer,
            answer_length=len(answer),
            confidence=confidence,
        )
    )


def test_dedupes_by_answer_keeping_highest_confidence():
    facts = [
        _fact("f1", "sports", "MEDAL", confidence=0.5),
        _fact("f2", "sports", "MEDAL", confidence=0.9),
    ]
    selected = select_facts_for_generation(facts, max_facts=10)
    assert len(selected) == 1
    assert selected[0].fact_id == "f2"


def test_balances_across_topics_round_robin():
    facts = [
        _fact("s1", "sports", "MEDALA"),
        _fact("s2", "sports", "MEDALB"),
        _fact("s3", "sports", "MEDALC"),
        _fact("e1", "entertainment", "ALBUMA"),
    ]
    selected = select_facts_for_generation(facts, max_facts=2)
    topics = [f.topic for f in selected]
    assert set(topics) == {"sports", "entertainment"}


def test_respects_max_facts_cap():
    facts = [
        _fact(f"f{i}", "sports", f"ANS{chr(65 + i % 26)}{chr(65 + (i * 3) % 26)}")
        for i in range(20)
    ]
    selected = select_facts_for_generation(facts, max_facts=5)
    assert len(selected) == 5


def test_deterministic_given_same_input():
    facts = [
        _fact(
            f"f{i}",
            "sports" if i % 2 else "entertainment",
            f"ANS{chr(65 + i % 26)}{chr(65 + (i * 3) % 26)}",
        )
        for i in range(10)
    ]
    first = select_facts_for_generation(facts, max_facts=6)
    second = select_facts_for_generation(facts, max_facts=6)
    assert [f.fact_id for f in first] == [f.fact_id for f in second]
