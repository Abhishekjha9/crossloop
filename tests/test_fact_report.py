from datetime import date

from crossloop.news.fact_report import build_fact_quality_report
from crossloop.schemas.news import ExtractionStats, FactBank, FactRejection, NewsFact

NEWS_DATE = date(2024, 1, 1)


def _fact(fact_id, topic, answer, depth="article", statement=None) -> NewsFact:
    return NewsFact(
        fact_id=fact_id,
        article_id=f"art-{fact_id}",
        topic=topic,
        statement=statement or f"{answer} happened",
        answer=answer,
        original_text=answer.title(),
        answer_type="concept",
        depth=depth,
        evidence=answer,
        answer_length=len(answer),
        confidence=0.9,
    )


def test_fact_quality_report_counts_and_examples():
    facts = [
        _fact("f1", "sports", "CRICKET"),
        _fact("f2", "sports", "MEDAL", depth="headline"),
        _fact("f3", "entertainment", "ALBUM"),
        _fact("f4", "entertainment", "ACTOR"),
        _fact("f5", "entertainment", "SINGER"),
        _fact("f6", "entertainment", "TRAILER"),
        _fact("f7", "entertainment", "DIRECTOR"),
        _fact("f8", "current_affairs", "BUDGET"),
    ]
    alternates = [_fact("a1", "sports", "CRICKET")]  # duplicate answer, preserved as alternate
    rejections = [
        FactRejection(article_id="art-x", reason="unsupported", detail="x"),
        FactRejection(article_id="art-y", reason="date_mismatch", detail="y"),
        FactRejection(article_id="art-z", reason="unsupported", detail="z"),
    ]
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=facts,
        alternates=alternates,
        rejections=rejections,
        stats=ExtractionStats(news_date=NEWS_DATE),
    )

    report = build_fact_quality_report(bank)

    assert report.accepted_by_topic == {"sports": 2, "entertainment": 5, "current_affairs": 1}
    assert report.depth_distribution == {"article": 7, "headline": 1}
    assert report.duplicate_answer_rate == 1 / 9
    assert report.rejection_rate == 3 / 12
    assert report.rejection_reasons == {"unsupported": 2, "date_mismatch": 1}
    assert report.answer_length_distribution["7"] == 2  # CRICKET, TRAILER
    # entertainment has 5 facts but examples capped at 5
    assert len(report.examples_by_topic["entertainment"]) == 5
    assert len(report.examples_by_topic["sports"]) == 2
    assert report.examples_by_topic["sports"][0] == "CRICKET <- CRICKET happened"


def test_fact_quality_report_handles_empty_bank():
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=[],
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    report = build_fact_quality_report(bank)
    assert report.accepted_by_topic == {}
    assert report.duplicate_answer_rate == 0.0
    assert report.rejection_rate == 0.0
    assert report.examples_by_topic == {}


def test_fact_quality_report_skips_topic_with_no_coverage():
    facts = [_fact("f1", "sports", "CRICKET")]
    bank = FactBank(
        news_date=NEWS_DATE,
        facts=facts,
        alternates=[],
        rejections=[],
        stats=ExtractionStats(news_date=NEWS_DATE),
    )
    report = build_fact_quality_report(bank)
    assert "entertainment" not in report.examples_by_topic
    assert "current_affairs" not in report.examples_by_topic
