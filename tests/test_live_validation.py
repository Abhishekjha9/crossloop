import json
from datetime import date

from crossloop.config import Settings
from crossloop.llm.base import LLMProvider, LLMResponse
from crossloop.news.fact_extractor import FactExtractor
from crossloop.news.ingestion import NewsIngestor
from crossloop.news.live_validation import run_live_validation
from crossloop.news.pipeline import NewsPipeline
from crossloop.news.validator import FactValidator
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.storage.news_store import NewsStore

NEWS_DATE = date(2024, 1, 1)


class StubSource(NewsIngestor):
    def __init__(self, articles):
        self.articles = articles

    def fetch(self, news_date):
        return NewsAcquisitionResult(
            news_date=news_date,
            articles=self.articles,
            skipped_articles=[],
            stats=AcquisitionStats(news_date=news_date, accepted_full_text=len(self.articles)),
        )


class ScriptedLLM(LLMProvider):
    def __init__(self, replies: dict[str, str]):
        super().__init__(model_name="scripted", api_key="k")
        self.replies = replies

    async def complete(self, messages, *, json_mode=False):
        user = messages[-1].content
        for marker, reply in self.replies.items():
            if marker in user:
                return LLMResponse(
                    text=reply,
                    model="scripted",
                    latency_seconds=0.2,
                )
        return LLMResponse(text="[]", model="scripted", latency_seconds=0.2)


def _article(article_id, topic, title):
    return NewsArticle(
        article_id=article_id,
        title=title,
        url=f"https://example.com/{article_id}",
        source_name="Example",
        published_date=NEWS_DATE,
        topic=topic,
        body=f"{title}. Full body text about {article_id}. " * 5,
        full_text_available=True,
    )


def _settings(api_key: str) -> Settings:
    return Settings(_env_file=None, api_key=api_key)


async def test_blocked_when_no_api_key(tmp_path):
    store = NewsStore(tmp_path)
    pipeline = NewsPipeline(source=StubSource([]), store=store, validator=FactValidator())
    report = await run_live_validation(pipeline, _settings(""), NEWS_DATE)
    assert report.blocked is True
    assert "no LLM API key" in report.blocker_reason
    assert report.llm_requests == 0


async def test_blocked_when_no_articles_available(tmp_path):
    store = NewsStore(tmp_path)
    extractor = FactExtractor(ScriptedLLM({}))
    pipeline = NewsPipeline(
        source=StubSource([]), store=store, validator=FactValidator(), extractor=extractor
    )
    report = await run_live_validation(pipeline, _settings("k"), NEWS_DATE)
    assert report.blocked is True
    assert "no ingested articles" in report.blocker_reason


async def test_reports_diversity_and_usage_on_success(tmp_path):
    articles = [
        _article("a1", "sports", "Team wins the cricket world cup"),
        _article("a2", "entertainment", "Band releases surprise album"),
    ]
    replies = {
        "a1": json.dumps(
            [
                {
                    "answer": "CRICKET",
                    "statement": "x",
                    "answer_type": "event",
                    "evidence": "cricket world cup",
                }
            ]
        ),
        "Band releases surprise album": json.dumps(
            [
                {
                    "answer": "ALBUM",
                    "statement": "x",
                    "answer_type": "concept",
                    "evidence": "surprise album",
                }
            ]
        ),
    }
    store = NewsStore(tmp_path)
    extractor = FactExtractor(ScriptedLLM(replies))
    pipeline = NewsPipeline(
        source=StubSource(articles), store=store, validator=FactValidator(), extractor=extractor
    )

    report = await run_live_validation(pipeline, _settings("k"), NEWS_DATE)

    assert report.blocked is False
    assert report.llm_requests == 2
    assert report.structured_response_ok is True
    assert report.answer_normalization_ok is True
    assert set(report.topics_seen) == {"sports", "entertainment"}
    assert report.depths_seen == ["article"]
    assert report.total_latency_seconds > 0
    assert not report.notes


async def test_notes_low_diversity_when_single_topic(tmp_path):
    articles = [_article("a1", "sports", "Team wins the cricket world cup")]
    replies = {
        "a1": json.dumps(
            [
                {
                    "answer": "CRICKET",
                    "statement": "x",
                    "answer_type": "event",
                    "evidence": "cricket world cup",
                }
            ]
        )
    }
    store = NewsStore(tmp_path)
    extractor = FactExtractor(ScriptedLLM(replies))
    pipeline = NewsPipeline(
        source=StubSource(articles), store=store, validator=FactValidator(), extractor=extractor
    )

    report = await run_live_validation(pipeline, _settings("k"), NEWS_DATE)

    assert any("diversity is low" in n for n in report.notes)
