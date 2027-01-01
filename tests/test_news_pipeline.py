import json
from datetime import date

from crossloop.llm.base import LLMProvider, LLMResponse
from crossloop.news.fact_extractor import FactExtractor
from crossloop.news.ingestion import NewsIngestor
from crossloop.news.pipeline import NewsPipeline
from crossloop.news.validator import FactValidator
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.storage.news_store import NewsStore

NEWS_DATE = date(2024, 1, 1)


class CountingSource(NewsIngestor):
    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, news_date):
        self.calls += 1
        article = NewsArticle(
            article_id="a1",
            title="Team wins the cricket world cup",
            url="https://example.com/story",
            source_name="Example News",
            published_date=news_date,
            topic="sports",
            body="The national team wins the cricket world cup after a final. " * 10,
            full_text_available=True,
        )
        return NewsAcquisitionResult(
            news_date=news_date,
            articles=[article],
            skipped_articles=[],
            stats=AcquisitionStats(news_date=news_date, candidates_found=1, accepted_full_text=1),
        )


class CountingLLM(LLMProvider):
    def __init__(self) -> None:
        super().__init__(model_name="fake", api_key="")
        self.calls = 0

    async def complete(self, messages, *, json_mode=False):
        self.calls += 1
        reply = json.dumps(
            [
                {
                    "answer": "cricket",
                    "statement": "x",
                    "answer_type": "event",
                    "evidence": "cricket world cup",
                }
            ]
        )
        return LLMResponse(text=reply, model="fake", latency_seconds=0.1)


def _pipeline(tmp_path):
    source = CountingSource()
    llm = CountingLLM()
    store = NewsStore(tmp_path)
    pipeline = NewsPipeline(
        source=source, store=store, validator=FactValidator(), extractor=FactExtractor(llm)
    )
    return pipeline, source, llm


async def test_ingest_uses_cache_on_second_call(tmp_path):
    pipeline, source, _ = _pipeline(tmp_path)
    pipeline.ingest(NEWS_DATE)
    pipeline.ingest(NEWS_DATE)
    assert source.calls == 1


async def test_ingest_refresh_bypasses_cache(tmp_path):
    pipeline, source, _ = _pipeline(tmp_path)
    pipeline.ingest(NEWS_DATE)
    pipeline.ingest(NEWS_DATE, refresh=True)
    assert source.calls == 2


async def test_extract_facts_uses_cache_on_second_call(tmp_path):
    pipeline, source, llm = _pipeline(tmp_path)
    await pipeline.extract_facts(NEWS_DATE)
    await pipeline.extract_facts(NEWS_DATE)
    assert source.calls == 1
    assert llm.calls == 1


async def test_prepare_news_runs_ingest_and_extract_once(tmp_path):
    pipeline, source, llm = _pipeline(tmp_path)
    bank = await pipeline.prepare_news(NEWS_DATE)
    assert bank.facts
    assert source.calls == 1
    assert llm.calls == 1
