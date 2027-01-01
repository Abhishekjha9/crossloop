import json
from datetime import date

import pytest

from crossloop.creator.clue_agent import ClueGenerationAgent
from crossloop.creator.clue_generator import ClueGenerator
from crossloop.creator.clue_pipeline import CluePipeline
from crossloop.creator.clue_validator import ClueValidator
from crossloop.creator.semantic_verifier import SemanticVerifier
from crossloop.llm.base import LLMProvider, LLMResponse
from crossloop.schemas.news import (
    AcquisitionStats,
    ExtractionStats,
    FactBank,
    NewsAcquisitionResult,
    NewsArticle,
    NewsFact,
)
from crossloop.storage.news_store import EvalDateAccessError, NewsStore

NEWS_DATE = date(2024, 1, 1)


class CountingLLM(LLMProvider):
    def __init__(self) -> None:
        super().__init__(model_name="counting", api_key="k")
        self.calls = 0

    async def complete(self, messages, *, json_mode=False):
        self.calls += 1
        user = messages[-1].content
        if "Candidate clues" in user:
            reply = json.dumps(
                [
                    {
                        "style": "direct",
                        "factually_grounded": True,
                        "answer_identifiable": True,
                        "clear": True,
                        "natural": True,
                        "depth_correct": True,
                        "notes": "",
                    }
                ]
            )
        else:
            reply = json.dumps(
                [
                    {
                        "style": "direct",
                        "clue": "It happened today",
                        "evidence_used": "CRICKET happened",
                    }
                ]
            )
        return LLMResponse(text=reply, model="counting", latency_seconds=0.02)


def _article() -> NewsArticle:
    return NewsArticle.model_validate(
        dict(
            article_id="a1",
            title="Big match headline",
            url="https://example.com/a1",
            source_name="Example",
            published_date=NEWS_DATE,
            topic="sports",
            body="CRICKET happened in the match today after a long contest.",
            full_text_available=True,
        )
    )


def _fact() -> NewsFact:
    return NewsFact.model_validate(
        dict(
            fact_id="f1",
            article_id="a1",
            topic="sports",
            statement="CRICKET happened in the match",
            answer="CRICKET",
            original_text="Cricket",
            answer_type="event",
            depth="article",
            evidence="CRICKET happened",
            answer_length=7,
        )
    )


def _seeded_store(tmp_path) -> NewsStore:
    store = NewsStore(tmp_path)
    store.save_acquisition(
        NewsAcquisitionResult(
            news_date=NEWS_DATE,
            articles=[_article()],
            skipped_articles=[],
            stats=AcquisitionStats(news_date=NEWS_DATE),
        )
    )
    store.save_fact_bank(
        FactBank(
            news_date=NEWS_DATE,
            facts=[_fact()],
            alternates=[],
            rejections=[],
            stats=ExtractionStats(news_date=NEWS_DATE),
        )
    )
    return store


def _pipeline(tmp_path, llm: CountingLLM) -> CluePipeline:
    agent = ClueGenerationAgent(
        generator=ClueGenerator(llm), validator=ClueValidator(), verifier=SemanticVerifier(llm)
    )
    return CluePipeline(store=_seeded_store(tmp_path), agent=agent)


async def test_generate_clues_uses_cache_on_second_call(tmp_path):
    llm = CountingLLM()
    pipeline = _pipeline(tmp_path, llm)
    await pipeline.generate_clues(NEWS_DATE)
    calls_after_first = llm.calls
    await pipeline.generate_clues(NEWS_DATE)
    assert llm.calls == calls_after_first


async def test_generate_clues_refresh_bypasses_cache(tmp_path):
    llm = CountingLLM()
    pipeline = _pipeline(tmp_path, llm)
    await pipeline.generate_clues(NEWS_DATE)
    calls_after_first = llm.calls
    await pipeline.generate_clues(NEWS_DATE, refresh=True)
    assert llm.calls > calls_after_first


async def test_generate_clues_requires_fact_bank(tmp_path):
    store = NewsStore(tmp_path)
    agent = ClueGenerationAgent(
        generator=ClueGenerator(CountingLLM()),
        validator=ClueValidator(),
        verifier=SemanticVerifier(CountingLLM()),
    )
    pipeline = CluePipeline(store=store, agent=agent)
    with pytest.raises(RuntimeError, match="fact bank"):
        await pipeline.generate_clues(NEWS_DATE)


async def test_clue_pool_respects_held_out_eval_dates(tmp_path):
    store = NewsStore(tmp_path, held_out_eval_dates=["2099-01-01"])
    eval_date = date(2099, 1, 1)
    agent = ClueGenerationAgent(
        generator=ClueGenerator(CountingLLM()),
        validator=ClueValidator(),
        verifier=SemanticVerifier(CountingLLM()),
    )
    pipeline = CluePipeline(store=store, agent=agent)
    with pytest.raises(EvalDateAccessError):
        pipeline.store.load_candidate_pool(eval_date)


async def test_clue_pool_isolated_between_dates(tmp_path):
    llm = CountingLLM()
    pipeline = _pipeline(tmp_path, llm)
    await pipeline.generate_clues(NEWS_DATE)
    other_date = date(2024, 1, 2)
    assert pipeline.store.load_candidate_pool(other_date) is None
    assert pipeline.store.load_candidate_pool(NEWS_DATE) is not None
