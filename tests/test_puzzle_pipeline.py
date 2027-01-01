from datetime import date

import pytest

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.puzzle_pipeline import PuzzlePipeline
from crossloop.construction.solver import SearchConfig
from crossloop.creator.puzzle_agent import NewsCreatorAgent
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.storage.news_store import EvalDateAccessError, NewsStore

NEWS_DATE = date(2024, 1, 1)
_ANSWERS = [
    "TRAILER", "WICKET", "ALBUM", "BUDGET",
    "MEDAL", "MERGER", "ACTOR", "SINGER",
    "CRICKET", "PLANET",
]  # fmt: skip


def _article(aid: str) -> NewsArticle:
    return NewsArticle(
        article_id=aid,
        title=f"Headline {aid}",
        url=f"https://example.com/{aid}",
        source_name="Example",
        published_date=NEWS_DATE,
        topic="sports",
        body="x" * 500,
        full_text_available=True,
    )


def _candidate(answer: str, aid: str) -> ClueCandidate:
    return ClueCandidate(
        candidate_id=f"c-{answer}",
        fact_id=f"f-{answer}",
        answer=answer,
        clue="A clue grounded in something notable",
        topic="sports",
        depth="article",
        style="direct",
        answer_type="concept",
        familiarity=0.5,
        answer_length=len(answer),
        source_article_id=aid,
        evidence="x",
        quality=QualityScore(
            grounding=0.8, clarity=0.8, specificity=0.8, relevance=0.8, naturalness=0.8, total=0.8
        ),
    )


def _seed_store(store: NewsStore) -> None:
    articles = [_article(f"a{i}") for i in range(len(_ANSWERS))]
    candidates = [_candidate(a, f"a{i}") for i, a in enumerate(_ANSWERS)]
    store.save_acquisition(
        NewsAcquisitionResult(
            news_date=NEWS_DATE,
            articles=articles,
            skipped_articles=[],
            stats=AcquisitionStats(news_date=NEWS_DATE),
        )
    )
    store.save_candidate_pool(
        CandidatePool(
            news_date=NEWS_DATE,
            candidates=candidates,
            rejections=[],
            stats=GenerationStats(news_date=NEWS_DATE),
        )
    )


def _pipeline(tmp_path, **eval_kwargs) -> PuzzlePipeline:
    store = NewsStore(tmp_path, **eval_kwargs)
    _seed_store(store)
    agent = NewsCreatorAgent(
        constructor=PuzzleConstructor(), search_config=SearchConfig(seed=1, max_layouts=2)
    )
    return PuzzlePipeline(store=store, agent=agent)


def test_generate_puzzle_succeeds(tmp_path):
    pipeline = _pipeline(tmp_path)
    result = pipeline.generate_puzzle(NEWS_DATE)
    assert result.failure is None
    assert result.puzzle is not None


def test_generate_puzzle_caches_on_second_call(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path)
    pipeline.generate_puzzle(NEWS_DATE)

    calls = []
    original = pipeline.agent.constructor.construct

    def counting_construct(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline.agent.constructor, "construct", counting_construct)
    pipeline.generate_puzzle(NEWS_DATE)
    assert calls == []  # second call served from cache, constructor never invoked


def test_generate_puzzle_refresh_bypasses_cache(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path)
    pipeline.generate_puzzle(NEWS_DATE)

    calls = []
    original = pipeline.agent.constructor.construct

    def counting_construct(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline.agent.constructor, "construct", counting_construct)
    pipeline.generate_puzzle(NEWS_DATE, refresh=True)
    assert len(calls) == 1


def test_generate_puzzle_requires_candidate_pool(tmp_path):
    store = NewsStore(tmp_path)
    agent = NewsCreatorAgent(constructor=PuzzleConstructor(), search_config=SearchConfig(seed=1))
    pipeline = PuzzlePipeline(store=store, agent=agent)
    with pytest.raises(RuntimeError, match="clue pool"):
        pipeline.generate_puzzle(NEWS_DATE)


def test_puzzle_draft_respects_held_out_eval_dates(tmp_path):
    eval_date = date(2099, 1, 1)
    store = NewsStore(tmp_path, held_out_eval_dates=["2099-01-01"])
    with pytest.raises(EvalDateAccessError):
        store.load_puzzle_draft(eval_date)


def test_puzzle_draft_isolated_between_dates(tmp_path):
    pipeline = _pipeline(tmp_path)
    pipeline.generate_puzzle(NEWS_DATE)
    other_date = date(2024, 1, 2)
    assert pipeline.store.load_puzzle_draft(other_date) is None
    assert pipeline.store.load_puzzle_draft(NEWS_DATE) is not None
