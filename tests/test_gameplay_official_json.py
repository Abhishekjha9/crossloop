"""Confirms a *real* (mocked-LLM, not hand-fabricated) simulation run
produces an official-checker-compatible puzzle. Plays here are genuine
output of the simulation pipeline, not hand-written fixtures -- nothing is
fabricated to make the checker pass. The puzzle itself is built with the
real Phase 4 `PuzzleConstructor` (not a hand-rolled grid) so its
structure/numbering is independently known-valid.
"""

from datetime import date

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.player.crossword_player import CrosswordPlayerAgent
from crossloop.player.simulation import GameSimulationPipeline
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.storage.news_store import NewsStore
from crossloop.vendor.check_puzzle import check
from tests.test_crossword_player import ScriptedLLM, _reply

NEWS_DATE = date(2024, 1, 1)
_ANSWERS = [
    "TRAILER", "WICKET", "ALBUM", "BUDGET",
    "MEDAL", "MERGER", "ACTOR", "SINGER",
]  # fmt: skip
_TOPICS = ["sports", "entertainment", "current_affairs"]


def _article(aid: str, topic: str) -> NewsArticle:
    return NewsArticle(
        article_id=aid,
        title=f"Real headline for {aid}",
        url=f"https://example.com/{aid}",
        source_name="Example News",
        published_date=NEWS_DATE,
        topic=topic,
        body="x" * 500,
        full_text_available=True,
    )


def _candidate(answer: str, topic: str, aid: str) -> ClueCandidate:
    return ClueCandidate(
        candidate_id=f"c-{answer}",
        fact_id=f"f-{answer}",
        answer=answer,
        clue=f"A clue grounded in something about {topic}",
        topic=topic,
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


def _build_real_puzzle():
    articles = [_article(f"a{i}", _TOPICS[i % 3]) for i in range(len(_ANSWERS))]
    candidates = [_candidate(a, _TOPICS[i % 3], f"a{i}") for i, a in enumerate(_ANSWERS)]
    pool = CandidatePool(
        news_date=NEWS_DATE,
        candidates=candidates,
        rejections=[],
        stats=GenerationStats(news_date=NEWS_DATE),
    )
    acquisition = NewsAcquisitionResult(
        news_date=NEWS_DATE,
        articles=articles,
        skipped_articles=[],
        stats=AcquisitionStats(news_date=NEWS_DATE),
    )
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    assert result.puzzle is not None
    return result.puzzle, articles


async def test_real_simulation_output_passes_official_checker(tmp_path):
    puzzle, articles = _build_real_puzzle()
    store = NewsStore(tmp_path)
    replies = [_reply(w.id, w.answer) for w in puzzle.words] * 3
    player = CrosswordPlayerAgent(ScriptedLLM(replies))
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    simulation = await pipeline.simulate_all(puzzle, articles)
    final_puzzle = puzzle.model_copy(update={"plays": simulation.plays})

    errors = check(final_puzzle.to_official_dict())
    assert errors == []


async def test_official_dict_never_includes_telemetry_fields(tmp_path):
    puzzle, articles = _build_real_puzzle()
    store = NewsStore(tmp_path)
    replies = [_reply(w.id, w.answer) for w in puzzle.words] * 3
    player = CrosswordPlayerAgent(ScriptedLLM(replies))
    pipeline = GameSimulationPipeline(
        store=store, player=player, model_name="m", prompt_version="v1"
    )

    simulation = await pipeline.simulate_all(puzzle, articles)
    final_puzzle = puzzle.model_copy(update={"plays": simulation.plays})
    official = final_puzzle.to_official_dict()

    official_text = str(official)
    for forbidden in ("confidence", "latency", "tokens", "known_letters", "miss_streak"):
        assert forbidden not in official_text
