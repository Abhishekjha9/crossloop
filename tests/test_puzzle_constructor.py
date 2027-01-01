from datetime import date

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore
from crossloop.schemas.news import AcquisitionStats, NewsAcquisitionResult, NewsArticle
from crossloop.vendor.check_puzzle import check

NEWS_DATE = date(2024, 1, 1)

_ANSWERS = [
    "TRAILER", "WICKET", "ALBUM", "BUDGET",
    "MEDAL", "MERGER", "ACTOR", "SINGER",
    "CRICKET", "PLANET",
]  # fmt: skip
_TOPICS = ["sports", "entertainment", "current_affairs"]


def _article(aid: str, topic: str, title: str | None = None) -> NewsArticle:
    return NewsArticle(
        article_id=aid,
        title=title or f"Real headline for {aid}",
        url=f"https://example.com/{aid}",
        source_name="Example News",
        published_date=NEWS_DATE,
        topic=topic,
        body="x" * 500,
        full_text_available=True,
    )


def _candidate(answer: str, topic: str, aid: str, quality: float = 0.8) -> ClueCandidate:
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
            grounding=quality,
            clarity=quality,
            specificity=quality,
            relevance=quality,
            naturalness=quality,
            total=quality,
        ),  # fmt: skip
    )


def _pool_and_acquisition(extra_candidates: list[ClueCandidate] | None = None):
    articles = [_article(f"a{i}", _TOPICS[i % 3]) for i in range(len(_ANSWERS))]
    candidates = [_candidate(a, _TOPICS[i % 3], f"a{i}") for i, a in enumerate(_ANSWERS)]
    candidates.extend(extra_candidates or [])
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
    return pool, acquisition


def test_construct_succeeds_and_has_no_failure():
    pool, acquisition = _pool_and_acquisition()
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    assert result.failure is None
    assert result.puzzle is not None
    assert len(result.puzzle.words) == 8


def test_source_and_topic_preserved_from_candidate():
    pool, acquisition = _pool_and_acquisition()
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    articles_by_id = {a.article_id: a for a in acquisition.articles}
    clues_by_answer = {c.answer: c for c in pool.candidates}
    for w in result.puzzle.words:
        candidate = clues_by_answer[w.answer]
        article = articles_by_id[candidate.source_article_id]
        assert w.clue == candidate.clue
        assert w.topic == candidate.topic
        assert w.source.title == article.title
        assert str(w.source.url) == str(article.url)
        assert w.source.published_date == NEWS_DATE == article.published_date


def test_puzzle_is_9x9_with_8_unique_answers():
    pool, acquisition = _pool_and_acquisition()
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    puzzle = result.puzzle
    assert len(puzzle.grid) == 9
    assert all(len(row) == 9 for row in puzzle.grid)
    assert len({w.answer for w in puzzle.words}) == 8


def test_duplicate_answer_variants_collapse_to_one_placement():
    # Two candidates sharing the same answer (different clue variants) must
    # not become two separate placed words -- best quality wins, the rest
    # are just unused alternates.
    extra = [_candidate("TRAILER", "entertainment", "a0", quality=0.3)]  # weaker duplicate
    pool, acquisition = _pool_and_acquisition(extra_candidates=extra)
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    trailer_words = [w for w in result.puzzle.words if w.answer == "TRAILER"]
    assert len(trailer_words) == 1


def test_draft_puzzle_is_not_submission_ready_without_plays():
    pool, acquisition = _pool_and_acquisition()
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    assert result.puzzle.plays == []
    errors = check(result.puzzle.to_official_dict())
    assert any("need one play per persona" in e for e in errors)


def test_draft_puzzle_passes_official_checker_with_synthetic_test_only_plays():
    """Synthetic, test-only gameplay -- generated puzzle files never include
    fabricated plays; this only proves our grid/numbering/source structure
    is official-checker-compatible once real plays exist.
    """
    pool, acquisition = _pool_and_acquisition()
    result = PuzzleConstructor().construct(
        NEWS_DATE, pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    official = result.puzzle.to_official_dict()
    official["plays"] = [
        {
            "persona": persona,
            "attempts": [{"word": w["id"], "guess": w["answer"]} for w in official["words"]],
            "gave_up": False,
            "words_solved": len(official["words"]),
        }
        for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan")
    ]
    assert check(official) == []


def test_insufficient_unique_answers_fails_honestly():
    pool, acquisition = _pool_and_acquisition()
    small_pool = CandidatePool(
        news_date=NEWS_DATE,
        candidates=pool.candidates[:5],
        rejections=[],
        stats=GenerationStats(news_date=NEWS_DATE),
    )
    result = PuzzleConstructor().construct(
        NEWS_DATE, small_pool, acquisition, "final-1", SearchConfig(seed=1, max_layouts=3)
    )
    assert result.puzzle is None
    assert result.failure is not None
    assert result.failure.reason == "insufficient_unique_answers"
    assert result.failure.unique_answers_available == 5
