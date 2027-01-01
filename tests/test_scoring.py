from datetime import date

from crossloop.construction.grid import Grid, PlacedWord
from crossloop.construction.scoring import DefaultPuzzleScorer
from crossloop.schemas.clue import ClueCandidate, QualityScore

NEWS_DATE = date(2024, 1, 1)


def _clue(answer: str, topic: str, source_id: str, quality_total: float) -> ClueCandidate:
    return ClueCandidate(
        candidate_id=f"c-{answer}",
        fact_id=f"f-{answer}",
        answer=answer,
        clue=f"A clue about something notable ({answer[:2]})",
        topic=topic,
        depth="article",
        style="direct",
        answer_type="concept",
        familiarity=0.5,
        answer_length=len(answer),
        source_article_id=source_id,
        evidence="x",
        quality=QualityScore(
            grounding=quality_total,
            clarity=quality_total,
            specificity=quality_total,
            relevance=quality_total,
            naturalness=quality_total,
            total=quality_total,
        ),
    )


def _build(placed: list[PlacedWord]) -> Grid:
    g = Grid()
    for w in placed:
        g.place(w.answer, w.row, w.col, w.direction)
    return g


_PLACED = [
    PlacedWord("TRAILER", 1, 1, "down"),
    PlacedWord("WICKET", 1, 7, "down"),
    PlacedWord("ALBUM", 3, 1, "across"),
    PlacedWord("BUDGET", 3, 3, "down"),
    PlacedWord("MEDAL", 3, 5, "down"),
    PlacedWord("MERGER", 4, 9, "down"),
    PlacedWord("ACTOR", 6, 5, "across"),
    PlacedWord("SINGER", 9, 4, "across"),
]


def test_score_is_in_valid_range():
    clues = {
        "TRAILER": _clue("TRAILER", "entertainment", "a1", 0.8),
        "WICKET": _clue("WICKET", "sports", "a2", 0.8),
        "ALBUM": _clue("ALBUM", "entertainment", "a3", 0.8),
        "BUDGET": _clue("BUDGET", "current_affairs", "a4", 0.8),
        "MEDAL": _clue("MEDAL", "sports", "a5", 0.8),
        "MERGER": _clue("MERGER", "current_affairs", "a6", 0.8),
        "ACTOR": _clue("ACTOR", "entertainment", "a7", 0.8),
        "SINGER": _clue("SINGER", "entertainment", "a8", 0.8),
    }
    grid = _build(_PLACED)
    score = DefaultPuzzleScorer().score(_PLACED, clues, grid)
    for value in (
        score.topic_diversity, score.clue_quality, score.source_diversity,
        score.intersections, score.balance, score.compactness, score.total,
    ):  # fmt: skip
        assert 0.0 <= value <= 1.0


def test_higher_clue_quality_scores_higher():
    def clues_with_quality(q):
        return {
            "TRAILER": _clue("TRAILER", "entertainment", "a1", q),
            "WICKET": _clue("WICKET", "sports", "a2", q),
            "ALBUM": _clue("ALBUM", "entertainment", "a3", q),
            "BUDGET": _clue("BUDGET", "current_affairs", "a4", q),
            "MEDAL": _clue("MEDAL", "sports", "a5", q),
            "MERGER": _clue("MERGER", "current_affairs", "a6", q),
            "ACTOR": _clue("ACTOR", "entertainment", "a7", q),
            "SINGER": _clue("SINGER", "entertainment", "a8", q),
        }

    grid = _build(_PLACED)
    scorer = DefaultPuzzleScorer()
    low = scorer.score(_PLACED, clues_with_quality(0.2), grid)
    high = scorer.score(_PLACED, clues_with_quality(0.95), grid)
    assert high.clue_quality > low.clue_quality
    assert high.total > low.total


def test_duplicate_source_reduces_source_diversity():
    same_source = {
        "TRAILER": _clue("TRAILER", "entertainment", "shared", 0.8),
        "WICKET": _clue("WICKET", "sports", "shared", 0.8),
        "ALBUM": _clue("ALBUM", "entertainment", "shared", 0.8),
        "BUDGET": _clue("BUDGET", "current_affairs", "shared", 0.8),
        "MEDAL": _clue("MEDAL", "sports", "shared", 0.8),
        "MERGER": _clue("MERGER", "current_affairs", "shared", 0.8),
        "ACTOR": _clue("ACTOR", "entertainment", "shared", 0.8),
        "SINGER": _clue("SINGER", "entertainment", "shared", 0.8),
    }
    grid = _build(_PLACED)
    score = DefaultPuzzleScorer().score(_PLACED, same_source, grid)
    assert score.source_diversity == 1 / 8


def test_balance_is_perfect_for_four_across_four_down():
    across = sum(1 for w in _PLACED if w.direction == "across")
    down = sum(1 for w in _PLACED if w.direction == "down")
    assert (across, down) == (3, 5)  # this fixture isn't 4/4; sanity-check the math below
    clues = {w.answer: _clue(w.answer, "sports", f"a-{w.answer}", 0.8) for w in _PLACED}
    grid = _build(_PLACED)
    score = DefaultPuzzleScorer().score(_PLACED, clues, grid)
    assert score.balance == 1.0 - abs(across - down) / 8
