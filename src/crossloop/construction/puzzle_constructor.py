"""High-level constructor: CandidatePool + source articles -> ConstructionResult.

Never returns a puzzle that hasn't passed `validate_layout` -- a layout the
solver proposes is scored only after it independently re-validates clean.
"""

from __future__ import annotations

from datetime import date

from crossloop.construction.grid import Grid
from crossloop.construction.numbering import compute_numbering
from crossloop.construction.scoring import DefaultPuzzleScorer, PuzzleScorer
from crossloop.construction.solver import SearchConfig, solve
from crossloop.construction.validator import validate_layout
from crossloop.schemas.clue import CandidatePool, ClueCandidate
from crossloop.schemas.construction import (
    ConstructionFailure,
    ConstructionResult,
    ConstructionStats,
    LayoutScore,
)
from crossloop.schemas.learning import AdaptivePolicy
from crossloop.schemas.news import NewsAcquisitionResult
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource


def best_clue_by_answer(
    pool: CandidatePool, policy: AdaptivePolicy | None = None
) -> dict[str, ClueCandidate]:
    """Pick the clue variant for each unique answer.

    With no policy (or a neutral one), picks the highest-quality variant --
    identical to pre-Phase-6 behavior. With a non-neutral policy, defers to
    `select_clue_variant` so future puzzles can lean toward clearer/more
    accessible or more indirect/less-familiar variants based on how past
    rounds actually played -- never by changing wording, only by choosing
    among already-verified variants.
    """
    if policy is None:
        return {
            answer: max(variants, key=lambda c: c.quality.total)
            for answer, variants in pool.by_answer().items()
        }
    from crossloop.learning.policy import select_clue_variant

    return {
        answer: select_clue_variant(variants, policy)
        for answer, variants in pool.by_answer().items()
    }


class PuzzleConstructor:
    def __init__(
        self, scorer: PuzzleScorer | None = None, policy: AdaptivePolicy | None = None
    ) -> None:
        self.scorer = scorer or DefaultPuzzleScorer()
        self.policy = policy

    def construct(
        self,
        news_date: date,
        pool: CandidatePool,
        acquisition: NewsAcquisitionResult,
        puzzle_id: str,
        config: SearchConfig,
    ) -> ConstructionResult:
        articles_by_id = {a.article_id: a for a in acquisition.articles}
        clue_by_answer = {
            answer: candidate
            for answer, candidate in best_clue_by_answer(pool, self.policy).items()
            if candidate.source_article_id in articles_by_id
        }

        answers = {answer: len(answer) for answer in clue_by_answer}
        outcome = solve(answers, config)

        if not outcome.layouts:
            return ConstructionResult(
                news_date=news_date,
                failure=ConstructionFailure(
                    reason="no_valid_layout"
                    if len(answers) >= 8
                    else "insufficient_unique_answers",
                    message=(
                        f"could not find a connected 8-word layout from {len(answers)} "
                        "unique usable answers"
                        if len(answers) >= 8
                        else f"need at least 8 unique usable answers, pool has {len(answers)}"
                    ),
                    unique_answers_available=len(answers),
                    seeds_tried=outcome.seeds_tried,
                    iterations=outcome.iterations,
                    backtracks=outcome.backtracks,
                    deepest_progress=outcome.deepest_progress,
                ),
            )

        best_layout = None
        best_score: LayoutScore | None = None
        best_grid_rows: list[str] | None = None
        for layout in outcome.layouts:
            grid = Grid()
            for w in layout:
                grid.place(w.answer, w.row, w.col, w.direction)
            grid_rows = grid.to_rows()
            if validate_layout(grid_rows, layout):
                continue  # independently invalid; never candidate for success
            score = self.scorer.score(layout, clue_by_answer, grid)
            if best_score is None or score.total > best_score.total:
                best_layout, best_score, best_grid_rows = layout, score, grid_rows

        if best_layout is None or best_grid_rows is None or best_score is None:
            return ConstructionResult(
                news_date=news_date,
                failure=ConstructionFailure(
                    reason="all_layouts_failed_validation",
                    message="search produced layouts but none passed independent validation",
                    unique_answers_available=len(answers),
                    seeds_tried=outcome.seeds_tried,
                    iterations=outcome.iterations,
                    backtracks=outcome.backtracks,
                    deepest_progress=outcome.deepest_progress,
                ),
            )

        numbering = compute_numbering(best_grid_rows)
        id_by_placement = {v: k for k, v in numbering.items()}

        words: list[CrosswordWord] = []
        for w in best_layout:
            candidate = clue_by_answer[w.answer]
            article = articles_by_id[candidate.source_article_id]
            words.append(
                CrosswordWord(
                    id=id_by_placement[(w.direction, w.row, w.col, w.answer)],
                    direction=w.direction,
                    row=w.row,
                    col=w.col,
                    answer=w.answer,
                    clue=candidate.clue,
                    topic=candidate.topic,
                    source=NewsSource(
                        title=article.title,
                        url=str(article.url),
                        published_date=article.published_date,
                    ),
                    depth=candidate.depth,
                    style=candidate.style,
                    familiarity=candidate.familiarity,
                )
            )
        words.sort(key=lambda w: (int(w.id[:-1]), w.id[-1]))

        by_topic: dict[str, int] = {}
        across = down = 0
        for w in words:
            by_topic[w.topic] = by_topic.get(w.topic, 0) + 1
            across += w.direction == "across"
            down += w.direction == "down"

        final_grid = Grid()
        for w in best_layout:
            final_grid.place(w.answer, w.row, w.col, w.direction)

        puzzle = CrosswordPuzzle(
            puzzle_id=puzzle_id,
            news_date=news_date,
            grid=best_grid_rows,
            words=words,
            plays=[],
            internal_notes="draft: no gameplay yet, not submission-ready",
        )
        limitation = None
        if best_score.predicted_scores:
            off_target = {
                persona: round(score, 2)
                for persona, score in best_score.predicted_scores.items()
                if not (5.0 <= score <= 6.0)
            }
            if off_target:
                limitation = (
                    "best available layout's predicted scores fall outside the 5-6 target "
                    f"band for: {off_target}; candidate pool may need more variants at the "
                    "depth/style/familiarity the adaptive policy is currently favoring"
                )

        stats = ConstructionStats(
            news_date=news_date,
            seed=config.seed,
            unique_answers_available=len(answers),
            iterations=outcome.iterations,
            backtracks=outcome.backtracks,
            seeds_tried=outcome.seeds_tried,
            layouts_found=len(outcome.layouts),
            elapsed_seconds=outcome.elapsed_seconds,
            topic_distribution=by_topic,
            direction_counts={"across": across, "down": down},
            intersection_count=final_grid.intersection_count(best_layout),
            best_score=best_score,
            difficulty_limitation=limitation,
        )
        return ConstructionResult(news_date=news_date, puzzle=puzzle, stats=stats)
