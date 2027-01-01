"""Learned puzzle scoring: wraps any `PuzzleScorer` and blends in a
difficulty-fit term from the learned `DifficultyModel`.

Creator-side predictions only: this never plays a candidate layout against
the player/LLM to see how it scores. It only uses clue metadata
(topic/depth/style/familiarity, all already decided before placement) plus
grid-derived intersection counts, exactly the signals `PuzzleConstructor`
already has in hand while choosing among structurally valid layouts.
"""

from __future__ import annotations

from crossloop.construction.grid import Grid, PlacedWord, cells_of
from crossloop.construction.scoring import PuzzleScorer
from crossloop.learning.bayesian_model import DifficultyModel, WordFeatures
from crossloop.schemas.clue import ClueCandidate
from crossloop.schemas.construction import LayoutScore
from crossloop.schemas.learning import TARGET_SOLVED_RANGE
from crossloop.schemas.persona import PERSONAS

_DIFFICULTY_WEIGHT = 0.25
_MID_TARGET = sum(TARGET_SOLVED_RANGE) / 2


def _per_word_intersections(placed: list[PlacedWord]) -> dict[str, int]:
    cell_sets = {w.answer: set(cells_of(w.answer, w.row, w.col, w.direction)) for w in placed}
    counts: dict[str, int] = {}
    for answer, cells in cell_sets.items():
        counts[answer] = sum(
            len(cells & other)
            for other_answer, other in cell_sets.items()
            if other_answer != answer
        )
    return counts


def predict_persona_scores(
    model: DifficultyModel,
    placed: list[PlacedWord],
    clue_by_answer: dict[str, ClueCandidate],
) -> dict[str, float]:
    intersections = _per_word_intersections(placed)
    words = [
        WordFeatures(
            word_id=w.answer,
            topic=clue_by_answer[w.answer].topic,
            depth=clue_by_answer[w.answer].depth,
            style=clue_by_answer[w.answer].style,
            familiarity=clue_by_answer[w.answer].familiarity,
            answer_length=len(w.answer),
            intersections=intersections.get(w.answer, 0),
        )
        for w in placed
    ]
    return {
        persona: model.expected_solved(persona, config.full_article_topics, words)
        for persona, config in PERSONAS.items()
    }


class LearnedPuzzleScorer(PuzzleScorer):
    """Decorator: base editorial score blended with predicted difficulty fit."""

    def __init__(self, base: PuzzleScorer, model: DifficultyModel) -> None:
        self.base = base
        self.model = model

    def score(
        self,
        placed: list[PlacedWord],
        clue_by_answer: dict[str, ClueCandidate],
        grid: Grid,
    ) -> LayoutScore:
        base_score = self.base.score(placed, clue_by_answer, grid)
        predicted = predict_persona_scores(self.model, placed, clue_by_answer)

        loss = sum((v - _MID_TARGET) ** 2 for v in predicted.values())
        max_loss = len(predicted) * (_MID_TARGET**2)
        difficulty_fit = 1.0 - min(1.0, loss / max_loss) if max_loss > 0 else 1.0

        blended_total = (1 - _DIFFICULTY_WEIGHT) * base_score.total + (
            _DIFFICULTY_WEIGHT * difficulty_fit
        )
        return base_score.model_copy(
            update={
                "total": round(min(1.0, blended_total), 3),
                "difficulty_fit": round(difficulty_fit, 3),
                "predicted_scores": {k: round(v, 3) for k, v in predicted.items()},
            }
        )
