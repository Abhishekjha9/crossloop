"""Pluggable scoring for choosing among structurally valid layouts.

`PuzzleScorer` is the extension point Phase 6 can implement against to fold
in learned, persona-specific solve probabilities -- without changing this
interface or anything upstream of it. `DefaultPuzzleScorer` only uses
signals already available after Phase 3 (editorial quality, topic/source
metadata) plus structural properties of the layout itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from crossloop.construction.grid import Grid, PlacedWord
from crossloop.schemas.clue import ClueCandidate
from crossloop.schemas.construction import LayoutScore

# Explainable, documented weights -- must sum to 1.0.
_WEIGHTS = {
    "topic_diversity": 0.15,
    "clue_quality": 0.30,
    "source_diversity": 0.15,
    "intersections": 0.20,
    "balance": 0.10,
    "compactness": 0.10,
}


class PuzzleScorer(ABC):
    """Contract for scoring one structurally valid 8-word layout."""

    @abstractmethod
    def score(
        self,
        placed: list[PlacedWord],
        clue_by_answer: dict[str, ClueCandidate],
        grid: Grid,
    ) -> LayoutScore:
        raise NotImplementedError


class DefaultPuzzleScorer(PuzzleScorer):
    """Topic/source diversity, editorial quality, intersections, across/down
    balance, and grid compactness -- no persona-specific signal.
    """

    def score(
        self,
        placed: list[PlacedWord],
        clue_by_answer: dict[str, ClueCandidate],
        grid: Grid,
    ) -> LayoutScore:
        clues = [clue_by_answer[w.answer] for w in placed]

        topics = {c.topic for c in clues}
        topic_diversity = min(1.0, len(topics) / 4)

        clue_quality = sum(c.quality.total for c in clues) / len(clues)

        sources = {c.source_article_id for c in clues}
        source_diversity = min(1.0, len(sources) / len(placed))

        intersections = min(1.0, grid.intersection_count(placed) / 10)

        across = sum(1 for w in placed if w.direction == "across")
        down = len(placed) - across
        balance = 1.0 - abs(across - down) / len(placed)

        rows = [w.row for w in placed] + [
            w.row + (len(w.answer) - 1 if w.direction == "down" else 0) for w in placed
        ]
        cols = [w.col for w in placed] + [
            w.col + (len(w.answer) - 1 if w.direction == "across" else 0) for w in placed
        ]
        bbox_area = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
        compactness = max(0.0, 1.0 - bbox_area / (grid.size * grid.size))

        components = {
            "topic_diversity": topic_diversity,
            "clue_quality": clue_quality,
            "source_diversity": source_diversity,
            "intersections": intersections,
            "balance": balance,
            "compactness": compactness,
        }
        total = sum(components[k] * _WEIGHTS[k] for k in _WEIGHTS)

        return LayoutScore(
            total=round(min(1.0, total), 3), **{k: round(v, 3) for k, v in components.items()}
        )
