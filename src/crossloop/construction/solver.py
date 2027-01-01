"""Deterministic, seeded backtracking search for a connected 8-word layout.

Strategy: incrementally grow one partial layout (rather than pre-selecting
which 8 of N answers to use, which is combinatorially much larger). At each
step, every not-yet-used answer is checked for valid placements against the
current grid; the most-placeable answer is tried first (robustness
heuristic -- empirically far fewer backtracks than trying the most
*constrained* word first, which tends to commit to fragile partial layouts
early), ties broken by a seeded shuffle. On a dead end, the most recent word
is undone and the next alternative tried -- classic backtracking. A full
layout (8 words) is recorded and search continues (bounded) to collect a
handful of alternatives for `PuzzleScorer` to pick among.

Each restart gets its *own* iteration/backtrack budget: a single
pathological seed must not be able to starve every other seed of a chance
to succeed (`SearchOutcome.iterations`/`.backtracks` still report the sum
across all attempts, for honest diagnostics).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from crossloop.construction.grid import GRID_SIZE, Direction, Grid, PlacedWord

WORD_COUNT = 8


@dataclass
class SearchConfig:
    seed: int = 42
    max_iterations: int = 5_000
    max_backtracks: int = 5_000
    max_restarts: int = 10
    max_layouts: int = 5


@dataclass
class SearchOutcome:
    layouts: list[list[PlacedWord]] = field(default_factory=list)
    iterations: int = 0
    backtracks: int = 0
    seeds_tried: int = 0
    deepest_progress: int = 0
    elapsed_seconds: float = 0.0


def _placement_options(grid: Grid, answer: str, *, first: bool) -> list[tuple[int, int, Direction]]:
    if first:
        row = (GRID_SIZE + 1) // 2
        col = (GRID_SIZE - len(answer)) // 2 + 1
        return [(row, col, "across")] if grid.can_place(answer, row, col, "across") else []

    seen: set[tuple[int, int, Direction]] = set()
    options: list[tuple[int, int, Direction]] = []
    for (r, c), letter in grid.letters.items():
        for i, ch in enumerate(answer):
            if ch != letter:
                continue
            across = (r, c - i, "across")
            down = (r - i, c, "down")
            for option in (across, down):
                row, col, direction = option
                if option not in seen and grid.can_place(answer, row, col, direction):
                    seen.add(option)
                    options.append(option)
    return options


def _search_once(
    names: list[str],
    rng: random.Random,
    max_iterations: int,
    max_backtracks: int,
    max_layouts: int,
) -> tuple[list[list[PlacedWord]], int, int, int, bool]:
    """One restart attempt. Returns (layouts, iterations, backtracks,
    deepest_progress, budget_exceeded).
    """
    grid = Grid()
    placed: list[PlacedWord] = []
    used: set[str] = set()
    layouts: list[list[PlacedWord]] = []
    counters = {"iterations": 0, "backtracks": 0, "deepest": 0}
    budget_exceeded = False

    def backtrack() -> bool:
        nonlocal budget_exceeded
        counters["iterations"] += 1
        if counters["iterations"] > max_iterations or counters["backtracks"] > max_backtracks:
            budget_exceeded = True
            return True
        counters["deepest"] = max(counters["deepest"], len(placed))

        if len(placed) == WORD_COUNT:
            layouts.append(list(placed))
            return len(layouts) >= max_layouts

        candidates: list[tuple[str, list[tuple[int, int, Direction]]]] = []
        for name in names:
            if name in used:
                continue
            options = _placement_options(grid, name, first=not placed)
            if options:
                candidates.append((name, options))
        if not candidates:
            return False

        rng.shuffle(candidates)
        candidates.sort(key=lambda nc: -len(nc[1]))  # most-placeable first

        for name, options in candidates:
            rng.shuffle(options)
            for row, col, direction in options:
                new_cells = grid.place(name, row, col, direction)
                placed.append(PlacedWord(name, row, col, direction))
                used.add(name)

                if backtrack():
                    return True

                placed.pop()
                used.discard(name)
                grid.unplace(new_cells)
                counters["backtracks"] += 1
                if budget_exceeded:
                    return True
        return False

    backtrack()
    return (
        layouts,
        counters["iterations"],
        counters["backtracks"],
        counters["deepest"],
        budget_exceeded,
    )


def solve(answers: dict[str, int], config: SearchConfig) -> SearchOutcome:
    """`answers`: {answer: length}. Finds up to `max_layouts` connected,
    8-word placements, trying up to `max_restarts` seeds if stuck. Each
    restart gets its own budget, so one hard seed can't block the rest.
    """
    start = time.monotonic()
    outcome = SearchOutcome()
    if len(answers) < WORD_COUNT:
        outcome.elapsed_seconds = time.monotonic() - start
        return outcome

    names = list(answers.keys())

    for attempt in range(config.max_restarts):
        outcome.seeds_tried += 1
        rng = random.Random(config.seed + attempt)

        layouts, iterations, backtracks, deepest, _ = _search_once(
            names, rng, config.max_iterations, config.max_backtracks, config.max_layouts
        )
        outcome.iterations += iterations
        outcome.backtracks += backtracks
        outcome.deepest_progress = max(outcome.deepest_progress, deepest)
        outcome.layouts.extend(layouts)

        if len(outcome.layouts) >= config.max_layouts:
            break

    outcome.elapsed_seconds = time.monotonic() - start
    return outcome
