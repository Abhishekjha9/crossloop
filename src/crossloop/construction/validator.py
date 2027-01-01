"""Independent structural validation of a constructed layout.

Deliberately a separate code path from `crossloop.vendor.check_puzzle`
(which stays unmodified and is the official arbiter for submission) -- this
is Phase 4's own gate, run *before* a layout is ever returned as successful,
so a bug shared between "build" and "check" code can't silently pass.
"""

from __future__ import annotations

import re

from crossloop.construction.grid import GRID_SIZE, PlacedWord
from crossloop.construction.numbering import compute_numbering

_ANSWER_RE = re.compile(r"^[A-Z]{3,9}$")
_ROW_RE = re.compile(r"^[A-Z#]{9}$")
WORD_COUNT = 8


def validate_layout(grid_rows: list[str], placed: list[PlacedWord]) -> list[str]:
    """Return a list of error strings; empty means the layout is valid."""
    errors: list[str] = []

    if len(grid_rows) != GRID_SIZE or any(not _ROW_RE.fullmatch(row) for row in grid_rows):
        return [f"grid must be {GRID_SIZE} rows of {GRID_SIZE} chars, A-Z or #"]

    if len(placed) != WORD_COUNT:
        errors.append(f"need exactly {WORD_COUNT} words, got {len(placed)}")

    answers = {w.answer for w in placed}
    if len(answers) != len(placed):
        errors.append("duplicate answer among placed words")

    for w in placed:
        if not _ANSWER_RE.fullmatch(w.answer):
            errors.append(f"{w.answer}: must be 3-9 uppercase A-Z characters")
        if w.direction not in ("across", "down"):
            errors.append(f"{w.answer}: invalid direction {w.direction!r}")

    # No accidental runs: every run the grid actually contains must be
    # exactly one of our placed words, and every placed word must appear
    # as exactly one run -- a mismatch means an unintended letter run,
    # illegal adjacency, or an out-of-place word.
    runs = compute_numbering(grid_rows)
    expected = {(w.direction, w.row, w.col, w.answer) for w in placed}
    actual = set(runs.values())
    for item in actual - expected:
        errors.append(f"unintended letter run on grid: {item}")
    for item in expected - actual:
        errors.append(f"word not reflected on grid: {item}")

    # Connectivity: BFS over every open (non-'#') cell.
    cells = {(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE) if grid_rows[r][c] != "#"}
    if cells:
        seen: set[tuple[int, int]] = set()
        todo = [next(iter(cells))]
        while todo:
            r, c = todo.pop()
            if (r, c) in seen or (r, c) not in cells:
                continue
            seen.add((r, c))
            todo += [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        if seen != cells:
            errors.append("words are not all connected")

    return errors
