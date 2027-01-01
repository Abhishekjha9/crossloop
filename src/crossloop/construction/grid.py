"""Grid state and placement legality, 1-indexed to match `CrosswordWord`.

A word may only touch existing letters at genuine intersections (matching
letter, perpendicular word crossing through that cell) -- any other
adjacency is rejected so the final grid never contains an accidental letter
run that isn't one of the 8 declared words.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

GRID_SIZE = 9
Direction = Literal["across", "down"]

_DELTA: dict[Direction, tuple[int, int]] = {"across": (0, 1), "down": (1, 0)}


class PlacedWord(NamedTuple):
    answer: str
    row: int  # 1-indexed
    col: int  # 1-indexed
    direction: Direction


def cells_of(answer: str, row: int, col: int, direction: Direction) -> list[tuple[int, int]]:
    """1-indexed (row, col) for every letter of a word placed at (row, col)."""
    dr, dc = _DELTA[direction]
    return [(row + i * dr, col + i * dc) for i in range(len(answer))]


def in_bounds(row: int, col: int, size: int = GRID_SIZE) -> bool:
    return 1 <= row <= size and 1 <= col <= size


class Grid:
    """Mutable 1-indexed letter grid with incremental place/unplace."""

    def __init__(self, size: int = GRID_SIZE) -> None:
        self.size = size
        self.letters: dict[tuple[int, int], str] = {}

    def can_place(self, answer: str, row: int, col: int, direction: Direction) -> bool:
        dr, dc = _DELTA[direction]
        cells = cells_of(answer, row, col, direction)

        # Every cell must be in bounds.
        if any(not in_bounds(r, c, self.size) for r, c in cells):
            return False

        # No run extension: the cell immediately before/after must be
        # out of bounds or empty, never a letter.
        before = (row - dr, col - dc)
        after = (row + len(answer) * dr, col + len(answer) * dc)
        for r, c in (before, after):
            if in_bounds(r, c, self.size) and (r, c) in self.letters:
                return False

        for i, (r, c) in enumerate(cells):
            letter = answer[i]
            existing = self.letters.get((r, c))
            if existing is not None:
                if existing != letter:
                    return False
                # Legitimate intersection; no perpendicular-adjacency check
                # needed here since this cell already belongs to a crossing word.
                continue
            # Empty cell: must not be adjacent (perpendicular to this word's
            # direction) to any other letter, or we'd create an accidental run.
            if direction == "across":
                neighbors = [(r - 1, c), (r + 1, c)]
            else:
                neighbors = [(r, c - 1), (r, c + 1)]
            if any((nr, nc) in self.letters for nr, nc in neighbors):
                return False

        return True

    def place(self, answer: str, row: int, col: int, direction: Direction) -> list[tuple[int, int]]:
        """Place (assumes `can_place` already passed). Returns newly-written
        cells, i.e. the ones to erase on `unplace` (intersection cells that
        already held this letter are left alone -- they belong to another
        word too).
        """
        new_cells: list[tuple[int, int]] = []
        for i, (r, c) in enumerate(cells_of(answer, row, col, direction)):
            if (r, c) not in self.letters:
                self.letters[(r, c)] = answer[i]
                new_cells.append((r, c))
        return new_cells

    def unplace(self, new_cells: list[tuple[int, int]]) -> None:
        for cell in new_cells:
            del self.letters[cell]

    def intersection_count(self, placed: list[PlacedWord]) -> int:
        """Count crossing pairs, i.e. cells shared by >=2 of `placed`."""
        owners: dict[tuple[int, int], int] = {}
        for word in placed:
            for cell in cells_of(word.answer, word.row, word.col, word.direction):
                owners[cell] = owners.get(cell, 0) + 1
        return sum(1 for count in owners.values() if count > 1)

    def to_rows(self) -> list[str]:
        """Render as 9 strings, '#' for every cell without a letter."""
        rows = []
        for r in range(1, self.size + 1):
            rows.append("".join(self.letters.get((r, c), "#") for c in range(1, self.size + 1)))
        return rows
