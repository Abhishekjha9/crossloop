"""Standard crossword numbering, computed independently of
`crossloop.vendor.check_puzzle` (separate code path, same convention: a
cell gets one number if it starts an across and/or down entry; that number
is shared by both directions at that cell).
"""

from __future__ import annotations

from crossloop.construction.grid import GRID_SIZE


def compute_numbering(
    grid_rows: list[str], size: int = GRID_SIZE
) -> dict[str, tuple[str, int, int, str]]:
    """Return {id: (direction, row, col, word)}, 1-indexed row/col.

    `id` looks like "1A" / "12D", matching the official puzzle format.
    """

    def at(r: int, c: int) -> str:
        if 0 <= r < size and 0 <= c < size:
            return grid_rows[r][c]
        return "#"

    runs: dict[str, tuple[str, int, int, str]] = {}
    n = 0
    for r in range(size):
        for c in range(size):
            if at(r, c) == "#":
                continue
            starts = []
            for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    word = ""
                    y, x = r, c
                    while at(y, x) != "#":
                        word += at(y, x)
                        y, x = y + dr, x + dc
                    starts.append((direction, word))
            if starts:
                n += 1
                for direction, word in starts:
                    runs[f"{n}{direction[0].upper()}"] = (direction, r + 1, c + 1, word)
    return runs
