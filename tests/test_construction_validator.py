from crossloop.construction.grid import Grid, PlacedWord
from crossloop.construction.validator import validate_layout


def _valid_layout() -> tuple[list[str], list[PlacedWord]]:
    placed = [
        PlacedWord("TRAILER", 1, 1, "down"),
        PlacedWord("WICKET", 1, 7, "down"),
        PlacedWord("ALBUM", 3, 1, "across"),
        PlacedWord("BUDGET", 3, 3, "down"),
        PlacedWord("MEDAL", 3, 5, "down"),
        PlacedWord("MERGER", 4, 9, "down"),
        PlacedWord("ACTOR", 6, 5, "across"),
        PlacedWord("SINGER", 9, 4, "across"),
    ]
    g = Grid()
    for w in placed:
        assert g.can_place(w.answer, w.row, w.col, w.direction)
        g.place(w.answer, w.row, w.col, w.direction)
    return g.to_rows(), placed


def test_valid_layout_has_no_errors():
    rows, placed = _valid_layout()
    assert validate_layout(rows, placed) == []


def test_rejects_wrong_word_count():
    rows, placed = _valid_layout()
    assert any("exactly 8" in e for e in validate_layout(rows, placed[:7]))


def test_rejects_duplicate_answer():
    rows, placed = _valid_layout()
    dup = list(placed)
    dup[1] = PlacedWord(placed[0].answer, placed[1].row, placed[1].col, placed[1].direction)
    assert any("duplicate answer" in e for e in validate_layout(rows, dup))


def test_rejects_unintended_letter_run():
    # Build a grid with an accidental extra run the `placed` list doesn't declare.
    g = Grid()
    g.place("CAT", 1, 1, "across")
    g.place("DOG", 3, 1, "across")  # far enough apart, no accidental adjacency
    rows = g.to_rows()
    placed = [PlacedWord("CAT", 1, 1, "across")]  # DOG exists on the grid but isn't declared
    errors = validate_layout(rows, placed)
    assert any("unintended letter run" in e or "word not reflected" in e for e in errors)


def test_rejects_disconnected_layout():
    g = Grid()
    g.place("CAT", 1, 1, "across")
    g.place("DOG", 9, 1, "across")  # far away, not touching CAT at all
    rows = g.to_rows()
    placed = [PlacedWord("CAT", 1, 1, "across"), PlacedWord("DOG", 9, 1, "across")]
    errors = validate_layout(rows, placed)
    assert any("not all connected" in e for e in errors)


def test_rejects_malformed_grid_shape():
    bad_rows = ["A" * 9] * 8  # only 8 rows, not 9
    assert validate_layout(bad_rows, []) != []


def test_rejects_invalid_answer_characters():
    rows, placed = _valid_layout()
    bad = list(placed)
    bad[0] = PlacedWord("tr@iler", bad[0].row, bad[0].col, bad[0].direction)
    errors = validate_layout(rows, bad)
    assert any("uppercase A-Z" in e for e in errors)
