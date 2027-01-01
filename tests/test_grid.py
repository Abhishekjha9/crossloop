from crossloop.construction.grid import Grid


def test_first_word_places_freely():
    g = Grid()
    assert g.can_place("CRICKET", 1, 1, "across")
    g.place("CRICKET", 1, 1, "across")
    assert g.letters[(1, 1)] == "C"
    assert g.letters[(1, 7)] == "T"


def test_valid_intersection_matching_letter():
    g = Grid()
    g.place("CRICKET", 1, 1, "across")  # row1: C R I C K E T at cols 1-7
    # down word starting at row1,col3 = "I..." matches the I at (1,3)
    assert g.can_place("IGLOO", 1, 3, "down")


def test_invalid_intersection_letter_mismatch():
    g = Grid()
    g.place("CRICKET", 1, 1, "across")
    # (1,3) holds 'I'; placing a down word with a different letter there must fail
    assert not g.can_place("ABCDE", 1, 3, "down")


def test_rejects_out_of_bounds_placement():
    g = Grid()
    assert not g.can_place("CRICKET", 1, 5, "across")  # would run past column 9
    assert not g.can_place("CRICKET", 5, 1, "down")  # would run past row 9
    assert not g.can_place("CRICKET", 0, 1, "across")  # row 0 is out of 1-indexed bounds


def test_rejects_run_extension_adjacent_to_existing_word():
    g = Grid()
    g.place("CAT", 1, 1, "across")  # occupies cols 1-3
    # DOG at col 4 would sit immediately after CAT's last letter (col 3),
    # merging into one unintended 6-letter run instead of two 3-letter words
    assert not g.can_place("DOG", 1, 4, "across")
    # leaving a gap (col 5) is fine -- no accidental merge
    assert g.can_place("DOG", 1, 5, "across")


def test_rejects_illegal_parallel_adjacency():
    g = Grid()
    g.place("CRICKET", 1, 1, "across")
    # an across word directly below, overlapping columns, with no
    # intersection would create accidental vertical runs
    assert not g.can_place("WICKET", 2, 1, "across")


def test_allows_non_adjacent_parallel_word():
    g = Grid()
    g.place("CRICKET", 1, 1, "across")
    # far enough away (row 3) that no accidental adjacency occurs
    assert g.can_place("WICKET", 3, 1, "across")


def test_duplicate_placement_of_same_word_is_rejected_by_caller_not_grid():
    # Grid itself doesn't track "used answers" -- that's the solver's job --
    # but placing the identical word at the identical position twice should
    # be harmless (every cell already matches).
    g = Grid()
    g.place("CRICKET", 1, 1, "across")
    assert g.can_place("CRICKET", 1, 1, "across")


def test_unplace_restores_only_newly_added_cells():
    g = Grid()
    g.place("CRICKET", 1, 1, "across")
    new_cells = g.place("IGLOO", 1, 3, "down")
    assert (1, 3) not in new_cells  # shared intersection cell, not "new" to IGLOO
    g.unplace(new_cells)
    assert (1, 3) in g.letters  # still there, owned by CRICKET
    assert (2, 3) not in g.letters  # IGLOO's own cell is gone


def test_to_rows_produces_9x9_with_hash_blocks():
    g = Grid()
    g.place("CAT", 1, 1, "across")
    rows = g.to_rows()
    assert len(rows) == 9
    assert all(len(r) == 9 for r in rows)
    assert rows[0] == "CAT######"
    assert rows[1] == "#" * 9
