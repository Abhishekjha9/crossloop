import json

from crossloop.construction.numbering import compute_numbering


def test_matches_official_sample_puzzle_exactly():
    data = json.loads(open("assets/sample_puzzle.json").read())
    runs = compute_numbering(data["grid"])
    expected = {w["id"]: (w["direction"], w["row"], w["col"], w["answer"]) for w in data["words"]}
    assert runs == expected


def test_shared_cell_gets_one_number_for_both_directions():
    grid = [
        "AB#######",
        "C########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    runs = compute_numbering(grid)
    assert runs["1A"] == ("across", 1, 1, "AB")
    assert runs["1D"] == ("down", 1, 1, "AC")


def test_single_isolated_letter_gets_no_number():
    grid = [
        "#A#######",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    assert compute_numbering(grid) == {}


def test_numbers_increment_left_to_right_top_to_bottom():
    grid = [
        "AB#######",
        "#########",
        "CD#######",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    runs = compute_numbering(grid)
    assert runs["1A"] == ("across", 1, 1, "AB")
    assert runs["2A"] == ("across", 3, 1, "CD")
