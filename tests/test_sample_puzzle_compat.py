"""CrosswordPuzzle must round-trip the official sample exactly."""

from crossloop.schemas.puzzle import CrosswordPuzzle
from crossloop.vendor.check_puzzle import check


def test_sample_puzzle_parses(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    assert puzzle.puzzle_id == "final-1"
    assert len(puzzle.words) == 8


def test_to_official_dict_matches_sample_exactly(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    assert puzzle.to_official_dict() == sample_puzzle_dict


def test_to_official_dict_passes_check_puzzle(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    assert check(puzzle.to_official_dict()) == []


def test_raw_sample_passes_check_puzzle(sample_puzzle_dict):
    assert check(sample_puzzle_dict) == []
