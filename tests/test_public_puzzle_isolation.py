"""The public puzzle view must never leak answers, letters, or titles."""

import json

from crossloop.schemas.puzzle import CrosswordPuzzle, PublicPuzzle


def test_public_puzzle_has_no_answers(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    public = PublicPuzzle.from_puzzle(puzzle)

    public_json = public.model_dump_json()
    for word in puzzle.words:
        assert word.answer not in public_json
        assert word.source.title not in public_json


def test_public_puzzle_grid_has_no_letters(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    public = PublicPuzzle.from_puzzle(puzzle)

    for row in public.grid_shape:
        assert set(row) <= {"_", "#"}


def test_public_puzzle_clues_carry_length_not_answer(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    public = PublicPuzzle.from_puzzle(puzzle)

    words_by_id = {w.id: w for w in puzzle.words}
    for clue in public.clues:
        assert clue.length == len(words_by_id[clue.id].answer)
        assert not hasattr(clue, "answer")


def test_public_puzzle_model_dump_excludes_answer_key(sample_puzzle_dict):
    puzzle = CrosswordPuzzle.model_validate(sample_puzzle_dict)
    public = PublicPuzzle.from_puzzle(puzzle)
    dumped = json.loads(public.model_dump_json())
    assert "answer" not in json.dumps(dumped)
