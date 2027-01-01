"""Schema validation for individual models."""

import pytest
from pydantic import ValidationError

from crossloop.schemas.clue import ClueCandidate
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource


def _word(**overrides) -> dict:
    base = dict(
        id="1D",
        direction="down",
        row=1,
        col=1,
        answer="TRAILER",
        clue="Two-minute preview that broke a one-day viewing record",
        topic="entertainment",
        source={
            "title": "Space drama trailer breaks one-day viewing record",
            "url": "https://example.com/trailer",
            "published_date": "2026-12-30",
        },
    )
    base.update(overrides)
    return base


def test_crossword_word_valid():
    w = CrosswordWord.model_validate(_word())
    assert w.answer == "TRAILER"
    assert isinstance(w.source, NewsSource)


def test_crossword_word_rejects_lowercase_answer():
    with pytest.raises(ValidationError):
        CrosswordWord.model_validate(_word(answer="trailer"))


def test_crossword_word_rejects_answer_in_clue():
    with pytest.raises(ValidationError):
        CrosswordWord.model_validate(_word(clue="This is the trailer everyone watched"))


def test_crossword_word_rejects_bad_id_format():
    with pytest.raises(ValidationError):
        CrosswordWord.model_validate(_word(id="D1"))


def test_clue_candidate_rejects_answer_in_clue():
    with pytest.raises(ValidationError):
        ClueCandidate.model_validate(
            {
                "candidate_id": "c1",
                "fact_id": "f1",
                "source_article_id": "a1",
                "answer": "MEDAL",
                "clue": "She won a medal as a teenager",
                "topic": "sports",
            }
        )


def test_crossword_puzzle_rejects_duplicate_word_ids(sample_puzzle_dict):
    data = dict(sample_puzzle_dict)
    data["words"] = [data["words"][0], data["words"][0]] + data["words"][2:]
    with pytest.raises(ValidationError):
        CrosswordPuzzle.model_validate(data)


def test_crossword_puzzle_rejects_wrong_word_count(sample_puzzle_dict):
    data = dict(sample_puzzle_dict)
    data["words"] = data["words"][:7]
    with pytest.raises(ValidationError):
        CrosswordPuzzle.model_validate(data)


def test_crossword_puzzle_rejects_bad_grid_shape(sample_puzzle_dict):
    data = dict(sample_puzzle_dict)
    data["grid"] = data["grid"][:8]
    with pytest.raises(ValidationError):
        CrosswordPuzzle.model_validate(data)


def test_crossword_puzzle_rejects_source_date_mismatch(sample_puzzle_dict):
    import copy

    data = copy.deepcopy(sample_puzzle_dict)
    data["words"][0]["source"]["published_date"] = "2020-01-01"
    with pytest.raises(ValidationError):
        CrosswordPuzzle.model_validate(data)
