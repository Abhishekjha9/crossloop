from datetime import date

import pytest

from crossloop.evaluation.referee import DuplicateAttemptError, GameOverError, RefereeSession
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle, CrosswordWord, NewsSource

NEWS_DATE = date(2024, 1, 1)


def _word(i: int, direction: str, row: int, col: int, answer: str) -> CrosswordWord:
    return CrosswordWord(
        id=f"{i}{direction[0].upper()}",
        direction=direction,
        row=row,
        col=col,
        answer=answer,
        clue=f"Clue {i}",
        topic="sports",
        source=NewsSource(title="T", url="https://example.com", published_date=NEWS_DATE),
    )


def _puzzle() -> CrosswordPuzzle:
    # TRAILER(down,1,1) crosses WICKET-like words loosely; exact intersections
    # don't matter for referee tests, only that 8 distinct answers exist.
    words = [
        _word(1, "across", 1, 1, "ALBUM"),
        _word(2, "down", 1, 1, "ACTOR"),
        _word(3, "across", 3, 1, "MEDAL"),
        _word(4, "down", 1, 5, "BUDGET"),
        _word(5, "across", 5, 1, "SINGER"),
        _word(6, "down", 1, 9, "MERGER"),
        _word(7, "across", 7, 1, "WICKET"),
        _word(8, "down", 3, 9, "TRAILER"),
    ]
    return CrosswordPuzzle(
        puzzle_id="p1", news_date=NEWS_DATE, grid=["#" * 9] * 9, words=words, plays=[]
    )


def test_correct_guess_solves_and_resets_streak():
    session = RefereeSession(_puzzle(), PERSONAS["sports_fan"])
    session.miss_streak = 2
    correct = session.submit_attempt("1A", "ALBUM")
    assert correct is True
    assert session.miss_streak == 0
    assert "1A" in session.solved


def test_incorrect_guess_increments_streak():
    session = RefereeSession(_puzzle(), PERSONAS["sports_fan"])
    correct = session.submit_attempt("1A", "WRONG")
    assert correct is False
    assert session.miss_streak == 1
    assert "1A" not in session.solved


def test_empty_guess_counts_as_miss():
    session = RefereeSession(_puzzle(), PERSONAS["sports_fan"])
    correct = session.submit_attempt("1A", "")
    assert correct is False
    assert session.miss_streak == 1


def test_exact_give_up_thresholds_per_persona():
    for persona_name, limit in [
        ("sports_fan", 3),
        ("entertainment_fan", 4),
        ("current_affairs_fan", 6),
    ]:
        session = RefereeSession(_puzzle(), PERSONAS[persona_name])
        word_ids = [w.id for w in _puzzle().words]
        for i in range(limit - 1):
            session.submit_attempt(word_ids[i], "WRONG")
            assert session.terminated is False, f"{persona_name} gave up too early at miss {i + 1}"
        session.submit_attempt(word_ids[limit - 1], "WRONG")
        assert session.terminated is True
        assert session.result().gave_up is True


def test_miss_streak_resets_and_extends_give_up_window():
    # sports_fan gives up at 3 consecutive misses. Two misses, then a
    # correct guess, should reset the streak so the persona survives two
    # more misses afterward instead of giving up on the very next one.
    persona = PERSONAS["sports_fan"]
    session = RefereeSession(_puzzle(), persona)
    session.submit_attempt("1A", "WRONG")
    session.submit_attempt("2D", "WRONG")
    session.submit_attempt("3A", "MEDAL")  # correct -> resets streak
    assert session.miss_streak == 0
    assert session.terminated is False

    session.submit_attempt("4D", "WRONG")
    session.submit_attempt("5A", "WRONG")
    assert session.terminated is False  # only 2 misses since the reset

    session.submit_attempt("6D", "WRONG")
    assert session.terminated is True  # 3rd consecutive miss since the reset


def test_no_gameplay_after_termination():
    session = RefereeSession(_puzzle(), PERSONAS["sports_fan"])
    for wid in ["1A", "2D", "3A"]:
        session.submit_attempt(wid, "WRONG")
    assert session.terminated is True
    with pytest.raises(GameOverError):
        session.submit_attempt("4D", "WRONG")


def test_terminates_after_all_words_attempted_even_without_giving_up():
    session = RefereeSession(_puzzle(), PERSONAS["current_affairs_fan"])  # miss_limit=6
    for w in _puzzle().words:
        session.submit_attempt(w.id, w.answer)  # all correct, never gives up
    assert session.terminated is True
    assert session.result().words_solved == 8
    assert session.result().gave_up is False


def test_duplicate_attempt_rejected():
    session = RefereeSession(_puzzle(), PERSONAS["current_affairs_fan"])
    session.submit_attempt("1A", "ALBUM")
    with pytest.raises(DuplicateAttemptError):
        session.submit_attempt("1A", "ALBUM")


def test_unique_words_solved_count():
    session = RefereeSession(_puzzle(), PERSONAS["current_affairs_fan"])
    session.submit_attempt("1A", "ALBUM")
    session.submit_attempt("2D", "ACTOR")
    session.submit_attempt("3A", "WRONG")
    assert session.result().words_solved == 2


def test_known_letters_revealed_only_after_correct_guess():
    session = RefereeSession(_puzzle(), PERSONAS["current_affairs_fan"])
    assert session.known_letters() == {}
    session.submit_attempt("1A", "WRONG")
    assert session.known_letters() == {}
    session.submit_attempt("2D", "ACTOR")
    letters = session.known_letters()
    assert letters[f"{1}_{1}"] == "A"  # ACTOR's first letter, at its starting cell


def test_referee_never_exposes_answer_on_wrong_guess():
    session = RefereeSession(_puzzle(), PERSONAS["current_affairs_fan"])
    session.submit_attempt("1A", "WRONGGUESS")
    result = session.result()
    assert result.attempts[0].guess == "WRONGGUESS"
    # the real answer ("ALBUM") must never appear anywhere in the attempt record
    assert "ALBUM" not in result.model_dump_json()
