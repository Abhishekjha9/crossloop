"""The game referee: the only party holding the solution during play.

`GameReferee` is the stateless `Evaluator` (answer validation, target-range
scoring). `RefereeSession` wraps one persona's playthrough of one puzzle:
consecutive-miss tracking, give-up enforcement, "one committed attempt per
word", termination (no attempts accepted afterward), and the known-letters
pattern revealed after a correct guess. The player never touches
`puzzle`/`answers_by_id` directly -- it only calls the methods below.
"""

from __future__ import annotations

from crossloop.construction.grid import cells_of
from crossloop.evaluation.evaluator import TARGET_SOLVED_RANGE, Evaluator
from crossloop.schemas.persona import PersonaConfig
from crossloop.schemas.play import PlayerAttempt, PlayResult
from crossloop.schemas.puzzle import CrosswordPuzzle


class GameOverError(RuntimeError):
    """Raised when an attempt is submitted after the session has terminated."""


class DuplicateAttemptError(RuntimeError):
    """Raised on a second attempt at a word (one committed attempt per word)."""


class GameReferee(Evaluator):
    """Stateless answer validation -- never reveals the answer itself."""

    def validate_guess(self, puzzle: CrosswordPuzzle, word_id: str, guess: str) -> bool:
        if not guess:
            return False
        answer = next((w.answer for w in puzzle.words if w.id == word_id), None)
        return answer is not None and guess == answer

    def in_target_range(self, result: PlayResult) -> bool:
        low, high = TARGET_SOLVED_RANGE
        return low <= result.words_solved <= high


class RefereeSession:
    """Stateful tracker for one persona's playthrough of one puzzle."""

    def __init__(self, puzzle: CrosswordPuzzle, persona: PersonaConfig) -> None:
        self._puzzle = puzzle
        self._persona = persona
        self._referee = GameReferee()
        self._word_ids = [w.id for w in puzzle.words]
        self.attempts: list[PlayerAttempt] = []
        self.solved: set[str] = set()
        self.miss_streak = 0
        self.terminated = False

    def remaining_word_ids(self) -> list[str]:
        attempted = {a.word_id for a in self.attempts}
        return [wid for wid in self._word_ids if wid not in attempted]

    def known_letters(self) -> dict[str, str]:
        """Cell-keyed ('row_col') letters from words already solved."""
        letters: dict[str, str] = {}
        for w in self._puzzle.words:
            if w.id not in self.solved:
                continue
            for i, (r, c) in enumerate(cells_of(w.answer, w.row, w.col, w.direction)):
                letters[f"{r}_{c}"] = w.answer[i]
        return letters

    def submit_attempt(self, word_id: str, guess: str) -> bool:
        if self.terminated:
            raise GameOverError(f"session already terminated; cannot attempt {word_id}")
        if word_id not in self._word_ids:
            raise ValueError(f"unknown word_id {word_id!r}")
        if any(a.word_id == word_id for a in self.attempts):
            raise DuplicateAttemptError(f"{word_id} already attempted")

        correct = self._referee.validate_guess(self._puzzle, word_id, guess)
        self.attempts.append(PlayerAttempt(word=word_id, guess=guess))
        if correct:
            self.solved.add(word_id)
            self.miss_streak = 0
        else:
            self.miss_streak += 1

        gave_up = self.miss_streak >= self._persona.miss_limit
        if gave_up or len(self.attempts) == len(self._word_ids):
            self.terminated = True
        return correct

    def result(self) -> PlayResult:
        return PlayResult(
            persona=self._persona.name,
            attempts=self.attempts,
            gave_up=self.miss_streak >= self._persona.miss_limit,
            words_solved=len(self.solved),
        )
