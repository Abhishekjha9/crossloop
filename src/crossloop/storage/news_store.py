"""Date-isolated JSON snapshot storage for news acquisition and fact banks.

Every date gets its own directory (`data/news/<iso-date>/`), so Phase
3+ training code can only ever read the dates it is explicitly given. Dates
listed in `held_out_eval_dates` additionally require `allow_eval_access=True`
on every read/write -- a caller that doesn't pass it (i.e. all normal
training/dev code) cannot touch held-out evaluation data, even by accident.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from crossloop.schemas.clue import CandidatePool, ClueCheckpoint
from crossloop.schemas.construction import ConstructionResult
from crossloop.schemas.gameplay import PlayCacheEntry
from crossloop.schemas.news import FactBank, NewsAcquisitionResult
from crossloop.schemas.puzzle import CrosswordPuzzle

_ARTICLES_FILE = "articles.json"
_FACTS_FILE = "facts.json"
_CLUES_FILE = "clues.json"
_CLUE_CHECKPOINT_FILE = "clue_checkpoint.json"
_PUZZLE_DRAFT_FILE = "puzzle_draft.json"
_PUZZLE_FINAL_FILE = "puzzle_final.json"


class EvalDateAccessError(PermissionError):
    """Raised when code tries to touch a held-out evaluation date without opting in."""


class NewsStore:
    def __init__(self, data_dir: Path, held_out_eval_dates: list[str] | None = None) -> None:
        self.root = Path(data_dir) / "news"
        self.root.mkdir(parents=True, exist_ok=True)
        self._held_out = set(held_out_eval_dates or [])

    def _guard(self, news_date: date, allow_eval_access: bool) -> None:
        if news_date.isoformat() in self._held_out and not allow_eval_access:
            raise EvalDateAccessError(
                f"{news_date} is a held-out evaluation date; pass allow_eval_access=True "
                "explicitly if this call is part of the final evaluation run"
            )

    def _dir(self, news_date: date) -> Path:
        return self.root / news_date.isoformat()

    def _writable_dir(self, news_date: date) -> Path:
        path = self._dir(news_date)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def has_articles(self, news_date: date) -> bool:
        return (self._dir(news_date) / _ARTICLES_FILE).exists()

    def save_acquisition(
        self, result: NewsAcquisitionResult, *, allow_eval_access: bool = False
    ) -> None:
        self._guard(result.news_date, allow_eval_access)
        path = self._writable_dir(result.news_date) / _ARTICLES_FILE
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    def load_acquisition(
        self, news_date: date, *, allow_eval_access: bool = False
    ) -> NewsAcquisitionResult | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _ARTICLES_FILE
        if not path.exists():
            return None
        return NewsAcquisitionResult.model_validate_json(path.read_text(encoding="utf-8"))

    def has_facts(self, news_date: date) -> bool:
        return (self._dir(news_date) / _FACTS_FILE).exists()

    def save_fact_bank(self, bank: FactBank, *, allow_eval_access: bool = False) -> None:
        self._guard(bank.news_date, allow_eval_access)
        path = self._writable_dir(bank.news_date) / _FACTS_FILE
        path.write_text(bank.model_dump_json(indent=2), encoding="utf-8")

    def load_fact_bank(
        self, news_date: date, *, allow_eval_access: bool = False
    ) -> FactBank | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _FACTS_FILE
        if not path.exists():
            return None
        return FactBank.model_validate_json(path.read_text(encoding="utf-8"))

    def has_candidate_pool(self, news_date: date) -> bool:
        return (self._dir(news_date) / _CLUES_FILE).exists()

    def save_candidate_pool(self, pool: CandidatePool, *, allow_eval_access: bool = False) -> None:
        self._guard(pool.news_date, allow_eval_access)
        path = self._writable_dir(pool.news_date) / _CLUES_FILE
        path.write_text(pool.model_dump_json(indent=2), encoding="utf-8")

    def load_candidate_pool(
        self, news_date: date, *, allow_eval_access: bool = False
    ) -> CandidatePool | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _CLUES_FILE
        if not path.exists():
            return None
        return CandidatePool.model_validate_json(path.read_text(encoding="utf-8"))

    def save_clue_checkpoint(
        self, checkpoint: ClueCheckpoint, *, allow_eval_access: bool = False
    ) -> None:
        self._guard(checkpoint.news_date, allow_eval_access)
        path = self._writable_dir(checkpoint.news_date) / _CLUE_CHECKPOINT_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def load_clue_checkpoint(
        self, news_date: date, *, allow_eval_access: bool = False
    ) -> ClueCheckpoint | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _CLUE_CHECKPOINT_FILE
        if not path.exists():
            return None
        return ClueCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))

    def clear_clue_checkpoint(self, news_date: date, *, allow_eval_access: bool = False) -> None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _CLUE_CHECKPOINT_FILE
        path.unlink(missing_ok=True)

    def has_puzzle_draft(self, news_date: date) -> bool:
        return (self._dir(news_date) / _PUZZLE_DRAFT_FILE).exists()

    def save_puzzle_draft(
        self, result: ConstructionResult, *, allow_eval_access: bool = False
    ) -> None:
        self._guard(result.news_date, allow_eval_access)
        path = self._writable_dir(result.news_date) / _PUZZLE_DRAFT_FILE
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    def load_puzzle_draft(
        self, news_date: date, *, allow_eval_access: bool = False
    ) -> ConstructionResult | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _PUZZLE_DRAFT_FILE
        if not path.exists():
            return None
        return ConstructionResult.model_validate_json(path.read_text(encoding="utf-8"))

    def _play_cache_file(self, persona: str) -> str:
        return f"play_{persona}.json"

    def load_play_cache(
        self, news_date: date, persona: str, *, allow_eval_access: bool = False
    ) -> PlayCacheEntry | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / self._play_cache_file(persona)
        if not path.exists():
            return None
        return PlayCacheEntry.model_validate_json(path.read_text(encoding="utf-8"))

    def save_play_cache(
        self,
        news_date: date,
        persona: str,
        entry: PlayCacheEntry,
        *,
        allow_eval_access: bool = False,
    ) -> None:
        self._guard(news_date, allow_eval_access)
        path = self._writable_dir(news_date) / self._play_cache_file(persona)
        path.write_text(entry.model_dump_json(indent=2), encoding="utf-8")

    def has_final_puzzle(self, news_date: date) -> bool:
        return (self._dir(news_date) / _PUZZLE_FINAL_FILE).exists()

    def save_final_puzzle(
        self, puzzle: CrosswordPuzzle, *, allow_eval_access: bool = False
    ) -> None:
        self._guard(puzzle.news_date, allow_eval_access)
        path = self._writable_dir(puzzle.news_date) / _PUZZLE_FINAL_FILE
        path.write_text(puzzle.model_dump_json(indent=2), encoding="utf-8")

    def load_final_puzzle(
        self, news_date: date, *, allow_eval_access: bool = False
    ) -> CrosswordPuzzle | None:
        self._guard(news_date, allow_eval_access)
        path = self._dir(news_date) / _PUZZLE_FINAL_FILE
        if not path.exists():
            return None
        return CrosswordPuzzle.model_validate_json(path.read_text(encoding="utf-8"))
