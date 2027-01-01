"""SQLite-backed persistence for LearningState.

Phase 1: schema + load/save only. The adaptive-learning package owns the
logic that decides *what* to change; this module just makes the resulting
state durable across CLI invocations / rounds.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from crossloop.schemas.learning import LearningState

_SCHEMA = """
CREATE TABLE IF NOT EXISTS learning_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    state_json TEXT NOT NULL
);
"""


class LearningStore:
    """Single-row SQLite store for the creator's LearningState."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def load(self) -> LearningState:
        with self._connect() as conn:
            row = conn.execute("SELECT state_json FROM learning_state WHERE id = 1").fetchone()
        if row is None:
            return LearningState()
        return LearningState.model_validate_json(row[0])

    def save(self, state: LearningState) -> None:
        payload = state.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO learning_state (id, state_json) VALUES (1, ?) "
                "ON CONFLICT(id) DO UPDATE SET state_json = excluded.state_json",
                (payload,),
            )
