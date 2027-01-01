"""Player-level execution failures -- distinct from gameplay outcomes.

A provider error that survives bounded retries is an infrastructure
failure, not a miss: it must never be recorded as a guess/attempt, and the
run must stop and report failure explicitly rather than produce a
misleading `PlayResult`.
"""

from __future__ import annotations


class PlayerExecutionError(RuntimeError):
    """The LLM provider failed after exhausting bounded retries mid-game."""
