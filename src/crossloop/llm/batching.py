"""Token-aware (character-proxy) batch packing, shared by fact extraction,
clue generation, and semantic verification.

Character count is used as a token-cost proxy (the same approximation the
codebase already uses for `clue_prompt_max_source_chars`), not a literal
tokenizer -- documented here rather than re-justified at each call site.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def chunk_by_budget(  # noqa: UP047
    items: list[T], *, max_items: int, max_chars: int, cost_fn: Callable[[T], int]
) -> list[list[T]]:
    """Greedily pack `items` into chunks of at most `max_items` items and at
    most `max_chars` total cost. `max_items <= 1` disables batching
    entirely (each item gets its own chunk), reproducing one-call-per-item
    behavior exactly. A single oversized item still gets its own chunk
    rather than being dropped or split.
    """
    if max_items <= 1:
        return [[item] for item in items]

    chunks: list[list[T]] = []
    current: list[T] = []
    current_chars = 0
    for item in items:
        cost = cost_fn(item)
        if current and (len(current) >= max_items or current_chars + cost > max_chars):
            chunks.append(current)
            current, current_chars = [], 0
        current.append(item)
        current_chars += cost
    if current:
        chunks.append(current)
    return chunks
