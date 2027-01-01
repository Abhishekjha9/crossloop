"""Benchmarks grid construction against the real, live Phase 3 candidate
pool cached on disk for the reserved dev date (2024-01-01) -- no network or
LLM calls, just reads what `generate-clues` already produced.

Skips gracefully wherever that local cache doesn't exist (it's
environment-specific and gitignored) rather than depending on it.
"""

from __future__ import annotations

from datetime import date

import pytest

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.storage.news_store import NewsStore

DEV_DATE = date(2024, 1, 1)
SEEDS = range(10)

_store = NewsStore("./data")
_pool = _store.load_candidate_pool(DEV_DATE)
_acquisition = _store.load_acquisition(DEV_DATE)

pytestmark = pytest.mark.skipif(
    _pool is None or _acquisition is None,
    reason="no cached live candidate pool for 2024-01-01 in this environment",
)


def test_benchmark_ten_seeds_against_live_candidate_pool():
    constructor = PuzzleConstructor()
    successes = 0
    total_latency = 0.0
    total_iterations = 0
    total_backtracks = 0

    for seed in SEEDS:
        config = SearchConfig(seed=seed, max_iterations=5000, max_backtracks=5000, max_layouts=3)
        result = constructor.construct(DEV_DATE, _pool, _acquisition, f"bench-{seed}", config)
        if result.failure is None:
            successes += 1
            total_latency += result.stats.elapsed_seconds
            total_iterations += result.stats.iterations
            total_backtracks += result.stats.backtracks
            assert len(result.puzzle.words) == 8
            assert len({w.answer for w in result.puzzle.words}) == 8

    success_rate = successes / len(SEEDS)
    assert success_rate > 0, (
        "construction should succeed on at least one of 10 seeds from real data"
    )
    if successes:
        print(
            f"\nbenchmark: {successes}/{len(SEEDS)} seeds succeeded, "
            f"avg latency={total_latency / successes:.3f}s, "
            f"avg iterations={total_iterations / successes:.0f}, "
            f"avg backtracks={total_backtracks / successes:.0f}"
        )
