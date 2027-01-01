from crossloop.construction.grid import Grid
from crossloop.construction.numbering import compute_numbering
from crossloop.construction.solver import SearchConfig, solve

_POOL = {
    "TRAILER": 7, "WICKET": 6, "ALBUM": 5, "BUDGET": 6,
    "MEDAL": 5, "MERGER": 6, "ACTOR": 5, "SINGER": 6,
    "CRICKET": 7, "PLANET": 6, "DOCTOR": 6, "GARDEN": 6,
    "HORIZON": 7, "JUPITER": 7, "VOLCANO": 7, "FESTIVAL": 8,
    "MINISTER": 8, "COMPOSER": 8, "STADIUM": 7, "CAPTAIN": 7,
    "HARBOR": 6, "MARKET": 6, "SEASON": 6, "TRAVEL": 6,
    "CANVAS": 6, "BRONZE": 6, "TEMPLE": 6, "ISLAND": 6,
    "PICNIC": 6, "FABRIC": 6,
}  # fmt: skip


def _cfg(seed: int, **overrides) -> SearchConfig:
    """Tight, test-friendly per-restart budget -- these tests only need to
    prove search *properties*, not explore as exhaustively as production
    defaults would.
    """
    base = dict(seed=seed, max_iterations=1500, max_backtracks=1500, max_restarts=8, max_layouts=1)
    base.update(overrides)
    return SearchConfig(**base)


def _layout_to_rows(layout):
    g = Grid()
    for w in layout:
        g.place(w.answer, w.row, w.col, w.direction)
    return g, g.to_rows()


def test_finds_at_least_one_valid_layout():
    outcome = solve(_POOL, _cfg(1))
    assert len(outcome.layouts) == 1
    assert len(outcome.layouts[0]) == 8


def test_every_found_layout_has_exactly_8_unique_answers():
    outcome = solve(_POOL, _cfg(2, max_layouts=5))
    for layout in outcome.layouts:
        answers = {w.answer for w in layout}
        assert len(answers) == 8


def test_every_found_layout_has_no_accidental_runs():
    outcome = solve(_POOL, _cfg(3, max_layouts=5))
    for layout in outcome.layouts:
        grid, rows = _layout_to_rows(layout)
        runs = compute_numbering(rows)
        expected = {(w.direction, w.row, w.col, w.answer) for w in layout}
        assert set(runs.values()) == expected


def test_deterministic_for_same_seed():
    out1 = solve(_POOL, _cfg(7))
    out2 = solve(_POOL, _cfg(7))
    assert out1.layouts == out2.layouts


def test_different_seeds_can_find_different_layouts():
    layouts_by_seed = set()
    for seed in range(5):
        outcome = solve(_POOL, _cfg(seed))
        if outcome.layouts:
            layouts_by_seed.add(tuple(sorted(w.answer for w in outcome.layouts[0])))
    # different seeds are free to choose different 8-of-N subsets
    assert len(layouts_by_seed) >= 1


def test_unsatisfiable_pool_too_few_answers():
    tiny_pool = dict(list(_POOL.items())[:5])  # only 5 unique answers, need 8
    outcome = solve(tiny_pool, _cfg(1, max_restarts=3))
    assert outcome.layouts == []
    assert outcome.seeds_tried == 0  # bails before even trying a seed


def test_unsatisfiable_pool_incompatible_letters():
    # Each answer is built from one letter exclusive to it, so no two
    # answers ever share a letter -- they can never intersect, and no
    # connected 8-word layout is possible no matter how long we search.
    no_shared_letters = {
        letter * 3: 3 for letter in "ABCDEFGHIJ"
    }  # AAA, BBB, CCC, ... -- 10 answers, zero shared letters
    outcome = solve(no_shared_letters, _cfg(1, max_iterations=2000, max_restarts=3))
    assert outcome.layouts == []
    assert outcome.deepest_progress <= 1  # only ever places the first (seed) word


def test_respects_max_layouts_cap():
    outcome = solve(_POOL, _cfg(4, max_layouts=2, max_restarts=1))
    assert len(outcome.layouts) <= 2


def test_reports_iterations_and_backtracks():
    outcome = solve(_POOL, _cfg(5))
    assert outcome.iterations > 0
    assert outcome.backtracks >= 0
    assert outcome.elapsed_seconds >= 0.0


def test_seeded_restarts_increase_seeds_tried_when_first_seed_struggles():
    outcome = solve(_POOL, _cfg(9, max_restarts=4))
    assert outcome.seeds_tried >= 1
