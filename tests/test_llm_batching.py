from crossloop.llm.batching import chunk_by_budget


def test_max_items_le_1_disables_batching():
    chunks = chunk_by_budget([1, 2, 3], max_items=1, max_chars=1000, cost_fn=lambda x: 1)
    assert chunks == [[1], [2], [3]]


def test_packs_up_to_max_items_when_chars_allow():
    chunks = chunk_by_budget(list(range(7)), max_items=3, max_chars=1000, cost_fn=lambda x: 1)
    assert chunks == [[0, 1, 2], [3, 4, 5], [6]]


def test_respects_char_budget_even_under_max_items():
    items = ["aaaa", "bbbb", "cccc", "d"]
    chunks = chunk_by_budget(items, max_items=10, max_chars=9, cost_fn=len)
    assert chunks == [["aaaa", "bbbb"], ["cccc", "d"]]


def test_oversized_single_item_gets_its_own_chunk():
    items = ["short", "x" * 500]
    chunks = chunk_by_budget(items, max_items=10, max_chars=100, cost_fn=len)
    assert chunks == [["short"], ["x" * 500]]


def test_empty_input_produces_no_chunks():
    assert chunk_by_budget([], max_items=5, max_chars=100, cost_fn=len) == []
