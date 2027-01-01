"""One real, end-to-end ingestion smoke test against a reserved dev date.

Not part of the default test run (no paid API calls are allowed there).
Opt in explicitly:

    CROSSLOOP_LIVE_SMOKE=1 uv run pytest tests/test_live_smoke.py -v -m live

2024-01-01 is a fixed development date, distinct from the three dates used
for the assignment's final evaluation run -- never use a held-out
evaluation date here.
"""

from __future__ import annotations

import os
from datetime import date

import pytest

from crossloop.news.wikipedia_source import WikipediaCurrentEventsSource

DEV_SMOKE_DATE = date(2024, 1, 1)

pytestmark = pytest.mark.skipif(
    os.environ.get("CROSSLOOP_LIVE_SMOKE") != "1",
    reason="live smoke test: set CROSSLOOP_LIVE_SMOKE=1 to run (needs real network access)",
)


@pytest.mark.live
def test_live_wikipedia_ingestion_for_dev_date():
    source = WikipediaCurrentEventsSource(user_agent="CrossLoopBot/0.1 (dev smoke test)")
    result = source.fetch(DEV_SMOKE_DATE)

    assert result.stats.candidates_found > 0
    assert len(result.articles) > 0
    for article in result.articles:
        assert article.published_date == DEV_SMOKE_DATE
        if article.full_text_available:
            assert len(article.body) > 0
