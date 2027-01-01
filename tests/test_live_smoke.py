"""One real, end-to-end ingestion smoke test against a reserved dev date.

Not part of the default test run (no paid API calls are allowed there).
Opt in explicitly:

    CROSSLOOP_LIVE_SMOKE=1 uv run pytest tests/test_live_smoke.py -v -m live

2024-01-01 is a fixed development date, distinct from the three dates used
for the assignment's final evaluation run -- never use a held-out
evaluation date here.
"""

from __future__ import annotations

import asyncio
import os
from datetime import date

import pytest

from crossloop.config import get_settings
from crossloop.creator.clue_agent import ClueGenerationAgent
from crossloop.creator.clue_generator import ClueGenerator
from crossloop.creator.clue_pipeline import CluePipeline
from crossloop.creator.clue_validator import ClueValidator
from crossloop.creator.semantic_verifier import SemanticVerifier
from crossloop.llm import create_provider, register_default_providers
from crossloop.news.acquisition import CategoryAcquirer
from crossloop.news.fact_extractor import FactExtractor
from crossloop.news.guardian_source import GuardianArchiveProvider
from crossloop.news.live_validation import run_live_validation
from crossloop.news.pipeline import NewsPipeline
from crossloop.news.validator import FactValidator
from crossloop.news.wikipedia_source import WikipediaCurrentEventsSource
from crossloop.player.crossword_player import CrosswordPlayerAgent
from crossloop.player.simulation import GameSimulationPipeline
from crossloop.storage.news_store import NewsStore
from crossloop.vendor.check_puzzle import check

DEV_SMOKE_DATE = date(2024, 1, 1)
_USER_AGENT = "CrossLoopBot/0.1 (dev smoke test)"

pytestmark = pytest.mark.skipif(
    os.environ.get("CROSSLOOP_LIVE_SMOKE") != "1",
    reason="live smoke test: set CROSSLOOP_LIVE_SMOKE=1 to run (needs real network access)",
)


@pytest.mark.live
def test_live_wikipedia_ingestion_for_dev_date():
    source = WikipediaCurrentEventsSource(user_agent=_USER_AGENT)
    result = source.fetch(DEV_SMOKE_DATE)

    assert result.stats.candidates_found > 0
    assert len(result.articles) > 0
    for article in result.articles:
        assert article.published_date == DEV_SMOKE_DATE
        if article.full_text_available:
            assert len(article.body) > 0


@pytest.mark.live
def test_live_guardian_ingestion_for_dev_date():
    provider = GuardianArchiveProvider(user_agent=_USER_AGENT)
    articles, skipped = provider.fetch_section("football", DEV_SMOKE_DATE, limit=5)

    assert len(articles) > 0
    for article in articles:
        assert article.published_date == DEV_SMOKE_DATE
        assert article.topic == "sports"


@pytest.mark.live
def test_live_category_acquisition_reaches_topic_diversity(tmp_path):
    acquirer = CategoryAcquirer(
        guardian=GuardianArchiveProvider(user_agent=_USER_AGENT),
        wikipedia=WikipediaCurrentEventsSource(user_agent=_USER_AGENT),
        target_per_topic=5,
    )
    result = acquirer.fetch(DEV_SMOKE_DATE)

    for topic in ("sports", "entertainment", "current_affairs"):
        assert result.stats.by_topic.get(topic, 0) > 0, f"no live coverage for {topic}"


@pytest.mark.live
def test_live_validate_llm_reports_blocker_when_no_api_key_is_configured(tmp_path):
    """Confirms the blocker-reporting path runs against a real pipeline.

    This environment has no LLM API key configured, so this asserts the
    honest blocker report, not success -- see the completion report for how
    to run this with a real key.
    """
    settings = get_settings()
    if settings.api_key:
        pytest.skip("an API key is configured in this environment; this checks the no-key path")

    source = CategoryAcquirer(
        guardian=GuardianArchiveProvider(user_agent=_USER_AGENT),
        wikipedia=WikipediaCurrentEventsSource(user_agent=_USER_AGENT),
        target_per_topic=5,
    )
    pipeline = NewsPipeline(source=source, store=NewsStore(tmp_path), validator=FactValidator())
    report = asyncio.run(run_live_validation(pipeline, settings, DEV_SMOKE_DATE))
    assert report.blocked is True
    assert "API key" in report.blocker_reason


@pytest.mark.live
def test_live_fact_extraction_and_clue_generation_with_real_llm(tmp_path):
    """End-to-end Phase 2 + Phase 3 against a real, configured LLM provider.

    Skips (does not fabricate) if no API key is configured in this
    environment -- see the completion report for the numbers this produced
    when a real Gemini key was available.
    """
    settings = get_settings()
    if not settings.api_key:
        pytest.skip("no LLM API key configured in this environment")

    register_default_providers()
    llm = create_provider(settings)
    store = NewsStore(tmp_path)

    source = CategoryAcquirer(
        guardian=GuardianArchiveProvider(user_agent=_USER_AGENT),
        wikipedia=WikipediaCurrentEventsSource(user_agent=_USER_AGENT),
        target_per_topic=3,
    )
    news_pipeline = NewsPipeline(
        source=source, store=store, validator=FactValidator(), extractor=FactExtractor(llm)
    )
    bank = asyncio.run(news_pipeline.prepare_news(DEV_SMOKE_DATE))
    assert bank.facts, "live fact extraction produced no facts"

    agent = ClueGenerationAgent(
        generator=ClueGenerator(llm),
        validator=ClueValidator(),
        verifier=SemanticVerifier(llm),
        max_facts=3,
    )
    clue_pipeline = CluePipeline(store=store, agent=agent)
    pool = asyncio.run(clue_pipeline.generate_clues(DEV_SMOKE_DATE))

    assert pool.stats.llm_requests > 0
    for candidate in pool.candidates:
        assert 3 <= len(candidate.answer) <= 9
        assert candidate.answer.isalpha() and candidate.answer.isupper()
        assert candidate.answer.lower() not in candidate.clue.lower()


@pytest.mark.live
def test_live_end_to_end_simulation_with_real_llm(tmp_path):
    """Phase 5 end-to-end: all three personas, real LLM, against the
    already-cached, real Phase 4 draft puzzle for the reserved dev date.

    Skips (does not fabricate) if no API key is configured, or if no draft
    puzzle has been cached for this date yet (run generate-puzzle first).
    """
    settings = get_settings()
    if not settings.api_key:
        pytest.skip("no LLM API key configured in this environment")

    source_store = NewsStore(settings.data_dir)
    draft = source_store.load_puzzle_draft(DEV_SMOKE_DATE)
    acquisition = source_store.load_acquisition(DEV_SMOKE_DATE)
    if draft is None or draft.puzzle is None or acquisition is None:
        pytest.skip(
            "no cached draft puzzle/articles for the dev date; run ingest + generate-puzzle first"
        )

    register_default_providers()
    llm = create_provider(settings)
    player = CrosswordPlayerAgent(
        llm,
        max_response_retries=settings.player_max_response_retries,
        context_max_chars_per_article=settings.player_context_max_chars_per_article,
        context_max_total_full_chars=settings.player_context_max_total_full_chars,
    )
    pipeline = GameSimulationPipeline(
        store=NewsStore(tmp_path),
        player=player,
        model_name=settings.model_name,
        prompt_version="player-turn-v1",
    )

    simulation = asyncio.run(pipeline.simulate_all(draft.puzzle, acquisition.articles))
    assert len(simulation.plays) == 3

    final_puzzle = draft.puzzle.model_copy(update={"plays": simulation.plays})
    errors = check(final_puzzle.to_official_dict())
    assert errors == [], f"live simulation output failed the official checker: {errors}"

    for play, telemetry in zip(simulation.plays, simulation.telemetry, strict=True):
        assert 0 <= play.words_solved <= 8
        assert telemetry.llm_requests > 0
