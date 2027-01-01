"""CrossLoop CLI."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date as date_type
from pathlib import Path

import typer

from crossloop.config import get_settings
from crossloop.construction import PuzzleConstructor, PuzzlePipeline, SearchConfig
from crossloop.creator import (
    ClueGenerationAgent,
    ClueGenerator,
    CluePipeline,
    ClueValidator,
    NewsCreatorAgent,
    SemanticVerifier,
)
from crossloop.llm import create_provider, register_default_providers
from crossloop.news import (
    CategoryAcquirer,
    FactExtractor,
    FactValidator,
    GuardianArchiveProvider,
    NewsPipeline,
    WikipediaCurrentEventsSource,
    build_fact_quality_report,
    run_live_validation,
)
from crossloop.storage import NewsStore
from crossloop.vendor.check_puzzle import check

app = typer.Typer(
    name="crossloop",
    help="CrossLoop: a self-improving, news-driven crossword engine.",
    no_args_is_help=True,
)

logger = logging.getLogger("crossloop")


def _build_pipeline(*, with_llm: bool) -> NewsPipeline:
    settings = get_settings()
    guardian = GuardianArchiveProvider(
        user_agent=settings.news_user_agent,
        request_timeout_seconds=settings.news_request_timeout_seconds,
        min_full_text_chars=settings.news_min_full_text_chars,
    )
    wikipedia = WikipediaCurrentEventsSource(
        user_agent=settings.news_user_agent,
        request_timeout_seconds=settings.news_request_timeout_seconds,
        min_full_text_chars=settings.news_min_full_text_chars,
    )
    source = CategoryAcquirer(
        guardian=guardian,
        wikipedia=wikipedia,
        target_per_topic=settings.news_topic_acquisition_target,
    )
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    validator = FactValidator()

    extractor = None
    if with_llm:
        if not settings.api_key:
            raise typer.BadParameter(
                "no LLM API key configured (set CROSSLOOP_API_KEY / .env) -- "
                "required for extract-facts and prepare-news"
            )
        register_default_providers()
        extractor = FactExtractor(create_provider(settings))

    return NewsPipeline(source=source, store=store, validator=validator, extractor=extractor)


def _build_clue_pipeline() -> CluePipeline:
    settings = get_settings()
    if not settings.api_key:
        raise typer.BadParameter(
            "no LLM API key configured (set CROSSLOOP_API_KEY / .env) -- "
            "required for generate-clues"
        )
    register_default_providers()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    llm = create_provider(settings)
    agent = ClueGenerationAgent(
        generator=ClueGenerator(llm, max_source_chars=settings.clue_prompt_max_source_chars),
        validator=ClueValidator(),
        verifier=SemanticVerifier(llm, max_source_chars=settings.clue_prompt_max_source_chars),
        max_facts=settings.clue_max_facts_per_day,
        max_regenerations_per_fact=settings.clue_max_regenerations_per_fact,
    )
    return CluePipeline(store=store, agent=agent)


def _build_puzzle_pipeline(seed: int | None = None) -> PuzzlePipeline:
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    search_config = SearchConfig(
        seed=seed if seed is not None else settings.random_seed,
        max_iterations=settings.puzzle_max_iterations,
        max_backtracks=settings.puzzle_max_backtracks,
        max_restarts=settings.puzzle_max_restarts,
        max_layouts=settings.puzzle_max_layouts,
    )
    agent = NewsCreatorAgent(constructor=PuzzleConstructor(), search_config=search_config)
    return PuzzlePipeline(store=store, agent=agent)


def _parse_date(value: str) -> date_type:
    try:
        return date_type.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a valid ISO date (YYYY-MM-DD)") from exc


@app.callback()
def main() -> None:
    """CrossLoop: a self-improving, news-driven crossword engine."""


@app.command()
def validate(
    puzzle_file: Path = typer.Argument(  # noqa: B008
        ..., exists=True, readable=True, help="Path to a puzzle JSON file"
    ),
) -> None:
    """Validate a puzzle JSON file against check_puzzle.py's official format."""
    try:
        data = json.loads(puzzle_file.read_text(encoding="utf-8"))
        errors = check(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors = [f"bad format: {type(exc).__name__}: {exc}"]

    status = "FAIL" if errors else "PASS"
    typer.echo(f"{status} {puzzle_file}")
    for message in errors:
        typer.echo(f"  - {message}")

    if errors:
        raise typer.Exit(code=1)


@app.command()
def ingest(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache; re-fetch from source"),
) -> None:
    """Acquire articles for --date (Wikipedia Current Events + publisher pages)."""
    news_date = _parse_date(date)
    pipeline = _build_pipeline(with_llm=False)
    result = pipeline.ingest(news_date, refresh=refresh)
    typer.echo(f"ingested {news_date}: {result.stats.model_dump()}")


@app.command(name="extract-facts")
def extract_facts(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache; re-run extraction"),
) -> None:
    """Extract and ground the fact bank for --date from already/newly ingested articles."""
    news_date = _parse_date(date)
    pipeline = _build_pipeline(with_llm=True)
    bank = asyncio.run(pipeline.extract_facts(news_date, refresh=refresh))
    typer.echo(f"facts for {news_date}: {bank.stats.model_dump()}")


@app.command(name="prepare-news")
def prepare_news(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache end-to-end"),
) -> None:
    """Run the full Phase 2 pipeline (ingest + extract-facts) for --date."""
    news_date = _parse_date(date)
    pipeline = _build_pipeline(with_llm=True)
    bank = asyncio.run(pipeline.prepare_news(news_date, refresh=refresh))
    typer.echo(f"prepared news for {news_date}: {bank.stats.model_dump()}")


@app.command(name="inspect-news")
def inspect_news(date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD")) -> None:
    """Show cached acquisition/fact-bank summaries for --date, read-only."""
    news_date = _parse_date(date)
    pipeline = _build_pipeline(with_llm=False)
    summary = pipeline.inspect(news_date)

    acquisition = summary["acquisition"]
    bank = summary["fact_bank"]
    if acquisition is None:
        typer.echo(f"no ingested articles cached for {news_date}")
    else:
        typer.echo(f"articles: {acquisition.stats.model_dump()}")
        for a in acquisition.articles:
            typer.echo(f"  [{a.topic}] {'FULL' if a.full_text_available else 'HEADLINE'} {a.title}")

    if bank is None:
        typer.echo(f"no fact bank cached for {news_date}")
    else:
        typer.echo(f"facts: {bank.stats.model_dump()}")
        for f in bank.facts:
            typer.echo(f"  [{f.topic}/{f.depth}] {f.answer} <- {f.statement}")


@app.command(name="validate-llm")
def validate_llm(
    date: str = typer.Option(..., "--date", help="ISO reserved development date, YYYY-MM-DD"),
) -> None:
    """Run one real, live fact-extraction call and report what was observed.

    Reports a blocker (no fabricated success) if no API key is configured.
    """
    news_date = _parse_date(date)
    settings = get_settings()
    pipeline = _build_pipeline(with_llm=bool(settings.api_key))
    report = asyncio.run(run_live_validation(pipeline, settings, news_date))
    typer.echo(report.model_dump_json(indent=2))
    if report.blocked:
        raise typer.Exit(code=1)


@app.command(name="fact-report")
def fact_report(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
) -> None:
    """Print a fact-quality analysis report for a cached fact bank."""
    news_date = _parse_date(date)
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    bank = store.load_fact_bank(news_date)
    if bank is None:
        typer.echo(f"no fact bank cached for {news_date}; run extract-facts first")
        raise typer.Exit(code=1)
    report = build_fact_quality_report(bank)
    typer.echo(report.model_dump_json(indent=2))


@app.command(name="generate-clues")
def generate_clues(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache; regenerate the pool"),
) -> None:
    """Generate, validate, verify, score and persist the clue-candidate pool for --date."""
    news_date = _parse_date(date)
    pipeline = _build_clue_pipeline()
    try:
        pool = asyncio.run(pipeline.generate_clues(news_date, refresh=refresh))
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc
    typer.echo(f"clues for {news_date}: {pool.stats.model_dump()}")


@app.command(name="inspect-clues")
def inspect_clues(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
) -> None:
    """Show the cached clue-candidate pool for --date, grouped by answer, read-only."""
    news_date = _parse_date(date)
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    pool = store.load_candidate_pool(news_date)
    if pool is None:
        typer.echo(f"no clue pool cached for {news_date}; run generate-clues first")
        raise typer.Exit(code=1)

    typer.echo(f"pool stats: {pool.stats.model_dump()}")
    for answer, variants in sorted(pool.by_answer().items()):
        typer.echo(f"  {answer} ({variants[0].topic}, {len(variants)} variant(s)):")
        for v in variants:
            typer.echo(f"    [{v.style}] {v.clue}  (quality={v.quality.total:.2f})")


@app.command(name="generate-puzzle")
def generate_puzzle(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache; reconstruct the grid"),
    seed: int | None = typer.Option(
        None, "--seed", help="Override the search seed (defaults to CROSSLOOP_RANDOM_SEED)"
    ),
) -> None:
    """Construct a draft 9x9 crossword for --date from the cached clue pool.

    No LLM calls -- reproducible from cached candidates alone. The result is
    a *draft* (no gameplay yet): it will not pass the official checker until
    a later phase attaches real per-persona play results.
    """
    news_date = _parse_date(date)
    pipeline = _build_puzzle_pipeline(seed=seed)
    try:
        result = pipeline.generate_puzzle(news_date, refresh=refresh, seed=seed)
    except RuntimeError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc

    if result.failure is not None:
        typer.echo(f"construction failed for {news_date}: {result.failure.model_dump()}")
        raise typer.Exit(code=1)
    typer.echo(f"puzzle draft for {news_date}: {result.stats.model_dump()}")


@app.command(name="inspect-puzzle")
def inspect_puzzle(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
) -> None:
    """Show the cached draft puzzle for --date, read-only."""
    news_date = _parse_date(date)
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    result = store.load_puzzle_draft(news_date)
    if result is None:
        typer.echo(f"no puzzle draft cached for {news_date}; run generate-puzzle first")
        raise typer.Exit(code=1)

    if result.failure is not None:
        typer.echo(f"construction failed: {result.failure.model_dump()}")
        raise typer.Exit(code=1)

    puzzle = result.puzzle
    typer.echo(f"stats: {result.stats.model_dump()}")
    for row in puzzle.grid:
        typer.echo(f"  {row}")
    for w in puzzle.words:
        typer.echo(f"  {w.id:<4} {w.direction:<7} {w.answer:<9} [{w.topic}] {w.clue}")


if __name__ == "__main__":
    app()
