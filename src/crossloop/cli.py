"""CrossLoop CLI."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date as date_type
from pathlib import Path

import typer

from crossloop.config import get_settings
from crossloop.llm import create_provider, register_default_providers
from crossloop.news import (
    FactExtractor,
    FactValidator,
    NewsPipeline,
    WikipediaCurrentEventsSource,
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
    source = WikipediaCurrentEventsSource(
        user_agent=settings.news_user_agent,
        request_timeout_seconds=settings.news_request_timeout_seconds,
        min_full_text_chars=settings.news_min_full_text_chars,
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


if __name__ == "__main__":
    app()
