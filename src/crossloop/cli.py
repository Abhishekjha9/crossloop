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
from crossloop.held_out_eval import (
    EvaluationOrchestrator,
    EvaluationRunError,
    estimate_evaluation_quota,
)
from crossloop.learning.engine import LearningEngine
from crossloop.llm import (
    LLMQuotaExhaustedError,
    create_component_provider,
    register_default_providers,
)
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
from crossloop.player import CrosswordPlayerAgent, GameSimulationPipeline, PlayerExecutionError
from crossloop.player.prompts import PROMPT_VERSION as PLAYER_PROMPT_VERSION
from crossloop.schemas.construction import ConstructionResult
from crossloop.schemas.gameplay import PlayTelemetry
from crossloop.schemas.learning import LearningState
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle
from crossloop.storage import LearningStore, NewsStore
from crossloop.training import (
    TrainingOrchestrator,
    TrainingRunError,
    estimate_training_quota,
    player_config_hash,
)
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
        if not (settings.api_key or settings.extraction_api_key):
            raise typer.BadParameter(
                "no LLM API key configured (set CROSSLOOP_API_KEY / .env) -- "
                "required for extract-facts and prepare-news"
            )
        register_default_providers()
        extractor = FactExtractor(
            create_component_provider("extraction", settings),
            batch_max_items=settings.extraction_batch_max_items,
            batch_max_chars=settings.extraction_batch_max_chars,
        )

    return NewsPipeline(source=source, store=store, validator=validator, extractor=extractor)


def _build_clue_pipeline() -> CluePipeline:
    settings = get_settings()
    if not (settings.api_key or settings.generation_api_key):
        raise typer.BadParameter(
            "no LLM API key configured (set CROSSLOOP_API_KEY / .env) -- "
            "required for generate-clues"
        )
    if (
        settings.verification_llm_provider == "openai_compatible"
        and not settings.verification_api_key
    ):
        raise typer.BadParameter(
            "no verification provider API key configured (set "
            "CROSSLOOP_VERIFICATION_API_KEY / .env) -- required for generate-clues"
        )
    register_default_providers()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    generation_llm = create_component_provider("generation", settings)
    verification_llm = create_component_provider("verification", settings)
    agent = ClueGenerationAgent(
        generator=ClueGenerator(
            generation_llm,
            max_source_chars=settings.clue_prompt_max_source_chars,
            batch_max_items=settings.generation_batch_max_items,
            batch_max_chars=settings.generation_batch_max_chars,
        ),
        validator=ClueValidator(),
        verifier=SemanticVerifier(
            verification_llm,
            max_source_chars=settings.clue_prompt_max_source_chars,
            batch_max_items=settings.verification_batch_max_items,
            batch_max_chars=settings.verification_batch_max_chars,
        ),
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
    return PuzzlePipeline(store=store, agent=agent, learning_store=_build_learning_store())


def _parse_date(value: str) -> date_type:
    try:
        return date_type.fromisoformat(value)
    except ValueError as exc:
        raise typer.BadParameter(f"{value!r} is not a valid ISO date (YYYY-MM-DD)") from exc


def _load_puzzle_from_path(path: Path) -> CrosswordPuzzle:
    """Accepts either a `puzzle_draft.json` (ConstructionResult) or a plain
    official-dict-shaped puzzle JSON (e.g. an exported/sample puzzle).
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if {"puzzle", "stats", "failure"} & set(data):
        result = ConstructionResult.model_validate(data)
        if result.puzzle is None:
            raise typer.BadParameter(f"{path} has no constructed puzzle (construction failed)")
        return result.puzzle
    return CrosswordPuzzle.model_validate(data)


def _build_learning_store() -> LearningStore:
    settings = get_settings()
    return LearningStore(settings.db_path)


def _build_player_pipeline() -> GameSimulationPipeline:
    settings = get_settings()
    if not (settings.api_key or settings.player_api_key):
        raise typer.BadParameter(
            "no LLM API key configured (set CROSSLOOP_API_KEY / .env) -- required for play/simulate"
        )
    register_default_providers()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    llm = create_component_provider("player", settings)
    player = CrosswordPlayerAgent(
        llm,
        max_response_retries=settings.player_max_response_retries,
        context_max_chars_per_article=settings.player_context_max_chars_per_article,
        context_max_total_full_chars=settings.player_context_max_total_full_chars,
    )
    return GameSimulationPipeline(
        store=store,
        player=player,
        model_name=llm.model_name,
        prompt_version=PLAYER_PROMPT_VERSION,
    )


def _build_training_orchestrator(seed: int | None = None) -> TrainingOrchestrator:
    settings = get_settings()
    news_pipeline = _build_pipeline(with_llm=True)
    clue_pipeline = _build_clue_pipeline()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    search_config = SearchConfig(
        seed=seed if seed is not None else settings.random_seed,
        max_iterations=settings.puzzle_max_iterations,
        max_backtracks=settings.puzzle_max_backtracks,
        max_restarts=settings.puzzle_max_restarts,
        max_layouts=settings.puzzle_max_layouts,
    )
    creator_agent = NewsCreatorAgent(constructor=PuzzleConstructor(), search_config=search_config)
    player_pipeline = _build_player_pipeline()
    config_hash = player_config_hash(
        settings.model_name,
        PLAYER_PROMPT_VERSION,
        settings.player_max_response_retries,
        settings.player_context_max_chars_per_article,
        settings.player_context_max_total_full_chars,
    )
    held_out = {_parse_date(d) for d in settings.held_out_eval_dates}
    return TrainingOrchestrator(
        news_store=store,
        news_pipeline=news_pipeline,
        clue_pipeline=clue_pipeline,
        creator_agent=creator_agent,
        player_pipeline=player_pipeline,
        runs_dir=settings.training_runs_dir,
        player_config_hash=config_hash,
        random_seed=settings.random_seed,
        held_out_eval_dates=held_out,
    )


def _build_evaluation_orchestrator(seed: int | None = None) -> EvaluationOrchestrator:
    settings = get_settings()
    news_pipeline = _build_pipeline(with_llm=True)
    clue_pipeline = _build_clue_pipeline()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    search_config = SearchConfig(
        seed=seed if seed is not None else settings.random_seed,
        max_iterations=settings.puzzle_max_iterations,
        max_backtracks=settings.puzzle_max_backtracks,
        max_restarts=settings.puzzle_max_restarts,
        max_layouts=settings.puzzle_max_layouts,
    )
    creator_agent = NewsCreatorAgent(constructor=PuzzleConstructor(), search_config=search_config)
    player_pipeline = _build_player_pipeline()
    config_hash = player_config_hash(
        settings.model_name,
        PLAYER_PROMPT_VERSION,
        settings.player_max_response_retries,
        settings.player_context_max_chars_per_article,
        settings.player_context_max_total_full_chars,
    )
    held_out = {_parse_date(d) for d in settings.held_out_eval_dates}
    return EvaluationOrchestrator(
        news_store=store,
        news_pipeline=news_pipeline,
        clue_pipeline=clue_pipeline,
        creator_agent=creator_agent,
        player=player_pipeline.player,
        model_name=settings.model_name,
        prompt_version=PLAYER_PROMPT_VERSION,
        runs_dir=settings.evaluation_runs_dir,
        training_runs_dir=settings.training_runs_dir,
        player_config_hash=config_hash,
        random_seed=settings.random_seed,
        designated_held_out_dates=held_out,
    )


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


@app.command()
def play(
    puzzle: Path = typer.Option(  # noqa: B008
        ..., "--puzzle", exists=True, readable=True, help="Path to a puzzle JSON"
    ),
    persona: str = typer.Option(..., "--persona", help=f"One of: {', '.join(PERSONAS)}"),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache; replay this persona"),
) -> None:
    """Play one persona against --puzzle, reading the same-day cached news."""
    if persona not in PERSONAS:
        raise typer.BadParameter(f"{persona!r} must be one of: {', '.join(PERSONAS)}")
    crossword = _load_puzzle_from_path(puzzle)
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    acquisition = store.load_acquisition(crossword.news_date)
    if acquisition is None:
        typer.echo(f"no ingested articles cached for {crossword.news_date}; run ingest first")
        raise typer.Exit(code=1)

    pipeline = _build_player_pipeline()
    try:
        session = asyncio.run(
            pipeline.play_persona(crossword, persona, acquisition.articles, refresh=refresh)
        )
    except PlayerExecutionError as exc:
        typer.echo(f"player execution failed: {exc}")
        raise typer.Exit(code=1) from exc

    typer.echo(session.result.model_dump_json(indent=2))
    typer.echo(
        f"telemetry: llm_requests={session.telemetry.llm_requests} "
        f"total_tokens={session.telemetry.total_tokens} "
        f"latency={session.telemetry.total_latency_seconds:.2f}s"
    )


@app.command()
def simulate(
    puzzle: Path = typer.Option(  # noqa: B008
        ..., "--puzzle", exists=True, readable=True, help="Path to a puzzle JSON"
    ),
    output: Path | None = typer.Option(  # noqa: B008
        None, "--output", help="Where to write the official JSON (default: CROSSLOOP_OUTPUT_DIR)"
    ),
    refresh: bool = typer.Option(False, "--refresh", help="Ignore cache; replay all personas"),
) -> None:
    """Play all three personas independently and export the official puzzle JSON."""
    crossword = _load_puzzle_from_path(puzzle)
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)
    acquisition = store.load_acquisition(crossword.news_date)
    if acquisition is None:
        typer.echo(f"no ingested articles cached for {crossword.news_date}; run ingest first")
        raise typer.Exit(code=1)

    pipeline = _build_player_pipeline()
    try:
        simulation = asyncio.run(
            pipeline.simulate_all(crossword, acquisition.articles, refresh=refresh)
        )
    except PlayerExecutionError as exc:
        typer.echo(f"player execution failed: {exc}")
        raise typer.Exit(code=1) from exc

    final_puzzle = crossword.model_copy(update={"plays": simulation.plays})
    official = final_puzzle.to_official_dict()
    errors = check(official)

    out_path = output or (settings.output_dir / f"{crossword.puzzle_id}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(official, indent=2), encoding="utf-8")

    for play_result in simulation.plays:
        typer.echo(
            f"{play_result.persona}: "
            f"words_solved={play_result.words_solved} gave_up={play_result.gave_up}"
        )
    typer.echo(f"wrote {out_path}")
    typer.echo(f"official checker: {'PASS' if not errors else 'FAIL'}")
    for message in errors:
        typer.echo(f"  - {message}")
    if errors:
        raise typer.Exit(code=1)


@app.command()
def train(
    date: str = typer.Option(..., "--date", help="ISO news date, YYYY-MM-DD"),
    round_id: str | None = typer.Option(
        None, "--round-id", help="Defaults to the puzzle_id for that date"
    ),
) -> None:
    """Train the adaptive difficulty model from one date's real gameplay.

    Reads the already-cached candidate pool, final puzzle (with plays), and
    per-persona play telemetry for --date; never fabricates or replays
    gameplay. Idempotent: re-running with the same round id is a no-op.
    """
    news_date = _parse_date(date)
    settings = get_settings()
    store = NewsStore(settings.data_dir, held_out_eval_dates=settings.held_out_eval_dates)

    pool = store.load_candidate_pool(news_date)
    puzzle = store.load_final_puzzle(news_date)
    if pool is None or puzzle is None:
        typer.echo(f"no cached candidate pool / final puzzle for {news_date}; run simulate first")
        raise typer.Exit(code=1)

    telemetry_by_persona: dict[str, PlayTelemetry] = {}
    for persona in PERSONAS:
        entry = store.load_play_cache(news_date, persona)
        if entry is not None:
            telemetry_by_persona[persona] = entry.telemetry

    learning_store = _build_learning_store()
    state = learning_store.load()
    rid = round_id or puzzle.puzzle_id
    already_trained = state.has_round(rid) or state.policy.frozen
    updated = LearningEngine().apply_round(
        state, round_id=rid, news_date=news_date, puzzle=puzzle, pool=pool,
        telemetry_by_persona=telemetry_by_persona,
    )  # fmt: skip
    learning_store.save(updated)

    if not already_trained and updated.update_history:
        typer.echo(updated.update_history[-1].explanation)
    else:
        typer.echo(f"round {rid} already trained on (or policy frozen); no change")


@app.command(name="inspect-learning")
def inspect_learning() -> None:
    """Show the current learning state: policy, rounds trained, bucket summary."""
    state = _build_learning_store().load()
    typer.echo(f"round_number={state.round_number} policy_frozen={state.policy.frozen}")
    typer.echo(f"policy: {state.policy.model_dump()}")
    typer.echo(f"rounds trained: {list(state.difficulty_model.observations_by_round)}")
    for record in state.update_history:
        typer.echo(f"  - {record.explanation}")


@app.command(name="reset-learning")
def reset_learning() -> None:
    """Reset all learned state back to the initial prior/neutral policy."""
    _build_learning_store().save(LearningState())
    typer.echo("learning state reset")


@app.command(name="freeze-learning")
def freeze_learning(
    unfreeze: bool = typer.Option(False, "--unfreeze", help="Unfreeze instead of freeze"),
) -> None:
    """Freeze (or unfreeze) the adaptive policy so further rounds stop changing it."""
    learning_store = _build_learning_store()
    state = learning_store.load()
    new_policy = state.policy.model_copy(update={"frozen": not unfreeze})
    learning_store.save(state.model_copy(update={"policy": new_policy}))
    typer.echo(f"policy frozen={not unfreeze}")


@app.command(name="run-training")
def run_training(
    dates: str = typer.Option(..., "--dates", help="5 comma-separated distinct ISO dates"),
    run_id: str = typer.Option(
        ..., "--run-id", help="Isolated run id under CROSSLOOP_TRAINING_RUNS_DIR"
    ),
    resume: bool = typer.Option(False, "--resume", help="Continue a checkpointed run"),
    seed: int | None = typer.Option(None, "--seed", help="Override the construction search seed"),
) -> None:
    """Live: run the autonomous 5-round training loop end-to-end.

    Consumes real LLM API quota (news extraction, clue generation/
    verification, and persona simulation for each of the 5 rounds). Run
    `estimate-training` first to preview expected request volume.
    """
    date_list = [_parse_date(d.strip()) for d in dates.split(",") if d.strip()]
    orchestrator = _build_training_orchestrator(seed=seed)
    try:
        checkpoint = asyncio.run(orchestrator.run(date_list, run_id, resume=resume))
    except LLMQuotaExhaustedError as exc:
        typer.echo(f"QUOTA_PAUSED retry_after_seconds={exc.retry_after_seconds:.1f}: {exc}")
        raise typer.Exit(code=2) from exc
    except TrainingRunError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"run {run_id} {checkpoint.status}: {len(checkpoint.log_entries)}/5 rounds, "
        f"policy frozen={checkpoint.learning_state.policy.frozen}"
    )
    typer.echo(f"artifacts: {orchestrator.runs_dir / run_id}")


@app.command(name="estimate-training")
def estimate_training(
    dates: str = typer.Option(..., "--dates", help="5 comma-separated distinct ISO dates"),
) -> None:
    """Preflight: estimate LLM request volume for run-training. No network/LLM calls."""
    date_list = [_parse_date(d.strip()) for d in dates.split(",") if d.strip()]
    settings = get_settings()
    estimate = estimate_training_quota(len(date_list), settings)
    typer.echo(json.dumps(estimate, indent=2))


@app.command(name="estimate-evaluation")
def estimate_evaluation(
    dates: str = typer.Option(..., "--dates", help="3 comma-separated distinct ISO dates"),
) -> None:
    """Preflight: estimate LLM request volume for evaluate. No network/LLM calls."""
    date_list = [_parse_date(d.strip()) for d in dates.split(",") if d.strip()]
    settings = get_settings()
    estimate = estimate_evaluation_quota(len(date_list), settings)
    typer.echo(json.dumps(estimate, indent=2))


@app.command()
def evaluate(
    training_run: str = typer.Option(..., "--training-run", help="Completed run-training run id"),
    dates: str = typer.Option(..., "--dates", help="3 comma-separated distinct held-out ISO dates"),
    submission_date: str = typer.Option(..., "--submission-date", help="ISO date"),
    run_id: str = typer.Option(..., "--run-id", help="Isolated evaluation run id"),
    resume: bool = typer.Option(False, "--resume", help="Continue a checkpointed evaluation run"),
    seed: int | None = typer.Option(None, "--seed", help="Override the construction search seed"),
) -> None:
    """Live: controlled held-out comparison of the initial vs. frozen trained
    policy on 3 unseen dates, then export final-1/2/3.json from the trained
    variant. Requires an already-completed `run-training` run. Do not launch
    this against genuine submission dates until that training run has
    finished successfully and the dates are confirmed.
    """
    date_list = [_parse_date(d.strip()) for d in dates.split(",") if d.strip()]
    sub_date = _parse_date(submission_date)
    orchestrator = _build_evaluation_orchestrator(seed=seed)
    try:
        checkpoint = asyncio.run(
            orchestrator.run(training_run, date_list, sub_date, run_id, resume=resume)
        )
        settings = get_settings()
        exported = orchestrator.export_final_puzzles(run_id, settings.output_dir)
    except LLMQuotaExhaustedError as exc:
        typer.echo(f"QUOTA_PAUSED retry_after_seconds={exc.retry_after_seconds:.1f}: {exc}")
        raise typer.Exit(code=2) from exc
    except EvaluationRunError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1) from exc

    if checkpoint.summary:
        typer.echo(json.dumps(checkpoint.summary.model_dump(mode="json"), indent=2))
    typer.echo(f"exported: {[str(p) for p in exported]}")


if __name__ == "__main__":
    app()
