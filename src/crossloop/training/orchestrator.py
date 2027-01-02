"""Autonomous five-round training orchestration.

Sequences the already-built per-date pipelines (news acquisition+extraction,
clue generation, construction, simulation) across five distinct dates,
threading one evolving, run-scoped `LearningState` through them -- without
changing any of those pipelines' own contracts or caching behavior.

Design notes (see the completion report for the full rationale):

* The run-scoped `LearningState` is separate from the global `LearningStore`
  used by `crossloop train`, so a training run never mixes with development
  telemetry (e.g. the 2024-01-01 dev date) and is reproducible independent
  of whatever the global store currently holds.
* Per-date news/fact/clue/puzzle/gameplay caching is still the existing,
  shared, date-keyed `NewsStore` -- reused as-is (see Phase 1-5). Each
  training date is expected to be used by exactly one run; the run
  directory additionally keeps its own copy of each round's final puzzle
  for "isolated, reproducible run outputs" without duplicating the
  underlying news/clue cache.
* A round only updates the learning state after its simulation passes the
  official checker -- never before, and never by replaying/selecting among
  multiple played puzzles (construction happens strictly before
  simulation).
* A failed round is recorded (`RoundFailure`) and raised, never silently
  skipped or fabricated; `--resume` retries the same date using the
  unmodified learning state from before that round.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from crossloop.creator.clue_pipeline import CluePipeline
from crossloop.creator.puzzle_agent import NewsCreatorAgent
from crossloop.learning.bayesian_model import DifficultyModel
from crossloop.llm.base import LLMQuotaExhaustedError
from crossloop.news.pipeline import NewsPipeline
from crossloop.player.simulation import GameSimulationPipeline
from crossloop.schemas.learning import AdaptivePolicy, LearningState
from crossloop.schemas.news import NewsAcquisitionResult
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle
from crossloop.schemas.training_run import (
    RoundFailure,
    RoundLogEntry,
    TrainingCheckpoint,
    TrainingRunManifest,
    target_error,
)
from crossloop.storage.news_store import NewsStore
from crossloop.vendor.check_puzzle import check

DEV_RESERVED_DATE = date(2024, 1, 1)
REQUIRED_DATE_COUNT = 5


class TrainingRunError(RuntimeError):
    """A round failed irrecoverably. Never caught and papered over --
    callers must see this and may retry with --resume after fixing the
    underlying cause (rate limit, credentials, sparse pool, etc.)."""


def player_config_hash(
    model_name: str,
    prompt_version: str,
    max_response_retries: int,
    context_max_chars_per_article: int,
    context_max_total_full_chars: int,
) -> str:
    payload = (
        f"{model_name}|{prompt_version}|{max_response_retries}|"
        f"{context_max_chars_per_article}|{context_max_total_full_chars}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class TrainingOrchestrator:
    def __init__(
        self,
        news_store: NewsStore,
        news_pipeline: NewsPipeline,
        clue_pipeline: CluePipeline,
        creator_agent: NewsCreatorAgent,
        player_pipeline: GameSimulationPipeline,
        runs_dir: Path,
        player_config_hash: str,
        random_seed: int,
        held_out_eval_dates: set[date] | None = None,
    ) -> None:
        self.news_store = news_store
        self.news_pipeline = news_pipeline
        self.clue_pipeline = clue_pipeline
        self.creator_agent = creator_agent
        self.player_pipeline = player_pipeline
        self.runs_dir = runs_dir
        self.player_config_hash = player_config_hash
        self.random_seed = random_seed
        self.held_out_eval_dates = held_out_eval_dates or set()

    # -- persistence -------------------------------------------------

    def _run_dir(self, run_id: str) -> Path:
        d = self.runs_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _checkpoint_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "checkpoint.json"

    def load_checkpoint(self, run_id: str) -> TrainingCheckpoint | None:
        path = self._checkpoint_path(run_id)
        if not path.exists():
            return None
        return TrainingCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))

    def _save_checkpoint(self, checkpoint: TrainingCheckpoint) -> None:
        path = self._checkpoint_path(checkpoint.run_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic on the same filesystem

    def _write_manifest(self, checkpoint: TrainingCheckpoint) -> None:
        manifest = TrainingRunManifest(
            run_id=checkpoint.run_id,
            dates=checkpoint.dates,
            model_name=self.player_pipeline.model_name,
            prompt_version=self.player_pipeline.prompt_version,
            player_config_hash=self.player_config_hash,
            random_seed=self.random_seed,
        )
        (self._run_dir(checkpoint.run_id) / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )

    def _write_policy_snapshot(self, run_id: str, filename: str, policy: AdaptivePolicy) -> None:
        (self._run_dir(run_id) / filename).write_text(
            policy.model_dump_json(indent=2), encoding="utf-8"
        )

    def _save_round_puzzle(self, run_id: str, news_date: date, puzzle: CrosswordPuzzle) -> None:
        puzzles_dir = self._run_dir(run_id) / "puzzles"
        puzzles_dir.mkdir(exist_ok=True)
        (puzzles_dir / f"{news_date.isoformat()}.json").write_text(
            json.dumps(puzzle.to_official_dict(), indent=2), encoding="utf-8"
        )

    def _write_improvement_log(self, checkpoint: TrainingCheckpoint) -> None:
        run_dir = self._run_dir(checkpoint.run_id)
        (run_dir / "improvement_log.json").write_text(
            json.dumps([e.model_dump(mode="json") for e in checkpoint.log_entries], indent=2),
            encoding="utf-8",
        )
        lines = [f"# Improvement log: {checkpoint.run_id}", ""]
        for e in checkpoint.log_entries:
            lines += [
                f"## Round {e.round_number}: {e.news_date} ({e.puzzle_id})",
                f"- observed: {e.observed_scores}  gave_up: {e.gave_up}",
                f"- predicted: {e.predicted_scores}",
                f"- distance from target band: {e.distance_from_target}",
                f"- topics: {e.topic_distribution}  depth: {e.depth_distribution}  "
                f"style: {e.style_distribution}",
                f"- posterior: {e.posterior_summary}",
                f"- policy: {e.policy_before.direction} -> {e.policy_after.direction}",
                f"- {e.explanation}",
                f"- official checker: {'PASS' if e.official_checker_passed else 'FAIL'}",
                f"- source articles: {e.source_article_count}  llm_requests: {e.llm_requests}  "
                f"latency: {e.total_latency_seconds:.1f}s",
                "",
            ]
        (run_dir / "improvement_log.md").write_text("\n".join(lines), encoding="utf-8")

    # -- validation ----------------------------------------------------

    def _validate_dates(self, dates: list[date]) -> None:
        if len(dates) != REQUIRED_DATE_COUNT:
            raise TrainingRunError(
                f"need exactly {REQUIRED_DATE_COUNT} distinct training dates, got {len(dates)}"
            )
        if len(set(dates)) != REQUIRED_DATE_COUNT:
            raise TrainingRunError("training dates must be distinct")
        for d in dates:
            if d == DEV_RESERVED_DATE:
                raise TrainingRunError(
                    f"{d} is the reserved development date; excluded from training runs"
                )
            if d in self.held_out_eval_dates:
                raise TrainingRunError(
                    f"{d} is a held-out evaluation date; never used for training"
                )

    # -- orchestration --------------------------------------------------

    async def run(
        self, dates: list[date], run_id: str, *, resume: bool = False
    ) -> TrainingCheckpoint:
        self._validate_dates(dates)
        existing = self.load_checkpoint(run_id)

        if existing is not None:
            if not resume:
                raise TrainingRunError(
                    f"run {run_id!r} already has a checkpoint; pass --resume to continue it "
                    "or choose a new --run-id"
                )
            if existing.dates != dates:
                raise TrainingRunError(
                    f"--resume run {run_id!r} was started with different dates "
                    f"({existing.dates}); cannot change dates mid-run"
                )
            if existing.player_config_hash != self.player_config_hash:
                raise TrainingRunError(
                    f"player configuration changed since run {run_id!r} started "
                    f"({existing.player_config_hash} != {self.player_config_hash}); "
                    "player model/prompt/config must stay fixed across a training run"
                )
            checkpoint = existing
        elif resume:
            raise TrainingRunError(f"--resume given but run {run_id!r} has no checkpoint to resume")
        else:
            initial_policy = AdaptivePolicy()
            checkpoint = TrainingCheckpoint(
                run_id=run_id,
                dates=dates,
                player_config_hash=self.player_config_hash,
                initial_policy=initial_policy,
                learning_state=LearningState(policy=initial_policy),
            )
            self._write_manifest(checkpoint)
            self._write_policy_snapshot(run_id, "policy_initial.json", initial_policy)
            self._save_checkpoint(checkpoint)

        for round_number, news_date in enumerate(dates, start=1):
            if news_date in checkpoint.completed_dates:
                continue
            try:
                entry, updated_state = await self._run_round(
                    run_id, round_number, news_date, checkpoint.learning_state
                )
            except LLMQuotaExhaustedError:
                # Not a round failure: a provider's quota was exhausted with
                # a known reset time. Checkpoint status is left untouched
                # (still "in_progress"/"failed" from before, never
                # overwritten here) -- any partial clue-generation progress
                # was already persisted incrementally via the clue
                # checkpoint, so --resume repeats nothing that succeeded.
                raise
            except Exception as exc:
                failure = RoundFailure(news_date=news_date, stage="round", error=str(exc))
                checkpoint = checkpoint.model_copy(update={"failure": failure, "status": "failed"})
                self._save_checkpoint(checkpoint)
                raise TrainingRunError(
                    f"round {round_number} ({news_date}) failed: {exc}; fix the underlying "
                    "issue and re-run with --resume to retry this round"
                ) from exc

            checkpoint = checkpoint.model_copy(
                update={
                    "learning_state": updated_state,
                    "completed_dates": [*checkpoint.completed_dates, news_date],
                    "log_entries": [*checkpoint.log_entries, entry],
                    "failure": None,
                    "status": "in_progress",
                }
            )
            self._save_checkpoint(checkpoint)
            self._write_improvement_log(checkpoint)

        final_policy = checkpoint.learning_state.policy.model_copy(update={"frozen": True})
        final_state = checkpoint.learning_state.model_copy(update={"policy": final_policy})
        checkpoint = checkpoint.model_copy(
            update={"learning_state": final_state, "status": "completed"}
        )
        self._save_checkpoint(checkpoint)
        self._write_policy_snapshot(run_id, "policy_final.json", final_policy)
        self._write_improvement_log(checkpoint)
        return checkpoint

    async def _run_round(
        self, run_id: str, round_number: int, news_date: date, learning_state: LearningState
    ) -> tuple[RoundLogEntry, LearningState]:
        fact_bank = await self.news_pipeline.prepare_news(news_date)
        acquisition = self.news_store.load_acquisition(news_date)
        if acquisition is None:
            raise TrainingRunError(f"no acquisition cached for {news_date} after prepare_news")

        pool = await self.clue_pipeline.generate_clues(news_date)

        result = self.creator_agent.create_puzzle(
            news_date, pool, acquisition.articles, learning_state
        )
        if result.puzzle is None:
            raise TrainingRunError(f"construction failed for {news_date}: {result.failure}")
        self.news_store.save_puzzle_draft(result)

        simulation = await self.player_pipeline.simulate_all(result.puzzle, acquisition.articles)
        final_puzzle = self.news_store.load_final_puzzle(news_date)
        if final_puzzle is None:
            raise TrainingRunError(f"no final puzzle persisted for {news_date} after simulation")

        errors = check(final_puzzle.to_official_dict())
        if errors:
            raise TrainingRunError(f"official checker failed for {news_date}: {errors}")

        telemetry_by_persona = {t.persona: t for t in simulation.telemetry}
        updated_state = self.creator_agent.update_from_round(
            learning_state,
            final_puzzle,
            candidate_pool=pool,
            telemetry_by_persona=telemetry_by_persona,
        )

        self._save_round_puzzle(run_id, news_date, final_puzzle)
        entry = self._build_log_entry(
            round_number,
            news_date,
            result,
            final_puzzle,
            simulation,
            acquisition,
            fact_bank,
            pool,
            learning_state,
            updated_state,
        )
        return entry, updated_state

    def _build_log_entry(
        self,
        round_number: int,
        news_date: date,
        result,
        final_puzzle: CrosswordPuzzle,
        simulation,
        acquisition: NewsAcquisitionResult,
        fact_bank,
        pool,
        learning_state: LearningState,
        updated_state: LearningState,
    ) -> RoundLogEntry:
        predicted_scores = (
            dict(result.stats.best_score.predicted_scores)
            if result.stats and result.stats.best_score and result.stats.best_score.predicted_scores
            else {}
        )
        observed_scores = {p.persona: p.words_solved for p in simulation.plays}
        gave_up = {p.persona: p.gave_up for p in simulation.plays}
        distance = {persona: target_error(score) for persona, score in observed_scores.items()}

        topic_dist: dict[str, int] = {}
        depth_dist: dict[str, int] = {}
        style_dist: dict[str, int] = {}
        for w in final_puzzle.words:
            topic_dist[w.topic] = topic_dist.get(w.topic, 0) + 1
            if w.depth:
                depth_dist[w.depth] = depth_dist.get(w.depth, 0) + 1
            if w.style:
                style_dist[w.style] = style_dist.get(w.style, 0) + 1

        personas = tuple(PERSONAS)
        before_model = DifficultyModel(learning_state.difficulty_model, personas)
        after_model = DifficultyModel(updated_state.difficulty_model, personas)
        before_mean = before_model.buckets["global"].mean
        after_mean = after_model.buckets["global"].mean

        record = updated_state.update_history[-1]

        sim_requests = sum(t.llm_requests for t in simulation.telemetry)
        llm_requests = fact_bank.stats.llm_requests + pool.stats.llm_requests + sim_requests
        latency = (
            fact_bank.stats.total_latency_seconds
            + pool.stats.total_latency_seconds
            + sum(t.total_latency_seconds for t in simulation.telemetry)
        )

        return RoundLogEntry(
            round_number=round_number,
            news_date=news_date,
            puzzle_id=final_puzzle.puzzle_id,
            predicted_scores=predicted_scores,
            observed_scores=observed_scores,
            gave_up=gave_up,
            distance_from_target=distance,
            topic_distribution=topic_dist,
            depth_distribution=depth_dist,
            style_distribution=style_dist,
            posterior_summary={"global_mean_before": before_mean, "global_mean_after": after_mean},
            policy_before=learning_state.policy,
            policy_after=updated_state.policy,
            policy_changes=record.policy_changes,
            explanation=record.explanation,
            source_article_count=len(acquisition.articles),
            total_latency_seconds=round(latency, 3),
            llm_requests=llm_requests,
            official_checker_passed=True,
            checker_errors=[],
        )
