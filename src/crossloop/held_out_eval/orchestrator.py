"""Controlled held-out evaluation: initial vs. frozen trained creator policy.

Reuses the same per-date news/fact/clue pipelines as training (Phase 7),
but deliberately does NOT reuse `GameSimulationPipeline`/`NewsStore`'s
puzzle-draft/final/play-cache slots for gameplay -- those are keyed by date
only, and here each date needs *two* independently constructed and played
puzzles (baseline vs. trained). Gameplay and puzzle artifacts are instead
persisted per (date, variant) under the evaluation run's own directory.

Never updates either policy (no `apply_round`/`update_from_round` call
anywhere in this module), never constructs more than one puzzle per
variant per date, and never re-runs construction after seeing scores.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from crossloop.construction.puzzle_constructor import best_clue_by_answer
from crossloop.creator.clue_pipeline import CluePipeline
from crossloop.creator.puzzle_agent import NewsCreatorAgent
from crossloop.llm.base import LLMQuotaExhaustedError
from crossloop.news.pipeline import NewsPipeline
from crossloop.player.agent import PlayerAgent
from crossloop.player.simulation import run_persona
from crossloop.schemas.clue import CandidatePool
from crossloop.schemas.evaluation_run import (
    DateComparison,
    EvaluationCheckpoint,
    EvaluationRunManifest,
    EvaluationSummary,
    PuzzleRunRecord,
)
from crossloop.schemas.learning import AdaptivePolicy, LearningState
from crossloop.schemas.news import NewsAcquisitionResult
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.training_run import RoundFailure, TrainingCheckpoint, target_error
from crossloop.storage.news_store import NewsStore
from crossloop.vendor.check_puzzle import check

DEV_RESERVED_DATE = date(2024, 1, 1)
REQUIRED_DATE_COUNT = 3


class EvaluationRunError(RuntimeError):
    """An evaluation round/date failed irrecoverably. Never swallowed."""


class EvaluationOrchestrator:
    def __init__(
        self,
        news_store: NewsStore,
        news_pipeline: NewsPipeline,
        clue_pipeline: CluePipeline,
        creator_agent: NewsCreatorAgent,
        player: PlayerAgent,
        model_name: str,
        prompt_version: str,
        runs_dir: Path,
        training_runs_dir: Path,
        player_config_hash: str,
        random_seed: int,
        designated_held_out_dates: set[date] | None = None,
    ) -> None:
        self.news_store = news_store
        self.news_pipeline = news_pipeline
        self.clue_pipeline = clue_pipeline
        self.creator_agent = creator_agent
        self.player = player
        self.model_name = model_name
        self.prompt_version = prompt_version
        self.runs_dir = runs_dir
        self.training_runs_dir = training_runs_dir
        self.player_config_hash = player_config_hash
        self.random_seed = random_seed
        self.designated_held_out_dates = designated_held_out_dates or set()

    # -- persistence -----------------------------------------------------

    def _run_dir(self, run_id: str) -> Path:
        d = self.runs_dir / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _checkpoint_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "checkpoint.json"

    def load_checkpoint(self, run_id: str) -> EvaluationCheckpoint | None:
        path = self._checkpoint_path(run_id)
        if not path.exists():
            return None
        return EvaluationCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))

    def _save_checkpoint(self, checkpoint: EvaluationCheckpoint) -> None:
        path = self._checkpoint_path(checkpoint.run_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def _record_path(self, run_id: str, news_date: date, variant: str) -> Path:
        d = self._run_dir(run_id) / "records"
        d.mkdir(exist_ok=True)
        return d / f"{news_date.isoformat()}-{variant}.json"

    def _puzzle_path(self, run_id: str, news_date: date, variant: str) -> Path:
        d = self._run_dir(run_id) / "puzzles"
        d.mkdir(exist_ok=True)
        return d / f"{news_date.isoformat()}-{variant}.json"

    def _load_training_checkpoint(self, training_run_id: str) -> TrainingCheckpoint:
        path = self.training_runs_dir / training_run_id / "checkpoint.json"
        if not path.exists():
            raise EvaluationRunError(f"no training run {training_run_id!r} found at {path}")
        checkpoint = TrainingCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        if checkpoint.status != "completed":
            raise EvaluationRunError(
                f"training run {training_run_id!r} has not completed all 5 rounds "
                f"(status={checkpoint.status!r})"
            )
        if not checkpoint.learning_state.policy.frozen:
            raise EvaluationRunError(
                f"training run {training_run_id!r}'s final policy is not frozen"
            )
        return checkpoint

    # -- validation --------------------------------------------------------

    def _validate(
        self,
        dates: list[date],
        submission_date: date,
        training_checkpoint: TrainingCheckpoint,
    ) -> None:
        if len(dates) != REQUIRED_DATE_COUNT or len(set(dates)) != REQUIRED_DATE_COUNT:
            raise EvaluationRunError(
                f"need exactly {REQUIRED_DATE_COUNT} distinct held-out dates, got {dates}"
            )
        for d in dates:
            if d == DEV_RESERVED_DATE:
                raise EvaluationRunError(f"{d} is the reserved development date")
            if d in training_checkpoint.dates:
                raise EvaluationRunError(
                    f"{d} was used during training run {training_checkpoint.run_id!r}; "
                    "evaluation dates must be unseen"
                )
        designated = self.designated_held_out_dates
        if designated and not set(dates).issubset(designated):
            raise EvaluationRunError(
                f"dates {dates} are not a subset of the designated held-out dates "
                f"{sorted(self.designated_held_out_dates)}"
            )
        if (submission_date - timedelta(days=1)) not in dates:
            raise EvaluationRunError(
                f"one of {dates} must equal submission_date - 1 day ({submission_date})"
            )

    # -- orchestration -------------------------------------------------------

    async def run(
        self,
        training_run_id: str,
        dates: list[date],
        submission_date: date,
        run_id: str,
        *,
        resume: bool = False,
    ) -> EvaluationCheckpoint:
        training_checkpoint = self._load_training_checkpoint(training_run_id)
        self._validate(dates, submission_date, training_checkpoint)

        initial_policy = training_checkpoint.initial_policy
        final_policy = training_checkpoint.learning_state.policy

        existing = self.load_checkpoint(run_id)
        if existing is not None:
            if not resume:
                raise EvaluationRunError(
                    f"evaluation run {run_id!r} already has a checkpoint; pass --resume or "
                    "choose a new --run-id"
                )
            if existing.dates != dates or existing.training_run_id != training_run_id:
                raise EvaluationRunError(
                    f"--resume run {run_id!r} was started with different dates/training run"
                )
            if existing.player_config_hash != self.player_config_hash:
                raise EvaluationRunError(
                    f"player configuration changed since run {run_id!r} started"
                )
            if existing.initial_policy != initial_policy or existing.final_policy != final_policy:
                raise EvaluationRunError(
                    f"training run {training_run_id!r}'s policies changed since run "
                    f"{run_id!r} started -- initial/final policies must stay immutable"
                )
            checkpoint = existing
        elif resume:
            raise EvaluationRunError(f"--resume given but run {run_id!r} has no checkpoint")
        else:
            checkpoint = EvaluationCheckpoint(
                run_id=run_id,
                training_run_id=training_run_id,
                dates=dates,
                submission_date=submission_date,
                initial_policy=initial_policy,
                final_policy=final_policy,
                player_config_hash=self.player_config_hash,
            )
            self._write_manifest(checkpoint)
            (self._run_dir(run_id) / "policy_initial.json").write_text(
                initial_policy.model_dump_json(indent=2), encoding="utf-8"
            )
            (self._run_dir(run_id) / "policy_final.json").write_text(
                final_policy.model_dump_json(indent=2), encoding="utf-8"
            )
            self._save_checkpoint(checkpoint)

        for idx, news_date in enumerate(dates, start=1):
            if any(c.news_date == news_date for c in checkpoint.comparisons):
                continue
            try:
                comparison = await self._run_date(
                    run_id, idx, news_date, initial_policy, final_policy, training_checkpoint
                )
            except LLMQuotaExhaustedError:
                # Not a failure: propagate so the caller can pause for the
                # provider's actual reset time and retry, repeating nothing
                # that already succeeded (clue generation is checkpointed).
                raise
            except Exception as exc:
                failure = RoundFailure(news_date=news_date, stage="evaluate", error=str(exc))
                checkpoint = checkpoint.model_copy(update={"failure": failure, "status": "failed"})
                self._save_checkpoint(checkpoint)
                raise EvaluationRunError(
                    f"evaluation for {news_date} failed: {exc}; fix the underlying issue "
                    "and re-run with --resume"
                ) from exc

            checkpoint = checkpoint.model_copy(
                update={
                    "comparisons": [*checkpoint.comparisons, comparison],
                    "failure": None,
                    "status": "in_progress",
                }
            )
            self._save_checkpoint(checkpoint)

        summary = self._build_summary(checkpoint.dates, checkpoint.comparisons)
        checkpoint = checkpoint.model_copy(update={"summary": summary, "status": "completed"})
        self._save_checkpoint(checkpoint)
        self._write_report(checkpoint)
        return checkpoint

    async def _run_variant(
        self,
        run_id: str,
        news_date: date,
        variant: str,
        puzzle_id: str,
        pool: CandidatePool,
        acquisition: NewsAcquisitionResult,
        learning_state: LearningState,
    ) -> PuzzleRunRecord:
        record_path = self._record_path(run_id, news_date, variant)
        if record_path.exists():
            return PuzzleRunRecord.model_validate_json(record_path.read_text(encoding="utf-8"))

        result = self.creator_agent.create_puzzle(
            news_date, pool, acquisition.articles, learning_state
        )
        if result.puzzle is None:
            raise EvaluationRunError(
                f"{variant} construction failed for {news_date}: {result.failure}"
            )
        puzzle = result.puzzle.model_copy(update={"puzzle_id": puzzle_id})

        sessions = [
            await run_persona(puzzle, PERSONAS[name], acquisition.articles, self.player)
            for name in PERSONAS
        ]
        final_puzzle = puzzle.model_copy(update={"plays": [s.result for s in sessions]})
        errors = check(final_puzzle.to_official_dict())

        self._puzzle_path(run_id, news_date, variant).write_text(
            json.dumps(final_puzzle.to_official_dict(), indent=2), encoding="utf-8"
        )

        observed_scores = {s.result.persona: s.result.words_solved for s in sessions}
        gave_up = {s.result.persona: s.result.gave_up for s in sessions}
        target_errors = {p: target_error(score) for p, score in observed_scores.items()}

        topic_dist: dict[str, int] = {}
        depth_dist: dict[str, int] = {}
        style_dist: dict[str, int] = {}
        for w in final_puzzle.words:
            topic_dist[w.topic] = topic_dist.get(w.topic, 0) + 1
            if w.depth:
                depth_dist[w.depth] = depth_dist.get(w.depth, 0) + 1
            if w.style:
                style_dist[w.style] = style_dist.get(w.style, 0) + 1

        record = PuzzleRunRecord(
            variant=variant,
            news_date=news_date,
            puzzle_id=puzzle_id,
            observed_scores=observed_scores,
            gave_up=gave_up,
            target_errors=target_errors,
            official_checker_passed=not errors,
            checker_errors=errors,
            topic_distribution=topic_dist,
            depth_distribution=depth_dist,
            style_distribution=style_dist,
            unique_source_articles=len({w.source.url for w in final_puzzle.words}),
            construction_latency_seconds=result.stats.elapsed_seconds if result.stats else 0.0,
            simulation_llm_requests=sum(s.telemetry.llm_requests for s in sessions),
            simulation_latency_seconds=sum(s.telemetry.total_latency_seconds for s in sessions),
        )
        if errors:
            raise EvaluationRunError(f"{variant} puzzle for {news_date} failed checker: {errors}")
        record_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        return record

    async def _run_date(
        self,
        run_id: str,
        idx: int,
        news_date: date,
        initial_policy: AdaptivePolicy,
        final_policy: AdaptivePolicy,
        training_checkpoint: TrainingCheckpoint,
    ) -> DateComparison:
        await self.news_pipeline.prepare_news(news_date, allow_eval_access=True)
        acquisition = self.news_store.load_acquisition(news_date, allow_eval_access=True)
        if acquisition is None:
            raise EvaluationRunError(f"no acquisition cached for {news_date} after prepare_news")
        pool = await self.clue_pipeline.generate_clues(news_date, allow_eval_access=True)

        baseline_record = await self._run_variant(
            run_id, news_date, "baseline", f"baseline-{idx}", pool, acquisition,
            LearningState(policy=initial_policy),
        )  # fmt: skip
        trained_record = await self._run_variant(
            run_id, news_date, "trained", f"final-{idx}", pool, acquisition,
            training_checkpoint.learning_state,
        )  # fmt: skip

        baseline_selection = best_clue_by_answer(pool, None)
        trained_selection = best_clue_by_answer(pool, final_policy)
        differences = sum(
            1
            for answer, candidate in trained_selection.items()
            if baseline_selection.get(answer) != candidate
        )

        return DateComparison(
            news_date=news_date,
            baseline=baseline_record,
            trained=trained_record,
            candidate_selection_differences=differences,
            candidate_pool_note=(
                f"policy direction={final_policy.direction}, "
                f"prefer_depth={final_policy.prefer_depth}, "
                f"familiarity_bias={final_policy.familiarity_bias:.2f}; "
                f"{differences} of {len(trained_selection)} answers got a different clue "
                "variant than pure quality-ranking would have picked"
            ),
        )

    def _build_summary(
        self, dates: list[date], comparisons: list[DateComparison]
    ) -> EvaluationSummary:
        def _metrics(records: list[PuzzleRunRecord]) -> tuple[float, float, float]:
            errors = [e for r in records for e in r.target_errors.values()]
            in_band = sum(1 for e in errors if e == 0.0)
            give_ups = sum(1 for r in records for v in r.gave_up.values() if v)
            total_plays = sum(len(r.gave_up) for r in records)
            pct_in_band = 100.0 * in_band / len(errors) if errors else 0.0
            mean_error = sum(errors) / len(errors) if errors else 0.0
            give_up_rate = give_ups / total_plays if total_plays else 0.0
            return pct_in_band, mean_error, give_up_rate

        baseline_records = [c.baseline for c in comparisons]
        trained_records = [c.trained for c in comparisons]
        b_pct, b_err, b_giveup = _metrics(baseline_records)
        t_pct, t_err, t_giveup = _metrics(trained_records)

        return EvaluationSummary(
            dates=dates,
            baseline_pct_in_band=round(b_pct, 1),
            trained_pct_in_band=round(t_pct, 1),
            baseline_mean_target_error=round(b_err, 3),
            trained_mean_target_error=round(t_err, 3),
            improvement_mean_target_error=round(b_err - t_err, 3),
            improvement_pct_in_band=round(t_pct - b_pct, 1),
            baseline_give_up_rate=round(b_giveup, 3),
            trained_give_up_rate=round(t_giveup, 3),
        )

    # -- artifacts -----------------------------------------------------------

    def _write_manifest(self, checkpoint: EvaluationCheckpoint) -> None:
        manifest = EvaluationRunManifest(
            run_id=checkpoint.run_id,
            training_run_id=checkpoint.training_run_id,
            dates=checkpoint.dates,
            submission_date=checkpoint.submission_date,
            model_name=self.model_name,
            prompt_version=self.prompt_version,
            player_config_hash=self.player_config_hash,
            random_seed=self.random_seed,
        )
        (self._run_dir(checkpoint.run_id) / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )

    def _write_report(self, checkpoint: EvaluationCheckpoint) -> None:
        run_dir = self._run_dir(checkpoint.run_id)
        summary_dump = checkpoint.summary.model_dump(mode="json") if checkpoint.summary else None
        (run_dir / "comparison_report.json").write_text(
            json.dumps(
                {
                    "summary": summary_dump,
                    "comparisons": [c.model_dump(mode="json") for c in checkpoint.comparisons],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        lines = [f"# Evaluation report: {checkpoint.run_id}", ""]
        if checkpoint.summary:
            s = checkpoint.summary
            lines += [
                f"- dates: {s.dates}",
                f"- % in 5-6 band: baseline {s.baseline_pct_in_band}% -> "
                f"trained {s.trained_pct_in_band}% (change {s.improvement_pct_in_band:+.1f} pts)",
                f"- mean target error: baseline {s.baseline_mean_target_error} -> "
                f"trained {s.trained_mean_target_error} "
                f"(improvement {s.improvement_mean_target_error:+.3f})",
                f"- give-up rate: baseline {s.baseline_give_up_rate} -> "
                f"trained {s.trained_give_up_rate}",
                f"- {s.sample_size_note}",
                "",
            ]
        for c in checkpoint.comparisons:
            b_checker = "PASS" if c.baseline.official_checker_passed else "FAIL"
            t_checker = "PASS" if c.trained.official_checker_passed else "FAIL"
            lines += [
                f"## {c.news_date}",
                f"- baseline ({c.baseline.puzzle_id}): {c.baseline.observed_scores}  "
                f"gave_up={c.baseline.gave_up}  checker={b_checker}",
                f"- trained ({c.trained.puzzle_id}): {c.trained.observed_scores}  "
                f"gave_up={c.trained.gave_up}  checker={t_checker}",
                f"- {c.candidate_pool_note}",
                "",
            ]
        (run_dir / "comparison_report.md").write_text("\n".join(lines), encoding="utf-8")

    def export_final_puzzles(self, run_id: str, output_dir: Path) -> list[Path]:
        """Write the trained variant's puzzles as final-1/2/3.json, re-checking
        each against the unmodified official checker before returning."""
        checkpoint = self.load_checkpoint(run_id)
        if checkpoint is None or checkpoint.status != "completed":
            raise EvaluationRunError(f"evaluation run {run_id!r} has not completed")

        output_dir.mkdir(parents=True, exist_ok=True)
        export_dir = self._run_dir(run_id) / "export"
        export_dir.mkdir(exist_ok=True)

        written: list[Path] = []
        for idx, comparison in enumerate(checkpoint.comparisons, start=1):
            puzzle_path = self._puzzle_path(run_id, comparison.news_date, "trained")
            official = json.loads(puzzle_path.read_text(encoding="utf-8"))
            errors = check(official)
            if errors:
                raise EvaluationRunError(f"final-{idx}.json failed the official checker: {errors}")
            for target_dir in (output_dir, export_dir):
                path = target_dir / f"final-{idx}.json"
                path.write_text(json.dumps(official, indent=2), encoding="utf-8")
                written.append(path)
        return written
