"""Mocked integration tests for the Phase 8 controlled evaluation
orchestrator. No network/LLM calls: news/fact/clue generation are faked
(deterministic fixtures written into the real NewsStore with
allow_eval_access=True); construction runs for real (no LLM); gameplay
uses a fake PlayerAgent that reads the referee's private puzzle to submit
correct guesses deterministically (test-only; real player fidelity is
covered by Phase 5's own suite). The official checker runs for real.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date

import pytest

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.creator.puzzle_agent import NewsCreatorAgent
from crossloop.held_out_eval.orchestrator import (
    REQUIRED_DATE_COUNT,
    EvaluationOrchestrator,
    EvaluationRunError,
)
from crossloop.player.agent import PlaySession
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore
from crossloop.schemas.gameplay import AttemptTelemetry, PlayTelemetry
from crossloop.schemas.learning import AdaptivePolicy, ClueObservation, LearningState
from crossloop.schemas.news import (
    AcquisitionStats,
    ExtractionStats,
    FactBank,
    NewsAcquisitionResult,
    NewsArticle,
)
from crossloop.schemas.training_run import TrainingCheckpoint
from crossloop.storage.news_store import NewsStore

TOPICS = ["sports", "entertainment", "current_affairs"]
ANSWERS = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]
TRAINING_DATES = [date(2025, 1, d) for d in (1, 2, 3, 4, 5)]
EVAL_DATES = [date(2025, 6, 1), date(2025, 6, 2), date(2025, 6, 3)]
SUBMISSION_DATE = date(2025, 6, 4)


def _fixture_for_date(news_date: date) -> tuple[NewsAcquisitionResult, FactBank, CandidatePool]:
    articles = [
        NewsArticle(
            article_id=f"{news_date.isoformat()}-a{i}",
            title=f"Headline {i} on {news_date}",
            url=f"https://example.com/{news_date.isoformat()}/a{i}",
            source_name="E",
            published_date=news_date,
            topic=TOPICS[i % 3],
            body="x" * 500,
            full_text_available=True,
        )
        for i in range(len(ANSWERS))
    ]
    acquisition = NewsAcquisitionResult(
        news_date=news_date, articles=articles, skipped_articles=[],
        stats=AcquisitionStats(news_date=news_date),
    )  # fmt: skip
    fact_bank = FactBank(
        news_date=news_date, facts=[], alternates=[], rejections=[],
        stats=ExtractionStats(news_date=news_date, llm_requests=len(articles)),
    )  # fmt: skip

    candidates = []
    for i, a in enumerate(ANSWERS):
        for style, familiarity, quality in (("direct", 0.9, 0.9), ("indirect", 0.2, 0.5)):
            candidates.append(
                ClueCandidate(
                    candidate_id=f"{news_date.isoformat()}-c-{a}-{style}",
                    fact_id=f"{news_date.isoformat()}-f-{a}",
                    answer=a,
                    clue=f"A {style} clue about {TOPICS[i % 3]} ({news_date})",
                    topic=TOPICS[i % 3],
                    depth="article",
                    style=style,
                    answer_type="concept",
                    familiarity=familiarity,
                    answer_length=len(a),
                    source_article_id=f"{news_date.isoformat()}-a{i}",
                    evidence="x",
                    quality=QualityScore(
                        grounding=quality,
                        clarity=quality,
                        specificity=quality,
                        relevance=quality,
                        naturalness=quality,
                        total=quality,
                    ),  # fmt: skip
                )
            )
    pool = CandidatePool(
        news_date=news_date, candidates=candidates, rejections=[],
        stats=GenerationStats(news_date=news_date, llm_requests=len(candidates)),
    )  # fmt: skip
    return acquisition, fact_bank, pool


class FakeNewsPipeline:
    def __init__(self, store: NewsStore) -> None:
        self.store = store

    async def prepare_news(self, news_date, refresh=False, *, allow_eval_access=False):
        if not refresh and self.store.has_facts(news_date):
            return self.store.load_fact_bank(news_date, allow_eval_access=allow_eval_access)
        acquisition, fact_bank, _ = _fixture_for_date(news_date)
        self.store.save_acquisition(acquisition, allow_eval_access=allow_eval_access)
        self.store.save_fact_bank(fact_bank, allow_eval_access=allow_eval_access)
        return fact_bank


class FakeCluePipeline:
    def __init__(self, store: NewsStore) -> None:
        self.store = store

    async def generate_clues(self, news_date, refresh=False, *, allow_eval_access=False):
        if not refresh and self.store.has_candidate_pool(news_date):
            return self.store.load_candidate_pool(news_date, allow_eval_access=allow_eval_access)
        _, _, pool = _fixture_for_date(news_date)
        self.store.save_candidate_pool(pool, allow_eval_access=allow_eval_access)
        return pool


class FakePlayerAgent:
    """Deterministic, all-correct gameplay; reads the referee's private
    puzzle to know the true answers (test-only cheat, never done by the
    real `CrosswordPlayerAgent`)."""

    def __init__(self, solved_override: dict[str, int] | None = None) -> None:
        self.solved_override = solved_override or {}
        self.play_calls: list[str] = []

    async def play(self, puzzle, persona, permitted_news, referee):
        self.play_calls.append(f"{puzzle.puzzle_id}:{persona.name}")
        solved = self.solved_override.get(persona.name, len(referee.remaining_word_ids()))
        steps = []
        answers_by_id = {w.id: w.answer for w in referee._puzzle.words}
        for i, word_id in enumerate(referee.remaining_word_ids()[:solved]):
            answer = answers_by_id[word_id]
            correct = referee.submit_attempt(word_id, answer)
            steps.append(
                AttemptTelemetry(
                    word_id=word_id,
                    attempt_order=i + 1,
                    confidence=0.9,
                    guess=answer,
                    correct=correct,
                    miss_streak_before=0,
                    miss_streak_after=referee.miss_streak,
                    known_letters_pattern="_" * len(answer),
                    clue_topic="sports",
                    latency_seconds=0.05,
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                )  # fmt: skip
            )
        telemetry = PlayTelemetry(
            persona=persona.name, puzzle_id=puzzle.puzzle_id, news_date=puzzle.news_date,
            model_name="fake-model", prompt_version="fake-v1", steps=steps,
            llm_requests=len(steps), total_latency_seconds=0.05 * len(steps),
            total_tokens=15 * len(steps),
        )  # fmt: skip
        return PlaySession(result=referee.result(), telemetry=telemetry)


def _write_training_checkpoint(training_runs_dir, run_id, frozen=True) -> TrainingCheckpoint:
    initial_policy = AdaptivePolicy()
    final_policy = AdaptivePolicy(
        direction="increase_difficulty", prefer_styles=["indirect", "descriptive", "direct"],
        prefer_depth="article", familiarity_bias=-0.4, frozen=frozen, version=2,
    )  # fmt: skip
    obs = ClueObservation(
        persona="sports_fan", topic="sports", topic_accessible=True, depth="article",
        style="direct", familiarity=0.5, answer_length=5, intersections=0, correct=True,
    )  # fmt: skip
    learning_state = LearningState(
        policy=final_policy,
        difficulty_model=LearningState().difficulty_model.model_copy(
            update={"observations_by_round": {"draft-2025-01-01": [obs]}}
        ),
    )
    checkpoint = TrainingCheckpoint(
        run_id=run_id, dates=TRAINING_DATES, player_config_hash="hash-x",
        initial_policy=initial_policy, learning_state=learning_state,
        completed_dates=TRAINING_DATES, status="completed",
    )  # fmt: skip
    d = training_runs_dir / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "checkpoint.json").write_text(checkpoint.model_dump_json(indent=2), encoding="utf-8")
    return checkpoint


def _orchestrator(tmp_path, solved_override=None) -> tuple[EvaluationOrchestrator, NewsStore]:
    training_runs_dir = tmp_path / "runs"
    _write_training_checkpoint(training_runs_dir, "train-a")
    store = NewsStore(tmp_path / "data", held_out_eval_dates=[d.isoformat() for d in EVAL_DATES])
    orchestrator = EvaluationOrchestrator(
        news_store=store,
        news_pipeline=FakeNewsPipeline(store),
        clue_pipeline=FakeCluePipeline(store),
        creator_agent=NewsCreatorAgent(
            constructor=PuzzleConstructor(), search_config=SearchConfig(seed=7, max_layouts=3)
        ),
        player=FakePlayerAgent(solved_override=solved_override),
        model_name="fake-model",
        prompt_version="fake-v1",
        runs_dir=tmp_path / "evaluations",
        training_runs_dir=training_runs_dir,
        player_config_hash="eval-hash",
        random_seed=7,
        designated_held_out_dates=set(EVAL_DATES),
    )
    return orchestrator, store


def _run(orchestrator, dates=EVAL_DATES, training_run="train-a", run_id="eval-a", resume=False):
    return orchestrator.run(training_run, dates, SUBMISSION_DATE, run_id, resume=resume)


def test_date_isolation_rejects_dates_seen_during_training(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    with pytest.raises(EvaluationRunError, match="unseen"):
        asyncio.run(_run(orchestrator, dates=[TRAINING_DATES[0], *EVAL_DATES[1:]]))


def test_date_isolation_rejects_non_designated_dates(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    other_dates = [date(2025, 7, 1), date(2025, 7, 2), date(2025, 7, 3)]
    with pytest.raises(EvaluationRunError, match="designated held-out"):
        asyncio.run(_run(orchestrator, dates=other_dates))


def test_submission_date_must_be_day_after_one_of_the_dates(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    with pytest.raises(EvaluationRunError, match="submission_date"):
        asyncio.run(orchestrator.run("train-a", EVAL_DATES, date(2025, 12, 25), "eval-b"))


def test_requires_completed_training_run(tmp_path):
    training_runs_dir = tmp_path / "runs"
    _write_training_checkpoint(training_runs_dir, "train-incomplete", frozen=False)
    store = NewsStore(tmp_path / "data", held_out_eval_dates=[d.isoformat() for d in EVAL_DATES])
    orchestrator = EvaluationOrchestrator(
        news_store=store,
        news_pipeline=FakeNewsPipeline(store),
        clue_pipeline=FakeCluePipeline(store),
        creator_agent=NewsCreatorAgent(
            constructor=PuzzleConstructor(), search_config=SearchConfig(seed=7)
        ),
        player=FakePlayerAgent(),
        model_name="m",
        prompt_version="v",
        runs_dir=tmp_path / "evaluations",
        training_runs_dir=training_runs_dir,
        player_config_hash="h",
        random_seed=7,
        designated_held_out_dates=set(EVAL_DATES),
    )
    with pytest.raises(EvaluationRunError, match="not frozen"):
        asyncio.run(_run(orchestrator, training_run="train-incomplete", run_id="eval-c"))


def test_baseline_comparison_and_candidate_differences(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    checkpoint = asyncio.run(_run(orchestrator))
    assert checkpoint.status == "completed"
    assert len(checkpoint.comparisons) == REQUIRED_DATE_COUNT
    for c in checkpoint.comparisons:
        assert c.baseline.puzzle_id.startswith("baseline-")
        assert c.trained.puzzle_id.startswith("final-")
        assert c.baseline.official_checker_passed is True
        assert c.trained.official_checker_passed is True
        # policy strongly prefers indirect/less-familiar variants -> should differ
        assert c.candidate_selection_differences > 0
    assert checkpoint.summary is not None


def test_frozen_policy_integrity_never_mutated(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    before_final = AdaptivePolicy(
        direction="increase_difficulty", prefer_styles=["indirect", "descriptive", "direct"],
        prefer_depth="article", familiarity_bias=-0.4, frozen=True, version=2,
    )  # fmt: skip
    checkpoint = asyncio.run(_run(orchestrator))
    assert checkpoint.final_policy == before_final
    assert checkpoint.initial_policy == AdaptivePolicy()


def test_resume_does_not_replay_completed_dates(tmp_path):
    orchestrator, store = _orchestrator(tmp_path)

    class FlakyPlayer(FakePlayerAgent):
        def __init__(self, fail_on_puzzle_id):
            super().__init__()
            self.fail_on_puzzle_id = fail_on_puzzle_id
            self._failed_once = False

        async def play(self, puzzle, persona, permitted_news, referee):
            if puzzle.puzzle_id == self.fail_on_puzzle_id and not self._failed_once:
                self._failed_once = True
                raise RuntimeError("simulated failure")
            return await super().play(puzzle, persona, permitted_news, referee)

    flaky = FlakyPlayer(fail_on_puzzle_id="final-2")
    orchestrator.player = flaky

    with pytest.raises(EvaluationRunError):
        asyncio.run(_run(orchestrator, run_id="eval-resume"))

    checkpoint = orchestrator.load_checkpoint("eval-resume")
    assert checkpoint.status == "failed"
    assert len(checkpoint.comparisons) == 1  # first date fully done

    calls_before = len(flaky.play_calls)
    final = asyncio.run(_run(orchestrator, run_id="eval-resume", resume=True))
    assert final.status == "completed"
    new_calls = flaky.play_calls[calls_before:]
    assert not any(c.startswith("baseline-1:") or c.startswith("final-1:") for c in new_calls)


def test_duplicate_update_prevention_on_resume(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    checkpoint = asyncio.run(_run(orchestrator, run_id="eval-dup"))
    again = asyncio.run(_run(orchestrator, run_id="eval-dup", resume=True))
    assert again == checkpoint


def test_player_config_hash_mismatch_on_resume_rejected(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    asyncio.run(_run(orchestrator, run_id="eval-hashcheck"))
    orchestrator.player_config_hash = "different-hash"
    with pytest.raises(EvaluationRunError, match="player configuration changed"):
        asyncio.run(_run(orchestrator, run_id="eval-hashcheck", resume=True))


def test_metric_calculations_match_target_error_definition(tmp_path):
    # Force baseline to solve only 3/8 (outside band, error=2) and trained 8/8
    # (error=0) for every persona, to get unambiguous, hand-checkable metrics.
    orchestrator, _ = _orchestrator(tmp_path, solved_override=None)
    orchestrator.player = FakePlayerAgent()
    # Make baseline under-solve by wrapping: baseline puzzles have id prefix "baseline-"
    real_play = orchestrator.player.play

    async def variant_aware_play(puzzle, persona, permitted_news, referee):
        if puzzle.puzzle_id.startswith("baseline-"):
            orchestrator.player.solved_override = {persona.name: 3}
        else:
            orchestrator.player.solved_override = {persona.name: 6}
        return await real_play(puzzle, persona, permitted_news, referee)

    orchestrator.player.play = variant_aware_play
    checkpoint = asyncio.run(_run(orchestrator, run_id="eval-metrics"))
    s = checkpoint.summary
    assert s.baseline_mean_target_error == pytest.approx(2.0)
    assert s.trained_mean_target_error == pytest.approx(0.0)
    assert s.improvement_mean_target_error == pytest.approx(2.0)
    assert s.baseline_pct_in_band == 0.0
    assert s.trained_pct_in_band == 100.0


def test_official_export_compatibility(tmp_path):
    from crossloop.vendor.check_puzzle import check

    orchestrator, _ = _orchestrator(tmp_path)
    asyncio.run(_run(orchestrator, run_id="eval-export"))
    output_dir = tmp_path / "output"
    exported = orchestrator.export_final_puzzles("eval-export", output_dir)
    names = {p.name for p in exported}
    assert {"final-1.json", "final-2.json", "final-3.json"}.issubset(names)
    for path in exported:
        if path.parent == output_dir:
            official = json.loads(path.read_text())
            assert check(official) == []
            assert len(official["plays"]) == 3
