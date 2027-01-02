"""Mocked integration tests for the Phase 7 training orchestrator.

No network/LLM calls: news acquisition, fact extraction, and clue
generation are faked (deterministic, pre-built fixtures written straight
into the real `NewsStore`); construction (`PuzzleConstructor`) and
simulation-result persistence are exercised for real, since neither needs
an LLM. The official checker runs for real on every round's output.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date

import pytest

from crossloop.construction.puzzle_constructor import PuzzleConstructor
from crossloop.construction.solver import SearchConfig
from crossloop.creator.puzzle_agent import NewsCreatorAgent
from crossloop.schemas.clue import CandidatePool, ClueCandidate, GenerationStats, QualityScore
from crossloop.schemas.gameplay import AttemptTelemetry, PlayTelemetry, SimulationResult
from crossloop.schemas.news import (
    AcquisitionStats,
    ExtractionStats,
    FactBank,
    NewsAcquisitionResult,
    NewsArticle,
)
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.play import PlayResult
from crossloop.storage.news_store import NewsStore
from crossloop.training.orchestrator import (
    REQUIRED_DATE_COUNT,
    TrainingOrchestrator,
    TrainingRunError,
    player_config_hash,
)

TOPICS = ["sports", "entertainment", "current_affairs"]
ANSWERS = ["TRAILER", "WICKET", "ALBUM", "BUDGET", "MEDAL", "MERGER", "ACTOR", "SINGER"]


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
        news_date=news_date,
        articles=articles,
        skipped_articles=[],
        stats=AcquisitionStats(news_date=news_date),
    )
    fact_bank = FactBank(
        news_date=news_date, facts=[], alternates=[], rejections=[],
        stats=ExtractionStats(news_date=news_date, llm_requests=len(articles)),
    )  # fmt: skip
    candidates = [
        ClueCandidate(
            candidate_id=f"{news_date.isoformat()}-c-{a}",
            fact_id=f"{news_date.isoformat()}-f-{a}",
            answer=a,
            clue=f"A clue about {TOPICS[i % 3]} ({news_date})",
            topic=TOPICS[i % 3],
            depth="article",
            style="direct",
            answer_type="concept",
            familiarity=0.5,
            answer_length=len(a),
            source_article_id=f"{news_date.isoformat()}-a{i}",
            evidence="x",
            quality=QualityScore(
                grounding=0.8,
                clarity=0.8,
                specificity=0.8,
                relevance=0.8,
                naturalness=0.8,
                total=0.8,
            ),  # fmt: skip
        )
        for i, a in enumerate(ANSWERS)
    ]
    pool = CandidatePool(
        news_date=news_date, candidates=candidates, rejections=[],
        stats=GenerationStats(news_date=news_date, llm_requests=len(candidates)),
    )  # fmt: skip
    return acquisition, fact_bank, pool


class FakeNewsPipeline:
    def __init__(self, store: NewsStore) -> None:
        self.store = store

    async def prepare_news(self, news_date: date, refresh: bool = False) -> FactBank:
        if not refresh and self.store.has_facts(news_date):
            return self.store.load_fact_bank(news_date)
        acquisition, fact_bank, _ = _fixture_for_date(news_date)
        self.store.save_acquisition(acquisition)
        self.store.save_fact_bank(fact_bank)
        return fact_bank


class FakeCluePipeline:
    def __init__(self, store: NewsStore) -> None:
        self.store = store

    async def generate_clues(self, news_date: date, refresh: bool = False) -> CandidatePool:
        if not refresh and self.store.has_candidate_pool(news_date):
            return self.store.load_candidate_pool(news_date)
        _, _, pool = _fixture_for_date(news_date)
        self.store.save_candidate_pool(pool)
        return pool


class FakePlayerPipeline:
    """Deterministic, all-correct gameplay -- no LLM, no parse errors."""

    model_name = "fake-model"
    prompt_version = "fake-v1"

    def __init__(self, store: NewsStore, solved_override: dict[str, int] | None = None) -> None:
        self.store = store
        self.solved_override = solved_override or {}
        self.simulate_calls: list[str] = []

    async def simulate_all(self, puzzle, articles, *, refresh: bool = False) -> SimulationResult:
        self.simulate_calls.append(puzzle.news_date.isoformat())
        plays = []
        telemetry = []
        for persona_name in PERSONAS:
            solved = self.solved_override.get(persona_name, len(puzzle.words))
            attempts = [{"word": w.id, "guess": w.answer} for w in puzzle.words[:solved]]
            plays.append(
                PlayResult(
                    persona=persona_name, attempts=attempts, gave_up=False, words_solved=solved
                )
            )
            steps = [
                AttemptTelemetry(
                    word_id=w.id,
                    attempt_order=i + 1,
                    confidence=0.9,
                    guess=w.answer,
                    correct=True,
                    miss_streak_before=0,
                    miss_streak_after=0,
                    known_letters_pattern="_" * len(w.answer),
                    clue_topic=w.topic,
                    latency_seconds=0.1,
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                )  # fmt: skip
                for i, w in enumerate(puzzle.words[:solved])
            ]
            telemetry.append(
                PlayTelemetry(
                    persona=persona_name,
                    puzzle_id=puzzle.puzzle_id,
                    news_date=puzzle.news_date,
                    model_name=self.model_name,
                    prompt_version=self.prompt_version,
                    steps=steps,
                    llm_requests=len(steps),
                    total_latency_seconds=0.1 * len(steps),
                    total_tokens=15 * len(steps),
                )  # fmt: skip
            )
        final_puzzle = puzzle.model_copy(update={"plays": plays})
        self.store.save_final_puzzle(final_puzzle)
        return SimulationResult(
            news_date=puzzle.news_date, puzzle_id=puzzle.puzzle_id, plays=plays, telemetry=telemetry
        )


def _orchestrator(tmp_path, solved_override=None) -> tuple[TrainingOrchestrator, NewsStore]:
    store = NewsStore(tmp_path / "data")
    news_pipeline = FakeNewsPipeline(store)
    clue_pipeline = FakeCluePipeline(store)
    creator_agent = NewsCreatorAgent(
        constructor=PuzzleConstructor(), search_config=SearchConfig(seed=7, max_layouts=3)
    )
    player_pipeline = FakePlayerPipeline(store, solved_override=solved_override)
    config_hash = player_config_hash("fake-model", "fake-v1", 2, 2000, 12000)
    orchestrator = TrainingOrchestrator(
        news_store=store,
        news_pipeline=news_pipeline,
        clue_pipeline=clue_pipeline,
        creator_agent=creator_agent,
        player_pipeline=player_pipeline,
        runs_dir=tmp_path / "runs",
        player_config_hash=config_hash,
        random_seed=7,
    )
    return orchestrator, store


FIVE_DATES = [date(2025, 3, d) for d in (1, 2, 3, 4, 5)]


async def _run(orchestrator, dates=FIVE_DATES, run_id="run-a", resume=False):
    return await orchestrator.run(dates, run_id, resume=resume)


def test_five_round_execution_produces_one_round_per_date(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    checkpoint = asyncio.run(_run(orchestrator))

    assert checkpoint.status == "completed"
    assert len(checkpoint.log_entries) == REQUIRED_DATE_COUNT
    assert checkpoint.completed_dates == FIVE_DATES
    assert checkpoint.learning_state.policy.frozen is True
    assert checkpoint.initial_policy.frozen is False  # baseline preserved, never mutated

    run_dir = orchestrator.runs_dir / "run-a"
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "policy_initial.json").exists()
    assert (run_dir / "policy_final.json").exists()
    assert (run_dir / "improvement_log.json").exists()
    assert (run_dir / "improvement_log.md").exists()
    for d in FIVE_DATES:
        assert (run_dir / "puzzles" / f"{d.isoformat()}.json").exists()


def test_date_isolation_rejects_duplicate_dates(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    bad_dates = [FIVE_DATES[0]] * 5
    with pytest.raises(TrainingRunError, match="distinct"):
        asyncio.run(_run(orchestrator, dates=bad_dates, run_id="run-b"))


def test_date_isolation_rejects_dev_reserved_date(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    dates = [date(2024, 1, 1), *FIVE_DATES[1:]]
    with pytest.raises(TrainingRunError, match="development date"):
        asyncio.run(_run(orchestrator, dates=dates, run_id="run-c"))


def test_date_isolation_rejects_held_out_dates(tmp_path):
    store = NewsStore(tmp_path / "data", held_out_eval_dates=[FIVE_DATES[2].isoformat()])
    orchestrator = TrainingOrchestrator(
        news_store=store,
        news_pipeline=FakeNewsPipeline(store),
        clue_pipeline=FakeCluePipeline(store),
        creator_agent=NewsCreatorAgent(
            constructor=PuzzleConstructor(), search_config=SearchConfig(seed=7, max_layouts=3)
        ),
        player_pipeline=FakePlayerPipeline(store),
        runs_dir=tmp_path / "runs",
        player_config_hash=player_config_hash("m", "v", 2, 2000, 12000),
        random_seed=7,
        held_out_eval_dates={FIVE_DATES[2]},
    )
    with pytest.raises(TrainingRunError, match="held-out"):
        asyncio.run(_run(orchestrator, run_id="run-d"))


def test_policy_propagates_and_becomes_non_neutral_across_rounds(tmp_path):
    # All-correct, all-8/8 gameplay every round should push the policy
    # toward increase_difficulty well before round 5.
    orchestrator, _ = _orchestrator(tmp_path)
    checkpoint = asyncio.run(_run(orchestrator, run_id="run-e"))
    assert checkpoint.log_entries[-1].policy_after.direction == "increase_difficulty"
    assert checkpoint.log_entries[0].policy_before.direction == "neutral"


def test_checkpoint_recovery_resumes_without_redoing_completed_rounds(tmp_path):
    orchestrator, store = _orchestrator(tmp_path)

    class FlakyPlayerPipeline(FakePlayerPipeline):
        def __init__(self, store, fail_on_date):
            super().__init__(store)
            self.fail_on_date = fail_on_date
            self.calls = []
            self._fail_once_remaining = 1

        async def simulate_all(self, puzzle, articles, *, refresh=False):
            self.calls.append(puzzle.news_date)
            if puzzle.news_date == self.fail_on_date and self._fail_once_remaining > 0:
                self._fail_once_remaining -= 1
                raise RuntimeError("simulated rate-limit exhaustion")
            return await super().simulate_all(puzzle, articles, refresh=refresh)

    flaky = FlakyPlayerPipeline(store, fail_on_date=FIVE_DATES[2])
    orchestrator.player_pipeline = flaky

    with pytest.raises(TrainingRunError):
        asyncio.run(_run(orchestrator, run_id="run-f"))

    checkpoint = orchestrator.load_checkpoint("run-f")
    assert checkpoint.status == "failed"
    assert len(checkpoint.completed_dates) == 2  # first two rounds succeeded

    # Resuming should not replay the first two dates through the player.
    calls_before_resume = len(flaky.calls)
    final = asyncio.run(orchestrator.run(FIVE_DATES, "run-f", resume=True))
    assert final.status == "completed"
    new_calls = flaky.calls[calls_before_resume:]
    assert FIVE_DATES[0] not in new_calls
    assert FIVE_DATES[1] not in new_calls


def test_duplicate_update_prevention_across_resume(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    checkpoint = asyncio.run(_run(orchestrator, run_id="run-g"))
    # Re-running an already-completed run with --resume must be a pure no-op.
    again = asyncio.run(orchestrator.run(FIVE_DATES, "run-g", resume=True))
    assert again == checkpoint
    assert len(again.learning_state.difficulty_model.observations_by_round) == 5


def test_player_config_hash_mismatch_on_resume_is_rejected(tmp_path):
    orchestrator, store = _orchestrator(tmp_path)
    other_dates = FIVE_DATES[:1] + [date(2025, 4, d) for d in (1, 2, 3, 4)]
    asyncio.run(orchestrator.run(other_dates, "run-h"))
    orchestrator.player_config_hash = player_config_hash("different-model", "v2", 5, 1, 1)
    with pytest.raises(TrainingRunError, match="player configuration changed"):
        asyncio.run(orchestrator.run(other_dates, "run-h", resume=True))


def test_failure_handling_never_silently_skips_a_round(tmp_path):
    orchestrator, store = _orchestrator(tmp_path)

    class AlwaysFailsOnThird(FakePlayerPipeline):
        async def simulate_all(self, puzzle, articles, *, refresh=False):
            if puzzle.news_date == FIVE_DATES[2]:
                raise RuntimeError("persistent failure")
            return await super().simulate_all(puzzle, articles, refresh=refresh)

    orchestrator.player_pipeline = AlwaysFailsOnThird(store)
    with pytest.raises(TrainingRunError, match="round 3"):
        asyncio.run(_run(orchestrator, run_id="run-i"))

    checkpoint = orchestrator.load_checkpoint("run-i")
    assert checkpoint.failure is not None
    assert checkpoint.failure.news_date == FIVE_DATES[2]
    assert len(checkpoint.completed_dates) == 2
    assert len(checkpoint.log_entries) == 2  # never fabricated a 3rd entry


def test_quota_exhaustion_is_never_recorded_as_a_round_failure(tmp_path):
    """A provider quota exhaustion must propagate distinctly, not be
    converted into a RoundFailure/checkpoint status=failed -- the caller
    (CLI) is expected to pause and retry, not treat this as broken."""
    from crossloop.llm.base import LLMQuotaExhaustedError

    orchestrator, store = _orchestrator(tmp_path)

    class QuotaExhaustedOnThird(FakePlayerPipeline):
        async def simulate_all(self, puzzle, articles, *, refresh=False):
            if puzzle.news_date == FIVE_DATES[2]:
                raise LLMQuotaExhaustedError("daily quota exhausted", retry_after_seconds=3600.0)
            return await super().simulate_all(puzzle, articles, refresh=refresh)

    orchestrator.player_pipeline = QuotaExhaustedOnThird(store)
    with pytest.raises(LLMQuotaExhaustedError):
        asyncio.run(_run(orchestrator, run_id="run-quota"))

    checkpoint = orchestrator.load_checkpoint("run-quota")
    assert checkpoint.failure is None
    assert checkpoint.status == "in_progress"
    assert len(checkpoint.completed_dates) == 2


def test_valid_output_serialization_round_trips(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    checkpoint = asyncio.run(_run(orchestrator, run_id="run-j"))
    restored = orchestrator.load_checkpoint("run-j")
    assert restored == checkpoint

    run_dir = orchestrator.runs_dir / "run-j"
    log = json.loads((run_dir / "improvement_log.json").read_text())
    assert len(log) == 5
    for entry in log:
        assert entry["official_checker_passed"] is True
        assert entry["puzzle_id"]


def test_player_invariance_fake_pipeline_attributes_never_mutated(tmp_path):
    orchestrator, _ = _orchestrator(tmp_path)
    before = (orchestrator.player_pipeline.model_name, orchestrator.player_pipeline.prompt_version)
    asyncio.run(_run(orchestrator, run_id="run-k"))
    after = (orchestrator.player_pipeline.model_name, orchestrator.player_pipeline.prompt_version)
    assert before == after
