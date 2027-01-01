"""Phase 6 engine tests.

`test_training_update_uses_real_dev_gameplay_telemetry` is the required
demonstration: it trains directly off the genuine Phase 5 live-LLM
simulation output cached at data/news/2024-01-01 (the fixed, reserved dev
date -- never a held-out evaluation date), not fabricated or synthetic data.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from crossloop.construction.grid import PlacedWord
from crossloop.learning.bayesian_model import DifficultyModel
from crossloop.learning.engine import LearningEngine, build_observations_for_persona
from crossloop.learning.learned_scorer import LearnedPuzzleScorer
from crossloop.learning.policy import derive_policy, select_clue_variant
from crossloop.schemas.clue import CandidatePool
from crossloop.schemas.construction import LayoutScore
from crossloop.schemas.gameplay import PlayTelemetry
from crossloop.schemas.learning import AdaptivePolicy, LearningState
from crossloop.schemas.puzzle import CrosswordPuzzle
from crossloop.storage.learning_store import LearningStore

DEV_DATE = date(2024, 1, 1)
DEV_DATA_DIR = Path(__file__).parent.parent / "data" / "news" / "2024-01-01"


def _real_dev_fixture() -> tuple[CrosswordPuzzle, CandidatePool, dict]:
    puzzle = CrosswordPuzzle.model_validate_json((DEV_DATA_DIR / "puzzle_final.json").read_text())
    pool = CandidatePool.model_validate_json((DEV_DATA_DIR / "clues.json").read_text())
    telemetry = {}
    for persona in ("sports_fan", "entertainment_fan", "current_affairs_fan"):
        raw = json.loads((DEV_DATA_DIR / f"play_{persona}.json").read_text())
        telemetry[persona] = PlayTelemetry.model_validate(raw["telemetry"])
    return puzzle, pool, telemetry


def test_training_update_uses_real_dev_gameplay_telemetry():
    puzzle, pool, telemetry = _real_dev_fixture()
    assert puzzle.plays, "fixture must be real cached gameplay, not synthetic"

    state = LearningState()
    updated = LearningEngine().apply_round(
        state,
        round_id=puzzle.puzzle_id,
        news_date=DEV_DATE,
        puzzle=puzzle,
        pool=pool,
        telemetry_by_persona=telemetry,
    )

    assert updated.round_number == 1
    record = updated.update_history[-1]
    assert record.observed_scores["sports_fan"] == 7
    assert record.observed_scores["entertainment_fan"] == 8
    assert record.observed_scores["current_affairs_fan"] == 8
    # 8 words x 3 personas, all attempted, none malformed in this real run
    assert record.observations_added == 24
    assert record.failures_added == 1  # the real MUSE->MUSI near-miss
    assert record.censored_count == 0
    assert record.parse_error_excluded_count == 0

    all_personas = ("sports_fan", "entertainment_fan", "current_affairs_fan")
    model = DifficultyModel(updated.difficulty_model, all_personas)
    assert model.buckets["global"].n_observations == 24


def test_idempotent_apply_round_is_a_true_no_op():
    puzzle, pool, telemetry = _real_dev_fixture()
    state = LearningState()
    once = LearningEngine().apply_round(
        state, round_id="r1", news_date=DEV_DATE, puzzle=puzzle, pool=pool,
        telemetry_by_persona=telemetry,
    )  # fmt: skip
    twice = LearningEngine().apply_round(
        once, round_id="r1", news_date=DEV_DATE, puzzle=puzzle, pool=pool,
        telemetry_by_persona=telemetry,
    )  # fmt: skip
    assert twice == once
    assert len(twice.update_history) == 1


def test_parse_error_attempts_are_excluded_from_training():
    puzzle, pool, telemetry = _real_dev_fixture()
    sports = telemetry["sports_fan"]
    tampered_steps = list(sports.steps)
    tampered_steps[0] = tampered_steps[0].model_copy(
        update={"correct": False, "parse_error": "malformed JSON from provider"}
    )
    tampered = sports.model_copy(update={"steps": tampered_steps})

    clean = LearningEngine().apply_round(
        LearningState(), round_id="r1", news_date=DEV_DATE, puzzle=puzzle, pool=pool,
        telemetry_by_persona={**telemetry, "sports_fan": sports},
    )  # fmt: skip
    with_parse_error = LearningEngine().apply_round(
        LearningState(), round_id="r1", news_date=DEV_DATE, puzzle=puzzle, pool=pool,
        telemetry_by_persona={**telemetry, "sports_fan": tampered},
    )  # fmt: skip

    assert with_parse_error.update_history[0].parse_error_excluded_count == 1
    assert (
        with_parse_error.update_history[0].observations_added
        == clean.update_history[0].observations_added - 1
    )


def test_unattempted_clue_is_censored_not_incorrect():
    puzzle, pool, _ = _real_dev_fixture()
    all_ids = [w.id for w in puzzle.words]
    attempts = {wid: True for wid in all_ids[:-1]}  # last word never attempted
    obs = build_observations_for_persona(puzzle, pool, "sports_fan", attempts)
    assert len(obs) == len(all_ids) - 1
    assert all(o.correct for o in obs)


def test_frozen_policy_blocks_further_updates():
    puzzle, pool, telemetry = _real_dev_fixture()
    frozen_state = LearningState(policy=AdaptivePolicy(frozen=True))
    result = LearningEngine().apply_round(
        frozen_state, round_id="r1", news_date=DEV_DATE, puzzle=puzzle, pool=pool,
        telemetry_by_persona=telemetry,
    )  # fmt: skip
    assert result == frozen_state
    assert result.update_history == []


def test_persistence_round_trips_through_learning_store(tmp_path):
    puzzle, pool, telemetry = _real_dev_fixture()
    updated = LearningEngine().apply_round(
        LearningState(), round_id="r1", news_date=DEV_DATE, puzzle=puzzle, pool=pool,
        telemetry_by_persona=telemetry,
    )  # fmt: skip
    store = LearningStore(tmp_path / "learning.db")
    store.save(updated)
    restored = store.load()
    assert restored == updated


def test_derive_policy_pushes_harder_when_average_is_high():
    previous = AdaptivePolicy()
    new_policy, changes = derive_policy(previous, {"a": 7, "b": 8, "c": 7})
    assert new_policy.direction == "increase_difficulty"
    assert new_policy.prefer_depth == "article"
    assert any(c.parameter == "direction" for c in changes)


def test_derive_policy_eases_up_when_average_is_low():
    previous = AdaptivePolicy()
    new_policy, _ = derive_policy(previous, {"a": 2, "b": 3, "c": 3})
    assert new_policy.direction == "decrease_difficulty"
    assert new_policy.prefer_depth == "headline"


def test_select_clue_variant_prefers_indirect_when_increasing_difficulty():
    from crossloop.schemas.clue import ClueCandidate, QualityScore

    def _variant(style, familiarity):
        return ClueCandidate(
            candidate_id=f"c-{style}",
            fact_id="f1",
            answer="ACTOR",
            clue=f"A {style} clue",
            topic="entertainment",
            depth="article",
            style=style,
            answer_type="person",
            familiarity=familiarity,
            answer_length=5,
            source_article_id="a1",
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

    variants = [_variant("direct", 0.9), _variant("indirect", 0.2)]
    hard_policy = AdaptivePolicy(
        direction="increase_difficulty", prefer_styles=["indirect", "descriptive", "direct"],
        prefer_depth="article", familiarity_bias=-0.5,
    )  # fmt: skip
    chosen = select_clue_variant(variants, hard_policy)
    assert chosen.style == "indirect"


def test_learned_scorer_difficulty_fit_rewards_mid_band_predictions():
    base = LayoutScore(
        topic_diversity=0.8, clue_quality=0.8, source_diversity=0.8, intersections=0.8,
        balance=0.8, compactness=0.8, total=0.8,
    )  # fmt: skip

    class _FixedScorer:
        def score(self, placed, clue_by_answer, grid):
            return base

    class _FixedModel:
        def __init__(self, value):
            self.value = value

        def expected_solved(self, persona, topics, words):
            return self.value

    puzzle, pool, _ = _real_dev_fixture()
    placed = [
        PlacedWord(answer=w.answer, row=w.row, col=w.col, direction=w.direction)
        for w in puzzle.words
    ]
    from crossloop.construction.puzzle_constructor import best_clue_by_answer

    answers = {w.answer for w in puzzle.words}
    clue_by_answer = {k: v for k, v in best_clue_by_answer(pool).items() if k in answers}

    good_scorer = LearnedPuzzleScorer(_FixedScorer(), _FixedModel(5.5))
    bad_scorer = LearnedPuzzleScorer(_FixedScorer(), _FixedModel(8.0))
    good_score = good_scorer.score(placed, clue_by_answer, grid=None)
    bad_score = bad_scorer.score(placed, clue_by_answer, grid=None)
    assert good_score.difficulty_fit > bad_score.difficulty_fit
    assert good_score.total > bad_score.total
