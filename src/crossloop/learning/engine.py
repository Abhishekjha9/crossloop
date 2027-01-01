"""Training orchestration: real gameplay telemetry -> updated LearningState.

`apply_round` is the one entry point that mutates learning state, and it is
atomic and idempotent: it always returns a brand-new `LearningState` (never
mutates its input), and if `round_id` has already been recorded it returns
the input state completely unchanged.

Player integrity: when `PlayTelemetry` is available, any attempt whose LLM
response failed to parse (`AttemptTelemetry.parse_error is not None`) is
excluded from the observations built for training -- it is an
infrastructure-adjacent failure of the *response*, not evidence the persona
could not solve the clue, and must not corrupt the learned difficulty
signal. When only the official `PlayResult.attempts` shape is available (no
telemetry), this exclusion cannot be applied since parse_error is not part
of that shape; this is documented, not silently assumed away.
"""

from __future__ import annotations

from datetime import date, datetime

from crossloop.construction.grid import cells_of
from crossloop.construction.puzzle_constructor import best_clue_by_answer
from crossloop.learning.bayesian_model import DifficultyModel
from crossloop.learning.learned_scorer import predict_persona_scores
from crossloop.learning.policy import derive_policy
from crossloop.schemas.clue import CandidatePool
from crossloop.schemas.gameplay import PlayTelemetry
from crossloop.schemas.learning import (
    ClueObservation,
    LearningState,
    LearningUpdateRecord,
)
from crossloop.schemas.persona import PERSONAS
from crossloop.schemas.puzzle import CrosswordPuzzle


def _per_word_intersections(puzzle: CrosswordPuzzle) -> dict[str, int]:
    cell_sets = {w.id: set(cells_of(w.answer, w.row, w.col, w.direction)) for w in puzzle.words}
    counts: dict[str, int] = {}
    for wid, cells in cell_sets.items():
        counts[wid] = sum(
            len(cells & other) for other_id, other in cell_sets.items() if other_id != wid
        )
    return counts


def _attempts_from_telemetry(telemetry: PlayTelemetry) -> tuple[dict[str, bool], int, int]:
    """Returns ({word_id: correct} for cleanly-parsed attempts, count excluded
    for a malformed LLM response, total distinct words attempted -- clean or
    not, for censored-clue accounting)."""
    attempts: dict[str, bool] = {}
    excluded = 0
    attempted_ids: set[str] = set()
    for step in telemetry.steps:
        attempted_ids.add(step.word_id)
        if step.parse_error is not None:
            excluded += 1
            continue
        attempts[step.word_id] = step.correct
    return attempts, excluded, len(attempted_ids)


def build_observations_for_persona(
    puzzle: CrosswordPuzzle,
    pool: CandidatePool,
    persona_name: str,
    attempts: dict[str, bool],
) -> list[ClueObservation]:
    """Build censored-observation list for one persona's attempted clues.

    Words not present in `attempts` are unattempted -> censored, skipped.
    """
    persona_topics = PERSONAS[persona_name].full_article_topics
    clue_meta = best_clue_by_answer(pool)
    intersections = _per_word_intersections(puzzle)

    observations: list[ClueObservation] = []
    for w in puzzle.words:
        if w.id not in attempts:
            continue
        meta = clue_meta.get(w.answer)
        depth = w.depth or (meta.depth if meta else "article")
        style = w.style or (meta.style if meta else "direct")
        familiarity = (
            w.familiarity if w.familiarity is not None else (meta.familiarity if meta else 0.5)
        )
        observations.append(
            ClueObservation(
                persona=persona_name,
                topic=w.topic,
                topic_accessible=w.topic in persona_topics,
                depth=depth,
                style=style,
                familiarity=familiarity,
                answer_length=len(w.answer),
                intersections=intersections.get(w.id, 0),
                correct=attempts[w.id],
            )
        )
    return observations


class LearningEngine:
    """Orchestrates one round's worth of real gameplay into LearningState."""

    def apply_round(
        self,
        state: LearningState,
        round_id: str,
        news_date: date,
        puzzle: CrosswordPuzzle,
        pool: CandidatePool,
        telemetry_by_persona: dict[str, PlayTelemetry] | None = None,
    ) -> LearningState:
        if state.policy.frozen:
            return state
        if state.has_round(round_id):
            return state  # idempotent: already trained on this round

        telemetry_by_persona = telemetry_by_persona or {}
        observed_scores: dict[str, int] = {}
        round_observations: list[ClueObservation] = []
        parse_error_excluded = 0
        censored_count = 0

        for play in puzzle.plays:
            persona = play.persona
            telemetry = telemetry_by_persona.get(persona)
            if telemetry is not None:
                attempts, excluded, attempted_total = _attempts_from_telemetry(telemetry)
                parse_error_excluded += excluded
            else:
                answer_by_id = {w.id: w.answer for w in puzzle.words}
                attempts = {
                    a.word_id: a.guess.strip().upper() == answer_by_id[a.word_id]
                    for a in play.attempts
                    if a.word_id in answer_by_id
                }
                attempted_total = len(attempts)
            observed_scores[persona] = play.words_solved
            censored_count += len(puzzle.words) - attempted_total
            round_observations.extend(
                build_observations_for_persona(puzzle, pool, persona, attempts)
            )

        # Predicted scores *before* this round's update (diagnostic baseline).
        model_before = DifficultyModel(state.difficulty_model, tuple(PERSONAS))
        try:
            predicted_before = predict_persona_scores(
                model_before, _placed_words(puzzle), best_clue_by_answer(pool)
            )
        except KeyError:
            predicted_before = {}

        new_diff_state = state.difficulty_model.model_copy(
            update={
                "observations_by_round": {
                    **state.difficulty_model.observations_by_round,
                    round_id: round_observations,
                }
            }
        )

        new_policy, policy_changes = derive_policy(state.policy, observed_scores)

        successes = sum(1 for o in round_observations if o.correct)
        failures = len(round_observations) - successes

        explanation = (
            f"round {round_id} ({news_date.isoformat()}): observed {observed_scores}; "
            f"{len(round_observations)} observations added ({successes} correct, "
            f"{failures} incorrect), {censored_count} unattempted clues censored, "
            f"{parse_error_excluded} malformed-response attempts excluded from training; "
            f"policy -> direction={new_policy.direction}"
        )

        record = LearningUpdateRecord(
            round_id=round_id,
            news_date=news_date,
            observations_added=len(round_observations),
            successes_added=successes,
            failures_added=failures,
            censored_count=censored_count,
            parse_error_excluded_count=parse_error_excluded,
            observed_scores=observed_scores,
            predicted_scores_before={k: round(v, 3) for k, v in predicted_before.items()},
            policy_changes=policy_changes,
            explanation=explanation,
        )

        return state.model_copy(
            update={
                "difficulty_model": new_diff_state,
                "policy": new_policy,
                "update_history": [*state.update_history, record],
                "round_number": state.round_number + 1,
                "updated_at": datetime.utcnow(),
            }
        )


def _placed_words(puzzle: CrosswordPuzzle):
    from crossloop.construction.grid import PlacedWord

    return [
        PlacedWord(answer=w.answer, row=w.row, col=w.col, direction=w.direction)
        for w in puzzle.words
    ]
