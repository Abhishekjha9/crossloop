"""Adaptive creator policy: bounded, explainable knobs derived from how the
*last* round actually played, used to bias which already-valid clue variant
gets picked for future puzzles.

Never changes clue wording or meaning, and never makes a clue more
ambiguous to increase difficulty -- it only reorders which verified,
already-generated candidate variant (direct/descriptive/indirect,
headline/article depth, more/less familiar answer) is selected for a given
answer.
"""

from __future__ import annotations

from crossloop.schemas.learning import AdaptivePolicy, PolicyAdjustment

_STEP = 0.2
_EASY_THRESHOLD = 6.0
_HARD_THRESHOLD = 5.0


def derive_policy(
    previous: AdaptivePolicy, observed_scores: dict[str, int]
) -> tuple[AdaptivePolicy, list[PolicyAdjustment]]:
    """Derive the next policy from one round's observed persona scores.

    `observed_scores` is words_solved per persona for the round just played.
    Average > 6: puzzles are running easy -> push toward indirect/article
    clues and less-familiar answers. Average < 5: puzzles are running hard
    -> push toward direct/headline clues and more-familiar answers.
    """
    if previous.frozen:
        return previous, []

    avg = sum(observed_scores.values()) / len(observed_scores) if observed_scores else 5.5
    adjustments: list[PolicyAdjustment] = []

    if avg > _EASY_THRESHOLD:
        direction = "increase_difficulty"
        prefer_styles = ["indirect", "descriptive", "direct"]
        prefer_depth = "article"
        bias_step = -_STEP
    elif avg < _HARD_THRESHOLD:
        direction = "decrease_difficulty"
        prefer_styles = ["direct", "descriptive", "indirect"]
        prefer_depth = "headline"
        bias_step = _STEP
    else:
        direction = "neutral"
        prefer_styles = ["direct", "descriptive", "indirect"]
        prefer_depth = None
        bias_step = -previous.familiarity_bias * 0.5  # gentle reversion toward 0

    new_bias = max(-1.0, min(1.0, previous.familiarity_bias + bias_step))

    if direction != previous.direction:
        adjustments.append(
            PolicyAdjustment(
                parameter="direction",
                previous_value=previous.direction,
                new_value=direction,
                reason=f"observed average solved = {avg:.2f} vs target band 5-6",
            )
        )
    if prefer_styles != previous.prefer_styles:
        adjustments.append(
            PolicyAdjustment(
                parameter="prefer_styles",
                previous_value=str(previous.prefer_styles),
                new_value=str(prefer_styles),
                reason=f"direction={direction}: reorder clue-style preference accordingly",
            )
        )
    if prefer_depth != previous.prefer_depth:
        adjustments.append(
            PolicyAdjustment(
                parameter="prefer_depth",
                previous_value=str(previous.prefer_depth),
                new_value=str(prefer_depth),
                reason=f"direction={direction}: prefer {prefer_depth or 'either'} knowledge depth",
            )
        )
    if round(new_bias, 3) != round(previous.familiarity_bias, 3):
        adjustments.append(
            PolicyAdjustment(
                parameter="familiarity_bias",
                previous_value=f"{previous.familiarity_bias:.3f}",
                new_value=f"{new_bias:.3f}",
                reason=f"bounded step of {bias_step:+.2f} toward {direction}",
            )
        )

    new_policy = AdaptivePolicy(
        version=previous.version + (1 if adjustments else 0),
        direction=direction,
        prefer_styles=prefer_styles,
        prefer_depth=prefer_depth,
        familiarity_bias=new_bias,
        frozen=False,
    )
    return new_policy, adjustments


def select_clue_variant(variants: list, policy: AdaptivePolicy):
    """Pick one ClueCandidate among same-answer variants under `policy`.

    Falls back to pure quality-ranking when there is only one variant or no
    policy preference applies -- identical to the pre-Phase-6 default.
    """
    if len(variants) == 1:
        return variants[0]

    style_rank = {s: i for i, s in enumerate(policy.prefer_styles)}

    def sort_key(c):
        depth_match = 0
        if policy.prefer_depth is not None:
            depth_match = 0 if c.depth == policy.prefer_depth else 1
        familiarity_term = -policy.familiarity_bias * c.familiarity
        return (
            depth_match,
            style_rank.get(c.style, len(style_rank)),
            familiarity_term,
            -c.quality.total,
        )

    return min(variants, key=sort_key)
