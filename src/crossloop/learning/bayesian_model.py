"""Hierarchical Beta-Bernoulli difficulty model.

Mathematical model
------------------
For a given (persona, topic_accessible, depth, style) cell, clue solves are
modeled as Bernoulli trials with an unknown success probability theta, and a
Beta(alpha, beta) distribution is the conjugate prior/posterior over theta.
Observing `s` successes and `f` failures updates alpha -> alpha+s,
beta -> beta+f; the posterior mean alpha/(alpha+beta) is the point estimate
used everywhere else (`BetaBucket.mean`).

Hierarchical backoff
--------------------
With only one puzzle's worth of gameplay per round, most leaf cells
(persona x accessibility x depth x style, 3*2*2*3 = 36 combinations) have
zero or one observation -- far too sparse to trust in isolation. Instead of
fitting each leaf from a fixed, uninformed prior, each leaf's *prior* is the
shrunk posterior mean of its parent in a strict hierarchy:

    global -> persona -> persona+accessibility -> persona+accessibility+depth
        -> persona+accessibility+depth+style

At each step the child's effective prior pseudo-count is
`parent_mean * backoff_strength` / `(1-parent_mean) * backoff_strength`, then
the child's own observed successes/failures are added on top. A leaf with no
observations of its own therefore inherits exactly its parent's estimate; a
leaf with many observations is dominated by its own empirical rate. This is
a standard empirical-Bayes shrinkage technique (the Beta-Bernoulli analogue
of n-gram backoff smoothing), chosen over a full hierarchical MCMC/ML fit
because it is closed-form, dependency-free, and auditable cell-by-cell.

Secondary signals
-----------------
Familiarity, answer length, and per-word intersection count are *not* given
their own Beta-Bernoulli cells (that would fragment the already-sparse data
further). Instead they apply a small, bounded, deterministic nudge on top of
the hierarchical posterior mean -- documented as a heuristic adjustment, not
a further Bayesian update, and capped at +/-0.15 so it can never dominate the
learned signal.
"""

from __future__ import annotations

from dataclasses import dataclass

from crossloop.schemas.learning import BetaBucket, ClueObservation, DifficultyModelState

DEPTHS = ("headline", "article")
STYLES = ("direct", "descriptive", "indirect")

_FAMILIARITY_WEIGHT = 0.15
_INTERSECTION_WEIGHT = 0.02
_INTERSECTION_CAP = 4
_LENGTH_PENALTY_WEIGHT = 0.02
_LENGTH_PENALTY_THRESHOLD = 6
_MAX_ADJUSTMENT = 0.15
_MIN_PROB = 0.01
_MAX_PROB = 0.99


def _counts(observations: list[ClueObservation]) -> tuple[int, int]:
    successes = sum(1 for o in observations if o.correct)
    failures = len(observations) - successes
    return successes, failures


def _bucket(key: str, prior_mean: float, strength: float, obs: list[ClueObservation]) -> BetaBucket:
    successes, failures = _counts(obs)
    alpha = prior_mean * strength + successes
    beta = (1.0 - prior_mean) * strength + failures
    return BetaBucket(key=key, alpha=alpha, beta=beta, successes=successes, failures=failures)


def compute_buckets(
    state: DifficultyModelState, personas: tuple[str, ...]
) -> dict[str, BetaBucket]:
    """Recompute every bucket in the hierarchy from the raw observation log."""
    obs = state.all_observations()
    k = state.backoff_strength
    buckets: dict[str, BetaBucket] = {}

    global_bucket = _bucket("global", state.global_prior_mean, state.global_prior_strength, obs)
    buckets["global"] = global_bucket

    persona_mean: dict[str, float] = {}
    for persona in personas:
        persona_obs = [o for o in obs if o.persona == persona]
        b = _bucket(f"persona={persona}", global_bucket.mean, k, persona_obs)
        buckets[b.key] = b
        persona_mean[persona] = b.mean

    acc_mean: dict[tuple[str, bool], float] = {}
    for persona in personas:
        for accessible in (True, False):
            sub = [o for o in obs if o.persona == persona and o.topic_accessible == accessible]
            key = f"persona={persona}|acc={accessible}"
            b = _bucket(key, persona_mean[persona], k, sub)
            buckets[key] = b
            acc_mean[(persona, accessible)] = b.mean

    depth_mean: dict[tuple[str, bool, str], float] = {}
    for persona in personas:
        for accessible in (True, False):
            for depth in DEPTHS:
                sub = [
                    o
                    for o in obs
                    if o.persona == persona
                    and o.topic_accessible == accessible
                    and o.depth == depth
                ]
                key = f"persona={persona}|acc={accessible}|depth={depth}"
                b = _bucket(key, acc_mean[(persona, accessible)], k, sub)
                buckets[key] = b
                depth_mean[(persona, accessible, depth)] = b.mean

    for persona in personas:
        for accessible in (True, False):
            for depth in DEPTHS:
                for style in STYLES:
                    sub = [
                        o
                        for o in obs
                        if o.persona == persona
                        and o.topic_accessible == accessible
                        and o.depth == depth
                        and o.style == style
                    ]
                    key = f"persona={persona}|acc={accessible}|depth={depth}|style={style}"
                    b = _bucket(key, depth_mean[(persona, accessible, depth)], k, sub)
                    buckets[key] = b

    return buckets


@dataclass
class WordFeatures:
    """Everything the model needs to predict one persona's solve chance."""

    word_id: str
    topic: str
    depth: str
    style: str
    familiarity: float
    answer_length: int
    intersections: int


def _secondary_adjustment(features: WordFeatures) -> float:
    adj = (features.familiarity - 0.5) * 2 * _FAMILIARITY_WEIGHT
    adj += min(features.intersections, _INTERSECTION_CAP) * _INTERSECTION_WEIGHT
    adj -= max(0, features.answer_length - _LENGTH_PENALTY_THRESHOLD) * _LENGTH_PENALTY_WEIGHT
    return max(-_MAX_ADJUSTMENT, min(_MAX_ADJUSTMENT, adj))


class DifficultyModel:
    """Predictive front-end over a fitted hierarchy of `BetaBucket`s.

    Confidence note: every predicted probability is a diagnostic estimate
    derived from a weak prior plus however many genuine observations have
    been recorded -- never treated as ground truth, and always traceable
    back to a specific bucket's successes/failures via `self.buckets`.
    """

    def __init__(self, state: DifficultyModelState, personas: tuple[str, ...]) -> None:
        self.state = state
        self.personas = personas
        self.buckets = compute_buckets(state, personas)

    def predict(self, persona: str, topic_accessible: bool, features: WordFeatures) -> float:
        key = (
            f"persona={persona}|acc={topic_accessible}|depth={features.depth}"
            f"|style={features.style}"
        )
        bucket = self.buckets.get(key)
        base = bucket.mean if bucket is not None else self.state.global_prior_mean
        prob = base + _secondary_adjustment(features)
        return max(_MIN_PROB, min(_MAX_PROB, prob))

    def expected_solved(
        self, persona: str, persona_topics: list[str], words: list[WordFeatures]
    ) -> float:
        return sum(self.predict(persona, w.topic in persona_topics, w) for w in words)

    def probability_in_band(
        self,
        persona: str,
        persona_topics: list[str],
        words: list[WordFeatures],
        low: int,
        high: int,
    ) -> float:
        """Exact Poisson-binomial P(low <= words_solved <= high)."""
        probs = [self.predict(persona, w.topic in persona_topics, w) for w in words]
        n = len(probs)
        dist = [1.0] + [0.0] * n
        for p in probs:
            for k in range(n, 0, -1):
                dist[k] = dist[k] * (1 - p) + dist[k - 1] * p
            dist[0] *= 1 - p
        return sum(dist[low : high + 1])
