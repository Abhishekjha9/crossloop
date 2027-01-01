from crossloop.learning.bayesian_model import DifficultyModel, WordFeatures
from crossloop.schemas.learning import ClueObservation, DifficultyModelState

PERSONAS = ("sports_fan", "entertainment_fan", "current_affairs_fan")


def _obs(persona="sports_fan", accessible=True, depth="article", style="direct", correct=True):
    return ClueObservation(
        persona=persona,
        topic="sports",
        topic_accessible=accessible,
        depth=depth,
        style=style,
        familiarity=0.5,
        answer_length=5,
        intersections=0,
        correct=correct,
    )


def test_empty_state_predicts_global_prior_mean():
    state = DifficultyModelState()
    model = DifficultyModel(state, PERSONAS)
    pred = model.predict(
        "sports_fan",
        True,
        WordFeatures("1A", "sports", "article", "direct", 0.5, 5, 0),
    )
    assert abs(pred - state.global_prior_mean) < 1e-9


def test_sparse_leaf_backs_off_toward_parent_not_raw_empirical_rate():
    # A single incorrect observation in an otherwise-untouched leaf should
    # NOT crash the estimate to near 0 -- hierarchical backoff keeps it
    # close to the (still-sparse) persona-level estimate.
    state = DifficultyModelState(observations_by_round={"r1": [_obs(correct=False)]})
    model = DifficultyModel(state, PERSONAS)
    pred = model.predict(
        "sports_fan", True, WordFeatures("1A", "sports", "article", "direct", 0.5, 5, 0)
    )
    assert pred > 0.15, "one failure should not collapse the sparse-data estimate to ~0"
    assert pred < state.global_prior_mean, "but it should still pull the estimate down"


def test_many_consistent_observations_dominate_toward_empirical_rate():
    obs = [_obs(correct=False) for _ in range(30)]
    state = DifficultyModelState(observations_by_round={"r1": obs})
    model = DifficultyModel(state, PERSONAS)
    pred = model.predict(
        "sports_fan", True, WordFeatures("1A", "sports", "article", "direct", 0.5, 5, 0)
    )
    assert pred < 0.2, "30 consistent failures should pull the leaf estimate close to 0"


def test_correct_and_incorrect_move_estimate_in_expected_directions():
    state_correct = DifficultyModelState(
        observations_by_round={"r1": [_obs(correct=True) for _ in range(10)]}
    )
    state_incorrect = DifficultyModelState(
        observations_by_round={"r1": [_obs(correct=False) for _ in range(10)]}
    )
    features = WordFeatures("1A", "sports", "article", "direct", 0.5, 5, 0)
    pred_correct = DifficultyModel(state_correct, PERSONAS).predict("sports_fan", True, features)
    pred_incorrect = DifficultyModel(state_incorrect, PERSONAS).predict(
        "sports_fan", True, features
    )
    assert pred_correct > pred_incorrect


def test_censored_unattempted_clues_are_never_recorded_as_observations():
    # The model itself has no notion of "unattempted" -- this is enforced at
    # observation-construction time (see test_learning_engine.py). Here we
    # simply confirm an empty observation list behaves identically to a
    # freshly-reset model (i.e. nothing was silently counted).
    empty_state = DifficultyModelState()
    one_round_no_obs = DifficultyModelState(observations_by_round={"r1": []})
    features = WordFeatures("1A", "sports", "article", "direct", 0.5, 5, 0)
    p1 = DifficultyModel(empty_state, PERSONAS).predict("sports_fan", True, features)
    p2 = DifficultyModel(one_round_no_obs, PERSONAS).predict("sports_fan", True, features)
    assert p1 == p2


def test_probability_in_band_sums_to_one_across_all_counts():
    state = DifficultyModelState()
    model = DifficultyModel(state, PERSONAS)
    words = [WordFeatures(f"{i}A", "sports", "article", "direct", 0.5, 5, 0) for i in range(8)]
    total = sum(model.probability_in_band("sports_fan", ["sports"], words, k, k) for k in range(9))
    assert abs(total - 1.0) < 1e-9


def test_familiarity_and_length_secondary_adjustment_is_bounded():
    state = DifficultyModelState()
    model = DifficultyModel(state, PERSONAS)
    low_familiarity = WordFeatures("1A", "sports", "article", "direct", 0.0, 9, 0)
    high_familiarity = WordFeatures("1A", "sports", "article", "direct", 1.0, 3, 8)
    p_low = model.predict("sports_fan", True, low_familiarity)
    p_high = model.predict("sports_fan", True, high_familiarity)
    assert p_high > p_low
    assert abs(p_high - p_low) <= 0.3 + 1e-9  # two bounded +/-0.15 adjustments
