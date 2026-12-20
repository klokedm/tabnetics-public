"""Mathematical and estimator-contract witnesses for binary Golub-style voting."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from tabnetics.classification.golub import GolubWeightedVoteClassifier


def reference_data():
    return np.array([[0., 6.], [2., 4.], [4., 2.], [6., 0.]]), np.array([0, 0, 1, 1])


def test_hand_computed_normalization_weights_midpoints_and_votes():
    X, y = reference_data()
    model = GolubWeightedVoteClassifier(n_features=2, feature_ids=("up", "down")).fit(X, y)
    scale = np.sqrt(20/3)
    np.testing.assert_allclose(model.mean_, [3, 3])
    np.testing.assert_allclose(model.scale_, [scale, scale])
    np.testing.assert_allclose(model.weights_, [np.sqrt(2), -np.sqrt(2)])
    np.testing.assert_allclose(model.midpoints_, [0, 0], atol=1e-15)
    np.testing.assert_allclose(model.class_std_, np.full((2, 2), np.sqrt(2)/scale))
    query = np.array([[0., 6.], [6., 0.], [6., 6.], [3., 3.]])
    np.testing.assert_allclose(model.decision_function(query), [-6*np.sqrt(2)/scale, 6*np.sqrt(2)/scale, 0, 0], atol=1e-14)
    np.testing.assert_allclose(model.prediction_strength(query), [1, 1, 0, 0], atol=1e-14)
    np.testing.assert_array_equal(model.predict(query), [0, 1, 0, 0])
    np.testing.assert_array_equal(model.rejection_mask(query), [False, False, True, True])
    assert model.selected_feature_ids_ == ("up", "down")
    assert model.fit_metadata_["ddof"] == 1 and not model.fit_metadata_["exact_published_protocol"]
    assert not hasattr(model, "predict_proba")


def test_row_permutation_and_test_batch_independence():
    X, y = reference_data()
    model = GolubWeightedVoteClassifier().fit(X, y)
    reordered = GolubWeightedVoteClassifier().fit(X[[3, 1, 0, 2]], y[[3, 1, 0, 2]])
    query = np.array([[5., 1.], [1., 5.]])
    before = pickle.dumps(model)
    np.testing.assert_allclose(model.decision_function(query), reordered.decision_function(query))
    np.testing.assert_allclose(model.decision_function(query), np.concatenate([model.decision_function(row[None]) for row in query]))
    extra = np.vstack([query, [1000., -1000.]])
    np.testing.assert_allclose(model.decision_function(extra)[:2], model.decision_function(query))
    assert pickle.dumps(model) == before


def test_positive_affine_per_feature_scaling_preserves_votes_and_confidence():
    X, y = reference_data()
    query = np.array([[4., 1.], [2., 5.], [6., 6.]])
    multiplier, offset = np.array([11., .125]), np.array([-45., 7.])
    original = GolubWeightedVoteClassifier().fit(X, y)
    changed = GolubWeightedVoteClassifier().fit(X * multiplier + offset, y)
    np.testing.assert_allclose(original.weights_, changed.weights_, rtol=1e-12)
    np.testing.assert_allclose(original.decision_function(query), changed.decision_function(query*multiplier+offset), atol=1e-12)
    np.testing.assert_allclose(original.prediction_strength(query), changed.prediction_strength(query*multiplier+offset), atol=1e-12)


def test_feature_permutation_lineage_and_deterministic_ties():
    X, y = reference_data()
    X = np.column_stack([X[:, 0], X[:, 0], X[:, 1], X[:, 1]])
    ids = ("up-z", "up-a", "down-z", "down-a")
    original = GolubWeightedVoteClassifier(n_features=2, feature_ids=ids).fit(X, y)
    assert original.selected_feature_ids_ == ("up-a", "down-a")
    order = np.array([3, 0, 2, 1])
    permuted = GolubWeightedVoteClassifier(n_features=2, feature_ids=tuple(ids[i] for i in order)).fit(X[:, order], y)
    assert permuted.selected_feature_ids_ == original.selected_feature_ids_
    np.testing.assert_allclose(permuted.decision_function(X[:, order]), original.decision_function(X))
    positional = GolubWeightedVoteClassifier(n_features=2).fit(X, y)
    np.testing.assert_array_equal(positional.selected_indices_, [0, 2])


def test_reversed_class_assignment_changes_orientation_not_strength():
    X, y = reference_data()
    original = GolubWeightedVoteClassifier().fit(X, y)
    flipped = GolubWeightedVoteClassifier().fit(X, 1-y)
    np.testing.assert_allclose(flipped.weights_, -original.weights_)
    np.testing.assert_allclose(flipped.decision_function(X), -original.decision_function(X))
    np.testing.assert_allclose(flipped.prediction_strength(X), original.prediction_strength(X))
    np.testing.assert_array_equal(flipped.predict(X), 1-original.predict(X))


@pytest.mark.parametrize("labels", [np.array([False, False, True, True]), np.array([3, 3, 8, 8]),
    np.array([3., 3., 8., 8.]), np.array(["AML", "AML", "ALL", "ALL"]),
    np.array(["AML", "AML", "ALL", "ALL"], dtype=object)])
def test_typed_binary_classes_and_label_orientation(labels):
    X, _ = reference_data()
    model = GolubWeightedVoteClassifier().fit(X, labels)
    np.testing.assert_array_equal(model.classes_, np.unique(labels))
    np.testing.assert_array_equal(model.predict(X), labels)
    assert model.predict(X).dtype == labels.dtype
    np.testing.assert_array_equal(model.class_counts_, [2, 2])


def test_constants_even_cap_and_one_direction_tails_are_explicit():
    X, y = reference_data()
    const = GolubWeightedVoteClassifier(n_features=5, denominator_floor=0).fit(np.ones((4, 3)), y)
    assert const.effective_n_features_ == 2
    assert const.fit_metadata_["zero_selected"] == 2
    np.testing.assert_array_equal(const.weights_, np.zeros(3))
    np.testing.assert_array_equal(const.predict(np.ones((2, 3))), [0, 0])
    np.testing.assert_array_equal(const.prediction_strength(np.ones((2, 3))), [0, 0])
    one_way = GolubWeightedVoteClassifier(n_features=4).fit(np.column_stack([X[:, 0]]*4), y)
    assert one_way.effective_n_features_ == 4 and one_way.fit_metadata_["positive_selected"] == 4
    assert len(set(one_way.selected_indices_)) == 4


def test_zero_within_class_variance_floor_policy():
    X = np.array([[0., 2.], [0., 2.], [2., 0.], [2., 0.]])
    y = np.array([0, 0, 1, 1])
    regularized = GolubWeightedVoteClassifier(denominator_floor=.25).fit(X, y)
    expected = (regularized.class_means_[1] - regularized.class_means_[0]) / .25
    np.testing.assert_allclose(regularized.weights_, expected)
    np.testing.assert_array_equal(regularized.predict(X), y)
    with pytest.raises(ValueError, match="Zero within-class denominator"):
        GolubWeightedVoteClassifier(denominator_floor=0).fit(X, y)


def test_decimal_constants_have_exact_zero_normalized_state():
    X = np.full((30, 4), .1)
    y = np.arange(30) % 2
    model = GolubWeightedVoteClassifier(denominator_floor=0).fit(X, y)
    np.testing.assert_array_equal(model.mean_, X[0])
    np.testing.assert_array_equal(model.class_means_, np.zeros((2, 4)))
    np.testing.assert_array_equal(model.class_std_, np.zeros((2, 4)))
    np.testing.assert_array_equal(model.weights_, np.zeros(4))
    np.testing.assert_array_equal(model.prediction_strength(X), np.zeros(30))


def test_threshold_is_inclusive_and_fitted_not_a_forced_label_override():
    X, y = reference_data()
    model = GolubWeightedVoteClassifier(rejection_threshold=1).fit(X, y)
    assert model.rejection_mask(X).all()
    np.testing.assert_array_equal(model.predict(X), y)
    model.rejection_threshold = 0  # Changing a constructor option does not mutate fitted threshold.
    assert model.rejection_mask(X).all()
    boundary = GolubWeightedVoteClassifier(rejection_threshold=0).fit(X, y)
    assert boundary.rejection_mask([[3., 3.]])[0]


@pytest.mark.parametrize("name,value", [("n_features", True), ("n_features", 1), ("n_features", 2.),
    ("denominator_floor", True), ("denominator_floor", -1), ("denominator_floor", np.inf),
    ("denominator_floor", np.nan), ("rejection_threshold", True), ("rejection_threshold", -1),
    ("rejection_threshold", 1.1), ("rejection_threshold", np.nan),
    ("feature_ids", ["x"]), ("feature_ids", ["x", "x"]), ("feature_ids", ["", "b"]),
    ("feature_ids", "ab"), ("feature_ids", [1, 2])])
def test_invalid_parameters_clear_previous_fit(name, value):
    X, y = reference_data()
    model = GolubWeightedVoteClassifier().fit(X, y)
    model.set_params(**{name: value})
    with pytest.raises((ValueError, TypeError)): model.fit(X, y)
    assert not any(key.endswith("_") for key in vars(model))
    with pytest.raises(NotFittedError): model.predict(X)


@pytest.mark.parametrize("bad", ["nan", "inf", "complex", "object", "masked", "rank", "width", "overflow"])
def test_invalid_training_inputs_clear_state(bad):
    X, y = reference_data()
    model = GolubWeightedVoteClassifier().fit(X, y)
    if bad == "nan": X[0, 0] = np.nan
    elif bad == "inf": X[0, 0] = np.inf
    elif bad == "complex": X = X.astype(complex)
    elif bad == "object": X = X.astype(object)
    elif bad == "masked": X = np.ma.array(X)
    elif bad == "rank": X = X.ravel()
    elif bad == "width": X = X[:, :1]
    else: X[:] = 1e308
    with pytest.raises((ValueError, FloatingPointError)): model.fit(X, y)
    with pytest.raises(NotFittedError): model.decision_function([[0, 0]])


@pytest.mark.parametrize("y", [np.array([0, 0, 0, 1]), np.array([0, 1, 2, 2]), np.zeros(4),
    np.array([0, 0, 1, np.nan]), np.array([0., .1, .2, .3]), np.array([0, 0, "x", "x"], dtype=object),
    np.array([None, None, "x", "x"], dtype=object), np.array([[0], [0], [1], [1]]), [0, 0, "x", "x"]])
def test_invalid_classification_targets(y):
    X, _ = reference_data()
    with pytest.raises((ValueError, TypeError)): GolubWeightedVoteClassifier().fit(X, y)


def test_prediction_errors_overflow_and_empty_queries():
    X, y = reference_data()
    model = GolubWeightedVoteClassifier().fit(X, y)
    for query in ([[np.nan, 0]], [[np.inf, 0]], [[1]], np.ones((1, 2), dtype=complex)):
        with pytest.raises(ValueError): model.predict(query)
    # Finite raw measurements overflow standardized voting arithmetic.
    extreme = GolubWeightedVoteClassifier().fit(X / 10, y)
    with pytest.raises((ValueError, FloatingPointError)): extreme.predict([[1e308, -1e308]])
    assert model.predict(np.empty((0, 2))).shape == (0,)
    assert model.prediction_strength(np.empty((0, 2))).shape == (0,)
    with pytest.raises(NotFittedError): GolubWeightedVoteClassifier().predict(X)


def test_clone_pickle_and_training_input_ownership():
    X, y = reference_data()
    ids = ["up", "down"]
    model = GolubWeightedVoteClassifier(n_features=2, feature_ids=ids).fit(X, y)
    copied = clone(model)
    assert copied.get_params() == model.get_params() and not hasattr(copied, "classes_")
    assert is_classifier(model)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    np.testing.assert_allclose(restored.prediction_strength(X), model.prediction_strength(X))
    query = X.copy()
    expected = model.decision_function(query)
    X[:] = 100; y[:] = 99; ids[:] = ["changed", "other"]
    np.testing.assert_allclose(model.decision_function(query), expected)
    assert model.feature_ids_ == ("up", "down")
    assert restored.fit_metadata_ == model.fit_metadata_
