"""Hand-calculated k-TSP mathematics and sklearn contract witnesses."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from tabnetics.classification.ktsp import KTSPClassifier


def fixture():
    return np.array([[1, 2, 3, 4, 5, 6]] * 2 + [[6, 5, 4, 3, 2, 1]] * 2), np.array([0, 0, 1, 1])


def test_hand_calculated_secondary_ranking_disjoint_pairs_and_votes():
    X, y = fixture()
    model = KTSPClassifier().fit(X, y)
    np.testing.assert_array_equal(model.pairs_, [[0, 5], [1, 4], [2, 3]])
    np.testing.assert_array_equal(model.pair_scores_, [1, 1, 1])
    np.testing.assert_array_equal(model.secondary_scores_, [10, 6, 2])
    np.testing.assert_array_equal(model.pair_class_probabilities_, [[1, 0]] * 3)
    np.testing.assert_array_equal(model.pair_ordering_counts_, [[2, 0]] * 3)
    np.testing.assert_array_equal(model.class_rank_sums_twice_,
                                  [[4, 8, 12, 16, 20, 24], [24, 20, 16, 12, 8, 4]])
    np.testing.assert_array_equal(model.less_class_indices_, [0, 0, 0])
    assert len(set(model.pairs_.ravel())) == 6
    query = np.array([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1], [1, 9, 3, 4, 5, 6], [1]*6])
    np.testing.assert_array_equal(model.decision_function(query), [-3, 3, -1, 3])
    np.testing.assert_array_equal(model.predict(query), [0, 1, 0, 1])
    assert model.requested_n_pairs_ == model.n_pairs_ == 3
    assert not model.fit_metadata_["exact_published_protocol"]
    assert model.fit_metadata_["rank_scope"] == "all_supplied_features"
    assert not hasattr(model, "predict_proba")


def test_average_rank_and_strict_expression_ties():
    X = [[1, 1], [1, 2], [2, 1], [1, 1]]
    model = KTSPClassifier(n_pairs=1).fit(X, [0, 0, 1, 1])
    np.testing.assert_array_equal(model.pair_scores_, [.5])
    np.testing.assert_array_equal(model.secondary_scores_, [1.])
    np.testing.assert_array_equal(model.pair_class_probabilities_, [[.5, 0]])
    np.testing.assert_array_equal(model.predict([[1, 1], [1, 2], [2, 1]]), [1, 0, 1])


def test_equal_probabilities_use_reversed_orientation_and_tertiary_order():
    model = KTSPClassifier(feature_ids=("f", "e", "d", "c", "b", "a")).fit(np.ones((4, 6)), [0, 0, 1, 1])
    assert model.pair_feature_ids_ == (("a", "b"), ("c", "d"), ("e", "f"))
    np.testing.assert_array_equal(model.less_class_indices_, [1, 1, 1])
    np.testing.assert_array_equal(model.pair_scores_, [0, 0, 0])
    np.testing.assert_array_equal(model.predict(np.ones((1, 6))), [0])
    np.testing.assert_array_equal(model.predict([[6, 5, 4, 3, 2, 1]]), [1])


def test_named_feature_permutation_preserves_canonical_order_including_equality():
    X, y = fixture()
    ids = ("f", "a", "e", "b", "d", "c")
    order = np.array([3, 5, 1, 4, 2, 0])
    first = KTSPClassifier(feature_ids=ids).fit(X, y)
    second = KTSPClassifier(feature_ids=tuple(ids[i] for i in order)).fit(X[:, order], y)
    query = np.vstack([X, np.ones(6), [2, 2, 3, 3, 2, 2]])
    assert first.pair_feature_ids_ == second.pair_feature_ids_
    np.testing.assert_array_equal(first.less_class_indices_, second.less_class_indices_)
    np.testing.assert_array_equal(first.decision_function(query), second.decision_function(query[:, order]))


@pytest.mark.parametrize("labels", [[False, False, True, True], [-4, -4, 9, 9], [1., 1., 2., 2.], ["z", "z", "a", "a"]])
def test_typed_labels_and_reordering(labels):
    X, _ = fixture()
    model = KTSPClassifier().fit(X, labels)
    np.testing.assert_array_equal(model.predict(X), labels)
    order = [3, 1, 0, 2]
    reordered = KTSPClassifier().fit(X[order], np.asarray(labels)[order])
    np.testing.assert_array_equal(reordered.predict(X), labels)


def test_common_strictly_increasing_per_sample_transforms_preserve_rule():
    X, y = fixture()
    X = np.vstack([X, [1, 1, 3, 3, 5, 6], [6, 5, 3, 3, 1, 1]])
    y = np.r_[y, 0, 1]
    changed = np.log(X) * np.arange(1, 7)[:, None] + np.arange(6)[:, None]
    first, second = KTSPClassifier().fit(X, y), KTSPClassifier().fit(changed, y)
    np.testing.assert_array_equal(first.pairs_, second.pairs_)
    np.testing.assert_array_equal(first.pair_scores_, second.pair_scores_)
    np.testing.assert_array_equal(first.secondary_scores_, second.secondary_scores_)
    np.testing.assert_array_equal(first.predict(X), second.predict(changed))


def test_per_gene_transform_is_not_an_invariance():
    X = np.array([[1, 2], [1, 3], [3, 1], [2, 1]])
    labels = [0, 0, 1, 1]
    first = KTSPClassifier(n_pairs=1).fit(X, labels)
    transformed = X + [100, 0]
    second = KTSPClassifier(n_pairs=1).fit(transformed, labels)
    assert first.pair_scores_[0] == 1 and second.pair_scores_[0] == 0


def test_large_integer_ordering_is_not_rounded_to_float_ties():
    a = 2**60
    X = np.array([[a, a+1], [a, a+2], [a+1, a], [a+2, a]], dtype=np.int64)
    model = KTSPClassifier(n_pairs=1).fit(X, [0, 0, 1, 1])
    np.testing.assert_array_equal(model.predict(X), [0, 0, 1, 1])
    np.testing.assert_array_equal(model.secondary_scores_, [2.])


def test_clone_pickle_batch_independence_and_fitted_parameter_snapshot():
    X, y = fixture()
    model = KTSPClassifier().fit(X, y)
    assert is_classifier(model)
    copied = clone(model)
    assert copied.get_params() == model.get_params() and not hasattr(copied, "pairs_")
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    before = pickle.dumps(model)
    np.testing.assert_array_equal(model.decision_function(X), np.concatenate([model.decision_function(row[None]) for row in X]))
    assert pickle.dumps(model) == before
    model.n_pairs = 1
    assert model.n_pairs_ == model.requested_n_pairs_ == 3
    np.testing.assert_array_equal(model.predict(X), y)


@pytest.mark.parametrize("count", [0, -1, 2, 4, 1.0, True, np.bool_(True)])
def test_invalid_pair_counts(count):
    X, y = fixture()
    with pytest.raises(ValueError): KTSPClassifier(n_pairs=count).fit(X, y)


def test_insufficient_pairs_and_failed_refit_clear_all_fitted_state():
    X, y = fixture()
    model = KTSPClassifier().fit(X, y)
    with pytest.raises(ValueError, match="Insufficient"): model.fit(X[:, :4], y)
    assert not any(name.endswith("_") for name in vars(model))
    with pytest.raises(NotFittedError): model.predict(X)


@pytest.mark.parametrize("labels", [[0, 0, 0, 1], [0, 1, 2, 2], [0, 0, np.nan, np.nan], [0, 0, np.inf, np.inf], [0, 0, "a", "a"], [False, False, 1, 1], [0., 0., .2, .2], [[0], [0], [1], [1]]])
def test_invalid_targets(labels):
    X, _ = fixture()
    with pytest.raises(ValueError): KTSPClassifier().fit(X, labels)


@pytest.mark.parametrize("ids", ["abcdef", ("a",)*6, ("a",), ("a", "b", "c", "d", "e", ""), tuple(range(6))])
def test_invalid_feature_ids(ids):
    X, y = fixture()
    with pytest.raises(ValueError): KTSPClassifier(feature_ids=ids).fit(X, y)


@pytest.mark.parametrize("bad", [np.full((4, 6), np.nan), np.full((4, 6), np.inf), np.ones((4, 6), dtype=complex), np.ones((4, 6), dtype=bool), np.ma.array(np.ones((4, 6))), np.ones(6)])
def test_invalid_train_and_predict_matrices(bad):
    X, y = fixture()
    model = KTSPClassifier().fit(X, y)
    with pytest.raises(ValueError): model.predict(bad)
    with pytest.raises(ValueError): model.fit(bad, y)
    with pytest.raises(NotFittedError): model.predict(X)


def test_prediction_width_mismatch():
    X, y = fixture()
    with pytest.raises(ValueError, match="width"): KTSPClassifier().fit(X, y).predict(X[:, :4])


def test_matches_independent_global_pair_sort_with_unequal_class_counts():
    # Reference materializes every pair once, ranks with Python counts, then
    # traverses the global ordering; production scans bounded blocks each step.
    X = np.array([[1, 4, 2, 2, 5, 3, 7, 0], [2, 2, 5, 1, 4, 0, 3, 6],
                  [3, 1, 2, 4, 2, 5, 0, 7], [6, 5, 4, 3, 2, 1, 0, 0],
                  [2, 6, 3, 1, 0, 4, 5, 2]])
    y = np.array([0, 0, 1, 1, 1])
    ranks = [[1 + sum(v < value for v in row) + (sum(v == value for v in row)-1)/2
              for value in row] for row in X.tolist()]
    candidates = []
    for i in range(X.shape[1]):
        for j in range(i+1, X.shape[1]):
            probabilities, rank_means = [], []
            for cls in (0, 1):
                rows = [r for r in range(len(y)) if y[r] == cls]
                probabilities.append(sum(X[r, i] < X[r, j] for r in rows) / len(rows))
                rank_means.append(sum(ranks[r][i]-ranks[r][j] for r in rows) / len(rows))
            candidates.append((abs(probabilities[0]-probabilities[1]), abs(rank_means[0]-rank_means[1]), i, j, probabilities))
    used, selected = set(), []
    # Round only the reference sorting keys to resolve rational ties represented
    # through floating-point subtraction; production uses exact count numerators.
    for item in sorted(candidates, key=lambda v: (-round(v[0], 12), -round(v[1], 12), v[2], v[3])):
        if item[2] not in used and item[3] not in used:
            selected.append(item)
            used.update(item[2:4])
            if len(selected) == 3: break
    model = KTSPClassifier().fit(X, y)
    np.testing.assert_array_equal(model.pairs_, [item[2:4] for item in selected])
    np.testing.assert_allclose(model.pair_scores_, [item[0] for item in selected])
    np.testing.assert_allclose(model.secondary_scores_, [item[1] for item in selected])
    np.testing.assert_allclose(model.pair_class_probabilities_, [item[4] for item in selected])


def test_pair_search_crosses_bounded_block_boundary_without_screening():
    ascending = np.arange(260)
    X = np.stack([ascending, ascending, ascending[::-1], ascending[::-1]])
    model = KTSPClassifier(n_pairs=1).fit(X, [0, 0, 1, 1])
    np.testing.assert_array_equal(model.pairs_, [[0, 259]])
    np.testing.assert_array_equal(model.secondary_scores_, [518.])
