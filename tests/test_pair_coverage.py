"""Exact training objectives, inference and public sklearn interfaces."""

from itertools import combinations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_is_fitted
from tabnetics.classification import RankPrototypeClassifier
from tabnetics.core.rank_geometry import check_capacity
from tabnetics.feature_selection import PairCoverageSelector


def test_saturation_preserves_a_pair_lost_by_static_ranking():
    # The first two columns are strong but collapse b vs c. The last
    # column has small pooled separation and distinguishes those classes.
    X = np.array([[0, 0, -2], [0, 0, 2], [1, 1, -1], [1, 1, -1], [1, 1, 1], [1, 1, 1]])
    y = np.repeat(["a", "b", "c"], 2)
    pipe = make_pipeline(PairCoverageSelector(2), RankPrototypeClassifier()).fit(X, y)
    selector, model = pipe
    np.testing.assert_array_equal(selector.uncapped_scores_, [32, 32, 6])
    np.testing.assert_array_equal(selector.selection_order_, [0, 2])
    np.testing.assert_array_equal(selector.marginal_gains_, [18, 4])
    assert selector.coverage_ == 22
    np.testing.assert_array_equal(selector.get_support(), [True, False, True])
    np.testing.assert_array_equal(model.centers_, selector.centers_[:, [0, 2]])
    np.testing.assert_array_equal(pipe.predict(X), y)
    assert np.all(pipe.decision_function(X).argmax(axis=1) == np.repeat([0, 1, 2], 2))
    np.testing.assert_array_equal(clone(pipe).fit(X[::-1], y[::-1]).predict(X), y)


def test_saturated_suffix_uses_raw_order_then_earliest_unused_position():
    X = np.array([[0, 0, 0, 0, 1], [1, 0, 0, 0, 1], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
    s = PairCoverageSelector(4).fit(X.repeat(2, axis=0), np.repeat([0, 1], 4))
    assert s.pair_cap_ == 32
    np.testing.assert_array_equal(s.selection_order_, [1, 2, 3, 0])
    np.testing.assert_array_equal(s.marginal_gains_, [32, 0, 0, 0])
    assert s.coverage_upper_bound_ == s.coverage_ == 32


def test_every_greedy_step_and_optimum_bound():
    rng = np.random.default_rng(393)
    for k in (1, 2, 4, 8, 20):
        X = rng.integers(0, 5, size=(15, 8))
        y = np.repeat([0, 1, 2, 3], [8, 3, 3, 1])
        s = PairCoverageSelector(k).fit(X, y)
        left, right = np.triu_indices(4, k=1)
        evidence = (s.centers_[left] - s.centers_[right]) ** 2

        def coverage(cols, cap=s.pair_cap_, scores=evidence):
            return np.minimum(cap, scores[:, cols].sum(axis=1)).sum()

        prefix = []
        for j, gain in zip(s.selection_order_, s.marginal_gains_, strict=True):
            pool = set(range(8)).difference(prefix)
            best = max(
                pool, key=lambda i: (coverage(prefix + [i]), evidence[:, i].sum(), -i)
            )
            assert j == best
            assert coverage(prefix + [j]) == coverage(prefix) + gain
            prefix.append(j)
        assert s.coverage_ == coverage(prefix)
        assert len(prefix) == min(8, k)
        opt = max(coverage(list(c)) for c in combinations(range(8), len(prefix)))
        assert s.coverage_ <= opt <= s.coverage_upper_bound_
        np.testing.assert_array_equal(s.transform(X), X[:, sorted(prefix)])


def test_training_only_ranks_and_strictly_increasing_recodings():
    X = np.array([[1, 0], [1, 1], [2, 0], [3, 1], [4, 1]])
    y = np.array([3, 3, 3, 7, 7])
    model = RankPrototypeClassifier().fit(X, y)
    query = np.array([[-3, 1], [1.5, 0], [2, 1], [9, 0]])
    distances = model.squared_distances(query)
    for a, d in zip(query, distances, strict=True):
        coord = (X < a).sum(axis=0) + (X <= a).sum(axis=0)
        np.testing.assert_array_equal(d, ((model.centers_ - coord) ** 2).sum(axis=1))
        np.testing.assert_array_equal(model.squared_distances([a]), [d])
    alt = RankPrototypeClassifier().fit((X[::-1] ** 3) + 1, y[::-1])
    np.testing.assert_array_equal(alt.squared_distances(query**3 + 1), distances)
    np.testing.assert_array_equal(
        model.decision_function(query), distances[:, 0] - distances[:, 1]
    )
    assert np.all(model.predict(query)[model.decision_function(query) > 0] == 7)


def test_certification_is_strict_and_ties_are_stable():
    X = [[0], [0], [1], [1]]
    model = RankPrototypeClassifier().fit(X, ["z", "z", "a", "a"])
    np.testing.assert_array_equal(model.predict([[0], [0.5], [1]]), ["z", "a", "a"])
    np.testing.assert_array_equal(
        model.certified_mask([[0], [0.5], [1]]), [False, False, False]
    )
    model.fit([[0], [1]], ["z", "a"])
    np.testing.assert_array_equal(model.certified_mask([[1]]), [True])
    model.fit([[0], [0]], ["z", "a"])
    assert not model.certified_mask([[0]])[0]


@pytest.mark.parametrize(
    "estimator", [PairCoverageSelector(), RankPrototypeClassifier()]
)
def test_bad_training_data_invalidates_previous_fit(estimator):
    X = [[0], [1]]
    for matrix, labels in [
        (X, [1, 1]),
        (X, [0, "0"]),
        (X, [1]),
        (X, [0.2, 0.4]),
        ([[0], [np.nan]], [0, 1]),
        ([[0], [np.inf]], [0, 1]),
        ([[0], [2**53 + 1]], [0, 1]),
        (np.ma.array(X), [0, 1]),
    ]:
        estimator.fit(X, [0, 1])
        with pytest.raises(ValueError):
            estimator.fit(matrix, labels)
        with pytest.raises(NotFittedError):
            check_is_fitted(estimator)
    estimator.fit(X, [0, 1])
    operation = getattr(estimator, "predict", None) or estimator.transform
    with pytest.raises(ValueError):
        operation([[0, 1]])


def test_impossible_integer_ranges_and_invalid_budgets_are_rejected():
    with pytest.raises(ValueError, match="overflow"):
        check_capacity(1_000_000, 10_000_000, 2)
    with pytest.raises(ValueError, match="overflow"):
        check_capacity(100_000, 1, 100_000)
    for k in [False, 1.2, 0, -1]:
        with pytest.raises(ValueError, match="n_features"):
            PairCoverageSelector(k).fit([[1], [2]], [0, 1])


def test_blocked_and_cached_paths_agree(monkeypatch):
    from tabnetics.feature_selection import pair_coverage

    rng = np.random.default_rng(42)
    X = rng.integers(-2, 4, size=(31, 25))
    y = np.arange(31) % 4
    cached = PairCoverageSelector(9).fit(X, y)
    monkeypatch.setattr(pair_coverage, "_MAX_EVIDENCE_ELEMENTS", 24)
    blocked = PairCoverageSelector(9).fit(X[::-1], y[::-1])
    for key in vars(cached):
        np.testing.assert_array_equal(getattr(cached, key), getattr(blocked, key))
