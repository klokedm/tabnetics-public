"""Binary pair ranking on synthetic data only."""

import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC
from tabnetics.classification import HodgeRankClassifier
from tabnetics.classification.hodge_rank import _pair_features


def test_comparison_parity_and_shared_support():
    a = np.array([[1.0, np.nan, 2.0], [3.0, np.nan, np.nan]])
    b = np.array([[-3.0, 1.0, 0.0], [np.nan, 8.0, 9.0]])
    forward, reverse = _pair_features(a, b), _pair_features(b, a)
    np.testing.assert_allclose(
        forward[0],
        [
            4,
            np.nan,
            2,
            -1,
            np.nan,
            1,
            4,
            np.nan,
            2,
            -3,
            np.nan,
            0,
            3,
            np.sqrt(10),
            -2,
            -1.5,
        ],
    )
    assert np.isnan(forward[1, :12]).all()
    np.testing.assert_array_equal(forward[1, 12:], 0)
    reverse[:, [0, 1, 2, -2]] *= -1
    np.testing.assert_array_equal(forward, reverse)


class _Record(BaseEstimator):
    """Expose exactly which pairs were consumed. Return reversed class columns."""

    def fit(self, X, y):
        self.features_ = X
        self.labels_ = y
        self.classes_ = np.array([1, 0])
        return self

    def predict_proba(self, X):
        p = expit(np.nan_to_num(X[:, 0]))
        return np.column_stack((p, 1 - p))


def test_training_orientations_anchor_reference_ties_and_cloning():
    x = np.arange(6.0).reshape(-1, 1)
    y = ["a"] * 4 + ["b"] * 2
    critic = _Record()
    model = HodgeRankClassifier(critic, batch_size=3).fit(x, y)
    assert model.n_pairs_ == 8
    assert not hasattr(critic, "labels_")
    np.testing.assert_array_equal(model.estimator_.labels_, np.repeat([1, 0], 8))
    ab, ba = np.split(model.estimator_.features_, 2)
    assert (ab[:, 0] > 0).all()
    assert len(np.unique(ab, axis=0)) == 8
    np.testing.assert_array_equal(ab[:, 0], -ba[:, 0])
    x[:] = 0
    np.testing.assert_array_equal(model.anchors_.ravel(), np.arange(6.0))
    probe = np.array([[-3.0], [9.0], [np.nan]])
    expected = (2 * expit(probe[:2] - np.arange(6.0)) - 1).mean(axis=1)
    np.testing.assert_allclose(
        model.decision_function(probe), np.r_[expected, 0], atol=1e-7
    )
    np.testing.assert_array_equal(model.predict(probe), ["a", "b", "a"])
    assert not hasattr(model, "predict_proba")
    with pytest.raises(NotFittedError):
        clone(model).predict(probe)


def test_missing_values_persistence_and_independent_query_scores():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 4))
    x[::4, 1:] = np.nan
    model = HodgeRankClassifier(max_anchors=17, max_pairs=101, random_state=8).fit(
        x, x[:, 0] > 0
    )
    assert model.n_pairs_ == 101 and model.anchors_.shape == (17, 4)
    assert model.decision_function(model.anchors_).sum() == pytest.approx(0, abs=1e-12)
    restored = pickle.loads(pickle.dumps(model))
    q = rng.normal(size=(20, 4))
    q[2, :] = np.nan
    initial = model.decision_function(q)
    assert initial[2] == 0 and max(abs(initial)) <= 1
    q[-1] = 123
    restored.set_params(batch_size=31)
    np.testing.assert_array_equal(restored.decision_function(q)[:-1], initial[:-1])
    np.testing.assert_array_equal(restored.decision_function(q[1:2]), initial[1:2])
    np.testing.assert_array_equal(
        clone(model).fit(x, x[:, 0] > 0).anchors_, model.anchors_
    )


def test_large_pair_population_bounded_fit_and_correct_orientation():
    # 2.5 billion possible pairs. Only 64 orientations reach the critic.
    x = np.arange(100000, dtype=float)[:, None] / 100000
    y = np.where(x[:, 0] < 0.5, -4, 7)
    model = HodgeRankClassifier(LogisticRegression(), max_pairs=32, max_anchors=8).fit(
        x, y
    )
    assert model.n_pairs_ == 32
    query = x[::1000]
    assert roc_auc_score(y[::1000], model.decision_function(query)) == 1.0
    np.testing.assert_array_equal(model.predict(query[[0, -1]]), [-4, 7])


@pytest.mark.parametrize("param", ["max_pairs", "batch_size", "max_anchors"])
@pytest.mark.parametrize("value", [True, 0, 1.25])
def test_invalid_fit_limits(param, value):
    with pytest.raises(ValueError, match=param):
        HodgeRankClassifier(**{param: value}).fit([[0], [1]], [0, 1])


def test_reject_invalid_data_and_clear_state_on_fit_failure():
    x = [[0.0], [1.0], [2.0], [3.0]]
    y = [0, 0, 1, 1]
    model = HodgeRankClassifier(_Record()).fit(x, y)
    with pytest.raises(ValueError):
        model.predict([[np.inf]])
    with pytest.raises(ValueError):
        model.decision_function([[1.0, 2.0]])
    with pytest.raises(ValueError, match="two classes"):
        model.fit(x, [0, 1, 1, 2])
    with pytest.raises(NotFittedError):
        model.predict(x)
    with pytest.raises(TypeError, match="predict_proba"):
        HodgeRankClassifier(LinearSVC()).fit(x, y)
    with pytest.raises(ValueError):
        model.fit([[1], [np.inf]], [0, 1])
