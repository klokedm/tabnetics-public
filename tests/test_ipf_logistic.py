"""Verify the weighted L1 objective and inductive/preprocessing boundary."""

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from tabnetics.core.compat import make_logistic_regression
from tabnetics.multiomics import BlockPenaltyLogisticClassifier


def data():
    rng = np.random.default_rng(92)
    X = rng.normal(size=(160, 12))
    y = (rng.random(160) < expit(1.4 * X[:, 0] - 1.2 * X[:, 7] + 0.4)).astype(int)
    return X, y, (tuple(range(6)), tuple(range(6, 12)))


@pytest.mark.parametrize("weights", [None, "balanced"])
def test_weighted_l1_kkt_conditions_with_unequal_factors(weights):
    X, y, blocks = data()
    model = BlockPenaltyLogisticClassifier(
        blocks, (0.4, 2.0), C=0.3, class_weight=weights, tol=1e-9
    ).fit(X, y)
    assert model.converged_
    Z = model.scaler_.transform(X)
    beta = model.standardized_coef_[0]
    sample_weights = (
        np.ones(len(y)) if weights is None else len(y) / (2 * np.bincount(y)[y])
    )
    residual = sample_weights * (model.predict_proba(X)[:, 1] - y)
    gradient = Z.T @ residual
    bound = model.feature_penalty_factors_ / model.C
    active = beta != 0
    assert active.any() and (~active).any()
    np.testing.assert_allclose(
        gradient[active] + bound[active] * np.sign(beta[active]), 0, atol=1e-4
    )
    assert np.all(np.abs(gradient[~active]) <= bound[~active] + 1e-4)
    assert abs(residual.sum()) < 1e-4  # intercept is not penalized


def test_uniform_factors_equal_ordinary_l1_and_common_factor_rescales_C():
    X, y, blocks = data()
    for factor in (1.0, 3.0):
        model = BlockPenaltyLogisticClassifier(
            blocks, (factor, factor), C=0.3, tol=1e-9
        ).fit(X, y)
        Z = model.scaler_.transform(X)
        control = make_logistic_regression(
            penalty="l1",
            solver="saga",
            C=0.3 / factor,
            tol=1e-9,
            max_iter=20000,
            random_state=42,
        ).fit(Z, y)
        np.testing.assert_allclose(
            model.decision_function(X), control.decision_function(Z), atol=1e-5
        )


def test_missing_values_labels_and_inductive_inference():
    X, y, blocks = data()
    X[0, 0] = np.nan
    X[:, 5] = np.nan
    model = clone(BlockPenaltyLogisticClassifier(blocks, (1.0, 0.5))).fit(
        X, np.where(y, "risk", "low")
    )
    median, mean = model.imputer_.statistics_.copy(), model.scaler_.mean_.copy()
    probes = np.vstack([X[:2], np.full((1, 12), 1e6)])
    np.testing.assert_allclose(
        model.decision_function(probes)[:2], model.decision_function(X[:2])
    )
    np.testing.assert_array_equal(model.imputer_.statistics_, median)
    np.testing.assert_array_equal(model.scaler_.mean_, mean)
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    assert set(model.predict(X)) <= {"low", "risk"}
    with pytest.raises(ValueError, match="feature count"):
        model.predict(X[:, :-1])


@pytest.mark.parametrize(
    "factors", [(0.0, 1.0), (-1.0, 1.0), (1.0, np.inf), (1.0,), ((1.0,), (1.0,))]
)
def test_invalid_factors_invalidate_previous_fit(factors):
    X, y, blocks = data()
    model = BlockPenaltyLogisticClassifier(blocks, (1.0, 1.0)).fit(X, y)
    model.set_params(penalty_factors=factors)
    with pytest.raises(ValueError, match="penalty factor"):
        model.fit(X, y)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_nonconvergence_is_visible():
    X, y, blocks = data()
    from sklearn.exceptions import ConvergenceWarning

    with pytest.warns(ConvergenceWarning):
        model = BlockPenaltyLogisticClassifier(
            blocks, (1.0, 1.0), max_iter=1, tol=1e-12
        ).fit(X, y)
    assert not model.converged_
