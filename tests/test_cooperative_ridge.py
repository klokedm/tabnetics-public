"""Numerical objective, boundary identities, leakage and invalid-input checks."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from tabnetics.multiomics import CooperativeRidgeClassifier


def data(p=12):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(36, p))
    y = (X[:, 0] + X[:, p // 2] + rng.normal(0, 0.2, len(X)) > 0).astype(int)
    return X, y, (tuple(range(p // 2)), tuple(range(p // 2, p)))


@pytest.mark.parametrize("p", [12, 180])
@pytest.mark.parametrize("rho", [0.0, 0.3, 1.0, 3.0])
def test_matches_direct_objective_stationarity(p, rho):
    X, y, blocks = data(p)
    model = CooperativeRidgeClassifier(blocks, alpha=0.07, rho=rho).fit(X, y)
    Z = model.scaler_.transform(X) / model.block_scales_
    w = model.normalized_coef_
    t = 2 * y - 1 - model.response_mean_
    gradient = Z.T @ (Z @ w - t) / len(X) + model.alpha * w
    left, right = blocks
    disagreement = Z[:, left] @ w[list(left)] - Z[:, right] @ w[list(right)]
    gradient[list(left)] += rho * Z[:, left].T @ disagreement / len(X)
    gradient[list(right)] -= rho * Z[:, right].T @ disagreement / len(X)
    np.testing.assert_allclose(gradient, 0, atol=2e-12)
    np.testing.assert_allclose(
        model.block_decision_function(X).sum(axis=1) + model.response_mean_,
        model.decision_function(X),
        atol=1e-12,
    )


def test_zero_is_concatenated_ridge_and_one_is_independent_block_average():
    X, y, _ = data()
    blocks = (tuple(range(4)), tuple(range(4, 8)), tuple(range(8, 12)))
    for rho in (0.0, 1.0):
        model = CooperativeRidgeClassifier(blocks, alpha=0.1, rho=rho).fit(X, y)
        Z = model.scaler_.transform(X) / model.block_scales_
        target = 2 * y - 1
        if rho == 0:
            expected = Ridge(alpha=len(X) * 0.1).fit(Z, target).predict(Z)
        else:
            expected = np.mean(
                [
                    Ridge(alpha=len(X) * 0.1 / 3).fit(Z[:, b], target).predict(Z[:, b])
                    for b in blocks
                ],
                axis=0,
            )
        np.testing.assert_allclose(model.decision_function(X), expected, atol=1e-12)


def test_imputation_and_single_row_predictions_are_inductive_and_cloneable():
    X, y, blocks = data()
    X[0, 0] = np.nan
    X[:, 2] = np.nan
    model = clone(CooperativeRidgeClassifier(blocks, rho=0.5)).fit(
        X, np.where(y, "risk", "low")
    )
    medians, mean = model.imputer_.statistics_.copy(), model.scaler_.mean_.copy()
    batch = np.vstack([X[:2], np.full((1, X.shape[1]), 1e6)])
    np.testing.assert_allclose(
        model.decision_function(batch)[:2], model.decision_function(X[:2])
    )
    np.testing.assert_array_equal(model.imputer_.statistics_, medians)
    np.testing.assert_array_equal(model.scaler_.mean_, mean)
    assert set(model.predict(X)) <= {"risk", "low"}
    assert not hasattr(model, "predict_proba")
    with pytest.raises(ValueError, match="feature count"):
        model.predict(X[:, :-1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0},
        {"alpha": np.nan},
        {"rho": -1},
        {"rho": np.inf},
        {"blocks": ((0, 1), (1, 2))},
        {"blocks": ((0.0,), (1.0,))},
        {"normalize_blocks": "yes"},
    ],
)
def test_invalid_configuration_fails_without_usable_stale_state(kwargs):
    X, y, blocks = data()
    model = CooperativeRidgeClassifier(blocks).fit(X, y)
    model.set_params(**kwargs)
    with pytest.raises(ValueError):
        model.fit(X, y)
    with pytest.raises(NotFittedError):
        model.predict(X)


def test_binary_labels_and_finite_features_required():
    X, y, blocks = data()
    for labels in (np.zeros(len(y)), np.arange(len(y)) % 3):
        with pytest.raises(ValueError, match="two classes"):
            CooperativeRidgeClassifier(blocks).fit(X, labels)
    X[0, 0] = np.inf
    with pytest.raises(ValueError):
        CooperativeRidgeClassifier(blocks).fit(X, y)
