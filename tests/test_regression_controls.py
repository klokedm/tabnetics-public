"""Numerical, isolation and failure checks for explicit regression controls."""

import pickle
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from tabnetics.pipeline.regression_controls import (
    LeverageRegressor,
    TailTable,
    _gate,
    leaf_mass,
    risk_floor,
    swap_loss,
)
from tabnetics.pipeline.tasks import TaskError


def test_swap_charge_matches_pinball_for_all_orders_and_positions():
    levels = np.array([0.05, 0.41, 0.6, 0.94])
    raw = np.array(list(permutations([-3.0, 1.0, 1.0, 7.0])))
    result = swap_loss(raw, levels)
    np.testing.assert_array_equal(result.predictions, np.sort(raw, axis=1))
    for value in [-10, -3, 0, 1, 5, 7, 40]:

        def loss(prediction, value=value):
            return ((value - prediction) * (levels - (value < prediction))).mean(axis=1)

        np.testing.assert_allclose(
            loss(raw) - loss(result.predictions), result.charge, atol=1e-14
        )
    assert result.swaps.max() == 5
    assert not result.admit(max_charge=0)
    assert result.admit(max_charge=0, sample_weight=(result.swaps == 0).astype(float))
    assert swap_loss([[2, 2]], [0.1, 0.9]).charge[0] == 0


@pytest.mark.parametrize(
    "levels", [[0.5, 0.5], [1, 0.1], [0, 0.8], [0.9, 1], [0.5], [0.1, np.nan]]
)
def test_quantile_levels_and_shape(levels):
    with pytest.raises(ValueError):
        swap_loss([[1, 2]], levels)


def test_leverage_gate_is_sharp_and_redescends():
    x = np.array([-1e300, -2, -1, 0, 1, 2, 1e300])
    values = np.abs(np.outer(_gate(x), _gate(x)))
    assert values.max() == values[2, 4] == 0.25
    assert values[-1, 4] < values[-2, 4] < values[-3, 4]


@pytest.mark.parametrize("damping", ["both", "feature", "residual", "row_norm"])
def test_leverage_weighted_missing_and_frozen_fit(damping):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(51, 3))
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(size=51) * 0.1
    x[::5, 1] = np.nan
    w = rng.integers(1, 4, len(y))
    w[-1] = 0
    x[-1, :], y[-1] = 1e8, -1e8
    fit = LeverageRegressor(damping=damping).fit(x, y, w)
    if damping == "both":
        assert fit.largest_update_ <= 0.25 + 1e-14
    pred = fit.predict(x[:10])
    np.testing.assert_array_equal(pred, pickle.loads(pickle.dumps(fit)).predict(x[:10]))
    repeated = np.repeat(np.arange(len(y)), w)
    reference = clone(fit).fit(x[repeated], y[repeated])
    np.testing.assert_allclose(pred, reference.predict(x[:10]), atol=1e-10)
    x[10:] = 1e7
    np.testing.assert_allclose(fit.predict(x)[:10], pred)
    with pytest.raises(TaskError, match="bundle_unsupported"):
        fit.to_safe_bundle()
    with pytest.raises(TaskError, match="no_observed"):
        fit.fit(np.full_like(x, np.nan), y)
    with pytest.raises(NotFittedError):
        fit.predict(x)


def test_leverage_uses_aligned_training_weights_and_order():
    x = pd.DataFrame({"a": [1, 2, 3], "b": [4, 3, 2]})
    y = pd.Series([1.0, 2.0, 3.0])
    with pytest.raises(TaskError, match="row_identity"):
        LeverageRegressor().fit(x, y[::-1])
    with pytest.raises(ValueError):
        LeverageRegressor().fit(x, y, [-1.0, 2.0, 1.0])
    with pytest.raises(ValueError):
        LeverageRegressor(passes=True).fit(x, y)
    with pytest.raises(ValueError):
        LeverageRegressor().fit(x, y).predict(x[["b", "a"]])


@pytest.mark.parametrize("noise", [(0, 0), (1, 2), (5, 0), (0, 5)])
def test_risk_floor_minimax_and_reversed_noise(noise):
    a, b = noise
    residuals = np.array([-1 - a, -1 + a, 2 - b, 2 + b])
    result = risk_floor(residuals, ["a", "a", "b", "b"])
    assert result.shift == pytest.approx(np.clip(0.5 + (b * b - a * a) / 6, -1, 2))

    def worst(z):
        return np.maximum((z + 1) ** 2 + a * a, (z - 2) ** 2 + b * b)

    assert worst(result.shift) <= worst(np.linspace(-4, 4, 5000)).min() + 1e-12
    np.testing.assert_allclose(result.floors, [a * a, b * b])


def test_risk_floor_duplicates_empty_source_and_equal_means():
    result = risk_floor([3, 5, 4, 7], [1, 1, 2, 3], sample_weight=[1, 1, 2, 0])
    assert result.shift == 4
    np.testing.assert_allclose(result.masses, [0.5, 0.5])
    for sources in (
        [1, 1, 1],
        [1, 2, 3],
        [None, 1, 2],
        ["x", "z", np.nan],
        [1, 2, np.inf],
    ):
        with pytest.raises(TaskError):
            risk_floor([1, 2, 3], sources)


def test_tail_table_both_directions_budget_and_frozen_support():
    fit = TailTable.fit(
        [-2, -2, 0, 2, 50],
        [0, 2, 3, 7, 500],
        sample_weight=[1, 1, 1, 1, 0],
        allowances=(2, 4),
        slope_cap=1.5,
    )
    np.testing.assert_array_equal(fit.knots, [-2, 0, 2])
    np.testing.assert_array_equal(fit.slopes, [-1.0, 1.5])
    d = np.array([0, 1e-7, 1, 2, 7, 100, 1e200])
    for sign, endpoint, value, slope, a in [(-1, -2, 1, -1, 2), (1, 2, 7, 1.5, 4)]:
        actual = fit.predict(endpoint + sign * d) - value
        np.testing.assert_allclose(actual, slope * a * (d / (a + d)), atol=1e-12)
        assert np.max(abs(actual)) <= abs(slope) * a
        assert np.all(abs(np.diff(actual)) <= abs(slope) * np.diff(d) + 1e-12)
    replay = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(fit.predict(d), replay.predict(d))
    with pytest.raises(TaskError, match="bundle_unsupported"):
        fit.to_safe_bundle()
    with pytest.raises(TaskError, match="knots"):
        TailTable.fit([1, 1], [1, 2], allowances=(1, 1), slope_cap=2)
    with pytest.raises(ValueError):
        fit.predict([np.nan])


def test_leaf_mass_matches_normal_equations_and_preserves_supported_total():
    x = [-2, -1, 0, 1, 1.5, 2.1]
    y = [2, 3, 8.2, 1, 3, 9]
    w = [1, 2, 3, 4, 1, 0]
    split = [[0, 1, 2]] * 3
    fit = leaf_mass(x, y, cuts_by_fold=split, strength=3, sample_weight=w)
    np.testing.assert_allclose(fit.masses, [3, 3, 5, 0])
    assert fit.masses @ fit.corrections == pytest.approx(np.dot(w, y))
    expected = np.linalg.solve([[6, -3], [-3, 6]], [8, 3 * 8.2])
    np.testing.assert_allclose(fit.corrections[:2], expected)
    assert fit.corrections[2] == fit.means[2]
    replay = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(replay.predict(x[:-1]), fit.predict(x[:-1]))
    with pytest.raises(TaskError, match="empty_leaf"):
        fit.predict([2.1])
    with pytest.raises(TaskError, match="bundle_unsupported"):
        fit.to_safe_bundle()
    with pytest.raises(TaskError, match="identical"):
        leaf_mass(x, y, cuts_by_fold=[[0, 1], [0, 1.1]], strength=1)
    with pytest.raises(ValueError):
        leaf_mass(x, y, cuts_by_fold=split, strength=-1)


def test_pooling_harms_a_true_jump():
    residual = [-4, -4, 4, 4]
    fit = leaf_mass([-2, -1, 1, 2], residual, cuts_by_fold=[[0], [0]], strength=3)
    np.testing.assert_allclose(fit.means, [-4, 4])
    np.testing.assert_allclose(fit.corrections, [-1, 1])
