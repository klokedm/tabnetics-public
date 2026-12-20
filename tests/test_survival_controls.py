"""Direct checks of time, risk mass and censoring conventions."""

import pickle
from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from sklearn.exceptions import NotFittedError
from tabnetics.pipeline.tasks import SurvivalTarget, TaskError
from tabnetics.survival.controls import (
    censor_error,
    fit_retime,
    pooled_hazard,
    retime,
    risk_table,
    tie_span,
)
from tabnetics.survival.cox import RiskSets
from tabnetics.survival.metrics import CensoringKM
from tabnetics.survival.piecewise import PiecewiseCox, _Interval, crossing


def test_tie_bounds_enumerate_orders_and_mark_exhaustion():
    span = None
    observed = []
    for order in set(permutations([0, 0, 1, 1])):
        y = SurvivalTarget([1, 1, 1, 1, 2, 3], [*order, 1, 0])
        span = tie_span(y, tolerance=0.1)
        np.testing.assert_allclose(span.event_first, [2 / 3, 1 / 3, 1 / 3])
        np.testing.assert_allclose(span.censor_first, [0.5, 0.25, np.nan])
        np.testing.assert_array_equal(span.flagged, [True, False, False])
        np.testing.assert_array_equal(span.supported, [True, True, False])
        observed.append(np.prod([1 - event / (6 - i) for i, event in enumerate(order)]))
    assert min(observed) == pytest.approx(span.censor_first[0])
    assert max(observed) == pytest.approx(span.event_first[0])


def test_risk_mass_matches_direct_delayed_entry_count():
    y = SurvivalTarget([1, 2, 2, 3, 4, 5, 6], [1, 1, 0, 1, 1, 1, 0])
    start = np.array([0, 0, 1, 2, 1.9, 3, 4])
    leaves = np.array([42, 42, 99, 42, 99, 42, 99])
    weight = np.array([1.0, 2.0, 3.0, 5.0, 4.0, 0.0, 6.0])
    table = risk_table(y, leaves, entry=start, sample_weight=weight)
    np.testing.assert_array_equal(table.times, [1, 2, 3, 4, 6])
    for i, leaf in enumerate(table.leaves):
        for j, t in enumerate(table.times):
            mask = (leaves == leaf) & (start < t) & (y.duration >= t)
            assert table.at_risk[i, j] == weight[mask].sum()
            assert (
                table.events[i, j] == weight[mask & y.event & (y.duration == t)].sum()
            )
            assert (
                table.censored[i, j]
                == weight[mask & ~y.event & (y.duration == t)].sum()
            )
    repeated = np.repeat(np.arange(len(y)), weight.astype(int))
    replica = tie_span(y.take(repeated), tolerance=0.1, entry=start[repeated])
    true = tie_span(y, tolerance=0.1, entry=start, sample_weight=weight)
    np.testing.assert_allclose(true.event_first, replica.event_first)
    np.testing.assert_allclose(true.censor_first, replica.censor_first)
    with pytest.raises(TaskError, match="entry_before_exit"):
        risk_table(y, entry=y.duration)
    with pytest.raises(TaskError, match="event_mass"):
        risk_table(SurvivalTarget([1, 2], [0, 0]))
    with pytest.raises(ValueError):
        risk_table(y, entry=[np.nan] * len(y))


def test_hazard_budget_matches_greedy_direct_and_keeps_unavailable_cells():
    r = np.array([[8, 6, 2], [4, 2, 0], [12, 8, 0]])
    d = np.array([[4, 4, 1], [0, 0, 0], [1, 6, 0]])
    result = pooled_hazard(r, d, budget=0.12, cap=3)
    for i in range(len(r)):
        spent = 0.0
        for j in range(r.shape[1]):
            if r[i, j] == 0:
                assert not result.supported[i, j]
                continue
            other = np.arange(len(r)) != i
            mass = r[other, j].sum()
            assert result.reference_mass[i, j] == mass
            p = d[other, j].sum() / mass if mass else 0
            k = result.borrowed[i, j]
            assert 0 <= k <= min(mass, 3)
            assert result.hazard[i, j] == pytest.approx(
                (d[i, j] + k * p) / (r[i, j] + k)
            )
            spent += abs(d[i, j] / r[i, j] - result.hazard[i, j])
            if k < min(mass, 3):
                assert spent == pytest.approx(0.12)
        assert spent == pytest.approx(result.spent[i])
        assert spent <= 0.12 + 1e-14
    assert result.hazard[0, 2] == 0.5
    assert result.borrowed[0, 2] == 0
    assert pooled_hazard([[4], [3]], [[1], [0]], budget=0).hazard[0, 0] == 0.25
    with pytest.raises(ValueError):
        pooled_hazard(r, d + 1, budget=2)


def test_hazard_no_self_reference_even_under_extreme_imbalance():
    result = pooled_hazard([[1e20], [2]], [[1], [1]], budget=2)
    assert result.reference_mass[0, 0] == 2
    assert result.borrowed[0, 0] == 2
    assert result.hazard[0, 0] == pytest.approx(2e-20, abs=1e-30)


def test_retime_preserves_disjoint_terminal_products():
    rng = np.random.default_rng(42)
    hazards = rng.random((64, 6))
    adjusted = retime(hazards, fraction=[0.25, 1, 0], censoring_support=np.ones(6))
    assert np.all(adjusted[:, ::2] >= hazards[:, ::2])
    assert np.all(adjusted[:, 1::2] <= hazards[:, 1::2])
    np.testing.assert_allclose(
        np.cumprod(1 - hazards, axis=1)[:, 1::2],
        np.cumprod(1 - adjusted, axis=1)[:, 1::2],
        atol=1e-14,
    )
    boundary = retime([[0, 1]], fraction=0.8, censoring_support=[1, 1])
    np.testing.assert_allclose(boundary, [[0.8, 1]])


@pytest.mark.parametrize(
    "h,f,g",
    [
        ([[1, 0.1]], 0.1, [1, 1]),
        ([[0, 1]], 1, [1, 1]),
        ([[0.1, 0.2]], -0.1, [1, 1]),
        ([[0.1, 0.2]], 1.2, [1, 1]),
        ([[0.1, 0.2]], 0.2, [1, 0]),
        ([[0.1, np.nan]], 0.2, [1, 1]),
        ([[0.1, 0.2, 0.3]], 0.2, [1, 1, 1]),
    ],
)
def test_retime_rejects_invalid_direction_support_or_mass(h, f, g):
    with pytest.raises(ValueError):
        retime(h, fraction=f, censoring_support=g)


def test_retime_fits_ipcw_inner_minimum_and_checks_second_horizon():
    train = SurvivalTarget([1, 2, 2, 3, 5, 9], [1, 0, 1, 1, 1, 0])
    calibration = SurvivalTarget([1, 2, 2, 6, 7, 9], [1, 0, 1, 1, 1, 0])
    km = CensoringKM(train)
    raw = np.repeat([[0.1, 0.7]], 6, axis=0)
    fit = fit_retime(calibration, raw, [2, 6], km)
    assert 0 < fit.fractions[0] < 1

    def loss(f):
        return km.brier_score(
            calibration,
            1 - retime(raw, fraction=f, censoring_support=[1, 0.5])[:, 0],
            horizon=2,
        )

    assert loss(fit.fractions[0]) < loss(fit.fractions[0] + 1e-3)
    assert loss(fit.fractions[0]) < loss(fit.fractions[0] - 1e-3)
    replay = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(fit.transform(raw), replay.transform(raw))
    with pytest.raises(TaskError, match="bundle_unsupported"):
        fit.to_safe_bundle()
    with pytest.raises(TaskError, match="unsupported_censoring_horizon"):
        fit_retime(calibration, raw, [2, 9], km)
    with pytest.raises(TaskError, match="no_identifiable"):
        fit_retime(calibration, raw * 0, [2, 6], km)


def test_censor_reserve_counts_original_mass_and_tie_left_limit():
    train = SurvivalTarget([2, 2, 3, 5], [1, 0, 1, 0])
    km = CensoringKM(train)
    y = SurvivalTarget([2, 2, 4, 6], [1, 0, 1, 1])
    w = np.array([2.0, 3.0, 1.0, 1.0])
    result = censor_error(y, km, horizon=3, radius=0.1, budget=0.05, sample_weight=w)
    # At t=2 G(t-)=1 for the failure, then G(3)=2/3 after the censor.
    g = np.array([1, 2 / 3, 2 / 3])
    expected = np.array([2, 1, 1]) @ (1 / (g - 0.1) - 1 / g) / w.sum()
    assert result.minimum_support == pytest.approx(2 / 3)
    assert result.reserve == pytest.approx(expected)
    assert not result.eligible
    assert censor_error(y, km, horizon=3, radius=0, budget=0).eligible
    with pytest.raises(TaskError, match="zero_support"):
        censor_error(y, km, horizon=3, radius=0.7, budget=0.05)
    with pytest.raises(TaskError, match="no_observed"):
        censor_error(
            SurvivalTarget([1, 1], [0, 0]), km, horizon=2, radius=0.1, budget=1
        )
    with pytest.raises(ValueError):
        censor_error(y, km, horizon=2, radius=0.1, budget=1, sample_weight=w * -1)


def test_crossing_boundary_reverses_only_after_the_tie():
    for late, reached, reversed_ in [
        (1, False, False),
        (2, True, False),
        (3, True, True),
    ]:
        result = crossing([2, 1], [1, 3], early_exposure=4, late_exposure=late)
        assert result.threshold[0] == 2
        assert result.reached[0] == reached
        assert result.reversed[0] == reversed_
    assert len(crossing([1, 2], [1, 2], early_exposure=3, late_exposure=4).pairs) == 0
    with pytest.raises(TaskError):
        crossing([1, 2], [1, 2], early_exposure=0, late_exposure=4)


def test_interval_gradient_and_fixed_risk_sets_against_existing_breslow():
    y = SurvivalTarget([3, 1, 1, 1, 4], [1, 1, 0, 1, 0])
    x = np.arange(10, dtype=float).reshape(5, 2)
    w = np.array([3, 1, 2, 1, 1])
    beta = np.array([0.3, -0.4])
    risk = RiskSets(y, w)
    block = _Interval(y, np.zeros(5), w, y.event)
    loss, gradient, steps = block.evaluate(x, beta)
    expected, grad = risk.loss_gradient(x[risk.rows], beta)
    assert loss / risk.mass == pytest.approx(expected)
    np.testing.assert_allclose(gradient / risk.mass, grad)
    np.testing.assert_allclose(
        np.cumsum(np.exp(steps)),
        np.exp(risk._log_terms(x[risk.rows] @ beta)[2][risk.observed]),
    )
    delayed = _Interval(y, np.array([2, 0, 0, 0, 2]), w, y.event)
    assert (
        check_grad(
            lambda b: delayed.evaluate(x, b)[0],
            lambda b: delayed.evaluate(x, b)[1],
            beta,
        )
        < 1e-5
    )
    direct = delayed.evaluate(x, np.zeros(2))[0]
    assert direct == pytest.approx(2 * np.log(4) + 3 * np.log(4))


def test_piecewise_model_learns_opposing_effects_and_refuses_scalar_risk():
    rng = np.random.default_rng(34)
    x = rng.choice([-1.0, 1.0], size=(240, 1))
    first = rng.exponential(2 * np.exp(-1.3 * x[:, 0]))
    second = rng.exponential(0.5 * np.exp(2 * x[:, 0]))
    time = np.where(first <= 1, first, 1 + second)
    y = SurvivalTarget(np.minimum(time, 5), time <= 5)
    x[::19] = np.nan
    w = rng.integers(0, 3, size=len(x))
    fit = PiecewiseCox(landmark=1, alpha=0.01).fit(x, y, w)
    assert fit.coef_[0, 0] > 0 > fit.coef_[1, 0]
    times = [0, 1, 2, 5]
    test = [[-1.0], [1.0]]
    pred = fit.predict_survival_function(test, times)
    assert np.all(np.diff(pred, axis=1) <= 0)
    assert pred[0, 1] > pred[1, 1]
    result = fit.crossings(test, horizon=5)
    assert len(result.pairs) == 1
    assert result.reversed[0] == (pred[0, -1] < pred[1, -1])
    replay = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(pred, replay.predict_survival_function(test, times))
    idx = np.repeat(np.arange(len(y)), w)
    repeat = PiecewiseCox(landmark=1, alpha=0.01).fit(x[idx], y.take(idx))
    np.testing.assert_allclose(
        pred, repeat.predict_survival_function(test, times), atol=1e-8
    )
    with pytest.raises(TaskError, match="single_risk"):
        fit.predict_risk(x)
    with pytest.raises(TaskError, match="bundle_unsupported"):
        fit.to_safe_bundle()
    with pytest.raises(TaskError, match="training_support"):
        fit.predict_survival_function(test, [9])
    with pytest.raises(TaskError, match="row_identity"):
        fit.fit(pd.DataFrame(x), y, entry=pd.Series(np.zeros(len(y)))[::-1])
    with pytest.raises(NotFittedError):
        fit.predict_survival_function(test, [2])
    with pytest.raises(TaskError, match="both_sides"):
        PiecewiseCox(landmark=7).fit(x, y)


def test_late_interval_without_covariate_contrast_is_unavailable():
    y = SurvivalTarget([1, 1.5, 2, 3, 4, 5], [1, 1, 1, 1, 1, 0])
    x = [[1.0], [2.0], [3.0], [3.0], [3.0], [3.0]]
    with pytest.raises(TaskError, match="no_predictor_contrast"):
        PiecewiseCox(landmark=2).fit(x, y)


def test_huge_frequency_masses_and_labeled_calibration_alignment():
    estimate = pooled_hazard([[1e308], [1e308]], [[1e308], [0]], budget=1)
    np.testing.assert_allclose(estimate.hazard, [[0.5], [0.5]])
    y = SurvivalTarget(pd.Series([1.0, 2.0, 3.0]), pd.Series([1, 1, 0]))
    pred = pd.DataFrame([[0.25, 0.25]] * 3, index=[2, 1, 0])
    with pytest.raises(TaskError, match="row_identity"):
        fit_retime(y, pred, [1, 2], CensoringKM(y))
