"""Objective, admission and solver-failure coverage without pipeline mocks."""

from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import approx_fprime, brentq
from tabnetics.pipeline import stacking_weights as weights_module
from tabnetics.pipeline.stacking_weights import (
    _loss_and_gradient,
    solve_simplex_weights,
)


def fixture_probabilities():
    rng = np.random.default_rng(1729)
    raw = rng.uniform(0.01, 1.0, size=(30, 3, 3))
    probabilities = raw / raw.sum(axis=2, keepdims=True)
    labels = np.tile(np.arange(3), 10)
    return probabilities, labels


def test_analytic_gradient_matches_finite_difference():
    probabilities, labels = fixture_probabilities()
    true = probabilities[np.arange(len(labels)), :, labels]
    row_weights = np.arange(1, len(labels) + 1, dtype=float)
    row_weights /= row_weights.sum()
    prior = np.array([0.1, 0.2, 0.7])
    point = np.array([0.2, 0.3, 0.5])
    args = (true, row_weights, prior, 0.3, 1e-8, 3)
    analytic = _loss_and_gradient(point, *args)
    numerical = approx_fprime(
        point, lambda w: _loss_and_gradient(w, *args)[0], epsilon=1e-7
    )
    np.testing.assert_allclose(analytic[1], numerical, atol=3e-7, rtol=0)
    assert analytic[0] == pytest.approx(analytic[2] + analytic[3])


def test_objective_matches_declared_smoothed_nll_and_shrinkage():
    probabilities, labels = fixture_probabilities()
    prior = (0.8, 0.1, 0.1)
    row_weights = np.arange(len(labels), dtype=float)
    fitted = solve_simplex_weights(
        probabilities,
        labels,
        prior=prior,
        sample_weight=row_weights,
        regularization=0.2,
        epsilon=0.01,
    )
    assert fitted.success
    mixture = np.einsum("nmc,m->nc", probabilities, fitted.weights)
    expected_nll = np.average(
        -np.log((mixture[np.arange(len(labels)), labels] + 0.01) / 1.03),
        weights=row_weights,
    )
    expected_penalty = 0.2 * np.sum((np.asarray(fitted.weights) - prior) ** 2)
    assert fitted.nll == pytest.approx(expected_nll, abs=1e-13)
    assert fitted.penalty == pytest.approx(expected_penalty, abs=1e-13)
    assert fitted.objective == pytest.approx(expected_nll + expected_penalty, abs=1e-13)
    assert all(weight >= 0 for weight in fitted.weights)
    assert sum(fitted.weights) == pytest.approx(1, abs=1e-15)
    with pytest.raises(FrozenInstanceError):
        fitted.weights = (1.0, 0.0, 0.0)


def test_better_probabilities_gain_weight_and_shrinkage_moves_toward_prior():
    probabilities = np.tile([[[0.9, 0.1], [0.2, 0.8]]], (12, 1, 1))
    labels = np.zeros(12, dtype=int)
    weak = solve_simplex_weights(probabilities, labels, regularization=0.01)
    strong = solve_simplex_weights(probabilities, labels, regularization=10.0)
    assert weak.success and strong.success
    assert weak.weights[0] > strong.weights[0] > 0.5
    assert abs(strong.weights[0] - 0.5) < 0.05


def test_two_member_solution_matches_independent_scalar_optimum():
    probabilities = np.array([[[0.9, 0.1], [0.1, 0.9]]])
    fitted = solve_simplex_weights(
        probabilities,
        np.array([0]),
        prior=(0.0, 1.0),
        regularization=0.7,
        tol=1e-12,
    )
    assert fitted.success
    expected = brentq(lambda w: -0.8 / (0.1 + 0.8 * w + 1e-12) + 2.8 * w, 0.0, 1.0)
    np.testing.assert_allclose(
        fitted.weights, (expected, 1 - expected), atol=1e-7, rtol=0
    )


def test_identical_members_recover_declared_prior():
    probabilities = np.tile([[[0.2, 0.8], [0.2, 0.8], [0.2, 0.8]]], (4, 1, 1))
    fitted = solve_simplex_weights(
        probabilities, np.array([0, 1, 0, 1]), prior=(0.1, 0.2, 0.7)
    )
    assert fitted.success
    np.testing.assert_allclose(fitted.weights, fitted.prior, atol=1e-12, rtol=0)


def test_extreme_zeros_and_wrong_corner_prior_do_not_block_optimization():
    probabilities = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    fitted = solve_simplex_weights(probabilities, np.array([1]), prior=(1.0, 0.0))
    assert fitted.success
    assert fitted.weights[1] > 0.99
    assert np.isfinite([fitted.objective, fitted.nll, fitted.penalty]).all()
    impossible = solve_simplex_weights(
        np.array([[[1.0, 0.0], [1.0, 0.0]]]), np.array([1]), prior=(0.0, 1.0)
    )
    assert impossible.success
    np.testing.assert_allclose(impossible.weights, (0.0, 1.0), atol=1e-12, rtol=0)
    assert impossible.nll > 20


def test_one_member_one_row_is_valid_numeric_problem():
    result = solve_simplex_weights(np.array([[[0.1, 0.9]]]), np.array([1]))
    assert result.success
    assert result.weights == result.prior == (1.0,)


def test_sample_weight_scale_zero_rows_and_overflow_safe_normalization():
    probabilities, labels = fixture_probabilities()
    row_weights = np.linspace(0, 1, len(labels))
    a = solve_simplex_weights(probabilities, labels, sample_weight=row_weights)
    b = solve_simplex_weights(probabilities, labels, sample_weight=row_weights * 1e308)
    c = solve_simplex_weights(
        probabilities[1:], labels[1:], sample_weight=row_weights[1:]
    )
    assert a.success and b.success and c.success
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-12, rtol=0)
    np.testing.assert_allclose(a.weights, c.weights, atol=1e-12, rtol=0)


def test_class_member_and_row_permutations_and_repeated_calls():
    probabilities, labels = fixture_probabilities()
    prior = np.array([0.2, 0.5, 0.3])
    fitted = solve_simplex_weights(probabilities, labels, prior=prior)
    repeated = solve_simplex_weights(probabilities, labels, prior=prior)
    assert fitted == repeated
    class_order = np.array([2, 0, 1])
    relabeled = np.argsort(class_order)[labels]
    classes = solve_simplex_weights(
        probabilities[:, :, class_order], relabeled, prior=prior
    )
    member_order = np.array([2, 1, 0])
    members = solve_simplex_weights(
        probabilities[:, member_order], labels, prior=prior[member_order]
    )
    rows = solve_simplex_weights(probabilities[::-1], labels[::-1], prior=prior)
    assert fitted.success and classes.success and members.success and rows.success
    np.testing.assert_allclose(classes.weights, fitted.weights, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        np.asarray(members.weights)[np.argsort(member_order)],
        fitted.weights,
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(rows.weights, fitted.weights, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "option,bad",
    [
        ("regularization", 0),
        ("regularization", -1),
        ("regularization", True),
        ("regularization", np.inf),
        ("regularization", np.nan),
        ("tol", 0),
        ("tol", "1e-9"),
        ("epsilon", 0),
        ("epsilon", 1),
        ("epsilon", np.nan),
        ("max_iter", True),
        ("max_iter", 1.5),
        ("max_iter", 0),
        ("max_iter", 10001),
    ],
)
def test_invalid_scalar_options_reject_before_solver(option, bad):
    probabilities, labels = fixture_probabilities()
    with pytest.raises(ValueError):
        solve_simplex_weights(probabilities, labels, **{option: bad})


@pytest.mark.parametrize(
    "kind",
    [
        "negative",
        "above_one",
        "nan",
        "inf",
        "unnormalized",
        "two_dimensions",
        "empty_rows",
        "one_class",
        "object",
        "masked",
    ],
)
def test_invalid_probabilities_reject(kind):
    probabilities, labels = fixture_probabilities()
    if kind in {"negative", "above_one", "nan", "inf"}:
        probabilities[0, 0, 0] = {
            "negative": -0.1,
            "above_one": 1.1,
            "nan": np.nan,
            "inf": np.inf,
        }[kind]
    elif kind == "unnormalized":
        probabilities *= 0.9
    elif kind == "two_dimensions":
        probabilities = probabilities[:, 0, :]
    elif kind == "empty_rows":
        probabilities = probabilities[:0]
    elif kind == "one_class":
        probabilities = probabilities[:, :, :1]
    elif kind == "object":
        probabilities = probabilities.astype(object)
    else:
        probabilities = np.ma.array(probabilities, mask=False)
    with pytest.raises(ValueError):
        solve_simplex_weights(probabilities, labels)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([0.0, 1.0]),
        np.array([True, False]),
        [True, 1],
        [0, 3],
        [-1, 1],
        [0],
        [[0], [1]],
        np.ma.array([0, 1], mask=False),
    ],
)
def test_invalid_targets_reject(bad):
    probabilities, _ = fixture_probabilities()
    with pytest.raises(ValueError):
        solve_simplex_weights(probabilities[:2], bad)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("prior", [0.5, 0.5]),
        ("prior", [0.5, 0.5, 0.5]),
        ("prior", [-0.1, 0.5, 0.6]),
        ("prior", [np.nan, 0, 1]),
        ("prior", [[1.0, 0.0, 0.0]]),
        ("prior", [True, 0, 0]),
        ("sample_weight", [0, 0]),
        ("sample_weight", [1]),
        ("sample_weight", [1, -1]),
        ("sample_weight", [1, np.inf]),
        ("sample_weight", [[1], [2]]),
        ("sample_weight", [True, 1]),
    ],
)
def test_invalid_prior_or_row_weights_reject(field, bad):
    probabilities, labels = fixture_probabilities()
    with pytest.raises(ValueError):
        solve_simplex_weights(probabilities[:2], labels[:2], **{field: bad})


def test_solver_failure_returns_no_weights_or_finite_success_claim(monkeypatch):
    probabilities, labels = fixture_probabilities()
    monkeypatch.setattr(
        weights_module,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(
            success=False, nit=1, message="declared iteration limit"
        ),
    )
    failed = solve_simplex_weights(probabilities, labels)
    assert not failed.success
    assert failed.status == "optimizer_failed"
    assert failed.weights == ()
    assert failed.objective is failed.nll is failed.penalty is None
    assert "iteration limit" in failed.reason
    with pytest.raises(ValueError):
        solve_simplex_weights(probabilities, labels, regularization=0)


@pytest.mark.parametrize(
    "solution,fun",
    [
        ([np.nan, 0, 1], 1.0),
        ([-0.1, 0.1, 1.0], 1.0),
        ([0.5, 0.5, 0.5], 1.0),
        ([0.2, 0.3, 0.5], np.inf),
    ],
)
def test_invalid_successful_solver_state_is_not_admitted(monkeypatch, solution, fun):
    probabilities, labels = fixture_probabilities()
    monkeypatch.setattr(
        weights_module,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(
            success=True, nit=1, x=solution, fun=fun, message="claimed success"
        ),
    )
    result = solve_simplex_weights(probabilities, labels)
    assert not result.success
    assert result.status == "invalid_optimizer_result"
    assert result.weights == ()


def test_solver_exception_is_reported_separately(monkeypatch):
    probabilities, labels = fixture_probabilities()

    def unavailable_solver(*args, **kwargs):
        raise RuntimeError("solver unavailable")

    monkeypatch.setattr(weights_module, "minimize", unavailable_solver)
    result = solve_simplex_weights(probabilities, labels)
    assert not result.success
    assert result.status == "optimizer_exception"
    assert result.weights == ()
    assert "RuntimeError" in result.reason


def test_real_iteration_limit_has_no_successful_weights():
    probabilities, labels = fixture_probabilities()
    result = solve_simplex_weights(probabilities, labels, max_iter=1)
    assert not result.success
    assert result.status == "optimizer_failed"
    assert result.weights == ()
    assert result.n_iter == 1


@pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp,
    reason="platform longdouble has no wider exponent range",
)
@pytest.mark.parametrize("field", ["regularization", "epsilon", "tol"])
@pytest.mark.parametrize("magnitude", ["1e-400", "1e400"])
def test_extended_precision_scalar_cannot_narrow_to_zero_or_infinity(field, magnitude):
    probabilities, labels = fixture_probabilities()
    value = np.longdouble(magnitude)
    assert np.isfinite(value) and value > 0
    with pytest.raises(ValueError, match="finite_positive_float64"):
        solve_simplex_weights(probabilities, labels, **{field: value})


@pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp,
    reason="platform longdouble has no wider exponent range",
)
@pytest.mark.parametrize("field", ["probabilities", "prior", "sample_weight"])
def test_negative_extended_precision_array_cannot_narrow_to_admissible_zero(field):
    probabilities = np.tile([[[0.5, 0.5], [0.5, 0.5]]], (2, 1, 1))
    labels = np.array([0, 1])
    negative = np.longdouble("-1e-400")
    if field == "probabilities":
        supplied = probabilities.astype(np.longdouble)
        supplied[0, 0] = [negative, np.longdouble(1)]
        kwargs = {}
    else:
        supplied = probabilities
        kwargs = {field: np.array([negative, np.longdouble(1)])}
    with pytest.raises(ValueError, match="outside_numeric_bounds"):
        solve_simplex_weights(supplied, labels, **kwargs)


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="platform longdouble has no wider mantissa",
)
@pytest.mark.parametrize("field", ["probabilities", "prior"])
def test_extended_precision_above_one_cannot_round_to_admissible_one(field):
    probabilities = np.tile([[[0.5, 0.5], [0.5, 0.5]]], (2, 1, 1))
    labels = np.array([0, 1])
    above_one = np.nextafter(np.longdouble(1), np.longdouble(2))
    assert above_one > 1 and float(above_one) == 1
    if field == "probabilities":
        supplied = probabilities.astype(np.longdouble)
        supplied[0, 0] = [above_one, 0]
        kwargs = {}
    else:
        supplied = probabilities
        kwargs = {"prior": np.array([above_one, np.longdouble(0)])}
    with pytest.raises(ValueError, match="outside_numeric_bounds"):
        solve_simplex_weights(supplied, labels, **kwargs)


def test_representable_extended_precision_inputs_remain_supported():
    probabilities = np.array([[[0.75, 0.25], [0.25, 0.75]]], dtype=np.longdouble)
    result = solve_simplex_weights(
        probabilities,
        np.array([0]),
        prior=np.array([0.5, 0.5], dtype=np.longdouble),
        sample_weight=np.array([1.0], dtype=np.longdouble),
        regularization=np.longdouble(0.1),
        epsilon=np.longdouble(1e-12),
        tol=np.longdouble(1e-9),
    )
    assert result.success
