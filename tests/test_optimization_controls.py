"""Numerical and adverse controls for the training-only optimizers."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from tabnetics.classification.optimization import (
    ControlledLinearClassifier,
    PlaneAdam,
    adaptive_repair,
    pair_square_loss,
    protected_step,
    repair_direction,
    symmetric_probe,
)


@pytest.mark.parametrize("floor", [0.0, 1.0, 3.0])
def test_gradient_projection_is_minimal(floor):
    g = np.array([1.0, 2.0])
    v = np.array([-2.0, 0.0])
    projected = repair_direction(g, v, floor=floor, max_repair_norm=10.0)
    assert projected.accepted
    assert g @ projected.direction == pytest.approx(floor)
    delta = projected.direction - v
    assert np.linalg.norm(delta) == pytest.approx((floor - g @ v) / np.linalg.norm(g))
    np.testing.assert_allclose(delta, np.array([1.0, 2.0]) * (floor - g @ v) / 5)
    assert np.linalg.norm(delta) < np.linalg.norm(delta + np.array([-2.0, 1.0]))


def test_over_budget_tiny_main_and_finite_step_counterexample():
    for g in ([0.0, 0.0], [1e-20, 1e-20]):
        assert not repair_direction(g, [0.0, -1.0]).accepted
    over = repair_direction([1.0, 0.0], [-1.0, 0.0], floor=10.0, max_repair_norm=0.2)
    assert not over.accepted and over.reason == "repair_budget"
    aligned = repair_direction([1.0], [1.0])
    assert aligned.after > 0
    assert 0.5 * (1 - 4 * aligned.direction[0]) ** 2 > 0.5


@pytest.mark.parametrize("ratio,sign", [(0.5, -1), (1.0, 0), (2.0, 1)])
def test_check_after_clipping_and_coordinate_preconditioning(ratio, sign):
    main = np.ones(3)
    auxiliary = np.array([17.0, -3.0, -3.0])
    assert main @ auxiliary == 11 and main @ (main + auxiliary) == 14
    c = 0.25
    eps = ratio * 18 * c / 7
    check = adaptive_repair(
        main,
        auxiliary,
        clip_norm=c * np.linalg.norm(main + auxiliary),
        epsilon=eps,
        floor=0.05,
        max_repair_norm=2.0,
    )
    expected = 2 * c * (7 * eps - 18 * c) / ((18 * c + eps) * (2 * c + eps))
    assert check.before == pytest.approx(expected, abs=1e-15)
    assert np.sign(round(check.before, 12)) == sign
    assert check.accepted and check.after >= 0.05
    assert -main @ check.direction < 0
    if sign < 0:
        reject = adaptive_repair(
            main,
            auxiliary,
            clip_norm=c * np.linalg.norm(main + auxiliary),
            epsilon=eps,
            max_repair_norm=0.0,
        )
        assert not reject.accepted


def test_protected_step_controls_stiff_and_flat_losses():
    a, b = np.array([2.0, 1.0]), np.array([0.01, 8.0])
    step = protected_step(a, b, limit=1.0)
    assert step == 0.125
    assert np.all(-a * step + b * step**2 / 2 <= -a * step / 2)
    assert (-a + b / 2).max() > 0
    assert protected_step([1.0, -1.0], b, limit=1.0) == 0
    assert protected_step(a, [1.0, 0.0], limit=1.0) == 0
    with pytest.raises(ValueError):
        protected_step(a, [np.inf, 1], limit=1.0)


def test_plane_moments_rotate_with_the_first_moment_and_cost_on_unequal_scales():
    rotation = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    a, b = PlaneAdam(3, [(0, 1)]), PlaneAdam(3, [(0, 1)])
    for g in [
        np.array([10.0, 0.02, -0.4]),
        np.array([2.0, -3.0, 0.1]),
        np.array([-1.0, 0.6, 1.0]),
    ]:
        da, db = a.update(g), b.update(rotation @ g)
        assert len(a.second) == 2
        np.testing.assert_allclose(a.second, b.second)
        np.testing.assert_allclose(b.first, rotation @ a.first, atol=1e-15)
        np.testing.assert_allclose(db, rotation @ da, atol=1e-14)
    # A large orthogonal gradient can nearly eliminate a desired weak update.
    weak = PlaneAdam(2, [(0, 1)]).update([100.0, 0.01])[1]
    assert weak < 0.001 and 0.01 / (0.01 + 1e-8) > 0.99
    with pytest.raises(ValueError):
        PlaneAdam(3, [(0, 1), (1, 2)])


def test_symmetric_probe_refuses_nonlinearity_and_bad_finite_trial():
    record = symmetric_probe(lambda t: (t - 0.4) ** 2, h=1.0)
    assert record.accepted and record.evaluations == 5
    assert record.slope == pytest.approx(-0.8)
    assert record.curvature == pytest.approx(2)
    assert record.step == pytest.approx(0.4)
    for bad in (lambda t: abs(t), lambda t: t**3, lambda t: t * t + float(t == 2.0)):
        assert symmetric_probe(bad, h=1.0).reason == "quadratic_mismatch"
    # This added term vanishes at all four probe points, but not the fitted step.
    check = symmetric_probe(
        lambda t: (t - 0.5) ** 2 + 10 * (t + 1) * t * (t - 1) * (t - 2), h=1.0
    )
    assert check.residual == 0 and check.reason == "no_actual_decrease"
    with pytest.raises(ValueError, match="finite"):
        symmetric_probe(lambda t: np.nan if t < 0 else t * t, h=1.0)


def _direct(scores, y, groups, weights, margin, within_mass):
    result = 0.0
    gradient = np.zeros_like(scores)
    strata = {}
    for i in np.flatnonzero(y == 1):
        for j in np.flatnonzero(y == 0):
            if weights[i] * weights[j] > 0:
                strata.setdefault((groups[i], groups[j]), []).append((i, j))
    same = sum(a == b for a, b in strata)
    for (a, b), rows in strata.items():
        budget = (
            within_mass / same if a == b else (1 - within_mass) / (len(strata) - same)
        )
        total = sum(weights[i] * weights[j] for i, j in rows)
        for i, j in rows:
            w = budget * weights[i] * weights[j] / total
            gap = margin - scores[i] + scores[j]
            result += w * gap**2
            gradient[i] -= 2 * w * gap
            gradient[j] += 2 * w * gap
    return result, gradient


@pytest.mark.parametrize("within_mass", [0.0, 0.2, 0.5, 1.0])
def test_source_pair_loss_gradient_matches_explicit_weighted_pairs(within_mass):
    groups = np.r_[0, 0, 0, 0, 1, 1, 1, 2, 2, 3]
    y = np.r_[1, 1, 1, 0, 0, 0, 1, 0, 0, 1]
    w = np.linspace(0, 1, len(y))
    scores = np.random.default_rng(42).normal(size=len(y)) + groups * 5
    expected, grad = _direct(scores, y, groups, w, 1.5, within_mass)

    def objective(s):
        return pair_square_loss(
            s, y, sources=groups, within_mass=within_mass, sample_weight=w, margin=1.5
        )

    actual, ds = objective(scores)
    assert actual == pytest.approx(expected)
    np.testing.assert_allclose(grad, ds, atol=1e-12)
    assert abs(ds.sum()) < 1e-12
    direction = np.arange(len(y))
    fp = objective(scores + 1e-5 * direction)[0]
    fm = objective(scores - 1e-5 * direction)[0]
    assert (fp - fm) / 2e-5 == pytest.approx(direction @ ds, abs=1e-8)
    if within_mass == 1:
        assert actual == pytest.approx(objective(scores - groups * 5)[0])


def test_pair_loss_is_neither_auc_nor_a_partial_pair_guess():
    assert pair_square_loss([0.0, 3.0], [0, 1], within_mass=None)[0] == 4.0
    assert pair_square_loss([0.0, 1.0], [0, 1], within_mass=None)[0] == 0.0
    with pytest.raises(ValueError, match="eligible"):
        pair_square_loss([0.0, 3.0], [0, 1], sources=["a", "b"])
    with pytest.raises(ValueError, match="binary"):
        pair_square_loss([1.0, 2.0, 3.0], [0, 1, 2], sources=[1, 1, 2])


def _sample():
    rng = np.random.default_rng(842)
    y = np.tile([0, 1], 60)
    x = rng.normal(size=(len(y), 5))
    x[:, 0] += 2 * y - 1
    return x, y, np.repeat(["private-site-A", "private-site-B"], 60)


@pytest.mark.parametrize(
    "method", ["repair", "protected_step", "plane", "probes", "pair_square"]
)
def test_estimator_real_training_loss_decreases_and_replays(method):
    X, y, source = _sample()
    w = np.linspace(0.0, 2.0, len(y))
    cfg = ControlledLinearClassifier(method, planes=((0, 1),), max_iter=12)
    learner = clone(cfg).fit(X, y, sample_weight=w, sources=source)
    (info,) = learner.diagnostics_
    assert info["accepted_steps"] > 0
    assert info["loss_evaluations"] > info["accepted_steps"]
    trace = [info["initial_loss"]] + [row["loss"] for row in info["history"]]
    assert np.max(np.diff(trace)) < 0
    scores = learner.decision_function(X)
    if method == "pair_square":
        loss = pair_square_loss(scores, y, sources=source, sample_weight=w)[0]
    else:
        loss = np.average(np.logaddexp(0.0, scores * (1 - 2 * y)), weights=w)
    assert loss + 0.005 * np.sum(learner.coef_**2) == pytest.approx(info["final_loss"])
    if method == "protected_step":
        assert max(row["max_source_change"] for row in info["history"]) < 0
    assert not hasattr(learner, "predict_proba")
    blob = pickle.dumps(learner)
    assert b"private-site-" not in blob
    saved = pickle.loads(blob)
    np.testing.assert_array_equal(saved.predict(X), learner.predict(X))
    np.testing.assert_array_equal(saved.decision_function(X), scores)
    without = clone(cfg).fit(X[1:], y[1:], sample_weight=w[1:], sources=source[1:])
    np.testing.assert_allclose(without.coef_, learner.coef_, atol=1e-12)
    with pytest.raises(ValueError):
        saved.fit(X, np.ones(len(y)), sources=source)
    with pytest.raises(NotFittedError):
        saved.predict(X)


def test_exact_source_conflict_refuses_and_missing_training_declarations_fail():
    x = np.array([[-2.0], [2.0], [1.0], [-1.0]])
    y = [0, 1, 0, 1]
    model = ControlledLinearClassifier("protected_step").fit(x, y, sources=[0, 0, 1, 1])
    (info,) = model.diagnostics_
    assert info["termination"] == "incompatible_source_directions"
    assert info["accepted_steps"] == 0 and info["rejected_steps"] == 1
    assert not np.any(model.coef_)
    with pytest.raises(ValueError, match="sources"):
        model.fit(x, y)
    with pytest.raises(ValueError, match="pairs"):
        ControlledLinearClassifier("plane").fit(x, y)


def test_repeated_training_and_multiclass_plane_rotation():
    X, y, _ = _sample()
    y = np.arange(len(y)) % 3
    rot = np.eye(5)
    rot[:2, :2] = [[0.6, -0.8], [0.8, 0.6]]
    cfg = ControlledLinearClassifier("plane", planes=((0, 1),), max_iter=4)
    left = clone(cfg).fit(X, y)
    right = clone(cfg).fit(X @ rot, y)
    assert left.decision_function(X).shape == (len(y), 3)
    np.testing.assert_allclose(
        left.decision_function(X), right.decision_function(X @ rot), atol=1e-12
    )
    with pytest.raises(ValueError, match="binary"):
        ControlledLinearClassifier("pair_square").fit(X, y)
