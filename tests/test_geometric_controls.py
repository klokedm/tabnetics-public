"""Direct formulas, adverse examples and replay for decision-only estimators."""

from __future__ import annotations

import itertools
import pickle
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from tabnetics.classification.geometric import (
    AxisPrototypeClassifier,
    BoxPrototypeClassifier,
    CorrelationSignClassifier,
    IntervalVoteClassifier,
    SourceVoteClassifier,
    offset_margins,
)

PAIRS = ((0, 1), (2, 3))


def paired():
    t = np.tile([-2.0, -1.0, 1.0, 2.0], 4)
    y = np.repeat(["a", "b"], 8)
    x = np.c_[t, np.where(y == "a", -t, t), t, t]
    sources = np.tile(["private-unit-A", "private-unit-B"], 8)
    return x, y, sources


@pytest.mark.parametrize(
    "model,needs_sources",
    [
        (BoxPrototypeClassifier(), True),
        (BoxPrototypeClassifier(radius=0.1), False),
        (CorrelationSignClassifier(), False),
        (AxisPrototypeClassifier(planes=PAIRS), False),
        (IntervalVoteClassifier(pairs=PAIRS), False),
        (SourceVoteClassifier(), True),
    ],
)
def test_estimator_contracts_and_replay(model, needs_sources):
    x, y, sources = paired()
    ids = {"sources": sources} if needs_sources else {}
    frame = pd.DataFrame(x, columns=list("abcd"))
    fitted = clone(model).fit(
        frame, y, sample_weight=np.linspace(1.0, 2.0, len(y)), **ids
    )
    blob = pickle.dumps(fitted)
    assert b"private-unit-" not in blob
    saved = pickle.loads(blob)
    assert not hasattr(saved, "predict_proba")
    np.testing.assert_array_equal(saved.classes_, ["a", "b"])
    assert saved.decision_function(frame).shape == (len(y),)
    for method in ("predict", "class_scores", "decision_function"):
        np.testing.assert_array_equal(
            getattr(saved, method)(frame), getattr(fitted, method)(frame)
        )
    with pytest.raises(ValueError):
        saved.predict(frame.iloc[:, ::-1])
    with pytest.raises(ValueError):
        saved.predict(csr_matrix(x))
    with pytest.raises(ValueError):
        saved.fit(frame, np.zeros(len(y)), **ids)
    with pytest.raises(NotFittedError):
        saved.predict(frame)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=np.full(len(y), -1.0), **ids)
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=np.r_[np.ones(8), np.zeros(8)], **ids)
    with pytest.raises(ValueError):
        model.fit(np.ma.array(x), y, **ids)


def test_leave_source_out_box_and_weighted_worst_corner():
    X = np.array([[0, 1], [2, 4], [1, 8], [9, 9], [9, 10], [7, 4]], dtype=float)
    y = np.repeat([0, 1], 3)
    source = np.tile([0, 1, 2], 2)
    w = np.array([1.0, 2, 1, 4, 2, 1])
    features = (2.0, 5.0)
    est = BoxPrototypeClassifier(feature_weights=features).fit(
        X, y, sample_weight=w, sources=source
    )
    test = np.array([[2, -3], [6, 7]])
    for k in (0, 1):
        shifts = []
        for s in np.unique(source):
            mask = (y == k) & (source != s)
            shifts.append(
                np.abs(np.average(X[mask], weights=w[mask], axis=0) - est.centers_[k])
            )
        np.testing.assert_allclose(est.radii_[k], np.max(shifts, axis=0))
        endpoint = np.stack(
            [
                ((test - est.centers_[k] - np.array(p) * est.radii_[k]) ** 2) @ features
                for p in itertools.product([-1, 1], repeat=2)
            ]
        )
        np.testing.assert_allclose(est.class_scores(test)[:, k], -endpoint.max(axis=0))
    assert np.all(-est.class_scores(test) >= est.ordinary_distances(test))
    pooled = BoxPrototypeClassifier(radius="pooled").fit(
        X, y, sample_weight=w, sources=source
    )
    np.testing.assert_array_equal(pooled.radii_[0], pooled.radii_[1])
    with pytest.raises(ValueError, match="every class"):
        est.fit(X, y, sources=[0, 0, 0, 0, 1, 2])
    with pytest.raises(ValueError, match="nonnegative"):
        BoxPrototypeClassifier(radius=(-1.0, 2.0)).fit(X, y)


def test_box_can_harm_the_rare_class():
    x = np.r_[np.zeros(20), -4.0, 10.0][:, None]
    y = np.r_[np.zeros(20), 1.0, 1.0]
    s = np.arange(len(y)) % 2
    assert BoxPrototypeClassifier(radius=0).fit(x, y).predict([[3]])[0] == 1
    assert BoxPrototypeClassifier().fit(x, y, sources=s).predict([[3]])[0] == 0


def test_signs_equal_precision_difference_and_tiny_support_refusal():
    x, y, _ = paired()
    model = CorrelationSignClassifier(pairs=PAIRS).fit(x, y)
    assert model.pairs_.tolist() == [[0, 1]]
    r = model.strength_[0]
    a, b = ((x - model.center_) / model.scale_)[:, :2].T

    def energy(corr):
        return (a * a - 2 * corr * a * b + b * b) / (1 - corr**2)

    np.testing.assert_allclose(model.decision_function(x), energy(-r) - energy(r))
    np.testing.assert_array_equal(model.predict(x), y)
    with pytest.raises(ValueError, match="no reliably"):
        CorrelationSignClassifier(pairs=((2, 3),)).fit(x, y)
    with pytest.raises(ValueError, match="three rows"):
        model.fit(x[:9], y[:9])
    selective = CorrelationSignClassifier(
        pairs=PAIRS, offset_direction=(1.0, 1.0, 0.0, 0.0), offset_radius=1.0
    ).fit(x, y)
    query = np.array([[0.25, 0.25, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]])
    assert selective.predict(query).tolist() == [None, "b"]
    assert selective.margin_bounds(query).shared[0, 1] == 0


@pytest.mark.parametrize("b,expected", [(-1.0, 1.0), (-3.0, -1.0)])
def test_shared_offset_interior_and_incompatible_independent_extremes(b, expected):
    m = offset_margins(
        [[[1.0, 1.0], [1.0, 1.0]]], [[1.0, 1.0], [-1.0, -1.0]], [1.0, 1.0], intercept=b
    )
    assert m.shared[0] == expected and m.independent[0] == b and m.endpoints[0] == 4 + b
    assert m.independent[0] < m.shared[0] < m.endpoints[0]


def test_analytic_offset_minimum_matches_exact_quadratic_oracle():
    rng = np.random.default_rng(403)
    for _ in range(75):
        z = rng.integers(-8, 9, size=(1, 3, 2))
        shift = rng.integers(-4, 5, size=(3, 2))
        w = rng.integers(-4, 5, size=3)

        def value(t, z=z, shift=shift, w=w):
            return sum(
                int(weight) * (int(a) + int(u) * t) * (int(b) + int(v) * t)
                for ((a, b), (u, v), weight) in zip(z[0], shift, w, strict=True)
            )

        left, middle, right = map(value, [Fraction(-1), Fraction(0), Fraction(1)])
        A = (left + right) / 2 - middle
        B = (right - left) / 2
        oracle = min(left, right)
        if A > 0 and abs(B) <= 2 * A:
            oracle = min(oracle, value(-B / (2 * A)))
        got = offset_margins(z, shift, w)
        assert got.shared[0] == pytest.approx(float(oracle), abs=1e-12)
        assert got.independent[0] <= got.shared[0] + 1e-12
        assert got.shared[0] <= got.endpoints[0] + 1e-12


def test_axis_declared_planes_and_antipodal_failure():
    X = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    y = [0, 0, 1, 1]
    model = AxisPrototypeClassifier(planes=((0, 1),)).fit(X, y)
    np.testing.assert_array_equal(model.class_scores(X), model.class_scores(-X))
    np.testing.assert_array_equal(model.predict(-X), y)
    # Opposite labels on antipodal measurements are unrecoverable.
    model.fit(np.array([[1.0, 0.0], [-1.0, 0.0]]), [0, 1])
    np.testing.assert_array_equal(model.decision_function(X), np.zeros(4))
    with pytest.raises(ValueError, match="explicit"):
        AxisPrototypeClassifier().fit(X, y)
    for bad in (((0, 1), (1, 0)), ((0, 2),), ((True, 0),)):
        with pytest.raises(ValueError):
            AxisPrototypeClassifier(planes=bad).fit(X, y)


def test_ordinal_cycle_missing_not_at_random_and_unresolved_gap():
    # The unmeasured third class in each contest cannot orient that stump.
    differences = np.repeat(
        [[-1, np.nan, 1], [1, -1, np.nan], [np.nan, 1, -1]], 3, axis=0
    )
    x = np.zeros((9, 6))
    x[:, ::2] = differences
    model = IntervalVoteClassifier(pairs=((0, 1), (2, 3), (4, 5)), gap=0.1).fit(
        x, np.repeat([0, 1, 2], 3)
    )
    test = np.zeros((4, 6))
    test[:, ::2] = [[1, 1, 1], [-1, -1, 1], [-1, -1, np.nan], [-1, -1, 0.1]]
    assert model.predict(test).tolist() == [None, 0, None, None]
    bounds = model.vote_bounds(test)
    assert bounds.unknown[2, 0, 2] == 1 and bounds.lower[2, 0, 2] == -1
    assert bounds.unknown[3, 0, 2] == 1
    assert model.class_scores(test)[0].max() < 0
    assert model.predict_with_mask(test)[1].mean() == 0.25


def test_interval_unknown_mass_not_dropped():
    x = np.repeat([[-1.0, 0.0, -1.0, 0.0], [1.0, 0.0, 1.0, 0.0]], 3, axis=0)
    model = IntervalVoteClassifier(pairs=PAIRS).fit(x, np.repeat([0, 1], 3))
    query = [[1.0, 0.0, np.nan, 0.0]]
    assert model.vote_bounds(query).unknown[0, 0, 1] == 0.5
    assert model.predict(query).tolist() == [None]


def test_donor_deletions_are_not_probabilities_and_retain_prior():
    x = np.array([[-1.0], [1.0], [-1.0], [1.0], [-1.0]])
    s = [0, 0, 1, 1, 2]
    y = [0, 1, 0, 1, 1]
    w = [1.0, 1.0, 1.0, 1.0, 80.0]
    model = SourceVoteClassifier(mass="count", bandwidth=0.3, prior_mass=2.0).fit(
        x, y, w, sources=s
    )
    test = np.array([[-1.0], [0.0], [1.0]])
    votes = model.votes(test)
    deleted = []
    for omit in range(3):
        mass = np.ones((len(test), 2))
        for row, label, source, weight in zip(x, y, s, w, strict=True):
            if source != omit:
                mass[:, label] += weight * np.exp(
                    -0.5 * ((test[:, 0] - row[0]) / 0.3) ** 2
                )
        deleted.append(mass / mass.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(votes.lower, np.min(deleted, axis=0))
    np.testing.assert_allclose(votes.nominal.sum(axis=1), 1)
    assert np.all(votes.lower.sum(axis=1) < 1)
    assert votes.nominal[0].argmax() == 1 and votes.largest_change_source[0] == 2
    assert votes.lower[0].argmax() == 1  # one deletion does not guarantee recovery
    assert np.min(votes.lower) > 0
    with pytest.raises(ValueError, match="sources"):
        model.fit(x, y, sources=np.zeros(len(y)))
    with pytest.raises(ValueError):
        SourceVoteClassifier(prior_mass=0.0).fit(x, y, sources=s)


def test_control_factory_constructs_ten_explicit_estimators_without_mutating_the_registry():
    from tabnetics.classification.controls import (
        ClassifierControl,
        make_classifier_control,
    )
    from tabnetics.classification.registry import DEFAULT_CLASSIFIER_REGISTRY

    before = DEFAULT_CLASSIFIER_REGISTRY.names()
    assert len(ClassifierControl) == 10
    for method in ClassifierControl:
        model = make_classifier_control(method, planes=PAIRS)
        assert not hasattr(model, "predict_proba")
        assert clone(model).get_params() == model.get_params()
    assert DEFAULT_CLASSIFIER_REGISTRY.names() == before
    with pytest.raises(ValueError):
        make_classifier_control("not_a_classifier_control")
