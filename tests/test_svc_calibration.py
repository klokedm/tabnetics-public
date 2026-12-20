"""Regression coverage for the Stage-2 SVC probability opt-in."""

from __future__ import annotations

import pickle
from functools import wraps

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.frozen import FrozenEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import tabnetics.classification.backends as backends
from tabnetics.classification.backends import OptunaBackend, SklearnBackend
from tabnetics.classification.conformance import (
    ProbabilityRequirement,
    extract_probability_matrix,
    inspect_fitted_classifier,
)
from tabnetics.classification.registry import ProbabilityKind

FAMILIES = ("svm_linear", "svm_rbf", "vote_ensemble")


def _candidates(X, y, enabled=True, *, weighted=False):
    backend = SklearnBackend(candidate_names=FAMILIES, enable_svc_probability=enabled)
    return backend._build_candidates(X_train=X, y_train=y, seed=391, sample_weight_requested=weighted)


@pytest.fixture
def strict_svc(monkeypatch):
    # Simulate the constructor after the probability switch is removed, even
    # on supported versions that still accept it with a warning.
    def constructor(**kwargs):
        assert "probability" not in kwargs
        return SVC(**kwargs)

    monkeypatch.setattr(backends, "SVC", constructor)


@pytest.mark.parametrize("enabled", [False, True])
def test_svc_construction_and_fitted_vote_provenance(strict_svc, enabled):
    X, y = make_classification(n_samples=50, n_features=6, random_state=391)
    candidates = _candidates(X, y, enabled)
    assert set(candidates) == set(FAMILIES)
    members = ("lr", "svm_linear", "nb")
    identity = backends._ensemble_member_identity_records(
        members, tuned_names={name: name for name in members}, enable_svc_probability=enabled
    )
    for family, model in candidates.items():
        model.fit(X, y)
        assert callable(getattr(model, "predict_proba", None)) is enabled
        descriptor = inspect_fitted_classifier(
            model,
            canonical_name=family,
            backend="sklearn",
            probe_X=X[:6],
            config={"enable_svc_probability": enabled},
            selection_identity={"members": identity} if family == "vote_ensemble" else None,
        )
        kind = ProbabilityKind.CALIBRATED if enabled else ProbabilityKind.NONE
        if family == "vote_ensemble":
            assert model.voting == ("soft" if enabled else "hard")
            member = descriptor.members[1]
            assert member.probability_kind is kind
            assert member.probability_source == (
                "calibrated_classifier_cv:sigmoid" if enabled else "decision_function"
            )
            kind = ProbabilityKind.SCORE_DERIVED if enabled else ProbabilityKind.NONE
        assert descriptor.fitted_probability_kind is kind
        assert extract_probability_matrix(model, X[:6], descriptor).available is enabled
        genuine = extract_probability_matrix(
            model, X[:6], descriptor, requirement=ProbabilityRequirement.GENUINE
        )
        assert genuine.available is (kind is ProbabilityKind.CALIBRATED)


def test_tuning_builders_keep_margin_only_svc(strict_svc):
    X, y = make_classification(n_samples=30, n_features=5, random_state=391)
    optuna = OptunaBackend(candidate_names=FAMILIES[:2])
    flaml = backends._get_flaml_custom_specs()
    for family in FAMILIES[:2]:
        tuned = optuna._build_tuned_model(
            family=family,
            params={},
            fallback=None,
            seed=391,
            n_samples=len(y),
            n_features=X.shape[1],
            n_classes=2,
            y_train=y,
        )
        for model in (tuned, flaml[family]["build"](391)):
            model.fit(X, y)
            assert not hasattr(model, "predict_proba")
            assert model.decision_function(X).shape == y.shape


@pytest.mark.parametrize("family", ["svm_linear", "svm_rbf"])
@pytest.mark.parametrize("n_minority", [2, 3, 8])
def test_calibration_splits_each_fit_and_refits_on_training_only(monkeypatch, family, n_minority):
    # Keep raw row identifiers visible at the scaler (linear) or SVC (RBF).
    X = np.arange(60, dtype=float).reshape(20, 3)
    y = np.r_[np.zeros(12, dtype=int), np.ones(8, dtype=int)]
    weighted = family == "svm_rbf"
    candidates = _candidates(X, y, weighted=weighted)
    if weighted:
        assert set(candidates) == {"svm_rbf"}
    model = clone(candidates[family])
    n = 12 + n_minority
    weights = np.linspace(0.5, 1.5, n) if weighted else None
    observed = []
    scored = []
    step = SVC if weighted else StandardScaler
    fit = step.fit

    @wraps(fit)
    def record_fit(self, X, y, sample_weight=None):
        rows = (X[:, 0] / 3).astype(int)
        observed.append(rows)
        if weighted:
            np.testing.assert_array_equal(sample_weight, weights[rows])
        return fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(step, "fit", record_fit)
    if weighted:
        # RBF sees the unscaled identifiers when producing calibration margins.
        decision = SVC.decision_function

        @wraps(decision)
        def record_margin(self, X):
            scored.append((X[:, 0] / 3).astype(int))
            return decision(self, X)

        monkeypatch.setattr(SVC, "decision_function", record_margin)

    model.fit(X[:n], y[:n], sample_weight=weights)
    assert len(observed) == min(5, n_minority) + 1
    np.testing.assert_array_equal(observed[-1], np.arange(n))
    # Each training row is absent from exactly one fitting fold. That fold
    # provides its held-out margin for the sigmoid.
    expected = list(model.cv.split(X[:n], y[:n]))
    for rows, (training, omitted) in zip(observed[:-1], expected, strict=True):
        np.testing.assert_array_equal(rows, training)
        assert not np.intersect1d(rows, omitted).size
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in expected])), np.arange(n))
    if weighted:
        for rows, (_, omitted) in zip(scored, expected, strict=True):
            np.testing.assert_array_equal(rows, omitted)


@pytest.mark.parametrize("family", ["svm_linear", "svm_rbf"])
def test_svc_preserves_native_decisions_and_round_trips(family):
    X, y = make_classification(n_samples=100, n_features=6, class_sep=0.5, random_state=391)
    y = np.where(y, "case", "control")
    train, probe = X[:75], X[75:]
    plain = _candidates(train, y[:75], False)[family].fit(train, y[:75])
    calibrated = _candidates(train, y[:75])[family].fit(train, y[:75])
    reloaded = pickle.loads(pickle.dumps(calibrated))
    # This fixture would catch silently switching predict() to sigmoid argmax.
    by_probability = calibrated.classes_[calibrated.predict_proba(probe).argmax(axis=1)]
    assert np.any(by_probability != plain.predict(probe))
    for model in (calibrated, reloaded):
        np.testing.assert_array_equal(model.classes_, plain.classes_)
        np.testing.assert_array_equal(model.predict(probe), plain.predict(probe))
        np.testing.assert_array_equal(model.decision_function(probe), plain.decision_function(probe))
        np.testing.assert_array_equal(model.predict_proba(probe), calibrated.predict_proba(probe))


def test_svc_failed_calibration_is_unfitted():
    X = np.arange(18, dtype=float).reshape(6, 3)
    y = np.array([0, 0, 0, 1, 1, 1])
    model = _candidates(X, y)["svm_rbf"].fit(X, y)
    with pytest.raises(ValueError, match="at least two rows per class"):
        model.fit(X[:4], y[:4])
    for method in (model.predict, model.predict_proba, model.decision_function):
        with pytest.raises(NotFittedError):
            method(X)
    backend = SklearnBackend(candidate_names=FAMILIES, enable_svc_probability=True)
    with pytest.raises(ValueError, match="at least two rows per class"):
        backend.fit_and_select(X[:4], y[:4], seed=391, n_classes=2, class_counts=np.array([3, 1]))


def test_svc_linear_cannot_silently_weight_the_sigmoid_alone():
    X, y = make_classification(n_samples=30, n_features=5, random_state=391)
    model = _candidates(X, y)["svm_linear"].fit(X, y)
    with pytest.raises(backends.SampleWeightRoutingError, match="sample_weight_route_failed") as failure:
        backends.fit_estimator_with_sample_weight(model, X, y, np.linspace(0.5, 1.5, len(y)))
    assert "Weighted calibration of a scaled SVC" in str(failure.value.__cause__)
    with pytest.raises(NotFittedError):
        model.predict_proba(X)


@pytest.mark.parametrize("scoring", ["balanced_accuracy", "neg_log_loss"])
def test_svc_calibration_failure_never_scores_partial_folds(scoring):
    # With three minority rows, only one of two outer fits could calibrate.
    X = np.arange(27, dtype=float).reshape(9, 3)
    y = np.array([0] * 6 + [1] * 3)
    kwargs = dict(seed=391, n_classes=2, class_counts=np.bincount(y), cv_splits=2, scoring=scoring)
    backend = SklearnBackend(candidate_names=FAMILIES, enable_svc_probability=True)
    with pytest.raises(ValueError, match="at least two rows per class"):
        backend.fit_and_select(X, y, **kwargs)
    mixed = SklearnBackend(candidate_names=(*FAMILIES, "lr"), enable_svc_probability=True)
    _, selected, _, _, folds, meta = mixed.fit_and_select(X, y, **kwargs)
    assert selected == "lr" and folds == 2
    assert set(meta["model_cv_failed_candidates"]) == set(FAMILIES)
    assert meta["model_cv_evaluated_candidates"] == ("lr",)


def test_frozen_posthoc_calibration_keeps_holdout_provenance():
    X, y = make_classification(n_samples=80, n_features=5, random_state=391)
    base = SVC().fit(X[:40], y[:40])
    model = CalibratedClassifierCV(FrozenEstimator(base)).fit(X[40:70], y[40:70])
    descriptor = inspect_fitted_classifier(model, canonical_name="svm_rbf", backend="sklearn", probe_X=X[70:])
    assert descriptor.calibration_observation == "posthoc_sigmoid_holdout"
    assert descriptor.argmax_contract == "required"
