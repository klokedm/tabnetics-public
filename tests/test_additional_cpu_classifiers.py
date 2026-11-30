"""Opt-in CPU candidates must work through real selection and conformance paths."""
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold

from tabnetics.classification.backends import MNPOClassifierBackend, SklearnBackend
from tabnetics.classification.registry import (
    REGIME_CLASSIFIER_POOLS, ProbabilityKind, get_classifier_spec,
)


@pytest.mark.parametrize("name", ["ridge", "hist_gradient_boosting"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_opt_in_candidate_selects_fits_and_roundtrips(name, n_classes):
    X, encoded = make_classification(
        n_samples=240, n_features=10, n_informative=6, n_redundant=1,
        n_classes=n_classes, n_clusters_per_class=1, random_state=7,
    )
    y = np.asarray([f"label-{i}" for i in encoded])
    backend = SklearnBackend(candidate_names=(name,))
    splits = list(StratifiedKFold(3, shuffle=True, random_state=4).split(X, y))
    model, selected, score, _, n_splits, _ = backend.fit_and_select(
        X, y, seed=9, n_classes=n_classes,
        class_counts=np.unique(y, return_counts=True)[1], cv_plan=splits,
    )
    assert selected == name
    assert n_splits == 3
    assert np.isfinite(score)
    # Selection returns an unfitted template; the pipeline owns final fitting.
    model.fit(X, y)
    predictions = model.predict(X[:12])
    assert set(predictions) <= set(y)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict(X[:12]), predictions)
    repeated = clone(model).fit(X, y)
    np.testing.assert_array_equal(repeated.predict(X[:12]), predictions)
    if name == "ridge":
        assert not hasattr(model, "predict_proba")
        assert get_classifier_spec(name).probability_kind is ProbabilityKind.NONE
    else:
        assert model.early_stopping is False
        assert get_classifier_spec(name).probability_kind is ProbabilityKind.NATIVE
        probabilities = model.predict_proba(X[:12])
        assert probabilities.shape == (12, n_classes)
        assert np.isfinite(probabilities).all()
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)


def test_hist_boosting_preserves_existing_tree_gate():
    X = np.zeros((40, 4))
    y = np.arange(40) % 2
    candidates = SklearnBackend(candidate_names=("hist_gradient_boosting", "ridge"))._build_candidates(
        X_train=X, y_train=y, seed=1,
    )
    assert set(candidates) == {"ridge"}
    for pool in REGIME_CLASSIFIER_POOLS.values():
        assert "hist_gradient_boosting" not in pool


@pytest.mark.parametrize("n_features", [300, 3000])
def test_explicit_ridge_survives_hdlss_regime_filter(n_features):
    backend = MNPOClassifierBackend(candidate_names=("ridge",))
    _, candidates, dropped = backend._filtered_candidates_by_regime(
        n_samples=60, n_features=n_features, n_classes=2,
    )
    assert candidates == ["ridge"]
    assert not dropped


def test_new_candidates_are_accepted_by_benchmark_cli():
    from tabnetics.benchmarks.runner import build_arg_parser
    args = build_arg_parser().parse_args([
        "--model-candidates", "ridge", "hist_gradient_boosting",
    ])
    assert args.model_candidates == ["ridge", "hist_gradient_boosting"]
