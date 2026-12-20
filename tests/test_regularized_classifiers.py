"""Numerical and integration checks for opt-in diagonal and kernel classifiers."""

import pickle

import numpy as np
import pytest
from scipy.special import softmax
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from tabnetics.classification import (
    DiagonalShrinkageClassifier,
    RBFKernelRidgeClassifier,
)
from tabnetics.classification.backends import SklearnBackend
from tabnetics.pipeline import DFFSClassifier, DFFSConfig


def fixture(classes=3):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(45, 28))
    X[:, -1] = 8.0
    labels = np.asarray(["c", "a", "b"])[:classes][np.arange(len(X)) % classes]
    weights = np.linspace(0.5, 2.0, len(X))
    return X, labels, weights


def test_diagonal_posterior_matches_weighted_gaussian():
    X, y, w = fixture()
    model = DiagonalShrinkageClassifier(pooling=0.3).fit(X, y, sample_weight=w)
    z = StandardScaler().fit(X, sample_weight=w).transform(X)
    classes, codes = np.unique(y, return_inverse=True)
    means = np.array(
        [np.average(z[y == c], weights=w[y == c], axis=0) for c in classes]
    )
    residuals = np.square(z - means[codes])
    within = np.average(residuals, axis=0, weights=w)
    local = np.array(
        [np.average(residuals[y == c], weights=w[y == c], axis=0) for c in classes]
    )
    var = np.maximum(0.3 * within + 0.7 * local, 1e-6)
    logp = -0.5 * (
        np.sum(np.square(z[:, None, :] - means) / var, axis=-1)
        + np.log(var).sum(axis=1)
    )
    np.testing.assert_allclose(
        softmax(logp, axis=1), model.predict_proba(X), atol=1e-12
    )
    np.testing.assert_array_equal(classes[np.argmax(logp, axis=1)], model.predict(X))
    assert np.all(model.variances_[:, -1] == model.variance_floor)


def test_kernel_scores_match_independent_dual_solve():
    X, y, w = fixture()
    X = X[:, :-1]  # Omit the constant column from the scaler reference.
    model = RBFKernelRidgeClassifier(alpha=0.3).fit(
        X[:-5], y[:-5], sample_weight=w[:-5]
    )
    z = StandardScaler().fit(X[:-5], sample_weight=w[:-5]).transform(X)
    classes, codes = np.unique(y[:-5], return_inverse=True)
    diagonal = (
        w[:-5] / np.bincount(codes, weights=w[:-5])[codes] * (len(codes) / len(classes))
    )
    matrix = rbf_kernel(z[:-5]) + np.diag(0.3 / diagonal)
    goal = np.eye(len(classes))[codes]
    reference = rbf_kernel(z[-5:], z[:-5]) @ np.linalg.solve(matrix, goal)
    np.testing.assert_allclose(model.decision_function(X[-5:]), reference, atol=1e-12)
    assert not hasattr(model, "predict_proba")


@pytest.mark.parametrize(
    "kind", [DiagonalShrinkageClassifier, RBFKernelRidgeClassifier]
)
@pytest.mark.parametrize("k", [2, 3])
def test_weighted_roundtrip_and_refit(kind, k):
    X, y, w = fixture(k)
    w[3] = 0.0
    model = kind().fit(X, y, sample_weight=w)
    prediction = model.predict(X)
    ref = clone(model).fit(X[w > 0][::-1], y[w > 0][::-1], sample_weight=w[w > 0][::-1])
    np.testing.assert_array_equal(ref.predict(X), prediction)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).predict(X), prediction
    )
    if k == 2:
        np.testing.assert_array_equal(
            model.classes_[(model.decision_function(X) > 0).astype(int)], prediction
        )
    with pytest.raises(ValueError):
        model.predict(X[:, 1:])
    for bad in (-w, w[:-1], np.where(y == "c", w, 0), np.full(len(y), np.nan)):
        with pytest.raises(ValueError):
            model.fit(X, y, sample_weight=bad)
        with pytest.raises(NotFittedError):
            model.predict(X)
    with pytest.raises(ValueError):
        model.fit(X, np.arange(len(X)) / 3)


@pytest.mark.parametrize(
    "model",
    [
        DiagonalShrinkageClassifier(pooling=1.1),
        DiagonalShrinkageClassifier(variance_floor=0),
        RBFKernelRidgeClassifier(alpha=-1),
        RBFKernelRidgeClassifier(gamma=np.inf),
    ],
)
def test_invalid_parameters(model):
    X, y, _ = fixture()
    with pytest.raises(ValueError):
        model.fit(X, y)


def test_dense_gram_limit_precedes_fit_and_candidate_budget():
    X = np.zeros((4097, 1))
    y = np.arange(len(X)) % 2
    with pytest.raises(ValueError, match="row limit"):
        RBFKernelRidgeClassifier().fit(X, y)
    backend = SklearnBackend(candidate_names=("rbf_kernel_ridge", "diagonal_shrinkage"))
    *_, info = backend.fit_and_select(
        X, y, seed=1, n_classes=2, class_counts=np.bincount(y), eligible_limit=1
    )
    assert info["model_cv_effective_candidates"] == ("diagonal_shrinkage",)
    assert (
        info["model_cv_candidate_build_failures"]["rbf_kernel_ridge"]
        == "containment:dense_gram_row_limit"
    )


@pytest.mark.parametrize("name", ["diagonal_shrinkage", "rbf_kernel_ridge"])
def test_opt_in_dffs_fit_predict(name):
    assert name not in DFFSConfig().model_candidates
    X, y, _ = fixture()
    config = DFFSConfig(
        enabled_methods=("anova_f",),
        n_final_features=4,
        fs_augmentation_ranker="",
        selection_strategy="legacy_voting",
        apply_cdf_transform=False,
        stage2_ratio_augmentation_enabled=False,
        model_cv_allocation="eligible",
        model_candidates=(name,),
        model_cv_runtime_max_candidates=1,
    )
    model = DFFSClassifier(config=config, random_state=11).fit(X, y)
    assert model.model_name_ == name
    assert set(model.predict(X)).issubset(set(y))
