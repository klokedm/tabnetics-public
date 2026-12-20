"""Small-sample CPU classifiers with explicit, training-only regularization."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.kernel_ridge import KernelRidge
from sklearn.utils.validation import check_is_fitted, validate_data

from tabnetics.core.rank_geometry import classification_labels


def _training_data(estimator, X, y, sample_weight):
    for attr in list(vars(estimator)):
        if attr.endswith("_"):
            delattr(estimator, attr)
    if np.ma.isMaskedArray(X) or np.ma.isMaskedArray(sample_weight):
        raise ValueError("Masked input is unsupported")
    values = validate_data(estimator, X, dtype=np.float64, reset=True)
    labels = classification_labels(y)
    if len(labels) != len(values):
        raise ValueError("Expected one target per training row")
    classes, codes = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Expected at least two classes")
    weights = (
        np.ones(len(values))
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    if (
        weights.shape != labels.shape
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isfinite(weights.sum())
    ):
        raise ValueError(
            "Expected one finite nonnegative weight per row and finite total mass"
        )
    mass = np.bincount(codes, weights=weights)
    if (mass <= 0).any():
        raise ValueError("Each class must have positive weight")
    keep = weights > 0
    return values[keep], classes, codes[keep], weights[keep], mass


def _parameter(value, name, *, unit_interval=False):
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not np.isfinite(value)
        or (not 0 <= value <= 1 if unit_interval else value <= 0)
    ):
        raise ValueError(
            f"{name} must be finite and "
            + ("in [0, 1]" if unit_interval else "positive")
        )
    return float(value)


class _ScoreClassifier(ClassifierMixin, BaseEstimator):
    def __sklearn_is_fitted__(self):
        return hasattr(self, "classes_")

    def _standardize(self, data, weights):
        # A two-pass weighted variance stays nonnegative on constant columns.
        center = np.average(data, axis=0, weights=weights)
        deviation = data - center
        scale = np.sqrt(np.average(deviation**2, axis=0, weights=weights))
        constant = (scale == 0) | (data.min(axis=0) == data.max(axis=0))
        scale[constant] = 1.0
        if not (np.isfinite(center).all() and np.isfinite(scale).all()):
            raise ValueError("Nonfinite standardization parameters")
        self.center_, self.scale_ = center, scale
        return deviation / scale

    def _values(self, X):
        check_is_fitted(self, "classes_")
        if np.ma.isMaskedArray(X):
            raise ValueError("Masked input is unsupported")
        return (
            validate_data(self, X, dtype=np.float64, reset=False) - self.center_
        ) / self.scale_

    def predict(self, X):
        scores = self._scores(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def decision_function(self, X):
        """Return the class-1 minus class-0 score in binary problems."""
        scores = self._scores(X)
        return scores[:, 1] - scores[:, 0] if scores.shape[1] == 2 else scores


class DiagonalShrinkageClassifier(_ScoreClassifier):
    """Gaussian diagonal discriminant with equal priors and pooled shrinkage.

    Interpolate from class-specific variances (pooling=0) to a common
    within-class variance per column (pooling=1). Apply the variance
    floor in training-standardized units. Posterior probabilities follow
    the fitted Gaussian model and have no separate calibration step.
    """

    def __init__(self, *, pooling=0.5, variance_floor=1e-6):
        self.pooling = pooling
        self.variance_floor = variance_floor

    def fit(self, X, y, sample_weight=None):
        data, classes, codes, weights, mass = _training_data(self, X, y, sample_weight)
        pooling = _parameter(self.pooling, "pooling", unit_interval=True)
        floor = _parameter(self.variance_floor, "variance_floor")
        z = self._standardize(data, weights)
        means, variances = [], []
        for i in range(len(classes)):
            mask = codes == i
            mean = np.average(z[mask], weights=weights[mask], axis=0)
            means.append(mean)
            variances.append(
                np.average((z[mask] - mean) ** 2, weights=weights[mask], axis=0)
            )
        pooled = np.average(variances, weights=mass, axis=0)
        shrunk = (1 - pooling) * np.asarray(variances) + pooling * pooled
        if not np.isfinite(shrunk).all() or not np.isfinite(means).all():
            raise ValueError("Nonfinite Gaussian parameters")
        self.means_ = np.asarray(means)
        self.variances_ = np.maximum(shrunk, floor)
        self.classes_ = classes
        return self

    def _scores(self, X):
        z = self._values(X)
        # Work one class at a time to bound scratch space on wide matrices.
        scores = -0.5 * np.column_stack(
            [
                np.log(var).sum() + (((z - mean) ** 2) / var).sum(axis=1)
                for mean, var in zip(self.means_, self.variances_, strict=True)
            ]
        )
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite Gaussian log likelihood")
        return scores

    def predict_proba(self, X):
        """Return model posterior probabilities in classes_ order."""
        return softmax(self._scores(X), axis=1)


class RBFKernelRidgeClassifier(_ScoreClassifier):
    """Class-balanced kernel ridge fit to one-hot target columns.

    Gamma defaults to 1 / n_features after weighted standardization. The
    fitted estimator retains standardized training rows. Protect it like the
    training data. The 4,096-row limit bounds the dense Gram matrix to 128 MiB
    before solver workspace. Predictions are scores without calibration.
    """

    MAX_TRAIN_ROWS = 4096

    def __init__(self, *, alpha=1.0, gamma=None):
        self.alpha = alpha
        self.gamma = gamma

    def fit(self, X, y, sample_weight=None):
        data, classes, codes, weights, mass = _training_data(self, X, y, sample_weight)
        if len(data) > self.MAX_TRAIN_ROWS:
            raise ValueError("RBF kernel ridge exceeds the dense Gram matrix row limit")
        alpha = _parameter(self.alpha, "alpha")
        gamma = (
            1.0 / data.shape[1]
            if self.gamma is None
            else _parameter(self.gamma, "gamma")
        )
        z = self._standardize(data, weights)
        balanced = weights / mass[codes] * (len(data) / len(classes))
        model = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
        model.fit(z, np.eye(len(classes))[codes], sample_weight=balanced)
        if not np.isfinite(model.dual_coef_).all():
            raise ValueError("Nonfinite kernel coefficients")
        self.regressor_ = model
        self.classes_ = classes
        return self

    def _scores(self, X):
        z = self._values(X)
        return self.regressor_.predict(z)
