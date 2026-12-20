"""Shared numeric contracts for explicit decision-only estimators."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def number(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return value


def count(value, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < 1
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def real_vector(values, name: str, width: int | None = None) -> np.ndarray:
    x = np.asarray(values)
    if (
        np.ma.isMaskedArray(values)
        or x.ndim != 1
        or not x.size
        or x.dtype.kind not in "iuf"
        or (width is not None and x.size != width)
    ):
        raise ValueError(f"{name} must be an aligned dense numeric vector")
    result = x.astype(float, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result


def plane_indices(planes: Sequence[tuple[int, int]] | None, width: int) -> np.ndarray:
    if planes is None or np.ma.isMaskedArray(planes):
        raise ValueError("explicit pairs of feature indices are required")
    pairs = np.asarray(planes, dtype=object)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or not len(pairs)
        or any(
            not isinstance(i, Integral)
            or isinstance(i, (bool, np.bool_))
            or not 0 <= i < width
            for i in pairs.flat
        )
        or len(set(pairs.flat)) != pairs.size
    ):
        raise ValueError(
            "planes must contain disjoint, in-range pairs of integer indices"
        )
    return pairs.astype(np.intp)


def identifiers(values, n: int, name: str) -> np.ndarray:
    a = np.asarray(values, dtype=object)
    if np.ma.isMaskedArray(values) or a.shape != (n,):
        raise ValueError(f"{name} must have one identifier per row")
    kinds = {
        "bool"
        if isinstance(x, (bool, np.bool_))
        else "integer"
        if isinstance(x, Integral)
        else "float"
        if isinstance(x, Real) and np.isfinite(x)
        else "str"
        if isinstance(x, str) and x
        else "invalid"
        for x in a
    }
    if "invalid" in kinds or len(kinds) != 1:
        raise ValueError(
            f"{name} must be homogeneous, nonmissing finite numbers or nonempty strings"
        )
    return np.asarray(a.tolist())


def source_codes(sources, active: np.ndarray) -> np.ndarray:
    if sources is None:
        raise ValueError("training sources are required")
    ids = identifiers(sources, len(active), "sources")[active]
    levels, codes = np.unique(ids, return_inverse=True)
    if len(levels) < 2:
        raise ValueError("at least two positive-weight training sources are required")
    return codes


def row_weights(sample_weight, n: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n)
    weights = real_vector(sample_weight, "sample_weight", n)
    if (weights < 0).any() or not (weights > 0).any() or not np.isfinite(weights.sum()):
        raise ValueError(
            "sample_weight requires nonnegative entries and finite positive mass"
        )
    return weights


class DecisionClassifier(ClassifierMixin, BaseEstimator):
    """Common classifier API. Higher scores favor a class in sorted order."""

    _allow_nan = False
    _selective = False

    def _values(self, X, *, reset=False):
        if not reset:
            check_is_fitted(self, "classes_")
        if np.ma.isMaskedArray(X) or np.asarray(X).dtype.kind not in "iuf":
            raise ValueError("X must be a dense, unmasked real numeric matrix")
        return validate_data(
            self,
            X,
            dtype=np.float64,
            reset=reset,
            ensure_all_finite="allow-nan" if self._allow_nan else True,
        )

    def _training(self, X, y, sample_weight):
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        x = self._values(X, reset=True)
        labels = identifiers(y, len(x), "targets")
        check_classification_targets(labels)
        classes, codes = np.unique(labels, return_inverse=True)
        weights = row_weights(sample_weight, len(x))
        active = weights > 0
        if (
            classes.size < 2
            or (np.bincount(codes, weights, minlength=len(classes)) <= 0).any()
        ):
            raise ValueError(
                "at least two classes and positive mass for each class are required"
            )
        return x[active], codes[active], weights[active], classes, active

    def __sklearn_is_fitted__(self):
        return hasattr(self, "classes_")

    def class_scores(self, X) -> np.ndarray:
        """Return the raw decision scores in classes_ order."""
        scores = self._scores(self._values(X))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite class scores, rescale the input")
        return scores

    def decision_function(self, X) -> np.ndarray:
        scores = self.class_scores(X)
        return scores[:, 1] - scores[:, 0] if scores.shape[1] == 2 else scores

    def predict_with_mask(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Return tentative labels and an explicit mask of supported decisions."""
        scores = self.class_scores(X)
        winners = np.argmax(scores, axis=1)
        resolved = (
            scores.max(axis=1) > 0
            if self._selective
            else np.ones(len(winners), dtype=bool)
        )
        return self.classes_[winners], resolved

    def predict(self, X) -> np.ndarray:
        """Return None for unresolved selective decisions."""
        labels, resolved = self.predict_with_mask(X)
        if resolved.all():
            return labels
        answer = labels.astype(object)
        answer[~resolved] = None
        return answer
