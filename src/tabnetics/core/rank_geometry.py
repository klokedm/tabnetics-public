"""Shared integer geometry for the opt-in rank estimators. See Pair coverage in the usage guide."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import validate_data


def check_capacity(n: int, width: int, classes: int) -> None:
    # Each coordinate/center lies in [0, 2n]. Bound the largest reduction,
    # including the factor four in the open-ball test, before using int64.
    pairs = classes * (classes - 1) // 2
    if (2 * n) ** 2 * max(4 * width, pairs) > np.iinfo(np.int64).max:
        raise ValueError("Rank distances or pair gains could overflow int64")


def matrix(estimator, X, *, reset=False):
    if np.ma.isMaskedArray(X):
        raise ValueError("Masked ranks are undefined")
    raw = validate_data(estimator, X, reset=reset, dtype=None)
    if raw.dtype.kind not in "iuf" or raw.dtype.itemsize > 8:
        raise ValueError(
            "Expected a dense real numeric matrix of at most 64-bit values"
        )
    # Keep one exact comparison domain for fitting and out-of-sample queries.
    if raw.dtype.kind in "iu" and (
        raw.max().item() > 2**53 or raw.min().item() < -(2**53)
    ):
        raise ValueError("Integer order keys must lie in [-2**53, 2**53]")
    return raw.astype(np.float64, copy=False)


def classification_labels(y):
    if np.ma.isMaskedArray(y) or np.ndim(y) != 1:
        raise ValueError("Expected one class label per row")
    if isinstance(y, (list, tuple)) or np.asarray(y).dtype.kind == "O":
        kinds = {np.asarray(label).dtype.kind for label in y}
        if len(kinds) != 1 or not kinds <= set("biufU"):
            raise ValueError("Expected homogeneous class labels")
        y = list(y)
    labels = np.asarray(y)
    check_classification_targets(labels)
    return labels


def fit_centers(estimator, X, y):
    """Fit class prototypes in twice-midrank coordinates with a midpoint prior."""
    for name in list(vars(estimator)):
        if name.endswith("_"):
            delattr(estimator, name)
    values = matrix(estimator, X, reset=True)
    n, width = values.shape
    labels = classification_labels(y)
    if len(labels) != n:
        raise ValueError("Expected one class label per row")
    classes, codes, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Expected at least two classes")
    check_capacity(n, width, len(classes))

    # Twice average 1-based rank minus one is #strictly below + #at or below.
    ranks = (2 * rankdata(values, axis=0, method="average") - 1).astype(np.int64)
    totals = np.full((len(classes), width), n, dtype=np.int64)
    np.add.at(totals, codes, ranks)
    denom = counts[:, None] + 1
    return values, classes, (totals + denom // 2) // denom
