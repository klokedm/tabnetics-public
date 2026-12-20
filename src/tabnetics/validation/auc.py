"""Sensitivity of binary ROC AUC to individual observations."""

import numpy as np

from tabnetics.core.rank_geometry import classification_labels

__all__ = ["roc_auc_after_deletion"]


def _twice_credit(query, reference):
    """Twice the number below each score plus the number tied with it."""
    ordered = np.sort(reference)
    return ordered.searchsorted(query, "left") + ordered.searchsorted(query, "right")


def roc_auc_after_deletion(y_true, y_score, *, positive_label=1) -> np.ndarray:
    """Return ROC AUC after dropping each row in turn, holding scores fixed.

    Both inputs must be aligned vectors. Supply two class labels and finite
    numeric scores oriented toward `positive_label`. Ties earn half credit.
    Entry i is NaN if deleting row i leaves just one class. The calculation
    uses O(n log n) time and O(n) memory without fitting a model.
    """
    labels = classification_labels(y_true)
    scores = np.asarray(y_score)
    if (
        np.ma.isMaskedArray(y_score)
        or scores.shape != labels.shape
        or scores.dtype.kind not in "iuf"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected one finite real score per label")
    if len(np.unique(labels)) != 2 or np.ndim(positive_label) != 0:
        raise ValueError("Expected two classes and a scalar positive_label")
    positive = labels == positive_label
    pos, neg = scores[positive], scores[~positive]
    if not len(pos) or not len(neg):
        raise ValueError("positive_label must match one of the two classes")

    # Each deleted row removes its incident pairs from both numerator and
    # denominator. Count from the opposite direction for a negative row.
    wins = _twice_credit(pos, neg)
    total = wins.sum()
    result = np.full(len(scores), np.nan)
    if len(pos) > 1:
        result[positive] = (total - wins) / (2 * (len(pos) - 1) * len(neg))
    if len(neg) > 1:
        losses = 2 * len(pos) - _twice_credit(neg, pos)
        result[~positive] = (total - losses) / (2 * len(pos) * (len(neg) - 1))
    return result
