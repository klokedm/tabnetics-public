"""Class-invariant MNPO prediction geometry (T-AUDIT-INV-01).

Probability columns use the outer-training class vocabulary, never numeric
class distances. Whole NaN rows denote failed predictions; a zero column for
a class missing from a training fold is valid. Metadata stays internal to CV.
"""

import numpy as np


class PredictionSignalError(ValueError):
    """An aligned prediction signal violates the categorical contract."""


def _probability_array(signal):
    try:
        return np.asarray(signal, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PredictionSignalError("Probability matrix must contain numeric values") from exc


def validate_probabilities(signal, *, n_rows, n_classes):
    values = _probability_array(signal)
    if values.shape != (n_rows, n_classes) or n_classes < 1:
        raise PredictionSignalError("Expected an unflattened rows-by-classes probability matrix")
    failed = np.isnan(values).all(axis=1)
    valid = ~failed
    rows = values[valid]
    if (
        not np.isfinite(rows).all()
        or np.any(rows < 0.0)
        or np.any(rows > 1.0)
        or not np.allclose(rows.sum(axis=1), 1.0, rtol=0.0, atol=1e-7)
    ):
        raise PredictionSignalError("Probability rows must be normalized, or wholly NaN on failure")
    return valid


def aligned_class_signal(predictions, classes, *, probabilities=None, model_classes=None):
    """Align fitted-model probabilities, or hard one-hot predictions, to classes."""
    axis = np.asarray(classes)
    if axis.ndim != 1 or axis.size < 1 or np.unique(axis).size != axis.size:
        raise PredictionSignalError("Class axis must be nonempty, one-dimensional and unique")
    predictions = np.asarray(predictions).reshape(-1)
    signal = np.zeros((predictions.size, axis.size), dtype=float)
    if probabilities is None:
        signal = (predictions[:, None] == axis[None, :]).astype(float)
    else:
        local_axis = np.asarray(model_classes)
        probs = _probability_array(probabilities)
        if local_axis.ndim != 1 or np.unique(local_axis).size != local_axis.size:
            raise PredictionSignalError("Fitted classifier must expose unique ordered classes")
        validate_probabilities(probs, n_rows=predictions.size, n_classes=local_axis.size)
        for col, label in enumerate(local_axis):
            positions = np.flatnonzero(axis == label)
            if positions.size != 1:
                raise PredictionSignalError("Fitted class is absent from the global class axis")
            signal[:, positions[0]] = probs[:, col]
        # Preserve whole-row failure, including columns absent from this fold.
        signal[np.isnan(probs).all(axis=1)] = np.nan
    validate_probabilities(signal, n_rows=predictions.size, n_classes=axis.size)
    return signal


def legacy_prediction_similarity(left, right):
    """Absolute Pearson similarity on shared evidence for scalar signals."""
    n = min(left.size, right.size)
    left, right = left[:n], right[:n]
    if np.isnan(left).any() or np.isnan(right).any():
        shared = np.isfinite(left) & np.isfinite(right)
        if shared.sum() <= 2:
            # Absent confidence cannot establish prediction diversity.
            return 1.0
        left, right = left[shared], right[shared]
    if n <= 2:
        return 0.0
    corr = np.corrcoef(left, right)[0, 1]
    return abs(float(corr)) if np.isfinite(corr) else 0.0


def categorical_prediction_similarity(left, right):
    """Return (similarity, common valid rows) with strict axis/row alignment.

    Similarity is one minus mean total variation. No shared valid rows is
    unavailable evidence: conservatively return similarity 1, count 0, so
    failed candidates cannot earn diversity from arbitrary fallback values.
    Explicit regression entries retain historical continuous geometry.
    """
    kind = left.get("prediction_signal_kind")
    if kind != right.get("prediction_signal_kind") or kind not in {"categorical", "continuous"}:
        raise PredictionSignalError("Missing or mismatched prediction signal kinds")
    a = _probability_array(left["prediction_signal"])
    b = _probability_array(right["prediction_signal"])
    if kind == "continuous":
        return legacy_prediction_similarity(a, b), None
    classes = np.asarray(left.get("prediction_classes", []))
    rows = np.asarray(left.get("prediction_row_ids", []))
    if (
        classes.ndim != 1
        or np.unique(classes).size != classes.size
        or not np.array_equal(classes, np.asarray(right.get("prediction_classes", [])))
        or rows.ndim != 2
        or rows.shape[1] != 2
        or not np.array_equal(rows, np.asarray(right.get("prediction_row_ids", [])))
        or np.unique(rows, axis=0).shape[0] != rows.shape[0]
    ):
        raise PredictionSignalError("Prediction class or fold/row identity mismatch")
    valid_a = validate_probabilities(a, n_rows=len(rows), n_classes=len(classes))
    valid_b = validate_probabilities(b, n_rows=len(rows), n_classes=len(classes))
    common = valid_a & valid_b
    count = int(common.sum())
    if not count:
        return 1.0, 0
    distance = np.abs(a[common] - b[common]).sum(axis=1) * 0.5
    return float(np.clip(1.0 - distance.mean(), 0.0, 1.0)), count
