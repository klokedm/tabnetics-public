"""Binary ranking by projecting antisymmetric comparisons onto training anchors."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils import get_tags
from sklearn.utils.validation import (
    check_consistent_length,
    check_is_fitted,
    column_or_1d,
    validate_data,
)

from tabnetics.core.rank_geometry import classification_labels

__all__ = ["HodgeRankClassifier"]


def _pair_features(a, b):
    """Odd differences and energy contrast, even context and distance features."""
    with np.errstate(over="raise", invalid="raise"):
        diff = a - b
        valid = ~np.isnan(diff)
        count = np.maximum(1, valid.sum(axis=1))
        x = np.where(valid, a, 0)
        y = np.where(valid, b, 0)
        delta = x - y
        return np.column_stack(
            (
                diff,
                (a + b) / 2,
                np.abs(diff),
                a * b,
                np.abs(delta).sum(axis=1) / count,
                np.sqrt((delta**2).sum(axis=1) / count),
                ((x**2).sum(axis=1) - (y**2).sum(axis=1)) / count,
                (x * y).sum(axis=1) / count,
            )
        ).astype(np.float32, copy=False)


def _positive(value, name):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class HodgeRankClassifier(ClassifierMixin, BaseEstimator):
    """Learn a binary ranking by comparing each query with fixed training rows.

    Fit a clone of a probabilistic classifier to both orientations of sampled
    opposite-class pairs. The default uses shallow histogram gradient boosting.
    Supply dense numeric features on comparable scales. Missing coordinates
    propagate as NaNs and require an estimator that accepts NaNs. Aggregate
    pair features use only shared observations, yielding zero for empty overlap.

    max_pairs counts unordered comparisons, each represented twice. To limit
    memory, the float32 training design is capped at 128 MiB. n_pairs_ reports
    the realized count. Use a smaller feature panel for very wide inputs.
    max_anchors limits the fixed uniform sample of training rows. batch_size
    limits the comparisons per prediction batch, separately from max_anchors.

    Positive scores favor classes_[1]. Zero resolves to classes_[0]. The
    decision function measures relative preference on [-1, 1]. It is uncalibrated.
    """

    def __init__(
        self,
        estimator=None,
        *,
        max_pairs=8192,
        max_anchors=128,
        random_state=0,
        batch_size=4096,
    ):
        self.estimator = estimator
        self.max_pairs = max_pairs
        self.max_anchors = max_anchors
        self.random_state = random_state
        self.batch_size = batch_size

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        tags.input_tags.allow_nan = (
            self.estimator is None or get_tags(self.estimator).input_tags.allow_nan
        )
        return tags

    def __sklearn_is_fitted__(self):
        return hasattr(self, "estimator_")

    def _values(self, X, reset):
        if np.ma.isMaskedArray(X):
            raise ValueError("Use NaN for missing values")
        return validate_data(
            self, X, dtype=np.float64, ensure_all_finite="allow-nan", reset=reset
        )

    def _batch(self):
        # Keep temporary feature and product arrays small even for wide input.
        return min(
            _positive(self.batch_size, "batch_size"),
            max(1, 262144 // self.n_features_in_),
        )

    def fit(self, X, y):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        cap = _positive(self.max_pairs, "max_pairs")
        anchors = _positive(self.max_anchors, "max_anchors")
        values = self._values(X, True)
        batch = self._batch()
        if y is None:
            raise ValueError(
                "This estimator requires y to be passed, but the target y is None"
            )
        if np.ma.isMaskedArray(y):
            raise ValueError("Masked labels are unsupported")
        # Check the original label types before NumPy can coerce mixed lists to strings.
        original = column_or_1d(np.asarray(y, dtype=object), warn=True)
        labels = classification_labels(original.tolist())
        check_consistent_length(values, labels)
        classes, codes = np.unique(labels, return_inverse=True)
        if len(classes) != 2:
            raise ValueError(
                "Only binary classification is supported. Expected two classes, "
                f"got {len(classes)} class labels."
            )
        model = (
            HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=5,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=self.random_state,
            )
            if self.estimator is None
            else clone(self.estimator)
        )
        if not hasattr(model, "predict_proba"):
            raise TypeError("Pair estimator must support predict_proba")

        width = 4 * values.shape[1] + 4
        pos, neg = np.flatnonzero(codes), np.flatnonzero(codes == 0)
        total = len(pos) * len(neg)
        n = min(cap, total, (128 << 20) // (2 * width * 4))
        if not n:
            raise ValueError("One pair exceeds the training memory limit")
        rng = np.random.default_rng(self.random_state)
        ids = rng.choice(total, n, replace=False) if n < total else np.arange(n)
        design = np.empty((2 * n, width), dtype=np.float32)
        for start in range(0, n, batch):
            stop = min(start + batch, n)
            i, j = np.divmod(ids[start:stop], len(neg))
            a, b = values[pos[i]], values[neg[j]]
            design[start:stop] = _pair_features(a, b)
            design[start + n : stop + n] = _pair_features(b, a)
        model.fit(design, np.repeat([1, 0], n))
        order = np.asarray(model.classes_)
        if order.shape != (2,) or set(order) != {0, 1}:
            raise ValueError("Pair estimator must return classes 0 and 1")
        self.positive_column_ = int(np.argmax(order))
        self.anchors_ = (
            values.copy()
            if anchors >= len(values)
            else values[rng.choice(len(values), anchors, replace=False)]
        )
        self.n_pairs_ = n
        self.classes_ = classes
        self.estimator_ = model
        return self

    def _probability(self, a, b):
        p = np.asarray(self.estimator_.predict_proba(_pair_features(a, b)), dtype=float)
        if (
            p.shape != (len(a), 2)
            or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError("Expected finite pair probabilities with two columns")
        return p[:, self.positive_column_]

    def decision_function(self, X):
        """Average P(query beats anchor) minus P(anchor beats query)."""
        check_is_fitted(self, "estimator_")
        values = self._values(X, False)
        n = len(self.anchors_)
        batch = self._batch()
        scores = np.zeros(len(values))
        for start in range(0, len(values) * n, batch):
            stop = min(start + batch, len(values) * n)
            i, j = np.divmod(np.arange(start, stop), n)
            a, b = values[i], self.anchors_[j]
            np.add.at(scores, i, self._probability(a, b) - self._probability(b, a))
        return scores / n

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[(scores > 0).astype(int)]
