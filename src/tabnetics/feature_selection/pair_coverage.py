"""Greedy feature selection for capped class-pair separation."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_is_fitted

from tabnetics.core.rank_geometry import fit_centers

__all__ = ["PairCoverageSelector"]
_MAX_EVIDENCE_ELEMENTS = 4_000_000


class PairCoverageSelector(SelectorMixin, BaseEstimator):
    """Select up to n_features columns by diminishing class-pair gains.

    Fit on training data only. Each feature contributes its squared distance
    between rank prototypes to every unordered pair. Saturate each pair at
    ceil(n_samples**2 * k / 8) for effective budget k. Break ties by
    uncapped total separation, then lowest input position. The fitted
    selection_order_ records greedy order. transform preserves input order.

    coverage_upper_bound_ bounds the best training objective at this budget.
    It has no test-accuracy interpretation. Intended for many features and
    few classes, with O(width * classes**2) work per greedy step.
    """

    def __init__(self, n_features=50):
        self.n_features = n_features

    def fit(self, X, y):
        values, classes, centers = fit_centers(self, X, y)
        if (
            isinstance(self.n_features, bool)
            or not isinstance(self.n_features, Integral)
            or self.n_features < 1
        ):
            raise ValueError("n_features must be a positive integer")
        n, width = values.shape
        k = min(width, int(self.n_features))
        cap = (n * n * k + 7) // 8
        left, right = np.triu_indices(len(classes), k=1)
        remaining = np.full(len(left), cap, dtype=np.int64)
        # Reuse the evidence matrix on small problems. Recompute in column
        # blocks for wide inputs instead of allocating a pairs × width matrix.
        block = max(1, _MAX_EVIDENCE_ELEMENTS // len(left))

        def evidence(cols):
            gap = centers[left, cols] - centers[right, cols]
            return np.square(gap, out=gap)

        cached = evidence(slice(None)) if block >= width else None
        raw = np.empty(width, dtype=np.int64)
        gain = np.empty_like(raw)
        selected = np.zeros(width, dtype=bool)
        order, trace = [], []
        for step in range(k + 1):
            if not remaining.any():
                # saturated_suffix: every future gain is zero, including
                # for the original pool used by the final certificate.
                unused = np.flatnonzero(~selected)
                tail = np.argsort(-raw[unused], kind="stable")[: k - step]
                order.extend(unused[tail].tolist())
                trace.extend([0] * len(tail))
                gain.fill(0)
                break
            for start in range(0, width, block):
                cols = slice(start, start + block)
                scores = cached if cached is not None else evidence(cols)
                if step == 0:
                    raw[cols] = scores.sum(axis=0)
                gain[cols] = np.minimum(scores, remaining[:, None]).sum(axis=0)
            if step == k:
                # The theorem allows repeated columns, including earlier choices.
                break
            gain[selected] = -1
            tied = np.flatnonzero(gain == gain.max())
            j = int(tied[raw[tied].argmax()])
            trace.append(int(gain[j]))
            order.append(j)
            selected[j] = True
            remaining = np.maximum(remaining - evidence(j), 0)

        self.classes_ = classes
        self.centers_ = centers
        self.selection_order_ = np.asarray(order)
        self.marginal_gains_ = np.asarray(trace)
        self.uncapped_scores_ = raw
        self.pair_cap_ = cap
        self.coverage_ = sum(trace)
        self.coverage_upper_bound_ = self.coverage_ + k * int(gain.max())
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "selection_order_")

    def _get_support_mask(self):
        check_is_fitted(self, "selection_order_")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selection_order_] = True
        return mask
