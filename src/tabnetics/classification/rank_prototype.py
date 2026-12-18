"""Nearest class prototypes on a fixed training empirical rank scale."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from tabnetics.core.rank_geometry import fit_centers, matrix

__all__ = ["RankPrototypeClassifier"]


class RankPrototypeClassifier(ClassifierMixin, BaseEstimator):
    """Fit class midranks with one pooled-midpoint pseudo-observation.

    All columns supplied at fit time participate. Use PairCoverageSelector
    upstream for a capped model. Prediction uses minimum squared distance
    with ties resolved toward the first sorted class. No probability model.
    """

    def fit(self, X, y):
        values, classes, centers = fit_centers(self, X, y)
        self.sorted_columns_ = np.sort(values.T, axis=1)
        self.classes_ = classes
        self.centers_ = centers
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "centers_")

    def squared_distances(self, X):
        """Return the integer scores in classes_ order, lower is better."""
        check_is_fitted(self, "centers_")
        values = matrix(self, X)
        ranks = np.empty(values.shape, dtype=np.int64)
        for j, column in enumerate(self.sorted_columns_):
            ranks[:, j] = column.searchsorted(
                values[:, j], side="left"
            ) + column.searchsorted(values[:, j], side="right")
        return np.column_stack(
            [np.square(ranks - c).sum(axis=1) for c in self.centers_]
        )

    def decision_function(self, X):
        """Larger favors a class. Binary scores are positive toward classes_[1]."""
        scores = -self.squared_distances(X)
        if scores.shape[1] == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def predict(self, X):
        winners = self.squared_distances(X).argmin(axis=1)
        return self.classes_[winners]

    def certified_mask(self, X):
        """Sufficient open-ball condition for a unique nearest prototype.

        This certifies the geometric decision only. False includes some
        unique decisions, and True does not certify the unknown label.
        """
        distances = self.squared_distances(X)
        winners = distances.argmin(axis=1)
        result = np.empty(len(winners), dtype=bool)
        for i in np.unique(winners):
            apart = np.square(self.centers_ - self.centers_[i]).sum(axis=1)
            closest = np.delete(apart, i).min()
            rows = winners == i
            result[rows] = 4 * distances[rows, i] < closest
        return result
