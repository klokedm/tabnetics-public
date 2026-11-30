"""Binary k-TSP voting rule (Tan et al., 2005, doi:10.1093/bioinformatics/bti631).

Uses a fixed, user-chosen odd K, not the paper's internally selected K protocol.
Input remains in measurement space: per-feature scaling can change pair orders.
"""
from __future__ import annotations

import numbers
import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

__all__ = ["KTSPClassifier"]


class KTSPClassifier(ClassifierMixin, BaseEstimator):
    """Exhaustively select K disjoint pairs and take their unweighted majority.

    Primary score is abs(P(X_i<X_j|C0)-P(X_i<X_j|C1)). Secondary
    score is the absolute between-class difference in mean within-row rank
    differences, ranking among ALL supplied features with average tied ranks.
    Tertiary ties use feature IDs (or input positions); those same IDs determine
    canonical pair order. Equality follows the otherwise branch, so reversing
    an ordered pair is not an equivalent representation when values tie.

    ``decision_function`` is the integer vote margin toward ``classes_[1]``.
    There are no probabilities, learned weights, scaling, or hidden screening.
    Strictly increasing transformations common to all features within each row
    preserve the rule; per-gene transformations need not do so.
    """

    def __init__(self, n_pairs=3, feature_ids=None):
        self.n_pairs = n_pairs
        self.feature_ids = feature_ids

    def _clear_fitted(self):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)

    @staticmethod
    def _matrix(X):
        values = np.asarray(X)
        if (np.ma.isMaskedArray(X) or values.ndim != 2
                or values.dtype.kind not in "iuf" or not np.all(np.isfinite(values))):
            raise ValueError("k-TSP requires a dense unmasked finite real numeric matrix")
        # Preserve integer precision: converting large integers to float can create ties.
        return values

    @staticmethod
    def _labels(y, n):
        if np.ma.isMaskedArray(y):
            raise ValueError("k-TSP targets must be unmasked")
        original = np.asarray(y, dtype=object)
        if original.shape != (n,):
            raise ValueError("k-TSP requires one target per row")
        families = {"bool" if isinstance(v, (bool, np.bool_)) else
                    "int" if isinstance(v, (int, np.integer)) else
                    "float" if isinstance(v, (float, np.floating)) else
                    "str" if isinstance(v, (str, np.str_)) else "unsupported" for v in original}
        if len(families) != 1 or "unsupported" in families:
            raise ValueError("k-TSP target types must be homogeneous")
        labels = np.asarray(y)
        checked = np.asarray(original.tolist()) if labels.dtype.kind == "O" else labels
        if checked.dtype.kind in "iuf" and not np.all(np.isfinite(checked)):
            raise ValueError("k-TSP targets must be finite")
        check_classification_targets(checked)
        classes, counts = np.unique(labels, return_counts=True)
        if len(classes) != 2 or np.any(counts < 2):
            raise ValueError("k-TSP requires two classes with at least two training rows each")
        return labels, classes, counts

    def fit(self, X, y):
        self._clear_fitted()
        try:
            if (isinstance(self.n_pairs, (bool, np.bool_))
                    or not isinstance(self.n_pairs, numbers.Integral)
                    or self.n_pairs <= 0 or self.n_pairs % 2 != 1):
                raise ValueError("n_pairs must be a positive odd integer")
            values = self._matrix(X)
            n, p = values.shape
            if p < 2 * self.n_pairs:
                raise ValueError("Insufficient features for the requested number of disjoint pairs")
            labels, classes, counts = self._labels(y, n)
            if self.feature_ids is None:
                ids = tuple(range(p))
            else:
                if isinstance(self.feature_ids, (str, bytes)):
                    raise ValueError("feature_ids must be unique nonempty strings matching input width")
                ids = tuple(self.feature_ids)
                if len(ids) != p or any(not isinstance(v, str) or not v for v in ids) or len(set(ids)) != p:
                    raise ValueError("feature_ids must be unique nonempty strings matching input width")
            masks = [labels == cls for cls in classes]
            n0, n1 = map(int, counts)
            denominator = n0 * n1
            # Twice average ranks are integral. Use their sums to resolve exact
            # secondary ties without different floating-point subtraction paths.
            ranks2 = np.asarray(2 * rankdata(values, axis=1, method="average"), dtype=np.int64)
            rank_sums = [ranks2[mask].sum(axis=0) for mask in masks]
            available = sorted(range(p), key=lambda j: ids[j])
            pairs, orientations, primary, secondary, probabilities = [], [], [], [], []
            ordering_counts = []
            for _ in range(int(self.n_pairs)):
                best_key, best = None, None
                for position, i in enumerate(available[:-1]):
                    rest = available[position + 1:]
                    for start in range(0, len(rest), 256):
                        js = rest[start:start + 256]
                        less = values[:, i, None] < values[:, js]
                        count0 = less[masks[0]].sum(axis=0)
                        count1 = less[masks[1]].sum(axis=0)
                        for offset, j in enumerate(js):
                            c0, c1 = int(count0[offset]), int(count1[offset])
                            difference = c0 * n1 - c1 * n0
                            rank_difference = ((int(rank_sums[0][i]) - int(rank_sums[0][j])) * n1
                                               - (int(rank_sums[1][i]) - int(rank_sums[1][j])) * n0)
                            key = (-abs(difference), -abs(rank_difference), ids[i], ids[j])
                            if best_key is None or key < best_key:
                                best_key = key
                                best = (i, j, difference, rank_difference, c0, c1)
                i, j, difference, rank_difference, c0, c1 = best
                pairs.append((i, j))
                orientations.append(0 if difference > 0 else 1)
                primary.append(abs(difference) / denominator)
                secondary.append(abs(rank_difference) / (2 * denominator))
                probabilities.append((c0 / n0, c1 / n1))
                ordering_counts.append((c0, c1))
                available = [index for index in available if index not in (i, j)]
            self.n_features_in_ = p
            self.classes_, self.class_counts_ = classes.copy(), counts.copy()
            self.feature_ids_ = ids
            self.pairs_ = np.asarray(pairs, dtype=int)
            self.pair_feature_ids_ = tuple((ids[i], ids[j]) for i, j in pairs)
            self.less_class_indices_ = np.asarray(orientations, dtype=int)
            self.pair_scores_ = np.asarray(primary)
            self.secondary_scores_ = np.asarray(secondary)
            self.pair_class_probabilities_ = np.asarray(probabilities)
            self.pair_ordering_counts_ = np.asarray(ordering_counts, dtype=np.int64)
            self.class_rank_sums_twice_ = np.asarray(rank_sums, dtype=np.int64)
            self.requested_n_pairs_ = self.n_pairs_ = int(self.n_pairs)
            self.fit_metadata_ = dict(input_transform="none", pair_search="exhaustive_greedy_disjoint",
                primary_score="abs(P(Xi<Xj|C0)-P(Xi<Xj|C1))",
                secondary_score="abs(class_mean_rank_difference_C0-class_mean_rank_difference_C1)",
                rank_scope="all_supplied_features", rank_ties="average", tertiary_ties="canonical_feature_ids",
                pair_order="ascending_feature_ids_or_positions", comparison="strict_less",
                equal_values="otherwise_branch", equal_class_probabilities="less_votes_classes_[1]",
                decision="unweighted_vote_margin_toward_classes_[1]", k_selection="fixed_user_positive_odd",
                exact_published_protocol=False)
            return self
        except Exception:
            self._clear_fitted()
            raise

    def _votes(self, X):
        check_is_fitted(self, "pairs_")
        values = self._matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("k-TSP prediction feature width differs from fitted input")
        less = values[:, self.pairs_[:, 0]] < values[:, self.pairs_[:, 1]]
        return np.where(less, self.less_class_indices_, 1 - self.less_class_indices_)

    def decision_function(self, X):
        return (2 * self._votes(X) - 1).sum(axis=1)

    def predict(self, X):
        positive = self.decision_function(X) > 0
        return self.classes_[positive.astype(int)]
