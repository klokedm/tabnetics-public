"""Binary Golub-style signal-to-noise weighted voting (Golub et al., 1999).

Input must already be in the intended measurement/log-expression space. Ranking,
centering and scaling are training-only. ddof=1, a configurable denominator floor,
forced labels and tie handling are explicit implementation conventions, not a
claim of reproducing the complete published protocol.
"""
from __future__ import annotations

import numbers
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

__all__ = ["GolubWeightedVoteClassifier"]


class GolubWeightedVoteClassifier(ClassifierMixin, BaseEstimator):
    """Signed signal-to-noise votes with balanced high/low ranking tails.

    ``decision_function`` returns the raw summed vote toward ``classes_[1]``.
    ``prediction_strength`` returns abs(sum(votes))/sum(abs(votes)), with zero
    for an all-zero vote. ``predict`` always returns a class, resolving zero votes
    toward ``classes_[0]``. ``rejection_mask`` separately flags strength <= the
    threshold (default .3), preserving sklearn's forced-label predict contract.

    The effective feature count is the largest even number <= min(n_features,p).
    Half come from each end of the signed weight ranking, without overlap. If
    both weight signs do not exist, tails can include zero/same-sign weights;
    metadata records this rather than manufacturing opposite feature directions.
    Feature IDs, when supplied, must be distinct nonempty strings and determine
    ranking ties. Without IDs, original column positions determine ties.
    """

    def __init__(self, n_features=50, denominator_floor=1e-12, rejection_threshold=.3,
                 feature_ids=None):
        self.n_features = n_features
        self.denominator_floor = denominator_floor
        self.rejection_threshold = rejection_threshold
        self.feature_ids = feature_ids

    def _clear_fitted(self):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)

    @staticmethod
    def _matrix(X):
        raw = np.asarray(X)
        if np.ma.isMaskedArray(X) or raw.ndim != 2 or raw.dtype.kind not in "iuf":
            raise ValueError("Golub voting requires a dense unmasked real numeric matrix")
        if not np.all(np.isfinite(raw)):
            raise ValueError("Golub voting requires finite input")
        with np.errstate(over="raise", invalid="raise"):
            values = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError("Golub input conversion overflowed")
        return values

    @staticmethod
    def _labels(y, n):
        # Check Python sequences before NumPy can coerce mixed scalar families.
        if isinstance(y, (list, tuple)):
            original = np.asarray(y, dtype=object)
            if original.ndim == 1:
                families = {"bool" if isinstance(v, (bool, np.bool_)) else
                            "int" if isinstance(v, (int, np.integer)) else
                            "float" if isinstance(v, (float, np.floating)) else
                            "str" if isinstance(v, (str, np.str_)) else "unsupported" for v in original}
                if len(families) != 1 or "unsupported" in families:
                    raise ValueError("Golub target types must be homogeneous")
        labels = np.asarray(y)
        if np.ma.isMaskedArray(y) or labels.shape != (n,) or labels.dtype.kind not in "biufUO":
            raise ValueError("Golub voting requires one binary typed target per row")
        if labels.dtype.kind == "O":
            families = {"bool" if isinstance(v, (bool, np.bool_)) else
                        "int" if isinstance(v, (int, np.integer)) else
                        "float" if isinstance(v, (float, np.floating)) else
                        "str" if isinstance(v, (str, np.str_)) else "unsupported" for v in labels}
            if len(families) != 1 or "unsupported" in families:
                raise ValueError("Golub target types must be homogeneous")
            checked = np.asarray(labels.tolist())
        else:
            checked = labels
        if checked.dtype.kind in "iuf" and not np.all(np.isfinite(checked)):
            raise ValueError("Golub targets must be finite")
        check_classification_targets(checked)
        classes, counts = np.unique(labels, return_counts=True)
        if len(classes) != 2 or np.any(counts < 2):
            raise ValueError("Golub voting requires exactly two classes with at least two training rows each")
        return labels, classes, counts

    def fit(self, X, y):
        self._clear_fitted()
        try:
            if (isinstance(self.n_features, (bool, np.bool_))
                    or not isinstance(self.n_features, numbers.Integral) or self.n_features < 2):
                raise ValueError("n_features must be an integer >=2")
            for name, upper in (("denominator_floor", None), ("rejection_threshold", 1.)):
                value = getattr(self, name)
                if (isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
                        or not np.isfinite(value) or not np.isfinite(float(value))
                        or value < 0 or (upper is not None and value > upper)):
                    raise ValueError(f"{name} must be a finite nonnegative real" + (" <=1" if upper else ""))
            values = self._matrix(X)
            n, p = values.shape
            if p < 2:
                raise ValueError("Golub voting requires at least two input features")
            labels, classes, counts = self._labels(y, n)
            if self.feature_ids is None:
                ids, tie_keys = tuple(range(p)), tuple(range(p))
            else:
                if isinstance(self.feature_ids, (str, bytes)):
                    raise ValueError("feature_ids must be a sequence of unique nonempty strings")
                ids = tuple(self.feature_ids)
                if len(ids) != p or any(not isinstance(v, str) or not v for v in ids) or len(set(ids)) != p:
                    raise ValueError("feature_ids must match width and contain unique nonempty strings")
                tie_keys = ids
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                means = np.mean(values, axis=0)
                scales = np.std(values, axis=0, ddof=1)
                constant = np.all(values == values[0], axis=0)
                means[constant] = values[0, constant]
                scales[constant] = 1.
                if np.any(scales <= 0):
                    raise ValueError("Nonconstant training features have nonpositive scale")
                z = (values - means) / scales
                class_means = np.stack([np.mean(z[labels == cls], axis=0) for cls in classes])
                class_sd = np.stack([np.std(z[labels == cls], axis=0, ddof=1) for cls in classes])
                numerator = class_means[1] - class_means[0]
                denominator = np.maximum(class_sd.sum(axis=0), float(self.denominator_floor))
                if np.any((denominator == 0) & (numerator != 0)):
                    raise ValueError("Zero within-class denominator with nonzero signal; use a positive denominator_floor")
                weights = np.divide(numerator, denominator, out=np.zeros(p), where=denominator != 0)
                weights[constant] = 0.
                midpoints = (class_means[0] + class_means[1]) / 2.
            if any(not np.all(np.isfinite(v)) for v in (means, scales, class_means, class_sd, weights, midpoints)):
                raise ValueError("Golub training arithmetic produced nonfinite state")
            count = 2 * (min(int(self.n_features), p) // 2)
            high = sorted(range(p), key=lambda j: (-weights[j], tie_keys[j]))[:count//2]
            remaining = set(range(p)) - set(high)
            low = sorted(remaining, key=lambda j: (weights[j], tie_keys[j]))[:count//2]
            selected = np.asarray(high + low, dtype=int)
            self.n_features_in_ = p
            self.classes_, self.class_counts_ = classes.copy(), counts.copy()
            self.feature_ids_ = ids
            self.selected_indices_ = selected
            self.selected_feature_ids_ = tuple(ids[j] for j in selected)
            self.effective_n_features_ = count
            self.requested_n_features_ = int(self.n_features)
            self.mean_, self.scale_ = means, scales
            self.class_means_, self.class_std_ = class_means, class_sd
            self.weights_, self.midpoints_ = weights, midpoints
            self.selected_weights_, self.selected_midpoints_ = weights[selected].copy(), midpoints[selected].copy()
            self.rejection_threshold_ = float(self.rejection_threshold)
            self.fit_metadata_ = dict(ddof=1, denominator_floor=float(self.denominator_floor),
                denominator_units="standardized_training_coordinates", input_transform="none",
                decision="signed_sum_of_selected_gene_votes_toward_classes_[1]", forced_tie="classes_[0]",
                zero_vote_strength=0., reject_rule="prediction_strength <= threshold",
                feature_count_rule="even_floor_of_min_requested_and_available", ranking="disjoint_high_and_low_signed_weight_tails",
                tail_size=count//2, positive_selected=int(np.sum(weights[selected] > 0)),
                negative_selected=int(np.sum(weights[selected] < 0)), zero_selected=int(np.sum(weights[selected] == 0)),
                constant_features=int(np.sum(constant)), exact_published_protocol=False)
            return self
        except Exception:
            self._clear_fitted()
            raise

    def _votes(self, X):
        check_is_fitted(self, "selected_weights_")
        values = self._matrix(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Golub prediction feature width differs from fitted input")
        selected = self.selected_indices_
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = (values[:, selected] - self.mean_[selected]) / self.scale_[selected]
            votes = (z - self.selected_midpoints_) * self.selected_weights_
        if not np.all(np.isfinite(votes)):
            raise ValueError("Golub prediction arithmetic produced nonfinite votes")
        return votes

    def decision_function(self, X):
        with np.errstate(over="raise", invalid="raise"):
            result = np.sum(self._votes(X), axis=1)
        if not np.all(np.isfinite(result)):
            raise ValueError("Golub vote sum is nonfinite")
        return result

    def prediction_strength(self, X):
        votes = self._votes(X)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            numerator = np.abs(np.sum(votes, axis=1))
            denominator = np.sum(np.abs(votes), axis=1)
            strength = np.divide(numerator, denominator, out=np.zeros(len(votes)), where=denominator != 0)
        if not np.all(np.isfinite(strength)):
            raise ValueError("Golub prediction strength is nonfinite")
        return np.clip(strength, 0., 1.)

    def predict(self, X):
        positive = self.decision_function(X) > 0
        return self.classes_[positive.astype(int)]

    def rejection_mask(self, X):
        """True marks abstention at the fitted threshold; predict remains forced."""
        return self.prediction_strength(X) <= self.rejection_threshold_
