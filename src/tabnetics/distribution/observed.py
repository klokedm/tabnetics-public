"""Empirical normal scores for incomplete continuous tables."""

import numpy as np
from scipy.special import ndtri
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from .cdf import FittedCDFTransformer


class ObservedGaussianizer(TransformerMixin, BaseEstimator):
    """Standardize empirical Gaussian scores using only observed training entries.

    Discard columns without at least two distinct observations. Compute a
    training mid-CDF per retained column, clip it to [clip, 1-clip], then
    standardize its normal quantiles. Missing values propagate by default.
    Set fill_zero=True to replace them by the observed mean *after* scaling.
    The transform never estimates location or spread from a query batch.
    """

    def __init__(self, *, clip=0.001, fill_zero=False):
        self.clip = clip
        self.fill_zero = fill_zero

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _values(self, X, reset):
        if np.ma.isMaskedArray(X):
            raise ValueError("Use NaN for missing measurements")
        return validate_data(
            self, X, dtype=np.float64, ensure_all_finite="allow-nan", reset=reset
        )

    def fit(self, X, y=None):
        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if not 0 < self.clip < 0.5:
            raise ValueError("clip must be in (0, 0.5)")
        values = self._values(X, True)
        lo = np.min(values, axis=0, where=np.isfinite(values), initial=np.inf)
        hi = np.max(values, axis=0, where=np.isfinite(values), initial=-np.inf)
        self.indices_ = np.flatnonzero(lo < hi)
        if not self.indices_.size:
            raise ValueError("No varying observed training column")
        self.cdf_ = FittedCDFTransformer(
            min_parametric_unique=len(values) + 1, clip=(self.clip, 1 - self.clip)
        )
        scores = ndtri(self.cdf_.fit_transform(values[:, self.indices_]))
        self.center_ = np.nanmean(scores, axis=0)
        sd = np.nanstd(scores, axis=0)
        if not np.all(sd > 0):
            raise ValueError("Clipping removed all variation in a training column")
        self.scale_ = sd
        return self

    def transform(self, X):
        check_is_fitted(self, "scale_")
        values = self._values(X, False)
        z = ndtri(self.cdf_.transform(values[:, self.indices_]))
        out = (z - self.center_) / self.scale_
        return np.where(np.isnan(out), 0.0, out) if self.fill_zero else out

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "scale_")
        names = getattr(self, "feature_names_in_", None)
        if input_features is not None:
            labels = np.asarray(input_features, dtype=object)
            if labels.shape != (self.n_features_in_,) or (
                names is not None and not np.array_equal(names, labels)
            ):
                raise ValueError("Input features differ from fitted schema")
            names = labels
        if names is None:
            names = np.asarray(
                [f"x{i}" for i in range(self.n_features_in_)], dtype=object
            )
        return names[self.indices_]
