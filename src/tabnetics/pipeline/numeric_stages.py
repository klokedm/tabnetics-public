"""Private numeric fit/replay primitives shared by training and serving.

These records do not define a new pipeline or persisted bundle format. Callers
retain the historical estimator fields; no oracle fold contract is implied.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class MedianStage:
    estimator: Any
    source_positions: tuple[int, ...]

    @classmethod
    def from_fitted(cls, estimator):
        statistics = np.asarray(estimator.statistics_)
        positions = (
            np.arange(statistics.size)
            if bool(getattr(estimator, "keep_empty_features", False))
            else np.flatnonzero(~np.isnan(statistics))
        )
        return cls(estimator, tuple(int(i) for i in positions))

    @classmethod
    def fit(cls, X, *, keep_empty_features=False):
        estimator = SimpleImputer(
            strategy="median", **({"keep_empty_features": True} if keep_empty_features else {})
        )
        train = estimator.fit_transform(X)
        return cls.from_fitted(estimator), train

    def transform(self, X):
        return self.estimator.transform(X)


@dataclass(frozen=True)
class BaseScaleStage:
    estimator: Any

    @classmethod
    def fit(cls, X, *, mode="standard", seed=0):
        mode = str(mode or "standard").strip().lower()
        if mode == "robust":
            from sklearn.preprocessing import RobustScaler

            estimator = RobustScaler()
        elif mode == "quantile":
            from sklearn.preprocessing import QuantileTransformer

            estimator = QuantileTransformer(output_distribution="normal", random_state=seed)
        else:
            estimator = StandardScaler()
        train = estimator.fit_transform(X)
        return cls(estimator), train

    def transform(self, X):
        return self.estimator.transform(X)


def replay_folding(X, *, metadata: Mapping, transformer, mean, scale):
    x = np.asarray(X, dtype=float)
    if not bool(metadata.get("folding_applied", False)):
        return x
    if transformer is None:
        raise RuntimeError("Folding was applied during training, but transformer state is missing in bundle.")
    x_fold = np.asarray(transformer.transform(x), dtype=float)
    if x_fold.ndim == 1:
        x_fold = x_fold.reshape(-1, 1)
    if (
        mean is not None
        and scale is not None
        and mean.size == x_fold.shape[1]
        and scale.size == x_fold.shape[1]
    ):
        x_fold = (x_fold - mean) / scale
    return np.asarray(np.nan_to_num(x_fold, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)


def replay_stage2_ratios(X, *, metadata: Mapping):
    x = np.asarray(X, dtype=float)
    if not bool(metadata.get("stage2_ratio_features_applied", False)):
        return x
    pairs = list(metadata.get("stage2_ratio_pairs", []) or [])
    if not pairs:
        return x
    eps = float(metadata.get("stage2_ratio_epsilon", 1e-6) or 1e-6)
    eps = float(max(1e-12, eps))
    cols = []
    for entry in pairs:
        a = int(entry.get("numerator", -1))
        b = int(entry.get("denominator", -1))
        if a < 0 or b < 0 or a >= x.shape[1] or b >= x.shape[1]:
            continue
        num_shift = float(entry.get("numerator_shift", 0.0) or 0.0)
        den_shift = float(entry.get("denominator_shift", 0.0) or 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log((x[:, a] + num_shift + eps) / (x[:, b] + den_shift + eps))
        ratio = np.asarray(np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)
        cols.append(ratio.reshape(-1, 1))
    if not cols:
        return x
    return np.hstack([x, np.hstack(cols)])


def make_numeric_controls(
    *, imputer: TransformerMixin | None = None, normalizer: TransformerMixin | None = None
):
    """Build a fresh sklearn pipeline for fold-local dense numeric preprocessing.

    Pass explicit unfitted transformers. Omitted stages pass through unchanged.
    Supply group labels or weights at fit time using the corresponding
    imputer__ or normalizer__ prefix. This leaves legacy numeric stages intact.
    """
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    from .normalization import MissingVarianceScaler

    if imputer is not None and isinstance(normalizer, MissingVarianceScaler):
        raise ValueError("MissingVarianceScaler needs the original NaN mask before imputation")
    return Pipeline(
        [
            ("imputer", clone(imputer) if imputer is not None else "passthrough"),
            ("normalizer", clone(normalizer) if normalizer is not None else "passthrough"),
        ]
    )
