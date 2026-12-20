"""Opt-in dense numeric controls. Fit each transformer on one training fold."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def _complete(estimator, X, *, fit=False):
    if not fit:
        check_is_fitted(estimator, "center_")
    return validate_data(estimator, X, reset=fit, dtype=np.float64)


def _positive_or_one(scale):
    if not np.all(np.isfinite(scale)):
        raise ValueError("Nonfinite training scale")
    return np.where(scale > 0, scale, 1.0)


class SlopeScaler(TransformerMixin, BaseEstimator):
    """Median/IQR scaling followed by odd rational compression with a slope floor.

    The inverse gain of the compression in scaled coordinates is at most 1/slope
    in exact arithmetic. A zero IQR or zero fitted knee falls back to one.
    """

    def __init__(self, *, slope: float = 0.1, quantile: float = 0.9):
        self.slope = slope
        self.quantile = quantile

    def fit(self, X, y=None):
        x = _complete(self, X, fit=True)
        if not (0 < self.slope <= 1 and 0 < self.quantile <= 1):
            raise ValueError("slope and quantile must lie in (0, 1]")
        lo, self.center_, hi = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
        self.scale_ = _positive_or_one(hi - lo)
        self.knee_ = _positive_or_one(
            np.quantile(np.abs((x - self.center_) / self.scale_), self.quantile, axis=0)
        )
        return self

    def transform(self, X):
        x = (_complete(self, X) - self.center_) / self.scale_
        # Divide first to avoid a product of large magnitudes.
        return (
            self.slope * x
            + (1 - self.slope) * (x / (self.knee_ + np.abs(x))) * self.knee_
        )


class MissingVarianceScaler(TransformerMixin, BaseEstimator):
    """Center observed values, fill with zero, scale and append missing indicators.

    alpha=0 scales after mean filling. alpha=1 uses observed-only moments.
    Inputs must still contain the original missing values as NaN.
    """

    def __init__(self, *, alpha: float = 0.5):
        self.alpha = alpha

    def fit(self, X, y=None):
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        x = validate_data(self, X, dtype=np.float64, ensure_all_finite="allow-nan")
        self.observed_fraction_ = np.mean(~np.isnan(x), axis=0)
        if np.any(self.observed_fraction_ == 0):
            raise ValueError("Cannot estimate a center for an entirely missing column")
        self.center_ = np.nanmean(x, axis=0)
        factor = self.alpha + (1 - self.alpha) * self.observed_fraction_
        self.scale_ = _positive_or_one(np.nanstd(x, axis=0) * np.sqrt(factor))
        return self

    def transform(self, X):
        check_is_fitted(self, "scale_")
        x = validate_data(
            self, X, reset=False, dtype=np.float64, ensure_all_finite="allow-nan"
        )
        mask = np.isnan(x)
        return np.hstack((np.where(mask, 0, (x - self.center_) / self.scale_), mask))


class QuantileBendScaler(TransformerMixin, BaseEstimator):
    """Interpolate fitted quantiles with a monotone within-cell rank correction."""

    def __init__(self, *, n_knots: int = 9, max_bend: float = 0.8):
        self.n_knots = n_knots
        self.max_bend = max_bend

    def _fit_column(self, column):
        levels = np.linspace(0, 1, self.n_knots)
        knots, starts, counts = np.unique(
            np.quantile(column, levels), return_index=True, return_counts=True
        )
        # Coincident quantiles map to the midpoint of their probability range.
        probs = (levels[starts] + levels[starts + counts - 1]) / 2
        values, counts = np.unique(column, return_counts=True)
        ranks = (np.cumsum(counts) - 0.5 * (counts + 1)) / max(1, column.size - 1)
        bend = np.zeros(knots.size - 1)
        for i in range(len(bend)):
            lo, hi = np.searchsorted(values, knots[i : i + 2])
            z = (values[lo:hi] - knots[i]) / (knots[i + 1] - knots[i])
            basis = z * (1 - z)
            residual = (ranks[lo:hi] - probs[i]) / (probs[i + 1] - probs[i]) - z
            weights = counts[lo:hi] * basis
            denom = weights @ basis
            if denom > np.finfo(float).eps:
                bend[i] = np.clip(
                    (weights @ residual) / denom, -self.max_bend, self.max_bend
                )
        return knots, probs, bend

    def fit(self, X, y=None):
        x = validate_data(self, X, dtype=np.float64)
        if (
            not isinstance(self.n_knots, int)
            or self.n_knots < 2
            or not 0 <= self.max_bend < 1
        ):
            raise ValueError("Require n_knots >= 2 and max_bend in [0, 1)")
        self.cells_ = tuple(self._fit_column(col) for col in x.T)
        return self

    def transform(self, X):
        check_is_fitted(self, "cells_")
        x = validate_data(self, X, reset=False, dtype=np.float64)
        out = np.empty_like(x)
        for j, (knots, probs, bend) in enumerate(self.cells_):
            if knots.size == 1:
                out[:, j] = probs[0]
                continue
            i = np.clip(np.searchsorted(knots, x[:, j]) - 1, 0, knots.size - 2)
            z = (x[:, j] - knots[i]) / (knots[i + 1] - knots[i])
            t = np.clip(z, 0, 1)
            out[:, j] = probs[i] + (probs[i + 1] - probs[i]) * (
                z + bend[i] * t * (1 - t)
            )
        return out


class ChordScaler(TransformerMixin, BaseEstimator):
    """Circular map with signed residuals retained for unresolved opposite tails.

    The alarm compares each value only with its reflection about the fitted center.
    The returned blocks are the two coordinates and the masked signed residual.
    """

    def __init__(self, *, radius: float = 1.0, resolution: float = 0.05):
        self.radius = radius
        self.resolution = resolution

    def fit(self, X, y=None):
        x = _complete(self, X, fit=True)
        if (
            not np.isfinite(self.radius)
            or self.radius <= 0
            or not 0 <= self.resolution <= 2
        ):
            raise ValueError("Require positive finite radius and resolution in [0, 2]")
        self.center_ = x.mean(axis=0)
        self.scale_ = _positive_or_one(x.std(axis=0))
        return self

    def transform(self, X):
        z = (_complete(self, X) - self.center_) / self.scale_
        # Normalize before squaring, even when both z and radius are huge.
        scale = np.maximum(np.abs(z), self.radius)
        u, v = z / scale, self.radius / scale
        norm = u * u + v * v
        first = 2 * u * v / norm
        second = (u * u - v * v) / norm
        alert = (np.abs(z) >= self.radius) & (2 * np.abs(first) <= self.resolution)
        return np.hstack((first, second, np.where(alert, z, 0)))


def _odds(z):
    return (np.hypot(2.0, z) + z) / 2


def _cross(a, b, p, c, d, q):
    """Intersection of one decreasing and one increasing half-angle branch."""
    if p == q:
        return np.sqrt((a + c) / (b + d))
    if p > q:
        return 1 / _cross(d, c, q, b, a, p)
    A, B = p * a + q * c, p * b + q * d
    C, D = q * a + p * c, q * b + p * d
    e = ((q - p) * (q + p)) ** 2 / (p * q)
    h = A * D + B * C
    # Rationalize the smaller root to avoid cancellation.
    disc = np.hypot(A * D - B * C, np.sqrt(e * (2 * h + e)))
    return np.sqrt(2 * A * C / (h + e + disc))


def _minimax_gain(a, b, factors, solver):
    if solver == "crossing":
        rows = list(zip(a, b, factors, strict=True))
        return min(max(_cross(*left, *right) for left in rows) for right in rows)

    if solver != "interval":
        raise ValueError("solver must be crossing or interval")
    # At t=1 the upper endpoint is feasible. A common feasibility interval
    # expands with the trial half-angle threshold. Keep the last feasible gain.
    lower = np.max(factors)
    upper = np.max(factors * _odds(np.abs(a - b)))
    gain = 1.0
    for _ in range(80):
        trial = 0.5 * (lower + upper)
        slack = trial / factors - factors / trial
        width = np.hypot(slack, 2 * np.sqrt(a * b)) + slack
        left = np.max(2 * a / width)
        right = np.min(width / (2 * b))
        if left <= right:
            upper, gain = trial, (left + right) / 2
        else:
            lower = trial
    return gain


class ContrastScaler(TransformerMixin, BaseEstimator):
    """Scale a declared pair along one contrast axis, leaving other columns intact.

    In target mode, standardize the pair and reflect a negative correlation
    before retaining the requested absolute correlation. In minimax mode,
    preserve the original pair sum and minimize worst absolute correlation
    over training sources. Supply source labels as fit(..., groups=labels).
    Optional uncertainty maps each label to positive relative PSD bounds
    (lower, upper) bracketing one. Gains here multiply coordinates.
    """

    def __init__(
        self,
        pair: tuple[int, int],
        *,
        mode: str = "target",
        target: float = 0.0,
        max_gain: float = 10.0,
        uncertainty: dict | None = None,
        solver: str = "crossing",
    ):
        self.pair = pair
        self.mode = mode
        self.target = target
        self.max_gain = max_gain
        self.uncertainty = uncertainty
        self.solver = solver

    def fit(self, X, y=None, *, groups=None):
        x = _complete(self, X, fit=True)
        pair = np.asarray(self.pair)
        if (
            pair.shape != (2,)
            or pair.dtype.kind not in "iu"
            or pair[0] == pair[1]
            or np.any(pair < 0)
            or np.any(pair >= x.shape[1])
        ):
            raise ValueError("pair requires two distinct valid column positions")
        if not np.isfinite(self.max_gain) or self.max_gain < 1:
            raise ValueError("max_gain must be finite and at least one")
        xy = x[:, pair]
        if self.mode == "target":
            if groups is not None or self.uncertainty is not None:
                raise ValueError("Source labels and uncertainty require minimax mode")
            center, scale = xy.mean(axis=0), xy.std(axis=0)
            if np.any(scale <= 0):
                raise ValueError("A constant coordinate makes the covariance singular")
            corr = np.corrcoef(xy.T)[0, 1]
            r = abs(corr)
            if not 0 <= self.target <= r < 1 - 1e-12:
                raise ValueError(
                    "Require nonsingular pair and target in [0, abs(correlation)]"
                )
            gain = np.sqrt((1 + r) * (1 - self.target) / ((1 - r) * (1 + self.target)))
            self.sign_ = -1 if corr < 0 else 1
            self.worst_correlation_ = self.target
            self.active_sources_ = ()
        elif self.mode == "minimax":
            if self.target != 0:
                raise ValueError(
                    "A fixed correlation target is incompatible with minimax mode"
                )
            labels = np.asarray(groups)
            if (
                labels.shape != (len(x),)
                or labels.dtype.kind not in "iufUS"
                or (labels.dtype.kind == "f" and not np.isfinite(labels).all())
            ):
                raise ValueError(
                    "Require a finite number or string source label per row"
                )
            sources = np.unique(labels)
            if self.uncertainty is None:
                factors = np.ones(len(sources))
            else:
                if set(self.uncertainty) != set(sources):
                    raise ValueError(
                        "Specify relative uncertainty for every training source"
                    )
                bounds = np.asarray([self.uncertainty[s] for s in sources], dtype=float)
                if (
                    bounds.shape != (len(sources), 2)
                    or not np.isfinite(bounds).all()
                    or np.any(bounds[:, 0] <= 0)
                    or np.any(bounds[:, 0] > 1)
                    or np.any(bounds[:, 1] < 1)
                ):
                    raise ValueError(
                        "Uncertainty bounds must satisfy 0 < lower <= 1 <= upper"
                    )
                factors = np.sqrt(bounds[:, 1]) / np.sqrt(bounds[:, 0])
                if np.any(factors > 1e12):
                    raise ValueError(
                        "Relative uncertainty too wide for float computation"
                    )
            center, scale, self.sign_ = np.zeros(2), np.ones(2), 1
            # The common 1/sqrt(2) multiplier cancels from the ratios.
            rotated = np.column_stack((xy[:, 0] + xy[:, 1], xy[:, 0] - xy[:, 1]))
            moments = []
            for source in sources:
                rows = rotated[labels == source]
                if len(rows) < 3:
                    raise ValueError("Need at least three observations per source")
                cov = np.cov(rows, rowvar=False)
                eigen = np.linalg.eigvalsh(cov)
                if not np.isfinite(eigen).all() or eigen[0] <= 1e-12 * eigen[1]:
                    raise ValueError("Source covariance is singular or ill-conditioned")
                moments.append(cov.diagonal() / np.sqrt(eigen[0]) / np.sqrt(eigen[1]))
            a, b = np.asarray(moments).T
            gain = _minimax_gain(a, b, factors, self.solver)
            odds = factors * _odds(np.abs(a / gain - b * gain))
            worst = odds.max()
            self.worst_correlation_ = 1 - 2 / (worst**2 + 1)
            self.active_sources_ = tuple(
                sources[np.isclose(odds, worst, rtol=1e-10, atol=1e-12)].tolist()
            )
        else:
            raise ValueError("mode must be target or minimax")
        if not np.isfinite(gain) or not 0 < gain <= self.max_gain:
            raise ValueError("Required gain exceeds permitted budget or is nonfinite")
        self.pair_ = pair.copy()
        self.center_, self.scale_, self.gain_ = center, scale, float(gain)
        return self

    def transform(self, X):
        out = _complete(self, X).copy()
        left, right = ((out[:, self.pair_] - self.center_) / self.scale_).T
        delta = 0.5 * (self.gain_ - 1) * (left - self.sign_ * right)
        out[:, self.pair_[0]] = left + delta
        out[:, self.pair_[1]] = right - self.sign_ * delta
        return out
