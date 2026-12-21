"""Single-column distribution controls with explicit support and error conventions."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np
from scipy.special import ndtr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from tabnetics.core._checks import count, number, real_array, unit_mass


def _column(model, X, fit=False):
    if not fit:
        check_is_fitted(model, "n_features_in_")
    data = validate_data(model, X, dtype=np.float64, reset=fit)
    if data.shape[1] != 1:
        raise ValueError("Require one column per fitted reference")
    return data[:, 0]


class AtomCDF(TransformerMixin, BaseEstimator):
    """Point mass at zero with a separate exponential or lognormal positive tail."""

    def __init__(self, *, tail: str = "exponential"):
        self.tail = tail

    def fit(self, X, y=None, *, sample_weight=None):
        x = _column(self, X, True)
        w = unit_mass(sample_weight, len(x))
        positive = (x > 0) & (w > 0)
        if np.any(x < 0) or not positive.any():
            raise ValueError(
                "Require nonnegative observations and a supported positive tail"
            )
        self.atom_mass_ = float(w[x == 0].sum())
        wt = w[positive] / w[positive].sum()
        if self.tail == "exponential":
            self.scale_ = float(wt @ x[positive])
        elif self.tail == "lognormal":
            z = np.log(x[positive])
            self.location_ = float(wt @ z)
            self.scale_ = float(np.sqrt(wt @ ((z - self.location_) ** 2)))
        else:
            raise ValueError("Unknown positive family")
        if not 0 < self.scale_ < np.inf:
            raise ValueError("Degenerate positive tail")
        return self

    def interval(self, X):
        x = _column(self, X)
        if np.any(x < 0):
            raise ValueError("Values outside nonnegative support")
        p = self.atom_mass_
        positive = x > 0
        lower = np.zeros(len(x))
        tail = x[positive]
        if self.tail == "exponential":
            prob = -np.expm1(-tail / self.scale_)
        else:
            prob = ndtr((np.log(tail) - self.location_) / self.scale_)
        lower[positive] = p + (1 - p) * prob
        return lower, np.where(positive, lower, p)

    def transform(self, X):
        low, high = self.interval(X)
        return (0.5 * (low + high))[:, None]


@dataclass(frozen=True)
class IntervalExcess:
    shared: float
    conservative: float
    midpoint: float


def interval_cdf_excess(
    grid, candidate, reference, lower, upper, *, sample_weight=None
) -> IntervalExcess:
    """Relative threshold Brier losses for interval observations, smaller is better.

    shared maximizes jointly over the admissible event change point for each
    row. conservative allows each threshold its own worst event. Both models
    use the same event at any threshold. Grid thresholds have equal weight.
    """
    t = real_array(grid, "grid")
    a = real_array(candidate, "candidate", shape=t.shape)
    b = real_array(reference, "reference", shape=t.shape)
    lo = real_array(lower, "lower")
    hi = real_array(upper, "upper", shape=lo.shape)
    if (
        np.any(np.diff(t) <= 0)
        or np.any(lo > hi)
        or any(np.any(np.diff(x) < 0) or x[0] < 0 or x[-1] > 1 for x in (a, b))
    ):
        raise ValueError("Require increasing thresholds, ordered bounds and valid CDFs")
    w = unit_mass(sample_weight, len(lo))
    loss0 = (a - b) * (a + b)
    loss1 = (a - b) * (a + b - 2)
    scores = np.r_[0, np.cumsum(loss0)] + np.r_[np.cumsum(loss1[::-1])[::-1], 0]
    starts, ends = np.searchsorted(t, lo), np.searchsorted(t, hi)
    worst = np.array(
        [scores[i : j + 1].max() for i, j in zip(starts, ends, strict=True)]
    )
    point = np.searchsorted(t, 0.5 * lo + 0.5 * hi)
    adverse = np.zeros(len(lo))
    for threshold, zero, one in zip(t, loss0, loss1, strict=True):
        adverse += np.where(
            hi <= threshold, one, np.where(lo > threshold, zero, max(zero, one))
        )
    return IntervalExcess(
        *(float(w @ z / len(t)) for z in (worst, adverse, scores[point]))
    )


class SlopeQuantiles(TransformerMixin, BaseEstimator):
    """Blend empirical quantiles with a uniform grid on the training range.

    Inputs are declared continuous. Values beyond fitted endpoints saturate.
    """

    def __init__(
        self, *, continuous: bool = False, knots: int = 17, fraction: float = 0.1
    ):
        self.continuous = continuous
        self.knots = knots
        self.fraction = fraction

    def fit(self, X, y=None):
        x = _column(self, X, True)
        if self.continuous is not True:
            raise ValueError("Require declared continuous support")
        n = count(self.knots, "knots", 2)
        f = number(self.fraction, "fraction", np.finfo(float).eps, 1.0)
        self.probabilities_ = np.linspace(0, 1, n)
        empirical = np.quantile(x, self.probabilities_)
        reference = np.linspace(x.min(), x.max(), n)
        self.quantiles_ = (1 - f) * empirical + f * reference
        self.min_increment_ = float(f * (x.max() - x.min()) / (n - 1))
        if not np.all(np.diff(self.quantiles_) > 0):
            raise ValueError("No resolvable positive quantile increment")
        return self

    def transform(self, X):
        return np.interp(_column(self, X), self.quantiles_, self.probabilities_)[
            :, None
        ]

    def inverse_transform(self, X):
        check_is_fitted(self, "quantiles_")
        p = real_array(X, "probabilities", 2)
        if p.shape[1] != 1 or p.min() < 0 or p.max() > 1:
            raise ValueError("Require one probability column")
        return np.interp(p, self.probabilities_, self.quantiles_)


def _atoms(x, weights):
    w = unit_mass(weights, len(x))
    support, index = np.unique(x, return_inverse=True)
    masses = np.bincount(index, weights=w)
    return support[masses > 0], masses[masses > 0]


class JumpCDF(TransformerMixin, BaseEstimator):
    """Empirical probability intervals with an integrated quadratic loss."""

    def fit(self, X, y=None, *, sample_weight=None):
        x = _column(self, X, True)
        self.support_, mass = _atoms(x, sample_weight)
        self.cumulative_ = np.r_[0, np.cumsum(mass)]
        self.cumulative_ /= self.cumulative_[-1]
        return self

    def interval(self, X):
        x = _column(self, X)
        return tuple(
            self.cumulative_[np.searchsorted(self.support_, x, side=side)]
            for side in ("left", "right")
        )

    def transform(self, X):
        lbound, ubound = self.interval(X)
        return (0.5 * (lbound + ubound))[:, None]

    def integrated_square(self, X, targets):
        low, high = self.interval(X)
        y = real_array(targets, "targets", shape=low.shape)
        return (0.5 * (low + high) - y) ** 2 + (high - low) ** 2 / 12


class MomentBinner(TransformerMixin, BaseEstimator):
    """Merge neighboring levels within a cumulative weighted MSE budget.

    A protected threshold separates values below it from values at or above
    it. Values in threshold regions without training support pass through.
    """

    def __init__(self, budget: float, *, thresholds: tuple[float, ...] = ()):
        self.budget = budget
        self.thresholds = thresholds

    def fit(self, X, y=None, *, sample_weight=None):
        x = _column(self, X, True)
        budget = number(self.budget, "budget", 0.0)
        cut = np.asarray(self.thresholds, dtype=float)
        if cut.ndim != 1 or not np.isfinite(cut).all() or np.any(np.diff(cut) <= 0):
            raise ValueError("Require ordered finite thresholds")
        values, mass = _atoms(x, sample_weight)
        original = values.copy()
        region = np.searchsorted(cut, values, side="right")
        n = len(values)
        prev = np.arange(n) - 1
        following = np.arange(n) + 1
        version = np.zeros(n, dtype=int)
        heap = []

        def offer(i):
            if i < 0:
                return
            j = following[i]
            if j < n and region[i] == region[j]:
                loss = (
                    mass[i]
                    * mass[j]
                    / (mass[i] + mass[j])
                    * (values[i] - values[j]) ** 2
                )
                heappush(heap, (loss, i, j, version[i], version[j]))

        for i in range(n):
            offer(i)
        loss = 0.0
        while heap:
            delta, i, j, vi, vj = heappop(heap)
            if version[i] != vi or version[j] != vj:
                continue
            if loss + delta > budget:
                break
            loss += delta
            total = mass[i] + mass[j]
            values[i] = (mass[i] * values[i] + mass[j] * values[j]) / total
            mass[i] = total
            mass[j] = 0.0
            version[i] += 1
            version[j] += 1
            following[i] = following[j]
            if following[i] < n:
                prev[following[i]] = i
            offer(prev[i])
            offer(i)
        keep = np.flatnonzero(mass > 0)
        self.centers_, self.mass_ = values[keep], mass[keep]
        self.thresholds_ = cut.copy()
        self.cost_ = float(loss)
        # Keep each training cluster intact, including uneven masses.
        self.starts_ = original[keep]
        return self

    def transform(self, X):
        x = _column(self, X)
        k = np.searchsorted(self.starts_, x, side="right") - 1
        centers = self.centers_[np.maximum(k, 0)]
        target = np.searchsorted(self.thresholds_, x, side="right")
        observed = np.searchsorted(self.thresholds_, centers, side="right")
        # A query may enter a new region before its first training point.
        next_center = self.centers_[np.minimum(k + 1, len(self.centers_) - 1)]
        other = np.searchsorted(self.thresholds_, next_center, side="right")
        mapped = np.where(
            observed == target, centers, np.where(other == target, next_center, x)
        )
        return mapped[:, None]
