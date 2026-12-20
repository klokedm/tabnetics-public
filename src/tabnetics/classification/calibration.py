"""Calibration maps for a frozen predictor and isolated calibration observations.

All inputs use probabilities and explicit class positions. Fit with calibration
labels only. A downstream fitted risk rule needs its own independent sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from tabnetics.core._checks import (
    class_codes,
    count,
    number,
    probabilities,
    real_array,
    unit_mass,
)


def _positive_probability(values):
    p = real_array(values, "positive-class probabilities")
    if p.min() < 0 or p.max() > 1:
        raise ValueError("Expected binary probabilities in [0, 1]")
    return p


@dataclass(frozen=True)
class QuadraticCalibration:
    """A monotone one-parameter adjustment preserving probabilities zero and one."""

    coefficient: float

    def __post_init__(self):
        if abs(number(self.coefficient, "coefficient")) >= 1:
            raise ValueError("Absolute coefficient must be below one")

    @classmethod
    def fit(cls, p, y, *, limit: float, sample_weight=None):
        p = _positive_probability(p)
        y = class_codes(y, (len(p), 2))
        w = unit_mass(sample_weight, len(y))
        c = number(limit, "limit", 0, 1)
        if c >= 1:
            raise ValueError("Require strictly positive minimum slope")
        basis = p * (1 - p)
        denom = w @ basis**2
        t = (w @ (basis * (y - p))) / denom if denom else 0.0
        return cls(float(np.clip(t, -c, c)))

    def transform(self, p):
        p = _positive_probability(p)
        return p + self.coefficient * p * (1 - p)


@dataclass(frozen=True)
class PriorOdds:
    """An externally specified multiplier range under a prior-shift assumption."""

    low: float
    high: float

    def __post_init__(self):
        lo = number(self.low, "low", 0)
        if lo <= 0:
            raise ValueError("Prior odds must be strictly positive")
        number(self.high, "high", lo)

    def interval(self, p):
        z = logit(_positive_probability(p))
        return expit(z + np.log(self.low)), expit(z + np.log(self.high))

    def point(self, p, *, multiplier: float, max_width: float):
        """Return NaN on unresolved rows, alongside the explicit eligibility mask."""
        lower, upper = self.interval(p)
        eligible = upper - lower <= number(max_width, "max_width", 0, 1)
        k = number(multiplier, "multiplier", self.low, self.high)
        values = expit(logit(_positive_probability(p)) + np.log(k))
        return np.where(eligible, values, np.nan), eligible


@dataclass(frozen=True)
class ConfusionTransport:
    """Column-stochastic true-given-predicted map for a fixed class order."""

    matrix: tuple[tuple[float, ...], ...]

    @classmethod
    def fit(cls, p, y, *, edges, shrinkage: float, sample_weight=None):
        """Use allowed (predicted, true) index pairs. Keep all other mass in place."""
        p = probabilities(p)
        y = class_codes(y, p.shape)
        weight = unit_mass(sample_weight, len(y))
        n = p.shape[1]
        alpha = number(shrinkage, "shrinkage", 0, 1)
        graph = np.eye(n, dtype=bool)
        for src, dst in edges:
            graph[
                count(dst, "true class", high=n - 1),
                count(src, "predicted class", high=n - 1),
            ] = True
        pred = p.argmax(axis=1)
        matrix = np.zeros((n, n))
        np.add.at(matrix, (np.where(graph[y, pred], y, pred), pred), weight)
        total = matrix.sum(axis=0)
        supported = total > 0
        matrix[:, supported] /= total[supported]
        matrix[:, ~supported] = np.eye(n)[:, ~supported]
        transform = alpha * np.eye(n) + (1 - alpha) * matrix
        return cls(tuple(map(tuple, transform.tolist())))

    def transform(self, p):
        p = probabilities(p)
        matrix = real_array(self.matrix, "class transport", 2, shape=(p.shape[1],) * 2)
        return p @ probabilities(matrix.T)


@dataclass(frozen=True)
class ContextCorrection:
    """Learn opposite residual corrections for one fixed binary context and bin."""

    lower: float
    upper: float
    offsets: tuple[float, float]
    shrinkage: float
    calibration_mass: float

    @classmethod
    def fit(cls, p, y, context, *, lower: float, upper: float, sample_weight=None):
        """Restrict the correction to the specified closed bin and stay in [0, 1]."""
        p = _positive_probability(p)
        lo = number(lower, "lower", 0, 1)
        hi = number(upper, "upper", lo, 1)
        y = class_codes(y, (len(p), 2))
        group = class_codes(context, (len(p), 2))
        w = unit_mass(sample_weight, len(p))
        use = (p >= lo) & (p <= hi)
        masses = np.bincount(group[use], weights=w[use], minlength=2)
        if min(masses) <= 0:
            raise ValueError("Both contexts must be represented in the requested bin")
        means = (
            np.bincount(group[use], weights=(w * (y - p))[use], minlength=2) / masses
        )
        share = float(masses[0] / masses.sum())
        offsets = (means[0] - means[1]) * np.array([1 - share, -share])
        factor = min(
            [1.0] + [(1 - hi) / d if d > 0 else lo / -d for d in offsets if d != 0]
        )
        return cls(lo, hi, tuple((offsets * factor).tolist()), float(factor), share)

    def transform(self, p, context):
        p = _positive_probability(p)
        group = class_codes(context, (len(p), 2))
        use = (p >= self.lower) & (p <= self.upper)
        return np.clip(p + np.where(use, np.array(self.offsets)[group], 0.0), 0, 1)


@dataclass(frozen=True)
class BinCalibration:
    """Robust Brier-optimal constants in fixed bins with a label error budget."""

    cuts: tuple[float, ...]
    rates: tuple[float, ...]
    intervals: tuple[tuple[float, float], ...]

    @classmethod
    def fit(cls, p, y, *, cuts=(), max_flips: int):
        """An exact cut belongs to the higher bin. No empty bin can be fitted."""
        p = _positive_probability(p)
        y = class_codes(y, (len(p), 2))
        if np.ma.isMaskedArray(cuts) or np.ndim(cuts) != 1:
            raise ValueError("Expected ordered, finite cuts")
        cuts = tuple(number(c, "cut", 0, 1) for c in cuts)
        if np.any(np.diff((0.0, *cuts, 1.0)) <= 0):
            raise ValueError("Expected strictly increasing interior cuts")
        b = count(max_flips, "max_flips")
        idx = np.searchsorted(cuts, p, side="right")
        n = np.bincount(idx, minlength=len(cuts) + 1)
        if n.min() == 0:
            raise ValueError("Empty calibration bin")
        k = np.bincount(idx[y == 1], minlength=len(n))
        b = min(b, len(y))
        lo, hi = np.maximum(0, k - b) / n, np.minimum(n, k + b) / n
        rate = np.clip(0.5, lo, hi)
        return cls(cuts, tuple(rate.tolist()), tuple(zip(lo.tolist(), hi.tolist())))

    def transform(self, p):
        return np.array(self.rates)[
            np.searchsorted(self.cuts, _positive_probability(p), side="right")
        ]
