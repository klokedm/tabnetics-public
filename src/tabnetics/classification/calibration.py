"""Calibration maps on held-out or cross-fitted predictions.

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


@dataclass(frozen=True)
class BrierShrinkage:
    """Mix each probability vector with the uniform distribution at one fixed weight."""

    n_classes: int
    weight: float

    def __post_init__(self):
        k = count(self.n_classes, "n_classes", 2)
        weight = number(self.weight, "weight", 0, 1)
        if weight >= 1:
            raise ValueError("The uniform weight must be less than one")
        object.__setattr__(self, "n_classes", k)
        object.__setattr__(self, "weight", weight)

    def transform(self, p):
        """Preserve the winning class, including the first maximum in an exact tie."""
        p = probabilities(p)
        if p.shape[1] != self.n_classes:
            raise ValueError("Expected the same number of probability columns")
        if self.weight == 0:
            return p.copy()
        q = (1 - self.weight) * p + self.weight / self.n_classes
        # Rounding can collapse a narrow lead into a tie. Use the original
        # probabilities on such rows rather than changing the decision.
        changed = p.argmax(axis=1) != q.argmax(axis=1)
        q[changed] = p[changed]
        return q


def _unit_codes(units, size):
    if units is None:
        return np.arange(size)
    if np.ma.isMaskedArray(units) or np.asarray(units, dtype=object).shape != (size,):
        raise ValueError("Expected one unit per calibration row")
    keys, codes = {}, np.empty(size, dtype=int)
    for i, unit in enumerate(units):
        key = unit.item() if isinstance(unit, np.generic) else unit
        if type(key) not in (str, int, float, bool) or (
            type(key) is float and not np.isfinite(key)
        ):
            raise ValueError("Expected nonmissing scalar calibration units")
        # Avoid coercing string, boolean and numeric IDs to a common dtype.
        codes[i] = keys.setdefault((type(key), key), len(keys))
    return codes


def _calibration_blocks(method, fold_ids, group):
    """Map each unit to its assessment fold, or to an individual omission."""
    if method != "guarded":
        if fold_ids is not None:
            raise ValueError("fold_ids are only used by the guarded method")
        return np.arange(group.max() + 1) if method == "conservative" else None
    if fold_ids is None:
        raise ValueError("The guarded method requires fold_ids")
    folds = _unit_codes(fold_ids, len(group))
    if folds.max() == 0:
        raise ValueError("Expected at least two assessment folds")
    _, first = np.unique(group, return_index=True)
    blocks = folds[first]
    if not np.array_equal(blocks[group], folds):
        raise ValueError("A calibration unit crosses assessment folds")
    return blocks


def fit_brier_shrinkage(
    p, y, *, units=None, max_weight=0.5, method="conservative", fold_ids=None
):
    """Fit on isolated calibration probabilities and integer class positions.

    Give each independent unit equal mass and average rows within a unit.
    The conservative method takes the smallest optimal uniform weight
    across the pool and every single-unit deletion. The pooled method
    uses the whole pool once. The guarded method requires assessment
    fold_ids, discounts uncertain gains and checks every fold omission.
    Its dispersion penalty is a heuristic because folds share training data.
    All methods require two units per class, cap the weight at max_weight
    and report the minimum gain over the checks made.
    No calibration observations are retained.
    """
    if type(method) is not str or method not in ("conservative", "pooled", "guarded"):
        raise ValueError("Expected method='conservative', 'pooled' or 'guarded'")
    index = None
    for data in (p, y, units, fold_ids):
        ids = getattr(data, "index", None)
        if ids is None or callable(ids):
            continue
        if ids.nlevels != 1 or not ids.is_unique or ids.hasnans:
            raise ValueError("Expected distinct nonmissing calibration row IDs")
        if index is not None and (ids.dtype != index.dtype or not index.equals(ids)):
            raise ValueError("Mismatched calibration row order")
        index = ids
    p = probabilities(p)
    codes = class_codes(y, p.shape)
    cap = number(max_weight, "max_weight", 0, 1)
    if cap >= 1:
        raise ValueError("max_weight must be less than one")
    group = _unit_codes(units, len(p))
    blocks = _calibration_blocks(method, fold_ids, group)
    counts = np.bincount(group)
    size, k = len(counts), p.shape[1]
    sizes = (
        np.array([size]) if blocks is None else np.r_[size, size - np.bincount(blocks)]
    )
    cells = np.unique(group * k + codes)
    support = np.bincount(cells % k, minlength=k)

    def by_unit(values):
        return np.bincount(group, weights=values) / counts

    def totals(across):
        total = across.sum()
        if blocks is None:
            return np.array([total])
        return np.r_[total, total - np.bincount(blocks, weights=across)]

    # Loss at weight w minus loss at zero is a*w**2 - 2*b*w.
    direction = p - 1 / k
    residual = p.copy()
    residual[np.arange(len(p)), codes] -= 1
    a = totals(by_unit(np.square(direction).sum(axis=1)))
    contributions = by_unit((residual * direction).sum(axis=1))
    b = totals(contributions)
    extra = {}
    if method == "guarded":
        # Penalize only the pooled direction. Each fold omission imposes
        # a separate upper limit on the weight, with equal mass per unit.
        penalty = float(contributions.std(ddof=1) / np.sqrt(size))
        extra = {
            "assessment_folds": len(sizes) - 1,
            "mean_direction": float(b[0] / size),
            "direction_penalty": penalty,
        }
        b[0] -= size * penalty
    weight = 0.0
    minimum_gain = 0.0
    reason = None
    if cap == 0:
        reason = "zero_cap"
    elif support.min() < 2:
        reason = "insufficient_class_units"
    elif a.min() <= 1e-14:
        reason = "no_probability_contrast"
    elif method == "guarded" and b[0] <= 0:
        reason = "weak_direction"
    elif method == "guarded" and b[1:].min() <= 0:
        reason = "fold_disagreement"
    elif b.min() <= 0:
        reason = "no_stable_gain"
    else:
        weight = min(cap, float(np.min(b / a)))
        # Check the realized effect too, including the floating-point tie rule.
        q = BrierShrinkage(k, weight).transform(p)
        adjusted = q.copy()
        adjusted[np.arange(len(p)), codes] -= 1
        realized = ((residual - adjusted) * (residual + adjusted)).sum(axis=1)
        gains = totals(by_unit(realized)) / sizes
        minimum_gain = float(gains.min())
        if minimum_gain <= 1e-12:
            reason = "no_stable_gain"
            weight = minimum_gain = 0.0
    if method == "pooled" and reason == "no_stable_gain":
        reason = "no_pooled_gain"
    return BrierShrinkage(k, weight), {
        **extra,
        "units": size,
        "units_per_class": support.tolist(),
        "max_weight": cap,
        "weight": weight,
        "minimum_brier_gain": minimum_gain,
        "reason": reason,
    }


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
