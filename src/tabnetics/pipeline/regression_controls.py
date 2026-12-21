"""Opt-in controls for numeric outcomes and protected training residuals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.utils.validation import check_is_fitted

from tabnetics.core._checks import count, number, real_array, unit_mass
from tabnetics.datasets.schema import DatasetSchema

from .tasks import TaskError, _matrix, metric_weights, task_context, weights_for


@dataclass(frozen=True)
class QuantileRepair:
    predictions: np.ndarray
    charge_by_gap: np.ndarray
    swaps: np.ndarray

    @property
    def charge(self) -> np.ndarray:
        """Mean pinball reduction per row, divided by the number of levels."""
        return self.charge_by_gap.sum(axis=1) / self.predictions.shape[1]

    def admit(self, *, max_charge: float, sample_weight=None) -> bool:
        """Apply a declared charge limit to isolated inner predictions."""
        limit = number(max_charge, "max_charge", 0)
        return bool(unit_mass(sample_weight, len(self.charge)) @ self.charge <= limit)


def swap_loss(predictions, levels) -> QuantileRepair:
    """Rearrange one outcome's quantiles and charge every adjacent inversion."""
    values = real_array(predictions, "quantile predictions", 2).copy()
    n, k = values.shape
    levels = real_array(levels, "levels", shape=(k,))
    gaps = np.diff(levels)
    if k < 2 or levels[0] <= 0 or levels[-1] >= 1 or np.any(gaps <= 0):
        raise TaskError("need_increasing_interior_quantile_levels")
    charge = np.zeros((n, k - 1))
    swaps = np.zeros(n, dtype=int)
    for end in range(1, k):
        for j in range(end - 1, -1, -1):
            rows = values[:, j] > values[:, j + 1]
            if not rows.any():
                break
            lo, hi = values[rows, j], values[rows, j + 1]
            charge[rows, j] += gaps[j] * (lo - hi)
            values[rows, j], values[rows, j + 1] = hi, lo
            swaps[rows] += 1
    if not np.isfinite(charge.sum(axis=1)).all():
        raise TaskError("unrepresentable_charge")
    return QuantileRepair(values, charge, swaps)


def _median(x, w):
    order = np.argsort(x, kind="stable")
    total = np.cumsum(w[order])
    return x[order[np.searchsorted(total, 0.5 * total[-1])]]


def _location_scale(x, w):
    observed = ~np.isnan(x)
    if not observed.any():
        raise TaskError("no_observed_training_values")
    x, w = x[observed], w[observed]
    center = _median(x, w)
    return center, 1.4826 * _median(np.abs(x - center), w) or 1.0


def _gate(x):
    # Evaluate on the smaller of |x| and its reciprocal, preserving the sign.
    small = np.divide(1, x, out=x.copy(), where=np.abs(x) > 1)
    return small / (1 + small**2)


class LeverageRegressor(RegressorMixin, BaseEstimator):
    """Weighted robust standardization, ridge start and a capped correction.

    The coordinate bound applies only to the 'both' update before step size.
    Other modes are ablations. The intercept is a separate weighted median.
    """

    def __init__(
        self,
        *,
        damping: Literal["both", "feature", "residual", "row_norm"] = "both",
        alpha: float = 0.01,
        step: float = 0.5,
        passes: int = 20,
    ):
        self.damping = damping
        self.alpha = alpha
        self.step = step
        self.passes = passes

    def fit(self, X, y, sample_weight=None):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        if self.damping not in ("both", "feature", "residual", "row_norm"):
            raise TaskError("unsupported_damping")
        alpha = number(self.alpha, "alpha", 0)
        step = number(self.step, "step", 0)
        passes = count(self.passes, "passes", low=0)
        context = task_context(X, y, None, sample_weight)
        w = unit_mass(weights_for(context), len(y))
        keep = w > 0
        if keep.sum() < 2:
            raise TaskError("need_two_positive_weight_rows")
        schema = DatasetSchema.from_input(X)
        raw = _matrix(X, schema)[keep]
        target = real_array(y, "target")[keep]
        w = w[keep]
        center, scale = np.array([_location_scale(col, w) for col in raw.T]).T
        location, spread = _location_scale(target, w)
        z = (np.where(np.isnan(raw), center, raw) - center) / scale
        target = (target - location) / spread
        coef = Ridge(alpha=alpha).fit(z, target, sample_weight=w).coef_
        intercept = _median(target - z @ coef, w)
        if self.damping == "row_norm":
            design = z / (1 + (z**2).sum(axis=1, keepdims=True))
        elif self.damping == "residual":
            design = z
        else:
            design = _gate(z)
        largest = 0.0
        for _ in range(passes):
            residual = target - intercept - z @ coef
            if self.damping in ("both", "residual"):
                residual = _gate(residual)
            delta = design.T @ (w * residual)
            largest = max(largest, float(np.max(np.abs(delta))))
            coef += step * delta
            intercept = _median(target - z @ coef, w)
        beta = coef * spread / scale
        bias = location + spread * intercept - center @ beta
        if not np.isfinite(np.r_[center, scale, beta, bias, largest]).all():
            raise TaskError("nonfinite_leverage_fit")
        self.schema_ = schema
        self.center_ = center
        self.n_features_in_ = len(center)
        self.intercept_ = bias
        self.largest_update_ = largest
        self.coef_ = beta
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        raw = _matrix(X, self.schema_)
        pred = np.where(np.isnan(raw), self.center_, raw) @ self.coef_ + self.intercept_
        if not np.isfinite(pred).all():
            raise TaskError("nonfinite_prediction")
        return pred

    def to_safe_bundle(self):
        raise TaskError("leverage_bundle_unsupported")


@dataclass(frozen=True)
class RiskCorrection:
    shift: float
    centers: np.ndarray
    floors: np.ndarray
    masses: np.ndarray


def risk_floor(residuals, sources, *, sample_weight=None) -> RiskCorrection:
    """Minimize the worst squared risk for two sources on protected residuals.

    Residuals are observed minus predicted. The returned statistics are
    ordered by increasing source mean, independently of the source labels.
    """
    r = real_array(residuals, "residuals")
    w = unit_mass(metric_weights(residuals, sample_weight, sources), len(r))
    s = np.asarray(sources, dtype=object)
    if (
        np.ma.isMaskedArray(sources)
        or s.shape != r.shape
        or not (
            all(isinstance(v, str) and v.strip() for v in s)
            or all(
                type(v) in (int, float) or isinstance(v, (np.integer, np.floating))
                for v in s
            )
            and all(np.isfinite(v) for v in s)
        )
    ):
        raise TaskError("need_complete_source_labels")
    keep = w > 0
    labels, idx = np.unique(s[keep], return_inverse=True)
    if labels.size != 2:
        raise TaskError("need_exactly_two_sources")
    w, r = w[keep], r[keep]
    masses = np.bincount(idx, weights=w)
    centers = np.bincount(idx, weights=w * r) / masses
    floors = np.bincount(idx, weights=w * (r - centers[idx]) ** 2) / masses
    if not np.isfinite(np.r_[centers, floors]).all():
        raise TaskError("unrepresentable_source_risk")
    order = np.argsort(centers)
    u, v = centers[order]
    a, b = floors[order]
    shift = u if u == v else np.clip(0.5 * u + 0.5 * v + 0.5 * (b - a) / (v - u), u, v)
    return RiskCorrection(float(shift), centers[order], floors[order], masses[order])


@dataclass(frozen=True)
class TailTable:
    """Linear interpolation between training knots with two finite tail budgets."""

    knots: np.ndarray
    values: np.ndarray
    slopes: np.ndarray
    allowances: np.ndarray

    @classmethod
    def fit(
        cls,
        x,
        y,
        *,
        allowances: tuple[float, float],
        slope_cap: float,
        sample_weight=None,
    ) -> TailTable:
        """Fit weighted means at supplied ordered values. Repeats share one knot."""
        w = unit_mass(metric_weights(y, sample_weight, x), len(y))
        keep = w > 0
        points = real_array(x, "ordered feature", shape=w.shape)[keep]
        target = real_array(y, "target")[keep]
        cap = number(slope_cap, "slope_cap", 0)
        limits = real_array(allowances, "allowances", shape=(2,)).copy()
        knots, idx = np.unique(points, return_inverse=True)
        if len(knots) < 2 or np.any(limits <= 0):
            raise TaskError("need_two_knots_and_positive_allowances")
        mass = np.bincount(idx, weights=w[keep])
        values = np.bincount(idx, weights=w[keep] * target) / mass
        secants = np.diff(values) / np.diff(knots)
        slopes = np.clip([-secants[0], secants[-1]], -cap, cap)
        if not np.isfinite(np.r_[values, slopes, slopes * limits]).all():
            raise TaskError("unrepresentable_tail")
        return cls(knots, values, slopes, limits)

    def predict(self, x):
        x = real_array(x, "ordered feature")
        out = np.interp(x, self.knots, self.values)
        for side, distance in enumerate((self.knots[0] - x, x - self.knots[-1])):
            active = distance > 0
            d, a = distance[active], self.allowances[side]
            effective = np.minimum(a, d) / (1 + np.minimum(a, d) / np.maximum(a, d))
            out[active] += self.slopes[side] * effective
        if not np.isfinite(out).all():
            raise TaskError("nonfinite_prediction")
        return out

    def to_safe_bundle(self):
        raise TaskError("tail_bundle_unsupported")


@dataclass(frozen=True)
class LeafCorrections:
    cuts: np.ndarray
    masses: np.ndarray
    means: np.ndarray
    corrections: np.ndarray

    def predict(self, x):
        leaves = np.searchsorted(
            self.cuts, real_array(x, "ordered feature"), side="right"
        )
        if np.any(self.masses[leaves] == 0):
            raise TaskError("unsupported_empty_leaf")
        return self.corrections[leaves]

    def to_safe_bundle(self):
        raise TaskError("leaf_correction_bundle_unsupported")


def leaf_mass(
    x, residuals, *, cuts_by_fold, strength: float, sample_weight=None
) -> LeafCorrections:
    """Pool adjacent disjoint leaf pairs in a fixed ordered partition.

    Supply out-of-fold residuals and the actual cut vector for each fold.
    The same ordered feature must define every partition. An empty leaf
    makes its pair ineligible, leaving the other correction unchanged.
    """
    cuts = real_array(cuts_by_fold, "cut vectors", 2)
    if len(cuts) < 2 or np.any(np.diff(cuts[0]) <= 0) or not np.all(cuts == cuts[0]):
        raise TaskError("need_identical_ordered_partitions")
    cuts = cuts[0].copy()
    level = number(strength, "strength", 0)
    r = real_array(residuals, "residuals")
    x_values = real_array(x, "ordered feature", shape=r.shape)
    w = metric_weights(residuals, sample_weight, x)
    leaves = np.searchsorted(cuts, x_values, side="right")
    n = len(cuts) + 1
    mass = np.bincount(leaves, weights=w, minlength=n)
    total = np.bincount(leaves, weights=w * r, minlength=n)
    means = np.divide(total, mass, out=np.zeros(n), where=mass > 0)
    corrections = means.copy()
    for i in range(0, n - 1, 2):
        m, k = mass[i : i + 2]
        if min(m, k) == 0 or level == 0:
            continue
        # The harmonic mass form stays finite even for a very large penalty.
        h = min(m, k) / (1 + min(m, k) / max(m, k))
        ratio = 1 / (1 + h / level) if level >= h else level / (level + h)
        change = (means[i] - means[i + 1]) * ratio
        corrections[i] -= (h / m) * change
        corrections[i + 1] += (h / k) * change
    if not np.isfinite(np.r_[mass, means, corrections]).all():
        raise TaskError("unrepresentable_leaf_correction")
    return LeafCorrections(cuts, mass, means, corrections)
