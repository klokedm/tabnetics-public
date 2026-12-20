"""Training-fold numeric imputers. NaN denotes an unknown value."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold, KFold
from sklearn.utils.validation import check_is_fitted, validate_data

from ._imputation_reserve import DonorCap, _floating_reserve, reserve_bounds


def _matrix(model, X, *, fit=False):
    if not fit:
        check_is_fitted(model, "n_features_in_")
    return validate_data(
        model,
        X,
        reset=fit,
        dtype=np.float64,
        ensure_all_finite="allow-nan",
        copy=not fit,
    )


def _columns(x, target, context):
    columns = np.asarray((target, *context))
    if (
        len(columns) < 2
        or columns.dtype.kind not in "iu"
        or np.any(columns < 0)
        or np.any(columns >= x.shape[1])
        or len(np.unique(columns)) != len(columns)
    ):
        raise ValueError("Require distinct valid target and context column indices")
    return columns[1:]


def _mean(x):
    if np.isnan(x).all(axis=0).any():
        raise ValueError("Entirely missing training column has no fitted center")
    return np.nanmean(x, axis=0)


class TotalImputer(TransformerMixin, BaseEstimator):
    """Complete a pair under a known sum, reliability weights and box bounds.

    The total must already exclude any other observed components. Supplying
    known_at_prediction=True declares the total is available at serving time.
    """

    def __init__(
        self,
        pair: tuple[int, int],
        total: int,
        *,
        known_at_prediction: bool = False,
        reliability: tuple[float, float] = (1.0, 1.0),
        bounds: tuple[tuple[float, float], tuple[float, float]] = (
            (-np.inf, np.inf),
            (-np.inf, np.inf),
        ),
    ):
        self.pair = pair
        self.total = total
        self.known_at_prediction = known_at_prediction
        self.reliability = reliability
        self.bounds = bounds

    def fit(self, X, y=None):
        x = _matrix(self, X, fit=True)
        if self.known_at_prediction is not True:
            raise ValueError("Require a declared prediction-time total")
        if len(self.pair) != 2:
            raise ValueError("Require exactly two components")
        columns = _columns(x, self.total, self.pair)
        w = np.asarray(self.reliability, dtype=float)
        limits = np.asarray(self.bounds, dtype=float)
        if w.shape != (2,) or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("Require two positive finite reliability weights")
        if (
            limits.shape != (2, 2)
            or not np.all(limits[:, 0] <= limits[:, 1])
            or np.any(np.isposinf(limits[:, 0]))
            or np.any(np.isneginf(limits[:, 1]))
        ):
            raise ValueError("Require two ordered intervals")
        self.priors_ = _mean(x[:, columns])
        self.transform(x)
        return self

    def transform(self, X):
        x = _matrix(self, X)
        a, b = self.pair
        s = x[:, self.total]
        (lo, hi), (low, high) = self.bounds
        left, right = np.maximum(lo, s - high), np.minimum(hi, s - low)
        first, second = x[:, a], x[:, b]
        if np.isnan(s).any() or np.any(left > right):
            raise ValueError("Missing or infeasible total or component bounds")
        p, q = self.reliability
        prior = (p * self.priors_[0] + q * (s - self.priors_[1])) / (p + q)
        fill = np.where(np.isnan(second), np.clip(prior, left, right), s - second)
        first[:] = np.where(np.isnan(first), fill, first)
        second[:] = np.where(np.isnan(second), s - first, second)
        if not np.allclose(first + second, s, atol=1e-12, rtol=1e-12) or np.any(
            (first < lo) | (first > hi) | (second < low) | (second > high)
        ):
            raise ValueError("Observed components conflict with total or bounds")
        return x


class IntervalImputer(TransformerMixin, BaseEstimator):
    """Intersect declared Lipschitz envelopes using Euclidean context distances.

    Unknown contexts and inconsistent bounds abstain by leaving the target NaN.
    Use transform_with_width to obtain half-widths for supported fills.
    """

    def __init__(
        self,
        target: int,
        context: tuple[int, ...],
        *,
        lipschitz: float,
        error: float = 0.0,
        bounds: tuple[float, float] = (-np.inf, np.inf),
    ):
        self.target = target
        self.context = context
        self.lipschitz = lipschitz
        self.error = error
        self.bounds = bounds

    def fit(self, X, y=None):
        x = _matrix(self, X, fit=True)
        columns = _columns(x, self.target, self.context)
        if (
            not np.isfinite([self.lipschitz, self.error]).all()
            or min(self.lipschitz, self.error) < 0
            or not self.bounds[0] <= self.bounds[1]
        ):
            raise ValueError(
                "Require nonnegative finite envelope parameters and ordered bounds"
            )
        keep = ~np.isnan(x[:, columns]).any(axis=1) & ~np.isnan(x[:, self.target])
        if not keep.any():
            raise ValueError("No complete donors in the training fold")
        self.contexts_ = x[keep][:, columns]
        self.targets_ = x[keep, self.target]
        return self

    def transform_with_width(self, X):
        x = _matrix(self, X)
        widths = np.full(len(x), np.nan)
        for i in np.flatnonzero(np.isnan(x[:, self.target])):
            context = x[i, list(self.context)]
            if np.isnan(context).any():
                continue
            distance = np.hypot.reduce(self.contexts_ - context, axis=1)
            margin = self.error + self.lipschitz * distance
            lower = max(self.bounds[0], np.max(self.targets_ - margin))
            upper = min(self.bounds[1], np.min(self.targets_ + margin))
            if np.isfinite([lower, upper]).all() and lower <= upper:
                x[i, self.target] = 0.5 * lower + 0.5 * upper
                widths[i] = 0.5 * upper - 0.5 * lower
        return x, widths

    def transform(self, X):
        return self.transform_with_width(X)[0]


class ContractiveImputer(TransformerMixin, BaseEstimator):
    """Clipped sparse ridge iteration in observed-standardized coordinates.

    Each feature uses the next neighbors columns in cyclic input order.
    Row-sum contraction bounds distance to equilibrium in exact arithmetic.
    It does not bound reconstruction error or floating-point rounding error.
    The default solver requires convergence. With solver="single_step", take
    one simultaneous update from the fitted means regardless of tolerance.
    """

    def __init__(
        self,
        *,
        neighbors: int = 8,
        ridge: float = 1.0,
        contraction: float = 0.8,
        tol: float = 1e-6,
        max_iter: int = 256,
        solver: Literal["fixed_point", "single_step"] = "fixed_point",
    ):
        self.neighbors = neighbors
        self.ridge = ridge
        self.contraction = contraction
        self.tol = tol
        self.max_iter = max_iter
        self.solver = solver

    def fit(self, X, y=None):
        x = _matrix(self, X, fit=True)
        if self.solver not in ("fixed_point", "single_step"):
            raise ValueError("solver must be 'fixed_point' or 'single_step'")
        if (
            not 0 <= self.contraction < 1
            or not np.isfinite([self.ridge, self.tol]).all()
            or self.ridge <= 0
            or self.tol <= 0
            or not isinstance(self.neighbors, int)
            or self.neighbors < 1
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError(
                "Require 0 <= contraction < 1 and positive fit/iteration parameters"
            )
        self.center_ = _mean(x)
        sigma = np.nanstd(x, axis=0)
        self.scale_ = np.where(sigma > 0, sigma, 1.0)
        z = (x - self.center_) / self.scale_
        self.lower_, self.upper_ = np.nanmin(z, axis=0), np.nanmax(z, axis=0)
        missing = np.isnan(z)
        z[missing] = 0
        d = x.shape[1]
        k = min(d - 1, self.neighbors)
        columns = (np.arange(d)[:, None] + np.arange(1, k + 1)) % d
        coefficients = np.empty((d, k))
        for j, context in enumerate(columns):
            valid = ~missing[:, j]
            block = z[:, context][valid]
            beta = np.linalg.solve(
                block.T @ block + self.ridge * np.eye(k), block.T @ z[valid, j]
            )
            norm = np.abs(beta).sum()
            coefficients[j] = beta * (
                self.contraction / norm if norm > self.contraction else 1.0
            )
        self.weights_ = csr_matrix(
            (coefficients.ravel(), (np.repeat(np.arange(d), k), columns.ravel())),
            shape=(d, d),
        )
        self.factor_ = float(np.abs(coefficients).sum(axis=1).max())
        if not self.factor_ < 1:
            raise ValueError("Fitted row sum is not contractive")
        return self

    def transform_with_error(self, X):
        """Return completions and per-row scaled fixed-point error estimates.

        For a single step the estimate can exceed tol. In either mode, rows
        without missing values have zero error and no observations change.
        """
        x = _matrix(self, X)
        mask = np.isnan(x)
        state = np.where(mask, 0.0, (x - self.center_) / self.scale_)
        active = mask.any(axis=1)
        error = np.zeros(len(x))
        single = self.solver == "single_step"
        for _ in range(1 if single else self.max_iter):
            if not active.any():
                break
            before = state[active]
            after = np.clip((self.weights_ @ before.T).T, self.lower_, self.upper_)
            delta = np.where(mask[active], after - before, 0.0)
            error[active] = np.max(np.abs(delta), axis=1) / (1 - self.factor_)
            state[active] = np.where(mask[active], after, before)
            active = error > self.tol
        if not np.isfinite(error).all():
            raise RuntimeError("Nonfinite fixed-point error estimate")
        if not single and active.any():
            raise RuntimeError("Fixed-point tolerance not reached")
        x[mask] = (state * self.scale_ + self.center_)[mask]
        return x, error

    def transform(self, X):
        return self.transform_with_error(X)[0]


def _bins(context, target, n, fallback):
    keep = ~np.isnan(context) & ~np.isnan(target)
    if not keep.any():
        return np.empty(0), np.array([fallback])
    edges = np.unique(np.quantile(context[keep], np.arange(1, n) / n))
    index = np.searchsorted(edges, context[keep])
    sums = np.bincount(index, weights=target[keep], minlength=len(edges) + 1)
    count = np.bincount(index, minlength=len(edges) + 1)
    return edges, np.divide(
        sums, count, out=np.full_like(sums, fallback), where=count > 0
    )


def _local(context, table, fallback):
    edges, values = table
    return np.where(
        np.isnan(context), fallback, values[np.searchsorted(edges, context)]
    )


class SharedErrorImputer(TransformerMixin, BaseEstimator):
    """Cross-fit a mixture of a conditional bin mean and an overall mean.

    The next column in cyclic input order supplies the bin. Missing contexts
    use the overall mean. Pass training groups for internal blocked folds.
    """

    def __init__(
        self,
        *,
        bins: int = 5,
        folds: int = 3,
        penalty: float = 0.0,
        min_support: int = 5,
    ):
        self.bins = bins
        self.folds = folds
        self.penalty = penalty
        self.min_support = min_support

    def fit(self, X, y=None, *, groups=None):
        x = _matrix(self, X, fit=True)
        if (
            not all(
                isinstance(v, int) and v > 0
                for v in (self.bins, self.folds, self.min_support)
            )
            or self.folds < 2
            or not np.isfinite(self.penalty)
            or self.penalty < 0
        ):
            raise ValueError(
                "Require positive bin and support counts, folds >= 2 and nonnegative penalty"
            )
        n, d = x.shape
        self.center_ = _mean(x)
        if groups is None:
            splits = list(KFold(self.folds).split(x))
        else:
            splits = list(GroupKFold(self.folds).split(x, groups=groups))
        self.moments_ = np.zeros((d, 3))
        self.local_weight_ = np.zeros(d)
        self.support_ = np.zeros(d, dtype=int)
        self.tables_ = []
        for j in range(d):
            target = x[:, j]
            context = x[:, (j + 1) % d] if d > 1 else np.full(n, np.nan)
            self.tables_.append(_bins(context, target, self.bins, self.center_[j]))
            for train, test in splits:
                known = train[~np.isnan(target[train])]
                test = test[~np.isnan(target[test]) & ~np.isnan(context[test])]
                if not known.size or not test.size:
                    continue
                mean = target[known].mean()
                bins = _bins(context[known], target[known], self.bins, mean)
                a = _local(context[test], bins, mean) - target[test]
                b = mean - target[test]
                self.moments_[j] += (a @ a, b @ b, a @ b)
                self.support_[j] += len(test)
            if self.support_[j]:
                self.moments_[j] /= self.support_[j]
            a, b, c = self.moments_[j]
            curvature = a + b - 2 * c + self.penalty
            if self.support_[j] >= self.min_support and curvature > 0:
                self.local_weight_[j] = np.clip((b - c) / curvature, 0, 1)
        return self

    def transform(self, X):
        x = _matrix(self, X)
        output = x.copy()
        for j, table in enumerate(self.tables_):
            missing = np.isnan(x[:, j])
            if not missing.any():
                continue
            mean = self.center_[j]
            local = _local(x[missing, (j + 1) % x.shape[1]], table, mean)
            output[missing, j] = mean + self.local_weight_[j] * (local - mean)
        return output


class PhaseImputer(TransformerMixin, BaseEstimator):
    """Impute one target using two context coordinates in the closed unit disk.

    A query direction x reads donors u with weights proportional to
    1 + radius * dot(x, u). A cap requires group labels and a fixed external
    prior. Missing contexts abstain. A model covers one declared stratum.
    """

    def __init__(
        self,
        target: int,
        context: tuple[int, int],
        *,
        radius: float = 0.75,
        cap: DonorCap | None = None,
    ):
        self.target = target
        self.context = context
        self.radius = radius
        self.cap = cap

    def fit(self, X, y=None, *, groups=None, sample_weight=None):
        x = _matrix(self, X, fit=True)
        columns = _columns(x, self.target, self.context)
        if len(columns) != 2 or not 0 <= self.radius < 1:
            raise ValueError("Require two context coordinates and radius in [0,1)")
        w = (
            np.ones(len(x))
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float)
        )
        if w.shape != (len(x),) or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("Require a finite nonnegative weight per row")
        keep = (
            (w > 0)
            & ~np.isnan(x[:, columns]).any(axis=1)
            & ~np.isnan(x[:, self.target])
        )
        if not keep.any():
            raise ValueError("No complete donors with positive training mass")
        directions = x[keep][:, columns]
        if np.any(np.hypot(*directions.T) > 1):
            raise ValueError("Donor context outside unit disk")
        w = w[keep]
        if self.cap is None:
            if groups is not None:
                raise ValueError("Group labels require a DonorCap")
            labels = np.zeros(1, dtype=int)
            ids = np.zeros(len(w), dtype=int)
        else:
            group = np.asarray(groups)
            if (
                group.shape != (len(x),)
                or group.dtype.kind not in "iufUS"
                or (group.dtype.kind == "f" and not np.isfinite(group).all())
            ):
                raise ValueError("A cap requires a number or string group per row")
            labels, ids = np.unique(group[keep], return_inverse=True)
            self.cap.validate(len(labels))
        features = np.column_stack((w, self.radius * w[:, None] * directions))
        masses = np.zeros((len(labels), 3))
        weighted = np.zeros_like(masses)
        np.add.at(masses, ids, features)
        np.add.at(weighted, ids, features * x[keep, self.target, None])
        self.mass_ = masses.sum(axis=0)
        self.numerator_ = weighted.sum(axis=0)
        if not np.isfinite([self.mass_, self.numerator_]).all():
            raise ValueError("Nonfinite donor aggregates")
        self.reserve_ = np.zeros(3)
        self.reserve_bounds_ = None
        self.group_moments_ = {}
        if self.cap is not None:
            if self.cap.method == "polygon":
                rows = [[Fraction(0)] * 3 for _ in labels]
                for i, weight, (u, v) in zip(ids, w, directions, strict=True):
                    rows[i][0] += Fraction(weight)
                    rows[i][1] += Fraction(weight) * Fraction(u)
                    rows[i][2] += Fraction(weight) * Fraction(v)
                self.reserve_bounds_ = reserve_bounds(rows, self.radius, self.cap)
                upper = self.reserve_bounds_.upper
                intercept = float(upper)
                if Fraction(intercept) < upper:
                    intercept = np.nextafter(intercept, np.inf)
                self.reserve_ = np.array([intercept, *self.cap.slope], dtype=float)
            elif self.cap.method != "pointwise":
                self.reserve_ = _floating_reserve(masses, self.cap)
            if self.cap.deletions or self.cap.method == "pointwise":
                self.group_moments_ = {
                    label: (m.copy(), n.copy())
                    for label, m, n in zip(
                        labels.tolist(), masses, weighted, strict=True
                    )
                }
        if not np.isfinite(self.reserve_).all():
            raise ValueError("Nonfinite training reserve")
        return self

    def transform_with_reserve(self, X, *, unavailable=()):
        """Replay a declared group outage with frozen prior, weights and reserve."""
        x = _matrix(self, X)
        missing = set(unavailable)
        if missing and (
            self.cap is None
            or len(missing) > self.cap.deletions
            or not missing.issubset(self.group_moments_)
        ):
            raise ValueError("Unknown group or deletion budget exceeded")
        mass, numerator = self.mass_, self.numerator_
        if missing:
            remaining = [
                moments
                for label, moments in self.group_moments_.items()
                if label not in missing
            ]
            mass, numerator = np.sum(remaining, axis=0)
        context = x[:, self.context]
        use = np.isnan(x[:, self.target]) & ~np.isnan(context).any(axis=1)
        if np.any(np.hypot(*context[use].T) > 1):
            raise ValueError("Query context outside unit disk")
        query = np.column_stack((np.ones(use.sum()), context[use]))
        if self.cap is not None and self.cap.method == "pointwise":
            k, s = self.cap.coalition, self.cap.deletions
            groups = np.stack([m for m, _ in self.group_moments_.values()])
            values = np.sort(query @ groups.T, axis=1)[:, ::-1]
            reserve = (1 / self.cap.limit - 1) * values[:, :k].sum(axis=1) - values[
                :, k + s :
            ].sum(axis=1)
        else:
            reserve = query @ self.reserve_
        reserve = np.maximum(0.0, reserve)
        prior = 0.0 if self.cap is None else self.cap.prior
        denominator = query @ mass + reserve
        if not np.all(denominator > 0):
            raise ValueError("No positive denominator in donor stratum")
        filled = (query @ numerator + prior * reserve) / denominator
        if not np.isfinite(filled).all():
            raise ValueError("Nonfinite imputed value")
        x[use, self.target] = filled
        amounts = np.full(len(x), np.nan)
        amounts[use] = reserve
        return x, amounts

    def transform(self, X, *, unavailable=()):
        return self.transform_with_reserve(X, unavailable=unavailable)[0]
