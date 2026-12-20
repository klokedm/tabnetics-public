"""A two-interval Cox model with a shared effect and a penalized change."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from tabnetics.core._checks import number, real_array
from tabnetics.datasets.schema import DatasetSchema
from tabnetics.pipeline.tasks import (
    SurvivalTarget,
    TaskError,
    _matrix,
    get_task,
    task_context,
    weights_for,
)

from .controls import _entry
from .metrics import check_horizon


class _Interval:
    """Dense Breslow risk sets for one interval, including delayed entry."""

    def __init__(self, y, start, w, event):
        if not event.any():
            raise TaskError("need_events_on_both_sides_of_landmark")
        self.times, group = np.unique(y.duration[event], return_inverse=True)
        self.deaths = np.bincount(group, weights=w[event])
        self.observed = w * event
        t = self.times[:, None]
        at_risk = (start < t) & (t <= y.duration)
        if not np.any(at_risk @ w > self.deaths):
            raise TaskError("need_informative_interval_events")
        self.log_risk_weights = np.where(at_risk, np.log(w), -np.inf)

    def require_contrast(self, z):
        for row in self.log_risk_weights:
            active = z[np.isfinite(row)]
            if np.any(active != active[0]):
                return
        raise TaskError("no_predictor_contrast_in_interval_risk_sets")

    def evaluate(self, z, beta):
        linear = z @ beta
        log_mass = self.log_risk_weights + linear
        denom = logsumexp(log_mass, axis=1)
        loss = self.deaths @ denom - self.observed @ linear
        expected = self.deaths @ np.exp(log_mass - denom[:, None])
        return loss, z.T @ (expected - self.observed), np.log(self.deaths) - denom


@dataclass(frozen=True)
class Crossings:
    pairs: np.ndarray
    threshold: np.ndarray
    reached: np.ndarray
    reversed: np.ndarray
    late_exposure: float


def crossing(early, late, *, early_exposure: float, late_exposure: float) -> Crossings:
    """Find opposing relative hazards and the cumulative exposure for a tie."""
    early = real_array(early, "early relative hazards")
    late = real_array(late, "late relative hazards", shape=early.shape)
    a = number(early_exposure, "early_exposure", 0)
    b = number(late_exposure, "late_exposure", 0)
    if len(early) < 2 or np.any(early <= 0) or np.any(late <= 0) or a == 0:
        raise TaskError("need_two_positive_hazards_and_early_exposure")
    i, j = np.triu_indices(len(early), k=1)
    p, q = early[i] - early[j], late[i] - late[j]
    opposite = ((p > 0) & (q < 0)) | ((p < 0) & (q > 0))
    threshold = -a * p[opposite] / q[opposite]
    if np.any(~np.isfinite(threshold)) or np.any(threshold <= 0):
        raise TaskError("unrepresentable_crossing_exposure")
    pairs = np.column_stack((i[opposite], j[opposite]))
    return Crossings(pairs, threshold, b >= threshold, b > threshold, b)


class PiecewiseCox(BaseEstimator):
    """Right-censored Cox fit with a fixed change just after a landmark.

    Each predictor has a shared coefficient and a late change. Both blocks
    have a ridge penalty. Only horizon-specific estimates are exposed.
    """

    def __init__(self, *, landmark: float, alpha: float = 0.1):
        self.landmark = landmark
        self.alpha = alpha

    def fit(self, X, y: SurvivalTarget, sample_weight=None, *, entry=None):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        get_task("survival").validate_target(y)
        context = task_context(X, y, None, sample_weight)
        landmark = check_horizon(self.landmark)
        alpha = number(self.alpha, "alpha", 0)
        if alpha == 0:
            raise TaskError("need_positive_ridge_penalty")
        schema = DatasetSchema.from_input(X)
        w = weights_for(context)
        keep = w > 0
        start = _entry(y, entry)[keep]
        raw = _matrix(X, schema)[keep]
        y = y.take(np.flatnonzero(keep))
        w = w[keep]
        valid = ~np.isnan(raw)
        mass = w @ valid
        if np.any(mass <= 0):
            raise TaskError("no_observed_training_values")
        center = (w @ np.where(valid, raw, 0)) / mass
        centered = np.where(valid, raw - center, 0)
        scale = np.sqrt(np.average(centered**2, axis=0, weights=w))
        if not np.any(scale > 0) or not np.isfinite(scale).all():
            raise TaskError("no_finite_predictor_variation")
        scale[scale == 0] = 1
        z = centered / scale
        early = _Interval(y, start, w, y.event & (y.duration <= landmark))
        late = _Interval(y, start, w, y.event & (y.duration > landmark))
        early.require_contrast(z)
        late.require_contrast(z)
        event_mass = w @ y.event
        width = z.shape[1]

        def objective(coef):
            shared, delta = coef[:width], coef[width:]
            first, grad1, _ = early.evaluate(z, shared)
            second, grad2, _ = late.evaluate(z, shared + delta)
            value = (first + second) / event_mass + 0.5 * alpha * (coef @ coef)
            gradient = np.r_[grad1 + grad2, grad2] / event_mass + alpha * coef
            return value, gradient

        fit = minimize(
            objective,
            np.zeros(2 * width),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not fit.success or not np.isfinite(fit.fun):
            raise TaskError("piecewise_cox_solver_failure", status=int(fit.status))
        beta = fit.x.reshape(2, width).cumsum(axis=0)
        baseline = []
        for interval, coef in zip((early, late), beta, strict=True):
            log_steps = interval.evaluate(z, coef)[2]
            cumulative = np.cumsum(np.exp(log_steps))
            if not np.isfinite(cumulative).all() or cumulative[0] <= 0:
                raise TaskError("unrepresentable_cox_baseline")
            baseline.append((interval.times, np.r_[0.0, cumulative]))
        self.baseline_ = tuple(baseline)
        self.schema_ = schema
        self.center_, self.scale_ = center, scale
        self.n_features_in_ = width
        self.landmark_ = landmark
        self.last_time_ = float(y.duration.max())
        self.coef_ = beta
        return self

    def _exposure(self, times):
        check_is_fitted(self, "coef_")
        t = real_array(times, "times")
        if t[0] < 0 or t[-1] > self.last_time_ or np.any(np.diff(t) <= 0):
            raise TaskError("need_increasing_horizons_in_training_support")
        return np.array(
            [
                steps[np.searchsorted(grid, t, side="right")]
                for grid, steps in self.baseline_
            ]
        )

    def _relative(self, X):
        raw = _matrix(X, self.schema_)
        z = np.where(np.isnan(raw), 0, raw - self.center_) / self.scale_
        risk = np.exp(z @ self.coef_.T)
        if not np.isfinite(risk).all() or np.any(risk <= 0):
            raise TaskError("unrepresentable_relative_hazard")
        return risk

    def predict_survival_function(self, X, times):
        exposure = self._exposure(times)
        return np.exp(-self._relative(X) @ exposure)

    def crossings(self, X, *, horizon: float) -> Crossings:
        a, b = self._exposure([horizon])[:, 0]
        if horizon <= self.landmark_:
            raise TaskError("need_post_landmark_horizon")
        return crossing(*self._relative(X).T, early_exposure=a, late_exposure=b)

    def predict_risk(self, X):
        raise TaskError("single_risk_score_unsupported")

    def to_safe_bundle(self):
        raise TaskError("piecewise_cox_bundle_unsupported")
