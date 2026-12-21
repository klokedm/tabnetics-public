"""Opt-in proportional hazards for an explicit right-censored endpoint."""

from __future__ import annotations

from numbers import Real

import numpy as np

from .tasks import (
    OutcomeEstimator,
    TaskError,
    get_task,
    numeric_target,
    task_context,
    weights_for,
)


def _basis(z, model):
    if model == "cox":
        return z
    out = np.column_stack((z, z**2))
    if not np.isfinite(out).all():
        raise TaskError("nonfinite_quadratic_basis")
    return out


class TabneticsSurvival(OutcomeEstimator):
    """Elastic-net Cox model on linear or per-feature quadratic terms.

    Larger predicted log-relative hazards indicate earlier failure. Sample
    weights are frequency weights. Only right-censored outcomes are supported.
    """

    task = "survival"

    def __init__(self, model="cox", *, alpha=0.1, l1_ratio=0.5, k=None, schema=None):
        self.model = model
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.k = k
        self.schema = schema

    def fit(self, X, y, sample_weight=None, *, resampling_context=None):
        from tabnetics.survival.cox import RiskSets

        self._begin_fit()
        target = get_task(self.task).validate_target(y)
        context = task_context(X, target, resampling_context, sample_weight)
        for value in (self.alpha, self.l1_ratio):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
            ):
                raise TaskError("invalid_cox_penalty")
        if self.alpha <= 0 or not 0 <= self.l1_ratio <= 1:
            raise TaskError("invalid_cox_penalty")
        risk = RiskSets(target, weights_for(context))

        def score(z, w):
            basis = _basis(z[risk.rows], self.model)
            _, gradient = risk.loss_gradient(basis, np.zeros(basis.shape[1]))
            return np.abs(gradient).reshape(-1, z.shape[1]).max(axis=0)

        z, _ = self._design(X, context, score)
        self.state_ = risk.solve(_basis(z, self.model), self.alpha, self.l1_ratio)
        self.fit_provenance_.update(
            ties="breslow",
            alpha=float(self.alpha),
            l1_ratio=float(self.l1_ratio),
            event_mass=float(risk.mass),
        )
        return self._record_fit()

    def predict_risk(self, X):
        """Return log-relative hazard, one number per row."""
        z = self.transform(X)
        risk = _basis(z, self.fit_provenance_["model"]) @ self.state_["coef"]
        if not np.isfinite(risk).all():
            raise TaskError("nonfinite_prediction")
        return risk

    def predict(self, X):
        return self.predict_risk(X)

    def predict_survival_function(self, X, times):
        """Return right-continuous survival steps shaped (n_rows, n_times)."""
        times = numeric_target(times)
        if times[0] < 0 or np.any(np.diff(times) <= 0):
            raise TaskError("expected_increasing_nonnegative_times")
        risk = self.predict_risk(X)
        steps = np.searchsorted(self.state_["event_times"], times, side="right")
        log_hazard = np.r_[-np.inf, np.log(self.state_["cumulative_hazard"])]
        # exp(-exp(x)) rounds to zero before x reaches 7 in float64.
        return np.exp(-np.exp(np.minimum(7, risk[:, None] + log_hazard[steps])))
