"""Weighted Breslow partial likelihood and elastic-net proportional hazards."""

import numpy as np
from scipy.optimize import minimize

from tabnetics.pipeline.tasks import TaskError


class RiskSets:
    """Precompute tied failures once. Evaluate the loss in O(n p) without a risk matrix."""

    def __init__(self, y, weight):
        positive = np.flatnonzero(weight > 0)
        self.rows = positive[np.argsort(y.duration[positive], kind="stable")]
        time = y.duration[self.rows]
        w = weight[self.rows]
        self.times, self.first, self.group = np.unique(
            time, return_index=True, return_inverse=True
        )
        self.log_weight = np.log(w)
        self.events = w * y.event[self.rows]
        self.mass = self.events.sum()
        if self.mass <= 0 or not np.isfinite(self.mass):
            raise TaskError("need_positive_finite_event_mass")
        self.deaths = np.bincount(self.group, weights=self.events)
        self.observed = self.deaths > 0
        if not self.observed[:-1].any() and y.event[self.rows[self.first[-1] :]].all():
            raise TaskError("no_informative_training_events")

    def _log_terms(self, eta):
        # All rows observed at the tied failure time remain at risk. Accumulate
        # prefix sums of Breslow increments in log space to stabilize gradients.
        log_mass = self.log_weight + eta
        log_risk = np.logaddexp.accumulate(log_mass[::-1])[::-1][self.first]
        increments = np.full(len(self.times), -np.inf)
        observed = self.observed
        increments[observed] = np.log(self.deaths[observed]) - log_risk[observed]
        return log_mass, log_risk, np.logaddexp.accumulate(increments)

    def loss_gradient(self, z, beta):
        """Unpenalized negative partial log likelihood per unit event mass."""
        eta = z @ beta
        log_mass, log_risk, cumulative = self._log_terms(eta)
        loss = (self.deaths @ log_risk - self.events @ eta) / self.mass
        exposure = np.exp(log_mass + cumulative[self.group])
        gradient = z.T @ (exposure - self.events) / self.mass
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            raise TaskError("nonfinite_cox_objective")
        return loss, gradient

    def solve(self, z, alpha, l1_ratio):
        """Use beta = u - v with u,v >= 0 to optimize the exact L1 penalty."""
        z = z[self.rows]
        p = z.shape[1]
        l1, l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)

        def objective(parts):
            beta = parts[:p] - parts[p:]
            loss, gradient = self.loss_gradient(z, beta)
            loss += l1 * parts.sum() + 0.5 * l2 * (beta @ beta)
            gradient += l2 * beta
            return loss, np.concatenate([gradient + l1, -gradient + l1])

        result = minimize(
            objective,
            np.zeros(2 * p),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, None)] * (2 * p),
            options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not result.success or not np.isfinite(result.fun):
            raise TaskError("cox_solver_failure", status=int(result.status))
        beta = result.x[:p] - result.x[p:]
        _, _, cumulative = self._log_terms(z @ beta)
        hazard = np.exp(cumulative[self.observed])
        if not np.isfinite(hazard).all() or np.any(hazard <= 0):
            raise TaskError("unrepresentable_cox_baseline")
        return {
            "coef": beta,
            "event_times": self.times[self.observed],
            "cumulative_hazard": hazard,
        }
