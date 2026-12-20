"""Weighted right-censored metrics with explicit train/test separation."""

from numbers import Real

import numpy as np

from tabnetics.pipeline.tasks import TaskError, get_task, metric_weights, numeric_target


def _weights(y, weights, prediction=None):
    get_task("survival").validate_target(y)
    return metric_weights(y, weights, prediction)


def concordance_index(y, risk, *, sample_weight=None):
    """Harrell's C. A tied event precedes censoring at that time.

    Compare strictly earlier failures against later follow-up, and against
    same-time censoring. Ignore same-time event pairs. Risk ties get half credit.
    """
    w = _weights(y, sample_weight, risk)
    risk = numeric_target(risk)
    if len(risk) != len(y):
        raise TaskError("prediction_shape_mismatch")
    # Sweep backwards in time. A Fenwick tree stores later mass by risk rank
    # so the weighted number of lower-risk comparators costs O(log n) per row.
    _, rank = np.unique(risk, return_inverse=True)
    tree = np.zeros(len(y) + 1)
    masses = np.zeros(len(y))

    def insert(row):
        r = int(rank[row])
        masses[r] += w[row]
        j = r + 1
        while j < len(tree):
            tree[j] += w[row]
            j += j & -j

    def credit(row):
        j = int(rank[row])
        total = 0.5 * masses[j]
        while j:
            total += tree[j]
            j -= j & -j
        return total

    order = np.argsort(-y.duration)
    boundaries = np.flatnonzero(np.diff(y.duration[order])) + 1
    numerator = denominator = later = 0.0
    for group in np.split(order, boundaries):
        for row in group[~y.event[group]]:
            insert(row)
            later += w[row]
        events = group[y.event[group]]
        for row in events:
            numerator += w[row] * credit(row)
            denominator += w[row] * later
        for row in events:
            insert(row)
            later += w[row]
    if denominator <= 0 or not np.isfinite(denominator):
        raise TaskError("no_finite_comparable_pairs")
    return float(numerator / denominator)


def check_horizon(horizon):
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Real)
        or not np.isfinite(horizon)
        or horizon <= 0
    ):
        raise TaskError("expected_positive_finite_horizon")
    return float(horizon)


class CensoringKM:
    """Reverse Kaplan–Meier distribution learned exclusively on training rows."""

    def __init__(self, y_train, *, sample_weight=None):
        w = _weights(y_train, sample_weight)
        keep = w > 0
        self.times, group = np.unique(y_train.duration[keep], return_inverse=True)
        status, w = y_train.event[keep], w[keep]
        censored = np.bincount(group, weights=w * ~status)
        mass = np.bincount(group, weights=w)
        # At a tie, events leave first. The censoring risk set then consists
        # of later follow-up and the censorings at the current time.
        mass_from_time = np.cumsum(mass[::-1])[::-1]
        at_risk = np.r_[mass_from_time[1:], 0] + censored
        fraction = np.divide(
            censored, at_risk, out=np.zeros_like(at_risk), where=at_risk > 0
        )
        self.survival = np.r_[1.0, np.cumprod(1.0 - fraction)]

    def brier_score(self, y, survival, *, horizon, sample_weight=None):
        """IPCW Brier score for held-out survival predictions at a fixed time."""
        horizon = check_horizon(horizon)
        w = _weights(y, sample_weight, survival)
        survival = numeric_target(survival)
        if len(survival) != len(y) or np.any((survival < 0) | (survival > 1)):
            raise TaskError("invalid_survival_probabilities")
        g = self.survival[np.searchsorted(self.times, horizon, side="right")]
        if not (horizon <= self.times[-1] and g > 0):
            raise TaskError("unsupported_censoring_horizon", horizon=horizon)
        failure = y.event & (y.duration <= horizon)
        later = y.duration > horizon
        if not np.any((failure | later) & (w > 0)):
            raise TaskError("no_observed_horizon_status", horizon=horizon)
        before = self.survival[
            np.searchsorted(self.times, y.duration[failure], side="left")
        ]
        loss = w[failure] @ (survival[failure] ** 2 / before)
        loss += w[later] @ ((1 - survival[later]) ** 2 / g)
        value = loss / w.sum()
        if not np.isfinite(value):
            raise TaskError("nonfinite_brier_score")
        return float(value)
