"""Opt-in right-censored controls for tied times, borrowing and calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tabnetics.core._checks import number, real_array
from tabnetics.pipeline.tasks import (
    SurvivalTarget,
    TaskError,
    get_task,
    metric_weights,
    task_context,
)

from .metrics import CensoringKM, check_horizon


def _entry(y, entry):
    if entry is None:
        return np.zeros(len(y))
    metric_weights(y, None, entry)
    start = real_array(entry, "entry", shape=(len(y),))
    if np.any((start < 0) | (start >= y.duration)):
        raise TaskError("need_entry_before_exit")
    return start


@dataclass(frozen=True)
class RiskTable:
    times: np.ndarray
    leaves: np.ndarray
    at_risk: np.ndarray
    events: np.ndarray
    censored: np.ndarray


def risk_table(
    y: SurvivalTarget, leaves=None, *, entry=None, sample_weight=None
) -> RiskTable:
    """Tabulate (entry, duration] risk mass by integer leaf and exact exit time."""
    get_task("survival").validate_target(y)
    w = metric_weights(y, sample_weight, leaves)
    start = _entry(y, entry)
    ids = np.zeros(len(y), dtype=int) if leaves is None else np.asarray(leaves)
    if (
        np.ma.isMaskedArray(leaves)
        or ids.shape != w.shape
        or ids.dtype.kind not in "iu"
    ):
        raise TaskError("need_integer_leaf_ids")
    keep = w > 0
    times, exit_at = np.unique(y.duration[keep], return_inverse=True)
    levels, row = np.unique(ids[keep], return_inverse=True)
    event = y.event[keep]
    w = w[keep]
    if not event.any():
        raise TaskError("need_positive_finite_event_mass")
    shape = (len(levels), len(times))
    d, c = np.zeros(shape), np.zeros(shape)
    np.add.at(d, (row[event], exit_at[event]), w[event])
    np.add.at(c, (row[~event], exit_at[~event]), w[~event])
    # In a backward scan remove rows when we pass their open entry boundary.
    changes = d + c
    before_entry = np.searchsorted(times, start[keep], side="right") - 1
    delayed = before_entry >= 0
    np.add.at(changes, (row[delayed], before_entry[delayed]), -w[delayed])
    risk = np.cumsum(changes[:, ::-1], axis=1)[:, ::-1]
    if not np.isfinite(risk).all():
        raise TaskError("nonfinite_risk_mass")
    return RiskTable(times, levels, np.maximum(risk, d + c), d, c)


@dataclass(frozen=True)
class TieSpan:
    times: np.ndarray
    event_first: np.ndarray
    censor_first: np.ndarray
    flagged: np.ndarray

    @property
    def supported(self):
        return np.isfinite(self.censor_first)


def tie_span(
    y: SurvivalTarget, *, tolerance: float, entry=None, sample_weight=None
) -> TieSpan:
    """Bracket survival under all orders of recorded ties at the same time.

    Censoring that exhausts the risk set makes the censor-first product
    unavailable from that time onward. The event-first product is retained.
    """
    limit = number(tolerance, "tolerance", 0, 1)
    data = risk_table(y, entry=entry, sample_weight=sample_weight)
    r, d, c = data.at_risk[0], data.events[0], data.censored[0]
    low = d / r
    denom = np.maximum(r - c, d)
    high = np.divide(d, denom, out=np.full_like(r, np.nan), where=denom > 0)
    upper = np.cumprod(1 - low)
    lower = np.cumprod(1 - high)
    return TieSpan(data.times, upper, lower, (upper - lower) > limit)


@dataclass(frozen=True)
class Borrowing:
    hazard: np.ndarray
    borrowed: np.ndarray
    reference_mass: np.ndarray
    spent: np.ndarray

    @property
    def supported(self):
        return np.isfinite(self.hazard)


def pooled_hazard(
    at_risk, events, *, budget: float, cap: float | None = None
) -> Borrowing:
    """Greedily borrow mass in chronological order under a per-leaf L1 budget.

    Each time's cap is also bounded by mass in all *other* at-risk leaves.
    Unsupported target cells have NaN hazard. Without reference support, a
    supported target keeps its unpooled hazard with zero borrowing.
    """
    r = real_array(at_risk, "at-risk table", 2)
    d = real_array(events, "event table", 2, shape=r.shape)
    limit = number(budget, "budget", 0)
    if r.shape[0] < 2 or np.any((d < 0) | (d > r)) or not np.any(d > 0):
        raise TaskError("need_two_leaves_and_supported_events")
    cap = np.inf if cap is None else number(cap, "cap", 0)

    def other(mass):
        # Exclude each leaf explicitly even when one mass dominates the sum.
        earlier = np.cumsum(mass[:-1], axis=0)
        later = np.cumsum(mass[:0:-1], axis=0)[::-1]
        return np.vstack([np.zeros_like(mass[0]), earlier]) + np.vstack(
            [later, np.zeros_like(mass[0])]
        )

    ref = other(r)
    if not np.isfinite(ref).all():
        raise TaskError("nonfinite_reference_mass")
    p = np.divide(other(d), ref, out=np.zeros_like(d), where=ref > 0)
    raw = np.divide(d, r, out=np.full_like(d, np.nan), where=r > 0)
    hazard = raw.copy()
    borrowed = np.zeros_like(d)
    spent = np.zeros(len(r))
    for j in range(r.shape[1]):
        active = (r[:, j] > 0) & (ref[:, j] > 0)
        mass = r[active, j]
        gap = np.abs(p[active, j] - raw[active, j])
        left = np.maximum(0, limit - spent[active])
        k = np.minimum(ref[active, j], cap)
        # k * gap / (mass+k) <= left, including zero gaps and zero budget.
        tight = gap > left
        k[tight] = np.minimum(
            k[tight], mass[tight] * left[tight] / (gap[tight] - left[tight])
        )
        borrowed[active, j] = k
        # Normalize before adding to avoid overflow for two large masses.
        scale = np.maximum(mass, k)
        fraction = (k / scale) / (mass / scale + k / scale)
        hazard[active, j] += fraction * (p[active, j] - raw[active, j])
        spent[active] += fraction * gap
    return Borrowing(hazard, borrowed, ref, spent)


def _ipcw(y, censoring, horizon, sample_weight):
    """Use training G(t-) for failures and G(horizon) for survivors."""
    get_task("survival").validate_target(y)
    if not isinstance(censoring, CensoringKM):
        raise TaskError("need_training_censoring_km")
    horizon = check_horizon(horizon)
    w = metric_weights(y, sample_weight)
    g = censoring.survival[np.searchsorted(censoring.times, horizon, side="right")]
    if horizon > censoring.times[-1] or g <= 0:
        raise TaskError("unsupported_censoring_horizon", horizon=horizon)
    later = y.duration > horizon
    failure = y.event & ~later
    known = (w > 0) & (failure | later)
    if not known.any():
        raise TaskError("no_observed_horizon_status", horizon=horizon)
    denominator = np.full(len(y), g)
    denominator[failure] = censoring.survival[
        np.searchsorted(censoring.times, y.duration[failure], side="left")
    ]
    return w, known, later, denominator, g


@dataclass(frozen=True)
class CensorStress:
    reserve: float
    minimum_support: float
    eligible: bool


def censor_error(
    y: SurvivalTarget,
    censoring: CensoringKM,
    *,
    horizon: float,
    radius: float,
    budget: float,
    sample_weight=None,
) -> CensorStress:
    """Screen a time on protected inner observations with an external radius.

    The reserve bounds denominator perturbations for bounded squared loss.
    It cannot diagnose conditional independence or future censoring support.
    """
    stress = number(radius, "radius", 0, 1)
    limit = number(budget, "budget", 0)
    w, known, _, denominator, _ = _ipcw(y, censoring, horizon, sample_weight)
    g = denominator[known]
    if np.any(g <= stress):
        raise TaskError("stress_reaches_zero_support", horizon=float(horizon))
    w = w / w.max()
    reserve = float((w[known] / w.sum()) @ ((stress / g) / (g - stress)))
    if not np.isfinite(reserve):
        raise TaskError("unrepresentable_stress_reserve")
    return CensorStress(reserve, float(g.min()), reserve <= limit)


def _hazards(data):
    h = real_array(data, "paired hazards", 2)
    if h.shape[1] % 2 or np.any((h < 0) | (h > 1)):
        raise TaskError("need_disjoint_pairs_of_conditional_hazards")
    return h


def retime(hazards, *, fraction, censoring_support) -> np.ndarray:
    """Move a fraction of each second bin's failure mass to the first bin."""
    h = _hazards(hazards)
    g = real_array(censoring_support, "censoring support", shape=(h.shape[1],))
    if np.any((g <= 0) | (g > 1)):
        raise TaskError("need_positive_censoring_support_at_both_times")
    f = (
        np.full(h.shape[1] // 2, number(fraction, "fraction", 0, 1))
        if np.isscalar(fraction)
        else real_array(fraction, "fractions", shape=(h.shape[1] // 2,))
    )
    if np.any((f < 0) | (f > 1)):
        raise TaskError("need_forward_feasible_fraction")
    a, b = h[:, ::2], h[:, 1::2]
    first = a + (1 - a) * b * f
    if np.any(first >= 1):
        raise TaskError("retimed_second_bin_unidentified")
    out = h.copy()
    out[:, ::2] = first
    # Algebraically equivalent to 1 - (1-a)(1-b)/(1-first), stable near b=0.
    out[:, 1::2] = b * (1 - f) / (1 - b * f)
    return out


@dataclass(frozen=True)
class Retiming:
    times: np.ndarray
    fractions: np.ndarray
    support: np.ndarray

    def transform(self, hazards):
        return retime(hazards, fraction=self.fractions, censoring_support=self.support)

    def to_safe_bundle(self):
        raise TaskError("retiming_bundle_unsupported")


def fit_retime(
    y: SurvivalTarget, hazards, times, censoring: CensoringKM, *, sample_weight=None
) -> Retiming:
    """Fit one forward fraction per pair on isolated calibration predictions.

    Minimize IPCW squared error at each first time. Each second-time
    prediction is invariant. Times share the same origin as the target.
    """
    get_task("survival").validate_target(y)
    if isinstance(hazards, pd.DataFrame):
        task_context(hazards, y, None, sample_weight)
    h = _hazards(hazards)
    t = real_array(times, "times", shape=(h.shape[1],))
    if len(y) != len(h) or t[0] <= 0 or np.any(np.diff(t) <= 0):
        raise TaskError("need_aligned_increasing_horizons")
    survival = np.cumprod(1 - h, axis=1)
    fractions = np.empty(len(t) // 2)
    support = np.empty(len(t))
    for j, time in enumerate(t):
        w, known, later, g, support[j] = _ipcw(y, censoring, time, sample_weight)
        if j % 2:
            continue
        mass = survival[known, j] - survival[known, j + 1]
        weight = w[known] / g[known]
        denom = (weight * mass) @ mass
        if not (np.isfinite(denom) and denom > 0):
            raise TaskError("no_identifiable_retiming_mass", horizon=float(time))
        numer = (weight * mass) @ (survival[known, j] - later[known])
        fractions[j // 2] = np.clip(numer / denom, 0, 1)
    fitted = Retiming(t.copy(), fractions, support)
    fitted.transform(h)
    return fitted
