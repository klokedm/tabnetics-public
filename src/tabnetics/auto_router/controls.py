"""Conservative routing controls for measured development tasks.

Use consistent resource units. A support check may veto a route, never
override an existing capability rejection. Inputs exclude evaluation labels.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import ceil, sqrt

import numpy as np

from tabnetics.core._checks import count, number, real_array, unit_mass


def segment_support(
    query, descriptors, *, max_distance: float, nearest: int = 4, gate_result=None
) -> dict:
    """Check distance to a short list of training-source segments.

    Supply one descriptor per independent source, scaled by the same
    training-only map. Distinct rows with identical coordinates alone
    cannot establish support. Retain the existing OOD gate's veto.
    """
    x = real_array(descriptors, "training descriptors", 2)
    q = real_array(query, "query descriptor", shape=(x.shape[1],))
    k = count(nearest, "nearest", 2)
    limit = number(max_distance, "max_distance", 0)
    distance = np.linalg.norm(x - q, axis=1)
    best = None
    for i, j in combinations(np.argsort(distance, kind="stable")[:k].tolist(), 2):
        v = x[j] - x[i]
        length = v @ v
        if length == 0:
            continue
        t = float(np.clip((q - x[i]) @ v / length, 0, 1))
        d = float(np.linalg.norm(q - (x[i] + t * v)))
        if not np.isfinite(d):
            raise ValueError("Rescale descriptor coordinates")
        if best is None or d < best[0]:
            best = d, i, j, t
    if best is None:
        raise ValueError("Need distinct training descriptors")
    veto = gate_result is not None and gate_result.defaulted
    d, i, j, t = best
    return {
        "supported": bool(not veto and d <= limit),
        "gate_veto": bool(veto),
        "segment_distance": d,
        "nearest_distance": float(distance.min()),
        "endpoints": (i, j),
        "fraction": t,
    }


def commission_probe(
    *,
    utility: float,
    cost: float,
    extra_cost: float,
    gain: float,
    worst_harm: float,
    harm_limit: float,
    available: bool,
) -> dict:
    """Apply a throughput hurdle and a separate maximum-harm veto."""
    a, b = number(utility, "utility", 0), number(cost, "cost", 0)
    if min(a, b) <= 0 or type(available) is not bool:
        raise ValueError(
            "Require strictly positive utility, cost and explicit availability"
        )
    price = number(extra_cost, "extra_cost", 0) * a / b
    exceeds = number(worst_harm, "worst_harm") > number(harm_limit, "harm_limit", 0)
    return {
        "commission": number(gain, "gain") > price and available and not exceeds,
        "required_gain": price,
        "harm_veto": exceeds,
    }


def completion_bounds(
    completed, *, remaining: int, lower: float, upper: float, target_sum: float
) -> dict:
    """Check a partial development ledger. Never use to skip required final runs.

    Compare exact rational values of the supplied floats. A strict inequality
    is required, including when a displayed rounded endpoint looks tied.
    """
    n = count(remaining, "remaining")
    lo = number(lower, "lower")
    hi = number(upper, "upper", lo)
    target = number(target_sum, "target_sum")
    if np.ma.isMaskedArray(completed) or np.ndim(completed) != 1:
        raise ValueError("Expected an unmasked, one-dimensional ledger")
    values = [Fraction(number(v, "completed score", lo, hi)) for v in completed]
    if not values and not n:
        raise ValueError("Empty route")
    total = sum(values, Fraction())
    left, right = total + n * Fraction(lo), total + n * Fraction(hi)
    stop = n > 0 and right < Fraction(target)
    return {
        "lower_sum": float(left),
        "upper_sum": float(right),
        "stop": stop,
        "reason": "cannot_reach_target" if stop else None,
        "complete": n == 0,
    }


def affine_guard(
    descriptor, coefficients, *, intercept: float, radii, margin=0.0
) -> dict:
    """Discount an affine challenger-minus-default score for descriptor error."""
    x = real_array(descriptor, "descriptor")
    w = real_array(coefficients, "linear coefficients", shape=x.shape)
    e = real_array(radii, "coordinate error", shape=x.shape)
    if e.min() < 0:
        raise ValueError("Coordinate errors must be nonnegative")
    nominal = number(intercept, "intercept") + float(x @ w)
    charge = float(np.abs(w) @ e)
    worst = nominal - charge
    if not np.isfinite(worst):
        raise ValueError("Rescale the linear model")
    return {
        "nominal": nominal,
        "penalty": charge,
        "lower_gain": worst,
        "switch": worst > number(margin, "margin", 0),
    }


def burst_capacity(demand, *, tolerance: float, weights=None) -> dict:
    """First integer overflow threshold from a finite demand table.

    The bound concerns demand at least k. The capacity below that threshold
    is k-1. Assess spillover cost separately on unseen demand.
    """
    n = real_array(demand, "branch counts")
    alpha = number(tolerance, "tolerance", 0, 1)
    if alpha == 0 or n.min() < 0 or np.any(n != np.floor(n)):
        raise ValueError("Require nonnegative integer demand and positive tolerance")
    w = unit_mass(weights, len(n))
    moment = float(w @ (n * n))
    threshold = max(1, ceil(sqrt(moment / alpha)))
    while moment / threshold**2 > alpha:
        threshold += 1
    return {
        "overflow_at": threshold,
        "second_moment": moment,
        "bound": moment / threshold**2,
        "empirical": float(w[n >= threshold].sum()),
    }
