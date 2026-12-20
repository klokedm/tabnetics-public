"""Opt-in diagnostics on training measurements. No rows or columns are removed."""

from __future__ import annotations

import numpy as np

from tabnetics.core._checks import count, number, real_array

from ._training_units import aligned, codes, masses


def resolution_components(readings, *, radius):
    """Count components of closed intervals, retaining overlap chains."""
    aligned(readings, radius)
    x = real_array(readings, "observed readings")
    r = (
        np.full_like(x, number(radius, "radius", 0))
        if np.isscalar(radius)
        else real_array(radius, "radii", shape=x.shape)
    )
    if (r < 0).any():
        raise ValueError("Resolution radius must be nonnegative")
    # Round non-point intervals outward, conservatively treating close cuts as touching.
    lower = np.where(r > 0, np.nextafter(x - r, -np.inf), x)
    upper = np.where(r > 0, np.nextafter(x + r, np.inf), x)
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("Nonfinite measurement intervals")
    order = np.argsort(lower, kind="stable")
    return 1 + int(np.sum(lower[order][1:] > np.maximum.accumulate(upper[order])[:-1]))


def missing_direction(
    missing_a: int,
    total_a: int,
    missing_b: int,
    total_b: int,
    *,
    errors_a: int,
    errors_b: int,
) -> int:
    """Return +1 for higher missingness in A, -1 for B, 0 if unresolved."""
    a, b = count(total_a, "total_a", 1), count(total_b, "total_b", 1)
    gap = (
        count(missing_a, "missing_a", 0, a) * b
        - count(missing_b, "missing_b", 0, b) * a
    )
    budget = (
        count(errors_a, "errors_a", 0, a) * b + count(errors_b, "errors_b", 0, b) * a
    )
    return int(gap > budget) - int(gap < -budget)


def alias_check(X, *, confirm, noise_variance: float, sample_weight=None):
    """Check a two-column affine alias on two caller-separated training subsets."""
    aligned(X, confirm, sample_weight)
    data = real_array(X, "candidate pair", 2)
    hold = np.asarray(confirm)
    if (
        data.shape[1] != 2
        or np.ma.isMaskedArray(confirm)
        or hold.shape != (len(data),)
        or hold.dtype.kind != "b"
        or min(hold.sum(), (~hold).sum()) < 3
    ):
        raise ValueError("Require two columns and at least three rows per subset")
    floor = number(noise_variance, "noise_variance", 0)
    weights = masses(sample_weight, len(data))
    residuals = []
    pivot = None
    for mask in (~hold, hold):
        z = data[mask]
        w = weights[mask] / weights[mask].sum()
        z = z - w @ z
        var = w @ (z * z)
        if (
            not np.isfinite(var).all()
            or min(var) <= floor
            or np.any(np.ptp(z, axis=0) == 0)
        ):
            return {"suspected": None, "reason": "Insufficient variation"}
        if pivot is None:
            pivot = int(np.argmax(var))
        x, y = z[:, pivot], z[:, 1 - pivot]
        slope = w @ (x * y) / var[pivot]
        residuals.append(float(w @ ((y - slope * x) ** 2)))
    return {
        "suspected": max(residuals) <= floor,
        "residuals": residuals,
        "pivot": pivot,
    }


def source_support(sources, *, sample_weight=None):
    """Report grouped effective counts and the minimum after one source deletion."""
    aligned(sources, sample_weight)
    ids = codes(sources)
    w = masses(sample_weight, len(ids))
    w /= w.max()
    totals = np.bincount(ids, weights=w)
    if np.any(totals <= 0):
        raise ValueError("Source mass underflow")

    def effective(x):
        return float(x.sum() ** 2 / (x @ x))

    minimum = None
    if len(totals) > 1:
        # Keep tiny remaining tails when one mass dominates.
        def others(x):
            return np.r_[0, x[:-1].cumsum()] + np.r_[x[:0:-1].cumsum()[::-1], 0]

        squares = others(totals**2)
        if np.any(squares <= 0):
            raise ValueError("Remaining squared source mass underflow")
        minimum = float(np.min(others(totals) ** 2 / squares))
    return {
        "rows": len(w),
        "sources": len(totals),
        "row_effective": effective(w),
        "effective": effective(totals),
        "deletion_min": minimum,
    }


def zero_variance_range(values, *, sample_weight=None):
    """Bound variance when any fraction of the recorded zero mass is genuine."""
    aligned(values, sample_weight)
    x = real_array(values, "observations")
    w = masses(sample_weight, len(x))
    n = w[x != 0].sum()
    if not n:
        return None
    nonzero = x != 0
    values = x[nonzero]
    scale = np.max(np.abs(x))
    x = x / scale
    w = w / w.max()
    n = w[nonzero].sum()
    s, q, total = w @ x, w @ (x * x), w.sum()
    if q <= 0 or n <= 0:
        raise ValueError("Insufficient nonzero mass")

    # Decompose within-group variance and the between-group zero contrast.
    # Subtracting squared moments loses small variance on a large offset.
    mean = np.average(values, weights=w[nonzero])
    centered = values - mean
    within = np.average(centered**2, weights=w[nonzero])

    def variance(t):
        fraction = n / t
        result = fraction * within + fraction * ((t - n) / t) * mean * mean
        return number(result, "variance", 0)

    endpoints = (variance(n), variance(total))
    peak = np.clip(2 * s * s / q, n, total) if s != 0 else n
    return {
        "observed": endpoints[1],
        "lower": min(endpoints),
        "upper": max(*endpoints, variance(peak)),
    }
