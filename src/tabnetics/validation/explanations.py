"""Post-fit accounting on aligned, compatible evaluations of a fixed target.

The caller supplies the background, units, output scale and legal feature or
block interventions. These summaries do not infer causal relationships.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from tabnetics.core._checks import number, real_array, unit_mass


def crossed_effects(values):
    """Split a change between view and head using all four matched refits.

    Rows are old and new views, columns are old and new heads. Entries must
    refer to the same evaluation units, metric, weights and class convention.
    """
    (a, c), (b, d) = real_array(values, "view by head table", 2, shape=(2, 2))
    return {
        "view": float(0.5 * ((b - a) + (d - c))),
        "head": float(0.5 * ((c - a) + (d - b))),
        "interaction": float((d - c) - (b - a)),
        "view_first": float(b - a),
        "view_last": float(d - c),
        "total": float(d - a),
    }


def allocate_credit(effect, shares):
    """Distribute one fixed signed block effect with nonnegative prior shares."""
    w = real_array(shares, "within-block shares")
    return number(effect, "effect") * unit_mass(w, len(w))


def missing_paths(
    values, missing, *, coefficient, indicator, fill, baseline, fill_error
):
    """Split a linear contribution into value and recording paths for one field.

    The boolean mask is authoritative. Placeholders on missing rows are
    ignored. Nonfinite observations are invalid on the value path.
    """
    x = np.asarray(values)
    mask = np.asarray(missing)
    if (
        np.ma.isMaskedArray(values)
        or np.ma.isMaskedArray(missing)
        or x.ndim != 1
        or not x.size
        or mask.shape != x.shape
        or mask.dtype != bool
        or x.dtype.kind not in "iuf"
    ):
        raise ValueError("Require one boolean flag per numeric input")
    w = number(coefficient, "coefficient")
    b = number(indicator, "indicator")
    f = number(fill, "fill")
    ref = number(baseline, "baseline")
    e = number(fill_error, "fill error", 0)
    observed = real_array(np.where(mask, 0, x), "observed values")
    with np.errstate(over="raise", invalid="raise"):
        value = w * (np.where(mask, ref, observed) - ref)
        recording = np.where(mask, w * (f - ref) + b, 0.0)
        radius = np.where(mask, abs(w) * e, 0.0)
    if not np.isfinite([recording, radius]).all():
        raise ValueError("Unrepresentable missing contribution")
    return {"observed": value, "recording": recording, "recording_radius": radius}


def permutation_movement(values, proxy, donors, *, coefficient):
    """Mean squared movements under the same complete donor permutation.

    Estimate the proxy on training observations. Donor legality, including
    any grouping restrictions, is the caller's responsibility.
    """
    x = real_array(values, "observations")
    z = real_array(proxy, "training-model proxy", shape=x.shape)
    idx = np.asarray(donors)
    if (
        np.ma.isMaskedArray(donors)
        or idx.dtype.kind not in "iu"
        or idx.shape != x.shape
        or not np.array_equal(np.sort(idx), np.arange(len(x)))
    ):
        raise ValueError("Expected a complete permutation")
    w = number(coefficient, "coefficient")
    with np.errstate(over="raise", invalid="raise"):
        r = x - z
        u = w * (z - z[idx])
        v = w * (r - r[idx])
        return {
            "marginal": float(np.mean((u + v) ** 2)),
            "residual": float(np.mean(v**2)),
            "proxy": float(np.mean(u**2)),
            "mixed": float(2 * np.mean(u * v)),
        }


def coalition_interval(effects, weights, *, lower, upper):
    """Bound a fixed legal game with None for unresolved effects.

    Normalize once over the full list, including pending terms. For differing
    per-term bounds prioritize the widest weighted unresolved contribution.
    Returns the first such index or None when no positive width remains.
    """
    w = real_array(weights, "coalition weights")
    lo = real_array(lower, "effect lower bounds", shape=w.shape)
    hi = real_array(upper, "effect upper bounds", shape=w.shape)
    if (
        np.ma.isMaskedArray(effects)
        or np.shape(effects) != w.shape
        or w.min() < 0
        or w.max() == 0
        or np.any(lo > hi)
    ):
        raise ValueError(
            "Require aligned effects, ordered bounds and positive total mass"
        )
    total = known = mass = left = right = priority = Fraction()
    next_term = None
    for i, (effect, weight, a, b) in enumerate(zip(effects, w, lo, hi, strict=True)):
        weight, a, b = map(Fraction, map(float, (weight, a, b)))
        total += weight
        if effect is None:
            mass += weight
            left += weight * a
            right += weight * b
            width = weight * (b - a)
            if width > priority:
                priority = width
                next_term = i
        else:
            value = Fraction(number(effect, "observed effect"))
            if not a <= value <= b:
                raise ValueError("Observed effect outside declared bounds")
            known += weight * value
    low, high = (known + left) / total, (known + right) / total

    def endpoint(value, side):
        x = float(value)
        if (side < 0 and Fraction(x) > value) or (side > 0 and Fraction(x) < value):
            x = float(np.nextafter(x, side * np.inf))
        return x

    lower_bound, upper_bound = endpoint(low, -1), endpoint(high, 1)
    return {
        "lower": lower_bound,
        "upper": upper_bound,
        "direction": 1 if lower_bound > 0 else -1 if upper_bound < 0 else 0,
        "known_contribution": float(known / total),
        "unresolved_mass": float(mass / total),
        "next_term": next_term,
    }
