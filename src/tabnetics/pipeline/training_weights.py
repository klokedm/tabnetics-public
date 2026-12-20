"""Opt-in mass controls on original training units, views and proposed edges."""

from __future__ import annotations

import numpy as np

from tabnetics.core._checks import number, real_array

from ._training_units import aligned, codes, masses, pairs


def exchange_mass(
    axes,
    labels,
    edges,
    *,
    target,
    penalty: float,
    sample_weight=None,
    floor: float = 0.0,
    ceiling: float | None = None,
):
    """Sweep within-class transfers minimizing squared total imbalance plus move cost.

    Each row represents one eligible unit. The target is a vector of totals.
    """
    aligned(axes, labels, sample_weight)
    x = real_array(axes, "balance axes", 2)
    y = codes(labels, len(x))
    w = masses(sample_weight, len(x), allow_zero=True)
    lo = number(floor, "floor", 0)
    hi = w.sum() if ceiling is None else number(ceiling, "ceiling", lo)
    if (w < lo).any() or (w > hi).any():
        raise ValueError("Initial weights outside budget")
    moves = pairs(edges, len(x))
    if (y[moves[:, 0]] != y[moves[:, 1]]).any() or (moves[:, 0] == moves[:, 1]).any():
        raise ValueError("Only distinct within-class pairs may exchange mass")
    cost = number(penalty, "penalty", 0)
    goal = real_array(target, "target", shape=(x.shape[1],))
    gap = w @ x - goal
    before = number(gap @ gap, "squared imbalance", 0)
    changed = clipped = 0
    for i, j in moves:
        d = x[i] - x[j]
        curvature = d @ d + cost
        if not curvature:
            continue
        optimum = -(gap @ d) / curvature
        t = np.clip(optimum, max(lo - w[i], w[j] - hi), min(hi - w[i], w[j] - lo))
        w[i] += t
        w[j] -= t
        gap += t * d
        changed += int(t != 0)
        clipped += int(t != optimum)
    gap = w @ x - goal
    after = number(gap @ gap, "squared imbalance", 0)
    if (
        after > before
        or (w < 0).any()
        or (w < lo - 1e-12).any()
        or (w > hi + 1e-12).any()
    ):
        raise ValueError("Unreliable numerical exchange")
    return w, {"before": before, "after": after, "changed": changed, "clipped": clipped}


def view_mass(units, views, *, reliability=None, unit_weight=None):
    """Divide a unit's declared mass across views, then across copies of each view.

    Reliability and mass arrays are row-aligned declarations repeated on copies.
    """
    aligned(units, views, reliability, unit_weight)
    g = codes(units)
    v = codes(views, len(g))
    amount = masses(unit_weight, len(g))
    rel = masses(reliability, len(g))
    _, first, unique = np.unique(g, return_index=True, return_inverse=True)
    if not np.array_equal(amount[first][unique], amount):
        raise ValueError("Inconsistent unit mass")
    _, start, inv, counts = np.unique(
        np.stack((g, v), axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    if not np.array_equal(rel[start][inv], rel):
        raise ValueError("Inconsistent reliability across copies")
    total = np.bincount(g[start], weights=rel[start])
    w = amount * (rel / total[g]) / counts[inv]
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Invalid computed view mass")
    return w, {"units": len(first), "views": len(start), "copies": len(g) - len(start)}


def limit_concentration(target, *, squared_cap: float):
    """Move one class toward equal mass just enough to meet its sum-of-squares cap."""
    w = masses(target, len(target), allow_zero=True)
    cap = number(squared_cap, "squared cap", 0)
    avg = w.mean()
    minimum = number(avg * w.sum(), "uniform squared mass", 0)
    if cap < minimum:
        raise ValueError("Cap below uniform mass")
    shift = w - avg
    excess = number(shift @ shift, "excess squared mass", 0)
    t = min(1.0, np.sqrt((cap - minimum) / excess)) if excess else 1.0
    result = w if t == 1 else avg + t * shift
    return result, {
        "fraction": float(t),
        "squared": float(result @ result),
        "minimum": minimum,
    }


def match_mass(advantage, uncertainty, *, penalty: float):
    """Adverse utility maximizer for each proposed match before donor conflicts."""
    aligned(advantage, uncertainty)
    a = real_array(advantage, "match advantage")
    e = real_array(uncertainty, "uncertainty", shape=a.shape)
    cost = number(penalty, "penalty", 0)
    if (e < 0).any() or cost == 0:
        raise ValueError("Require nonnegative uncertainty and positive penalty")
    return np.clip(0.5 * (a - e) / cost, 0.0, 1.0)


def repair_association(
    labels, sources, *, sample_weight=None, floor_fraction: float = 0
):
    """Reduce one binary class by source association while preserving both margins."""
    aligned(labels, sources, sample_weight)
    y = codes(labels)
    g = codes(sources, len(y))
    if y.max() != 1 or g.max() != 1:
        raise ValueError("Require two classes and two sources")
    ids = 2 * y + g
    w = masses(sample_weight, len(ids))
    table = np.bincount(ids, weights=w, minlength=4)
    if np.any(table == 0):
        raise ValueError("Structural zero in class by source table")
    floor = number(floor_fraction, "floor fraction", 0, 1)

    def defect(v):
        a, b, c, d = v
        return number(a * d - b * c, "cross-product defect")

    before = defect(table)
    goal = -before / table.sum()
    a, b, c, d = (1 - floor) * table
    step = np.clip(goal, -min(a, d), min(b, c))
    factor = 1 + step * np.array([1, -1, -1, 1]) / table
    result = w * factor[ids]
    after = defect(np.bincount(ids, weights=result))
    if np.any(result <= 0):
        raise ValueError("A positive cell lost numerical support")
    return result, {
        "before": before,
        "after": after,
        "step": float(step),
        "limited": bool(step != goal),
    }
