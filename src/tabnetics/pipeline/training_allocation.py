"""Inner-training allocation on existing resampling components."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from tabnetics.core._checks import count, number, real_array

from ._training_units import aligned, codes, masses, pairs
from .resampling import FitResamplingContext, _component_labels


def _units(context: FitResamplingContext, *, allocate=True):
    if not isinstance(context, FitResamplingContext):
        raise TypeError("Supply the context of the legal training pool")
    p = context.policy
    if allocate and (
        p.temporal_order_required
        or p.kind == "supplied"
        or context.supplied_splits
        or p.temporal_gap
    ):
        raise ValueError("Cannot reallocate fixed or chronological splits")
    return _component_labels(context)


def _collapse(ids, values):
    starts = np.full(ids.max() + 1, len(ids))
    np.minimum.at(starts, ids, np.arange(len(ids)))
    if not np.array_equal(values[starts][ids], values):
        raise ValueError("Inconsistent metadata inside a protected component")
    return values[starts]


def midpoint_sample(
    context: FitResamplingContext,
    fraction: float,
    *,
    costs=None,
    strata=None,
    seed: int = 0,
    cap: float | None = None,
):
    """Select nested prefixes by component cost. A global cap may truncate the plan."""
    aligned(costs, strata)
    ids = _units(context)
    n = len(ids)
    t = number(fraction, "fraction", 0, 1)
    cost = np.bincount(ids, weights=masses(costs, n))
    keys = (
        _collapse(ids, codes(strata, n))
        if strata is not None
        else np.zeros(len(cost), int)
    )
    order = np.random.default_rng(count(seed, "seed")).permutation(len(cost))
    priority = np.empty(len(cost))
    for key in np.unique(keys):
        group = order[keys[order] == key]
        cumulative = np.cumsum(cost[group])
        priority[group] = (cumulative - cost[group] * 0.5) / cumulative[-1]
    wanted = order[priority[order] <= t]
    wanted = wanted[np.argsort(priority[wanted], kind="stable")]
    selected = (
        wanted
        if cap is None
        else wanted[np.cumsum(cost[wanted]) <= number(cap, "cap", 0)]
    )
    rows = np.flatnonzero(np.isin(ids, selected))
    if context.policy.class_coverage_required and (
        strata is None
        or len(np.unique(ids[rows])) == 0
        or len(np.unique(keys[np.unique(ids[rows])])) != len(np.unique(keys))
    ):
        raise ValueError("Selected units lack required class coverage")
    return rows, {
        "target": t * float(cost.sum()),
        "uncapped": float(cost[wanted].sum()),
        "spent": float(cost[selected].sum()),
        "removed": len(wanted) - len(selected),
    }


def repair_folds(
    context: FitResamplingContext,
    assignment,
    axes,
    *,
    labels=None,
    allowed=None,
    penalties=None,
    max_sweeps: int = 4,
):
    """Improve within-training fold mass balance without splitting components.

    Each nonnegative input column is a row contribution to an axis targeted
    equally across folds. A move requires every row in the component to permit
    the new fold. Supplied class labels require full coverage at every step.
    """
    aligned(assignment, axes, labels, allowed)
    ids = _units(context)
    n = len(ids)
    original = np.asarray(assignment)
    if (
        np.ma.isMaskedArray(assignment)
        or original.shape != (n,)
        or original.dtype.kind not in "iu"
        or not np.array_equal(np.unique(original), np.arange(len(np.unique(original))))
    ):
        raise ValueError("Expected contiguous fold IDs")
    folds = _collapse(ids, original.astype(int)).copy()
    k = int(folds.max()) + 1
    if k < 2 or (context.policy.class_coverage_required and labels is None):
        raise ValueError("Requires multiple folds and any mandated classes")
    legal = np.ones((len(folds), k), dtype=bool)
    if allowed is not None:
        a = np.asarray(allowed)
        if np.ma.isMaskedArray(allowed) or a.shape != (n, k) or a.dtype.kind != "b":
            raise ValueError("Expected a boolean row-by-fold permission table")
        np.logical_and.at(legal, ids, a)
        if not legal[np.arange(len(folds)), folds].all():
            raise ValueError("Initial assignment violates permissions")
    x = real_array(axes, "balance axes", 2)
    if len(x) != n or (x < 0).any():
        raise ValueError("Expected nonnegative row contributions")
    weight = masses(penalties, x.shape[1], allow_zero=True)
    total = np.zeros((len(folds), x.shape[1]))
    np.add.at(total, ids, x)
    residual = np.zeros((k, x.shape[1]))
    np.add.at(residual, folds, total)
    residual -= residual.mean(axis=0)
    y = codes(labels, n) if labels is not None else np.zeros(n, int)
    if (np.bincount(y) < k).any():
        raise ValueError("Insufficient examples for full class coverage")
    classes = np.zeros((len(folds), y.max() + 1), dtype=int)
    np.add.at(classes, (ids, y), 1)
    coverage = np.zeros((k, classes.shape[1]), dtype=int)
    np.add.at(coverage, folds, classes)
    if (coverage == 0).any():
        raise ValueError("Missing required class in starting fold")

    def objective():
        return number(np.sum(residual**2 @ weight), "fold cost", 0)

    before = objective()
    moves = 0
    for _ in range(count(max_sweeps, "max_sweeps", 1)):
        start = moves
        for i, row in enumerate(total):
            f = folds[i]
            if np.any(coverage[f] <= classes[i]):
                continue
            delta = 2 * ((residual - residual[f] + row) @ (weight * row))
            delta[~legal[i]] = np.inf
            g = int(np.argmin(delta))
            if g == f or delta[g] >= -64 * np.finfo(float).eps * max(1, before):
                continue
            residual[f] -= row
            residual[g] += row
            coverage[f] -= classes[i]
            coverage[g] += classes[i]
            folds[i] = g
            moves += 1
        if start == moves:
            break
    after = objective()
    if after > before:
        raise ValueError("Unreliable numerical improvement")
    return folds[ids], {
        "before": before,
        "after": after,
        "moves": moves,
        "target_met": bool(np.allclose(residual, 0)),
        "local_stop": moves == start,
    }


def embargo_mask(
    context: FitResamplingContext,
    latest,
    *,
    forward_error,
    horizon,
    first_evaluation: float,
    backward_error: float,
):
    """Keep whole training components whose latest release is strictly earlier."""
    aligned(latest, forward_error, horizon)
    ids = _units(context, allocate=False)
    n = len(ids)
    clock = real_array(latest, "latest measurement", shape=(n,))

    def delays(value):
        if np.isscalar(value):
            return np.full(n, number(real_array([value], "delay")[0], "delay", 0))
        v = real_array(value, "delays", shape=(n,))
        if np.any(v < 0):
            raise ValueError("Negative clock uncertainty or horizon")
        return v

    first = real_array([first_evaluation], "first evaluation")[0]
    error = real_array([backward_error], "backward error")[0]
    limit = Fraction(float(first)) - Fraction(number(error, "backward error", 0))
    keep = np.ones(ids.max() + 1, dtype=bool)
    for i, t, r, h in zip(
        ids, clock, delays(forward_error), delays(horizon), strict=True
    ):
        keep[i] &= Fraction(float(t)) + Fraction(float(r)) + Fraction(float(h)) < limit
    return keep[ids]


def pattern_folds(
    context: FitResamplingContext,
    descriptors,
    n_splits: int,
    *,
    allowed=None,
    seed: int = 0,
):
    """Use a regularized determinant to break ties in whole-component fold sizes."""
    aligned(descriptors, allowed)
    ids = _units(context)
    k = count(n_splits, "n_splits", 2, int(ids.max()) + 1)
    if context.policy.class_coverage_required:
        raise ValueError("Pattern allocation cannot guarantee class coverage")
    z = _collapse(ids, real_array(descriptors, "descriptors", 2, shape=(len(ids), 2)))
    permitted = np.ones((len(z), k), bool)
    if allowed is not None:
        a = np.asarray(allowed)
        if (
            np.ma.isMaskedArray(allowed)
            or a.shape != (len(ids), k)
            or a.dtype.kind != "b"
        ):
            raise ValueError("Expected a boolean row-by-fold permission table")
        np.logical_and.at(permitted, ids, a)
    size = np.bincount(ids)
    loads = np.zeros(k, int)
    gram = np.tile(np.eye(2), (k, 1, 1))
    order = np.random.default_rng(count(seed, "seed")).permutation(len(z))
    result = np.empty(len(z), int)
    for i in order[np.argsort(-size[order], kind="stable")]:
        eligible = np.flatnonzero(permitted[i])
        if not len(eligible):
            raise ValueError("No legal destination")
        tied = eligible[loads[eligible] == loads[eligible].min()]
        x, y = z[i]
        gains = (
            gram[tied, 1, 1] * x * x
            + gram[tied, 0, 0] * y * y
            - 2 * gram[tied, 0, 1] * x * y
        )
        if not np.isfinite(gains).all():
            raise ValueError("Descriptor overflow")
        j = tied[gains.argmax()]
        result[i] = j
        loads[j] += size[i]
        gram[j] += np.outer(z[i], z[i])
    if not loads.all():
        raise ValueError("No complete legal assignment found")
    return result[ids], {
        "sizes": loads.tolist(),
        "determinants": np.linalg.det(gram).tolist(),
    }


def sample_unit_pairs(
    context: FitResamplingContext, edges, probabilities, *, seed: int = 0
):
    """Return retained edge positions and inverse inclusion weights under independent unit draws."""
    ids = _units(context, allocate=False)
    p = _collapse(
        ids, real_array(probabilities, "inclusion probabilities", shape=(len(ids),))
    )
    if np.any((p <= 0) | (p > 1)):
        raise ValueError("Require strictly positive probabilities up to one")
    left, right = ids[pairs(edges, len(ids))].T
    included = np.random.default_rng(count(seed, "seed")).random(len(p)) < p
    joint = np.where(left == right, p[left], p[left] * p[right])
    if (joint <= 0).any() or not np.isfinite(1 / joint).all():
        raise ValueError("Inverse probability overflow")
    chosen = np.flatnonzero(included[left] & included[right])
    return chosen, 1 / joint[chosen]
