"""Constrained augmentations on an already isolated training partition."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tabnetics.core._checks import class_codes, number, real_array

from ._training_units import aligned, codes, masses, pairs


@dataclass(frozen=True)
class AugmentedTraining:
    """Ancestors index original rows. Each output weight is the sum of its two debits."""

    X: np.ndarray
    y: np.ndarray
    sample_weight: np.ndarray
    ancestors: np.ndarray
    debits: np.ndarray
    unit_ids: np.ndarray
    diagnostics: dict


def _training(X, y, units, sample_weight):
    aligned(X, y, units, sample_weight)
    data = real_array(X, "training matrix", 2)
    n = len(data)
    codes(units, n)
    codes(y, n)
    return data, np.asarray(y), np.asarray(units), masses(sample_weight, n)


def _assemble(training, rows, labels, ancestors, debits, **info):
    data, y, units, w = training
    n = len(data)
    if not len(rows):
        raise ValueError("No admissible training examples")
    if not np.isfinite(rows).all() or not np.isfinite(debits).all():
        raise ValueError("Nonfinite augmentation")
    spent = np.bincount(ancestors.ravel(), weights=debits.ravel(), minlength=n)
    if np.any(spent > w * (1 + 1e-14)) or np.any(debits < 0):
        raise ValueError("Ancestor mass exceeded")
    rest = np.maximum(0, w - spent)
    ids = np.flatnonzero(rest > 0)
    lineage = np.vstack([np.column_stack((ids, ids)), ancestors])
    shares = np.vstack([np.column_stack((rest[ids], np.zeros(len(ids)))), debits])
    amount = shares.sum(axis=1)
    if np.any(amount <= 0) or not np.allclose(
        np.bincount(lineage.ravel(), weights=shares.ravel(), minlength=n),
        w,
        atol=0,
        rtol=1e-13,
    ):
        raise ValueError("Invalid training mass after redistribution")
    return AugmentedTraining(
        np.vstack((data[ids], rows)),
        np.concatenate((y[ids], labels)),
        amount,
        lineage,
        shares,
        units,
        {
            "units": len(np.unique(units)),
            "generated": len(rows),
            "retained": len(ids),
            **info,
        },
    )


def _siblings(training, edges, t, fraction, *, soft=False, **info):
    x, y, _, w = training
    p = number(fraction, "fraction", 0, 1)
    if not p or not len(edges):
        raise ValueError("No eligible pair mass")
    a, b = edges.T
    if not soft and np.any(y[a] != y[b]):
        raise ValueError("Expected same-class pairs")
    move = p * np.minimum(w[a], w[b])
    parents = np.vstack([edges, edges[:, ::-1]])
    i, j = parents.T
    amounts = np.tile(move, 2)
    debits = amounts[:, None] * np.array([1 - t, t])
    rows = (1 - t) * x[i] + t * x[j]
    labels = (1 - t) * y[i] + t * y[j] if soft else y[i]
    return _assemble(training, rows, labels, parents, debits, **info)


def contract_pairs(
    X, y, edges, *, units, shrink: float, fraction: float, sample_weight=None
):
    """Redistribute matched mass to a same-class contracted pair without collapsing a direction."""
    training = _training(X, y, units, sample_weight)
    x = training[0]
    links = pairs(edges, len(x), disjoint=True)
    r = number(shrink, "shrink", 0, 1)
    result = _siblings(training, links, (1 - r) / 2, fraction)
    if fraction == 1:
        # An entire class may lose a direction even when other classes preserve it.
        for label in np.unique(training[1]):
            a = x[training[1] == label]
            b = result.X[result.y == label]
            if np.linalg.matrix_rank(a - a.mean(axis=0)) > np.linalg.matrix_rank(
                b - b.mean(axis=0)
            ):
                raise ValueError("Contraction loses within-class affine rank")
    return result


def quadratic_mix(
    X,
    y,
    edges,
    *,
    units,
    quadratic,
    t: float,
    max_error: float,
    fraction: float,
    sample_weight=None,
):
    """Mix class distributions under a fixed scalar quadratic logit on the supplied coordinates.

    The output labels are distributions in contiguous class code order.
    Linear and constant terms cancel from the chord error.
    """
    x, y, u, w = _training(X, y, units, sample_weight)
    n, d = x.shape
    q = real_array(quadratic, "quadratic matrix", 2, shape=(d, d))
    links = pairs(edges, n, disjoint=True)
    t = number(t, "mixing fraction", 0, 1)
    if not 0 < t < 1:
        raise ValueError("Expected interior interpolation")
    limit = number(max_error, "chord budget", 0)
    delta = x[links[:, 0]] - x[links[:, 1]]
    error = np.abs(np.sum((delta @ q) * delta, axis=1)) * t * (1 - t)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite chord errors")
    k = len(np.unique(y))
    classes = class_codes(y, (n, k))
    targets = np.eye(k)[classes]
    keep = error <= limit
    return _siblings(
        (x, targets, u, w),
        links[keep],
        t,
        fraction,
        soft=True,
        rejected=int((~keep).sum()),
    )


def prototype_mix(
    X, y, edges, *, units, margin: float, t: float, fraction: float, sample_weight=None
):
    """Keep segments whose endpoints clear every fixed rival class prototype."""
    training = _training(X, y, units, sample_weight)
    x, y, _, w = training
    links = pairs(edges, len(x), disjoint=True)
    if np.any(y[links[:, 0]] != y[links[:, 1]]) or len(np.unique(y)) < 2:
        raise ValueError("Require same-class pairs and rival classes")
    threshold = number(margin, "margin", 0)
    t = number(t, "mixing fraction", 0, 1)
    if not 0 < t < 1:
        raise ValueError("Expected interior interpolation")
    labels, inv = np.unique(y, return_inverse=True)
    centers = np.vstack(
        [np.average(x[y == a], weights=w[y == a], axis=0) for a in labels]
    )
    idx = links.ravel()
    home = inv[idx]
    own = np.sum((x[idx] - centers[home]) ** 2, axis=1)
    clear = np.ones(len(idx), bool)
    for i, center in enumerate(centers):
        gap = np.sum((x[idx] - center) ** 2, axis=1) - own
        clear &= (home == i) | (np.isfinite(gap) & (gap >= threshold))
    keep = clear.reshape(-1, 2).all(axis=1)
    return _siblings(training, links[keep], t, fraction, rejected=int((~keep).sum()))


def _views(training, indices, values, columns):
    x, y, _, w = training
    n_views = len(values)
    ids = np.tile(indices, n_views)
    rows = x[ids].copy()
    rows[:, columns] = np.vstack(values)
    return _assemble(
        training,
        rows,
        y[ids],
        np.column_stack((ids, ids)),
        np.column_stack((w[ids] / n_views, np.zeros(len(ids)))),
    )


def protected_jitter(
    X, y, *, units, columns, contrast, step: float, lower, upper, sample_weight=None
):
    """Use opposite perturbations in the null direction, shortening both at a shared box limit."""
    training = _training(X, y, units, sample_weight)
    x = training[0]
    cols = pairs([columns], x.shape[1], disjoint=True)[0]
    ab = real_array(contrast, "contrast", shape=(2,))
    direction = ab[::-1] * [1, -1]
    active = direction != 0
    if not active.any():
        raise ValueError("Zero contrast")
    lo = real_array(lower, "lower bounds", shape=(2,))
    hi = real_array(upper, "upper bounds", shape=(2,))
    values = x[:, cols]
    slack = np.minimum(values - lo, hi - values)
    if (slack < 0).any():
        raise ValueError("Original coordinates outside declared box")
    limit = np.min(slack[:, active] / np.abs(direction[active]), axis=1)
    size = np.minimum(limit, number(step, "step", 0))
    ids = np.flatnonzero(size > 0)
    if not len(ids):
        raise ValueError("No feasible nonzero perturbation")
    change = size[ids, None] * direction
    views = (values[ids] - change, values[ids] + change)
    for v in views:
        if (
            np.any(v < lo)
            or np.any(v > hi)
            or not np.allclose(v @ ab, values[ids] @ ab, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("Perturbation violated its training constraints")
    return _views(training, ids, views, cols)


def residual_orbit(
    X, y, *, units, columns, residuals, isotropic: bool, sample_weight=None
):
    """Rotate a caller-identified paired nuisance residual around the retained signal."""
    if isotropic is not True:
        raise ValueError("Explicit isotropic nuisance assumption required")
    aligned(X, residuals)
    training = _training(X, y, units, sample_weight)
    x = training[0]
    cols = pairs([columns], x.shape[1], disjoint=True)[0]
    r = real_array(residuals, "paired nuisance residuals", 2, shape=(len(x), 2))
    center = x[:, cols] - r
    quarter = r[:, ::-1] * [-1, 1]
    return _views(
        training,
        np.arange(len(x)),
        (x[:, cols], center + quarter, center - r, center - quarter),
        cols,
    )
