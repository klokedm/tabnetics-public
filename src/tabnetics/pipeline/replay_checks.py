"""Opt-in numerical checks for trusted, already decoded scores and transforms.

Nothing here loads a model, changes a fitted recipe or relaxes a bundle schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.special import expit, softmax

from tabnetics.core._checks import real_array
from tabnetics.pipeline._training_units import codes


def _identity(values):
    if np.unique(codes(values)).size != len(values):
        raise ValueError("Duplicate coordinate or class")
    return tuple((type(v), v) for v in np.asarray(values).tolist())


@dataclass(frozen=True)
class Coordinates:
    """Feature order and the identity of the complete pre-scaling input contract.

    This identity must include the fill state, encoding, masks and units. The
    two centers and scales may differ, but the raw values must be identical.
    """

    features: tuple
    input_identity: str
    center: tuple[float, ...]
    scale: tuple[float, ...]

    def _values(self):
        if not isinstance(self.input_identity, str) or not self.input_identity.strip():
            raise ValueError("Require a nonempty pre-scaling input identity")
        cols = _identity(self.features)
        u = real_array(self.center, "center", shape=(len(cols),))
        s = real_array(self.scale, "scale", shape=u.shape)
        if s.min() <= 0:
            raise ValueError("Scaling requires strictly positive denominators")
        return cols, u, s


def transport_affine(coef, intercept, *, old: Coordinates, new: Coordinates):
    """Express a fixed affine head in new centered/scaled coordinates."""
    a, u, s = old._values()
    b, v, t = new._values()
    if a != b or old.input_identity != new.input_identity:
        raise ValueError("Feature order or pre-scaling input differs")
    w = real_array(coef, "coefficient matrix", 2)
    if w.shape[1] != len(u):
        raise ValueError("Coefficient width mismatch")
    bias = real_array(intercept, "intercept", shape=(len(w),))
    with np.errstate(over="raise", invalid="raise"):
        return w * (t / s), bias + w @ ((v - u) / s)


@dataclass(frozen=True)
class LinearHead:
    """Trusted binary sigmoid (one row) or multiclass softmax parameters."""

    features: tuple
    classes: tuple
    coef: tuple[tuple[float, ...], ...]
    intercept: tuple[float, ...]


def linear_ensemble(X, heads, weights, *, features, classes, output="probabilities"):
    """Run a complete roster or stop strictly decided labels on individual rows.

    Only plain frozen linear heads on the same finite numeric input are
    accepted. All heads are checked before any label can be finalized.
    Probabilities always use the full computation. The returned second array
    counts evaluated heads per row.
    """
    if output not in ("labels", "probabilities"):
        raise ValueError("Unknown output")
    x = real_array(X, "input", 2)
    ids, labels = _identity(features), _identity(classes)
    k = len(labels)
    if len(ids) != x.shape[1] or k < 2:
        raise ValueError("Invalid feature or class count")
    heads = tuple(heads)
    w = real_array(weights, "weights", shape=(len(heads),))
    if w.min() < 0 or abs(w.sum() - 1) > 1e-12:
        raise ValueError("Expected convex weights")
    rows = 1 if k == 2 else k
    members = []
    largest = np.max(np.abs(x), axis=0)
    for h in heads:
        if (
            not isinstance(h, LinearHead)
            or _identity(h.features) != ids
            or _identity(h.classes) != labels
        ):
            raise ValueError("Missing or incompatible ensemble member")
        coef = real_array(h.coef, "coefficients", 2, shape=(rows, len(ids)))
        intercept = real_array(h.intercept, "intercept", shape=(rows,))
        with np.errstate(over="ignore"):
            bound = np.abs(coef) @ largest + np.abs(intercept)
        if np.any(bound >= np.finfo(float).max / 4):
            raise ValueError("Rescale scores before replay")
        members.append((coef, intercept))
    # Deterministic per-row reduction independent of how many other rows exit.
    active = np.arange(len(x))
    scores = np.zeros((len(x), k))
    steps = np.zeros(len(x), dtype=int)
    suffix = np.cumsum(w[::-1])[::-1]
    tol = 16 * len(w) * np.finfo(float).eps
    for i, (coef, intercept) in enumerate(members):
        z = np.einsum("ij,kj->ik", x[active], coef, optimize=False) + intercept
        if k == 2:
            p = expit(z[:, 0])
            probs = np.column_stack([1 - p, p])
        else:
            probs = softmax(z, axis=1)
        scores[active] += w[i] * probs
        steps[active] += 1
        if output == "labels" and i + 1 < len(members):
            pair = np.partition(scores[active], -2, axis=1)[:, -2:]
            determined = pair[:, 1] - pair[:, 0] > suffix[i + 1] + tol
            active = active[~determined]
            if not len(active):
                break
    if output == "labels":
        return np.asarray(classes)[scores.argmax(axis=1)], steps
    return scores, steps


def reachable_leaves(
    lower, upper, *, feature, left, right, threshold_lower, threshold_upper
):
    """Reachable leaf indices in a binary tree with interval splits.

    Node zero is the root. Both children of a leaf must be -1. Closed left,
    open right. Inclusion can be conservative for repeated features because
    the traversal does not intersect constraints from previous nodes.
    """
    a = real_array(lower, "input lower", 2)
    b = real_array(upper, "input upper", 2, shape=a.shape)
    low = real_array(threshold_lower, "lower thresholds")
    high = real_array(threshold_upper, "upper thresholds", shape=low.shape)
    if np.any(a > b) or np.any(low > high):
        raise ValueError("Reversed intervals")
    n = len(low)
    arrays = []
    for part in (feature, left, right):
        raw = np.asarray(part)
        if np.ma.isMaskedArray(part) or raw.dtype.kind not in "iu" or raw.shape != (n,):
            raise ValueError("Require integer feature and child indices")
        arrays.append(raw.tolist())
    features, lhs, rhs = arrays
    pending = [0]
    seen = set()
    while pending:
        j = pending.pop()
        if j in seen or not 0 <= j < n:
            raise ValueError("Cycle, repeated child or invalid node")
        seen.add(j)
        if lhs[j] == rhs[j] == -1:
            continue
        if not 0 <= features[j] < a.shape[1] or min(lhs[j], rhs[j]) < 0:
            raise ValueError("Invalid split feature or child")
        pending.extend([rhs[j], lhs[j]])
    if len(seen) != n:
        raise ValueError("Unreachable tree nodes")
    results = []
    for lo, hi in zip(a, b, strict=True):
        leaves = []
        pending = [0]
        while pending:
            j = pending.pop()
            if lhs[j] == -1:
                leaves.append(j)
                continue
            t = features[j]
            if hi[t] > low[j]:
                pending.append(rhs[j])
            if lo[t] <= high[j]:
                pending.append(lhs[j])
        results.append(tuple(leaves))
    return tuple(results)


def affine_swap(a, b, c, d, *, gain):
    """Signed score difference A(B(x)) minus B(A(x)) after a linear suffix.

    Return one term per coordinate. Sum for the total difference or sum
    absolute terms for a bound that does not rely on cancellation.
    """
    a = real_array(a, "first slope")
    b, c, d, g = (real_array(v, "affine term", shape=a.shape) for v in (b, c, d, gain))
    with np.errstate(over="raise", invalid="raise"):
        return g * (b * (1 - c) + d * (a - 1))


def stored_correction(
    delta, *, stored_full, stored_reference, full_error, reference_error
):
    """Check a stored additive correction against absolute rounding budgets.

    Ratios are None at zero correction. Validate the observed discrepancy
    using exact binary ratios. The strict comparison is made before rounding.
    """
    d = real_array(delta, "correction")
    a, b, e, f = (
        real_array(v, "replay values", shape=d.shape)
        for v in (stored_full, stored_reference, full_error, reference_error)
    )
    if min(e.min(), f.min()) < 0:
        raise ValueError("Negative error budget")
    result = []
    for row in zip(d, a, b, e, f, strict=True):
        change, full, base, u, v = map(Fraction, map(float, row))
        amount = abs(change)
        budget = u + v
        observed = full - base
        if abs(observed - change) > budget:
            raise ValueError("Observed discrepancy exceeds supplied error bounds")
        ratio = None
        if amount:
            # Round the displayed interval outwards as well.
            lo = max(
                0.0, float(np.nextafter(float((amount - budget) / amount), -np.inf))
            )
            hi = float(np.nextafter(float((amount + budget) / amount), np.inf))
            ratio = (lo, hi)
        result.append(
            {
                "sign_protected": amount > budget,
                "ratio_interval": ratio,
                "stored_change": float(observed),
            }
        )
    return result
