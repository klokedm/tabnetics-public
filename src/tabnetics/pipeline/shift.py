"""Aggregate diagnostics for two independent batches from a frozen workflow."""

from __future__ import annotations

import numpy as np
from pandas import RangeIndex
from scipy.stats import hypergeom

from tabnetics.core._checks import count, number, probabilities

from .joint_bundle import numeric_input
from .resampling import typed_scalar_key


def _positional(index):
    return (
        isinstance(index, RangeIndex)
        and index.name is None
        and index.start == 0
        and index.step == 1
    )


def _index(X, proba):
    result = None
    for data in (X, proba):
        index = getattr(data, "index", None)
        if index is None or callable(index):
            continue
        if index.nlevels != 1 or not index.is_unique or index.hasnans:
            raise ValueError("Expected distinct nonmissing row identifiers")
        if result is not None and (
            result.dtype != index.dtype or not result.equals(index)
        ):
            raise ValueError("Input and probability rows must be in the same order")
        # A fresh default index is just row position within its own batch.
        if result is None or _positional(result):
            result = index
    return None if _positional(result) else result


def _check_batches(X_reference, X_query, reference_proba, query_proba):
    for ref, query in ((X_reference, X_query), (reference_proba, query_proba)):
        if ref is not None and (
            ref is query
            or (
                isinstance(ref, np.ndarray)
                and isinstance(query, np.ndarray)
                and np.shares_memory(ref, query)
            )
        ):
            raise ValueError("Use disjoint reference and query batches")
    a = _index(X_reference, reference_proba)
    b = _index(X_query, query_proba)
    if a is not None and b is not None and len(a.intersection(b)):
        raise ValueError("Overlapping reference and query row identifiers")


def _inputs(matrix):
    # Preserve the order of large integer measurements when converting to
    # the joint predictor's numeric representation. Rounding can create ties.
    raw = np.asarray(matrix)
    if (
        raw.dtype.kind in "iu"
        and raw.size
        and (int(raw.min()) < -(2**53) or int(raw.max()) > 2**53)
    ):
        raise ValueError("Integer inputs exceed exact floating-point range")
    return numeric_input(matrix)


def _classes(matrix):
    columns = getattr(matrix, "columns", None)
    if columns is None:
        return None
    if (
        columns.nlevels != 1
        or not columns.is_unique
        or columns.hasnans
        or any(isinstance(c, str) and not c.strip() for c in columns)
    ):
        raise ValueError("Expected distinct nonmissing class columns")
    return tuple(map(typed_scalar_key, columns))


def _tails(a, b, n, m):
    """Double the smaller inclusive conditional tail, with a fixed pooled event."""
    # The reference count and query count sum to a+b. Evaluating the lower
    # tail in each batch avoids subtracting a near-unit CDF in the rare tail.
    size, hits = n + m, a + b
    left = hypergeom.cdf(a, size, hits, n)
    right = hypergeom.cdf(b, size, hits, m)
    p = np.minimum(left, right) * 2
    if not np.isfinite(p).all():
        raise ArithmeticError("Nonfinite hypergeometric probability")
    return np.clip(p, np.finfo(float).tiny, 1)


def _quartile_counts(reference, query, columns, sizes):
    """Event counts at three pooled splits, using only observed measurements."""
    counts = np.empty((len(columns), 3), dtype=np.int64)
    other = np.empty_like(counts)
    # Bound simultaneous sorts on very wide matrices. NumPy sorts NaN last.
    width = max(1, 1_000_000 // (len(reference) + len(query)))
    for start in range(0, len(columns), width):
        block = slice(start, start + width)
        a = reference[:, columns[block]].T
        b = query[:, columns[block]].T
        pooled = np.concatenate((a, b), axis=1)
        pooled.sort(axis=1)
        total = sizes[block]
        for j in range(3):
            target = total * (j + 1)
            pivot = pooled[np.arange(len(total)), (target - 1) // 4, None]
            lower_a = (a < pivot).sum(axis=1)
            lower_b = (b < pivot).sum(axis=1)
            upper_a = (a <= pivot).sum(axis=1)
            upper_b = (b <= pivot).sum(axis=1)
            # Keep ties together. Use the closest nontrivial pooled split,
            # preferring the inclusive side when both are equally close.
            lo = lower_a + lower_b
            hi = upper_a + upper_b
            strict = (lo > 0) & ((hi == total) | (target - 4 * lo < 4 * hi - target))
            counts[block, j] = np.where(strict, lower_a, upper_a)
            other[block, j] = np.where(strict, lower_b, upper_b)
    return counts, other


def _family(reference, query, n, m, *, missing, minimum, families, alpha):
    """Compare one family. n and m count nonmissing observations per column."""
    size = reference.shape[1]
    if missing:
        observed_a, observed_b = n, m
        n = np.full(size, len(reference))
        m = np.full(size, len(query))
    cols = np.flatnonzero((n >= minimum) & (m >= minimum))
    result = {
        "status": "tested" if len(cols) == size else "partial",
        "tested": len(cols),
        "insufficient": size - len(cols),
        "flagged": 0,
        "min_adjusted_p": None,
        "top": [],
    }
    if not len(cols):
        result["status"] = "insufficient"
        return result
    n, m = n[cols], m[cols]
    if missing:
        a = (n - observed_a[cols])[:, None]
        b = (m - observed_b[cols])[:, None]
    else:
        a, b = _quartile_counts(reference, query, cols, n + m)
    p = _tails(a, b, n[:, None], m[:, None])
    # Bonferroni across families, all declared dimensions (including those
    # skipped) and all three quartile looks even when cutoffs coincide.
    best = p.argmin(axis=1)
    adjusted = np.minimum(
        1, p[np.arange(len(cols)), best] * families * size * p.shape[1]
    )
    flagged = np.flatnonzero(adjusted <= alpha)
    result["flagged"] = len(flagged)
    result["min_adjusted_p"] = float(adjusted.min())
    for i in flagged[np.argsort(adjusted[flagged], kind="stable")[:5]]:
        j = best[i]
        result["top"].append(
            {
                "column": int(cols[i]),
                "adjusted_p": float(adjusted[i]),
                "quartile": None if missing else int(j + 1),
                "reference_rows": int(n[i]),
                "query_rows": int(m[i]),
                "reference_fraction": float(a[i, j] / n[i]),
                "query_fraction": float(b[i, j] / m[i]),
            }
        )
    return result


def _predictions(p, minimum, fraction):
    counts = np.bincount(p.argmax(axis=1), minlength=p.shape[1])
    peak = p.max(axis=1)
    dominant = float(counts.max() / len(p))
    saturated = float((peak >= 1 - 1e-12).mean())
    supported = len(p) >= minimum
    return {
        "counts": counts.tolist(),
        "dominant_fraction": dominant,
        "saturated_fraction": saturated,
        "tied_fraction": float(((p == peak[:, None]).sum(axis=1) > 1).mean()),
        "dominant": dominant >= fraction if supported else None,
        "saturated": saturated >= fraction if supported else None,
    }


def assess_batch_shift(
    X_reference,
    X_query,
    *,
    reference_proba=None,
    query_proba=None,
    alpha: float = 0.05,
    min_samples: int = 10,
    collapse_fraction: float = 0.95,
) -> dict:
    """Compare two independent unlabeled batches, without changing predictions.

    Supply dense numeric matrices in the same column order. NaN marks a
    missing value. Optional probability matrices must come from the same
    frozen model on both batches, with rows aligned and classes in the
    same order. Prefer named columns. Positional arrays carry no identities.

    Test marginal changes in observed values, missingness and optionally
    class probabilities. Use the same frozen representation for both
    batches. Use independent samples of identically distributed units
    within each batch. Reserve reference units outside fitting and
    calibration. The per-call Bonferroni correction covers all tested
    margins. Repeated monitoring needs its own error budget. Conditional
    changes in outcomes can be invisible to any of these checks.

    The report holds aggregate counts and at most five flagged columns
    per family, identified by zero-based positions. A statistical decision
    of None means every family lacked support. Dominance and saturation
    warnings are descriptive and do not enter the tests. See the evaluation
    and replay guide for assumptions and interpretation.
    """
    level = number(alpha, "alpha", 0, 1)
    minimum = count(min_samples, "min_samples", 2)
    fraction = number(collapse_fraction, "collapse_fraction", 0.5, 1)
    if not 0 < level < 1:
        raise ValueError("alpha must be strictly between zero and one")
    if fraction == 0.5:
        raise ValueError("collapse_fraction must exceed one half")
    if (reference_proba is None) != (query_proba is None):
        raise ValueError("Provide both probability matrices or neither")
    ref, names = _inputs(X_reference)
    query, other = _inputs(X_query)
    if names != other or ref.shape[1] != query.shape[1]:
        raise ValueError("Both inputs require identical feature columns and order")
    _check_batches(X_reference, X_query, reference_proba, query_proba)
    config = {
        "minimum": minimum,
        "families": 2 if reference_proba is None else 3,
        "alpha": level,
    }
    outputs = predictions = None
    if reference_proba is not None:
        if _classes(reference_proba) != _classes(query_proba):
            raise ValueError("Both probability matrices require identical class order")
        a = probabilities(reference_proba)
        if len(a) != len(ref):
            raise ValueError("Expected one probability row per reference row")
        b = probabilities(query_proba, shape=(len(query), a.shape[1]))
        outputs = _family(
            a,
            b,
            np.full(a.shape[1], len(a)),
            np.full(b.shape[1], len(b)),
            missing=False,
            **config,
        )
        predictions = {
            "reference": _predictions(a, minimum, fraction),
            "query": _predictions(b, minimum, fraction),
        }
    n = len(ref) - np.isnan(ref).sum(axis=0)
    m = len(query) - np.isnan(query).sum(axis=0)
    values = _family(ref, query, n, m, missing=False, **config)
    missingness = _family(ref, query, n, m, missing=True, **config)
    tests = [values, missingness] + ([] if outputs is None else [outputs])
    tested = any(family["tested"] for family in tests)
    partial = any(family["insufficient"] for family in tests)
    return {
        "status": "insufficient" if not tested else "partial" if partial else "tested",
        "shift_detected": any(family["flagged"] for family in tests)
        if tested
        else None,
        "reference_rows": len(ref),
        "query_rows": len(query),
        "n_features": ref.shape[1],
        "alpha": level,
        "min_samples": minimum,
        "collapse_fraction": fraction,
        "values": values,
        "missingness": missingness,
        "probabilities": outputs,
        "predictions": predictions,
    }
