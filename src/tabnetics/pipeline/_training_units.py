"""Shared validation for explicitly scoped training partitions."""

from __future__ import annotations

import numpy as np

from tabnetics.core._checks import real_array


def aligned(*arrays):
    reference = None
    for a in arrays:
        index = getattr(a, "index", None)
        if index is None or callable(index):
            continue
        if not index.is_unique or (
            reference is not None and not reference.equals(index)
        ):
            raise ValueError("Expected unique aligned training row IDs")
        reference = index


def codes(labels, n=None):
    if (
        np.ma.isMaskedArray(labels)
        or np.ndim(labels) != 1
        or not len(labels)
        or (n is not None and len(labels) != n)
    ):
        raise ValueError("Expected one complete identifier per row")
    if isinstance(labels, (list, tuple)) or np.asarray(labels).dtype.kind == "O":
        kinds = {np.asarray(i).dtype.kind for i in labels}
        if len(kinds) != 1 or not kinds <= set("iufU"):
            raise ValueError("Expected homogeneous training identifiers")
        labels = list(labels)
    a = np.asarray(labels)
    if (
        a.dtype.kind not in "iufU"
        or (a.dtype.kind == "f" and not np.isfinite(a).all())
        or (a.dtype.kind == "U" and any(not v.strip() for v in a))
    ):
        raise ValueError("Missing or unsupported identifier")
    return np.unique(a, return_inverse=True)[1]


def masses(weights, n, *, allow_zero=False):
    if weights is None:
        return np.ones(n)
    w = real_array(weights, "training mass", shape=(n,))
    if (w < 0).any() or (not allow_zero and (w == 0).any()) or not 0 < w.sum() < np.inf:
        raise ValueError("Invalid training mass")
    return w.copy()


def pairs(edges, n, *, disjoint=False):
    a = np.asarray(edges)
    if (
        np.ma.isMaskedArray(edges)
        or a.ndim != 2
        or a.shape[1] != 2
        or not a.size
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or a.max() >= n
    ):
        raise ValueError("Expected in-range integer training pairs")
    if isinstance(edges, (tuple, list)) and any(
        isinstance(value, (bool, np.bool_)) for edge in edges for value in edge
    ):
        raise ValueError("Boolean endpoints are unsupported")
    if disjoint and len(np.unique(a)) != a.size:
        raise ValueError("Pairs must have distinct, disjoint endpoints")
    return a.astype(np.intp, copy=False)
