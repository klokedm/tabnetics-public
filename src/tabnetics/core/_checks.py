"""Input checks shared by decision rules on fixed, aligned predictions."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np


def number(value, name, low=-np.inf, high=np.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be finite and real")
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(value)


def count(value, name, low=0, high=None) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < low
        or (high is not None and value > high)
    ):
        raise ValueError(f"Invalid integer {name}")
    return int(value)


def real_array(data, name, ndim=1, *, shape=None) -> np.ndarray:
    values = np.asarray(data)
    if (
        np.ma.isMaskedArray(data)
        or values.ndim != ndim
        or not values.size
        or values.dtype.kind not in "iuf"
        or values.dtype.itemsize > 8
        or (shape is not None and values.shape != shape)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Expected finite, unmasked and aligned {name}")
    if values.dtype.kind in "iu" and (
        values.min().item() < -(2**53) or values.max().item() > 2**53
    ):
        raise ValueError(f"Integer values in {name} exceed exact floating-point range")
    return values.astype(float, copy=False)


def unit_mass(weights, size) -> np.ndarray:
    if weights is None:
        return np.full(size, 1 / size)
    w = real_array(weights, "weights", shape=(size,))
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError("Weights need nonnegative values and positive total mass")
    w = w / w.max()
    return w / w.sum()


def probabilities(data, *, shape=None) -> np.ndarray:
    p = real_array(data, "probabilities", 2, shape=shape)
    if (
        p.shape[1] < 2
        or p.min() < 0
        or p.max() > 1
        or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError(
            "Expected complete probability rows in the declared class order"
        )
    return p


def class_codes(labels, shape) -> np.ndarray:
    y = np.asarray(labels)
    if (
        np.ma.isMaskedArray(labels)
        or y.dtype.kind not in "iu"
        or y.shape != (shape[0],)
        or np.any(y < 0)
        or np.any(y >= shape[1])
    ):
        raise ValueError("Expected one integer class index per probability row")
    return y.astype(np.intp, copy=False)
