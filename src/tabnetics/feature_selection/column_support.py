"""Input validation and portable column projection for fitted feature controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.validation import check_array, check_is_fitted

from tabnetics.core.rank_geometry import classification_labels

from .rank_fusion import _indices, _positive_integer


def _columns(X):
    if not hasattr(X, "columns"):
        return None
    names = tuple(X.columns)
    if len(set(names)) != len(names) or not all(
        isinstance(s, str) and s for s in names
    ):
        raise ValueError("Expected distinct nonempty string column names")
    return names


def _matrix(X, allow_nan=False):
    if np.ma.isMaskedArray(X):
        raise ValueError("Masked feature arrays are unsupported")
    a = check_array(X, dtype=None, ensure_all_finite="allow-nan" if allow_nan else True)
    if a.dtype.kind not in "biuf" or a.dtype.itemsize > 8:
        raise ValueError("Expected dense numeric features")
    if a.dtype.kind in "iu" and (a.max().item() > 2**53 or a.min().item() < -(2**53)):
        raise ValueError("Integer coordinates must be exactly representable")
    return a.astype(float, copy=False)


def _aligned(X, *vectors):
    index = None
    for v in (X, *vectors):
        if v is None:
            continue
        if np.ma.isMaskedArray(v):
            raise ValueError("Masked inputs are unsupported")
        ids = getattr(v, "index", None)
        if ids is not None and not callable(ids):
            if not ids.is_unique or (index is not None and not index.equals(ids)):
                raise ValueError("Expected unique, aligned row IDs")
            index = ids


def _weights(weights, n):
    if weights is None:
        return np.ones(n)
    v = np.asarray(weights)
    if (
        v.dtype.kind not in "iuf"
        or v.dtype.itemsize > 8
        or v.shape != (n,)
        or not np.isfinite(v).all()
        or np.any(v <= 0)
    ):
        raise ValueError("Expected one finite positive weight per row")
    return v.astype(float)


def _centered(values, weights):
    """Weighted zero-mean unit columns in square-root weight coordinates."""
    scale = np.max(np.abs(values), axis=0)
    z = values / np.where(scale == 0, 1, scale)
    z = (z - weights @ z) * np.sqrt(weights[:, None])
    norm = np.linalg.norm(z, axis=0)
    active = (values.max(axis=0) > values.min(axis=0)) & (norm > 0)
    z[:, ~active] = 0
    return z / np.where(active, norm, 1)


@dataclass(frozen=True)
class _Support:
    width: int
    names: tuple[str, ...] | None
    indices: tuple[int, ...]
    allow_nan: bool

    def transform(self, X):
        """Apply the training column mask, in original column order."""
        if _columns(X) != self.names:
            raise ValueError("Expected the same column names and order as training")
        data = _matrix(X, self.allow_nan)
        if data.shape[1] != self.width:
            raise ValueError("Feature width differs from training")
        return data[:, self.indices]


def load_feature_selection(bundle: dict) -> _Support:
    """Load an inference-only, JSON-compatible column mask, without any fitting."""
    if (
        not isinstance(bundle, dict)
        or set(bundle) != {"schema", "width", "names", "indices", "allow_nan"}
        or bundle["schema"] != "tabnetics.column_selection.v1"
        or type(bundle["allow_nan"]) is not bool
        or type(bundle["indices"]) is not list
    ):
        raise ValueError("Invalid column selection bundle")
    width = _positive_integer(bundle["width"], "width")
    names = bundle["names"]
    if names is not None:
        if (
            type(names) is not list
            or len(names) != width
            or not all(isinstance(s, str) and s for s in names)
            or len(set(names)) != width
        ):
            raise ValueError("Invalid column names")
        names = tuple(names)
    indices = tuple(_indices(bundle["indices"], width))
    if indices != tuple(sorted(indices)):
        raise ValueError("Expected indices in original column order")
    return _Support(width, names, indices, bundle["allow_nan"])


class _ColumnSelector(SelectorMixin, BaseEstimator):
    def _training(self, X, y, weights=None, groups=None, *, allow_nan=False):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        _aligned(X, y, weights, groups)
        _columns(X)
        data = _matrix(X, allow_nan)
        labels = classification_labels(y)
        classes, codes = np.unique(labels, return_inverse=True)
        if len(labels) != len(data) or len(classes) < 2:
            raise ValueError("Expected one label per row and at least two classes")
        return data, classes, codes, _weights(weights, len(labels))

    def _finish(self, X, width, classes, order, *, allow_nan=False):
        self.n_features_in_ = width
        names = _columns(X)
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        self.classes_ = classes
        self.selection_order_ = np.asarray(order, dtype=int)
        self._support_ = _Support(
            width, names, tuple(sorted(map(int, order))), allow_nan
        )
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "_support_")

    def _get_support_mask(self):
        check_is_fitted(self, "_support_")
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[list(self._support_.indices)] = True
        return mask

    def transform(self, X):
        """Select original columns. No fitting or scoring occurs on query rows."""
        check_is_fitted(self, "_support_")
        return self._support_.transform(X)

    def to_bundle(self) -> dict:
        """Export the inference support only. No training examples or labels."""
        check_is_fitted(self, "_support_")
        s = self._support_
        return {
            "schema": "tabnetics.column_selection.v1",
            "width": s.width,
            "names": None if s.names is None else list(s.names),
            "indices": list(s.indices),
            "allow_nan": s.allow_nan,
        }
