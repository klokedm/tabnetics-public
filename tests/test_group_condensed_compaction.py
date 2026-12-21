"""Exact prechange distance/linkage reference and checked ownership witnesses."""

import warnings

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage

from tabnetics.feature_selection.methods import group_fs as module


def reference(correlation, threshold=0.7, maximum=50):
    clean = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    square = np.clip(1.0 - np.abs(clean), 0.0, 2.0)
    values = np.asarray([square[i, j] for i in range(square.shape[0])
                         for j in range(i + 1, square.shape[1])], dtype=float)
    labels = np.asarray(fcluster(linkage(values, method="average"),
        t=float(np.clip(threshold, 0.01, 1.99)), criterion="distance"), dtype=int) - 1
    maximum = int(max(2, maximum))
    next_label = int(labels.max()) + 1
    for group in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == group)
        for start in range(maximum, len(members), maximum):
            labels[members[start:start + maximum]] = next_label
            next_label += 1
    return values, labels


@pytest.mark.parametrize("width", [2, 3, 8, 31, 65])
@pytest.mark.parametrize("kind", ["random", "ties", "constant", "nonfinite", "near_perfect"])
def test_native_compaction_exact_values_labels_and_unread_rows(width, kind, monkeypatch):
    X = np.random.default_rng(333).normal(size=(27, width))
    if kind == "ties":
        X[:, 1:] = X[:, [0]] * np.where(np.arange(width - 1) % 2, -1, 1)
    elif kind == "constant":
        X[:, ::2] = 3
    elif kind == "nonfinite":
        X[0, 0], X[1, 1] = np.nan, np.inf
    elif kind == "near_perfect":
        X[:, 1] = -X[:, 0] + 1e-13 * X[:, 1]
    before = X.copy()
    original_corrcoef, original_nan, original_clip = np.corrcoef, np.nan_to_num, np.clip
    with np.errstate(invalid="ignore", divide="ignore"):
        frozen = original_corrcoef(X, rowvar=False)
    expected_distances, expected_labels = reference(frozen, threshold=2.5, maximum=2)
    observed = {}
    rows = []

    def correlation(*args, **kwargs):
        value = original_corrcoef(*args, **kwargs)
        assert type(value) is np.ndarray and value.flags.owndata and value.flags.c_contiguous
        observed["owner_id"] = id(value)
        observed["start"] = value.ctypes.data
        observed["end"] = value.ctypes.data + value.nbytes
        return value

    def sanitize(values, *args, **kwargs):
        i = len(rows)
        np.testing.assert_array_equal(values, frozen[i, i + 1:])
        rows.append(i)
        return original_nan(values, *args, **kwargs)

    def clip(values, *args, **kwargs):
        result = original_clip(values, *args, **kwargs)
        if np.ndim(values) == 1:
            # Fully materialized RHS cannot point inside the live corr owner.
            if result.size:
                assert not observed["start"] <= result.ctypes.data < observed["end"]
        return result

    def cluster(values, **kwargs):
        assert id(values) == observed["owner_id"]  # Actual resize, not fallback.
        assert values.shape == (width * (width - 1) // 2,)
        assert values.dtype == np.float64 and values.flags.owndata and values.base is None
        np.testing.assert_array_equal(values, expected_distances)
        return linkage(values, **kwargs)

    monkeypatch.setattr(module.np, "corrcoef", correlation)
    monkeypatch.setattr(module.np, "nan_to_num", sanitize)
    monkeypatch.setattr(module.np, "clip", clip)
    monkeypatch.setattr(module, "linkage", cluster)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        labels = module.discover_feature_groups(X, distance_threshold=2.5, max_group_size=2)
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_array_equal(X, before)
    assert rows == list(range(width))


@pytest.mark.parametrize("layout", ["fortran", "nonowning", "strided", "readonly", "float32", "subclass"])
def test_ineligible_correlation_layout_uses_allocated_numerically_exact_fallback(layout, monkeypatch):
    X = np.random.default_rng(12).normal(size=(21, 9))
    before = X.copy()
    base = np.corrcoef(X, rowvar=False)
    base[0, 1] = np.nan
    base[0, 2] = np.inf
    if layout == "fortran":
        corr = np.array(base, order="F")
    elif layout == "nonowning":
        corr = base.view()
    elif layout == "strided":
        corr = np.zeros((18, 18), dtype=float)[::2, ::2]
        corr[:] = base
    elif layout == "readonly":
        corr = base.copy()
        corr.setflags(write=False)
    elif layout == "float32":
        corr = base.astype(np.float32)
    else:
        class CorrelationArray(np.ndarray):
            pass
        corr = base.view(CorrelationArray)
    expected_values, expected_labels = reference(np.asarray(corr), threshold=-1, maximum=3)
    original_shape = corr.shape
    def cluster(values, **kwargs):
        assert not np.shares_memory(values, corr)
        assert values.flags.owndata and values.dtype == np.float64
        np.testing.assert_array_equal(values, expected_values)
        return linkage(values, **kwargs)
    monkeypatch.setattr(module.np, "corrcoef", lambda *args, **kwargs: corr)
    monkeypatch.setattr(module, "linkage", cluster)
    np.testing.assert_array_equal(module.discover_feature_groups(X, distance_threshold=-1, max_group_size=3), expected_labels)
    assert corr.shape == original_shape
    np.testing.assert_array_equal(X, before)


def test_external_alias_blocks_resize_and_uses_safe_prefix_copy(monkeypatch):
    X = np.random.default_rng(99).normal(size=(20, 11))
    # Strong owner alias forces real ndarray.resize(refcheck=True) refusal.
    corr = np.corrcoef(X, rowvar=False)
    alias = corr.view()
    pointer, shape = alias.ctypes.data, alias.shape
    expected_values, expected_labels = reference(corr)
    def cluster(values, **kwargs):
        assert id(values) != id(corr)
        assert values.flags.owndata and not np.shares_memory(values, corr)
        np.testing.assert_array_equal(values, expected_values)
        return linkage(values, **kwargs)
    monkeypatch.setattr(module.np, "corrcoef", lambda *args, **kwargs: corr)
    monkeypatch.setattr(module, "linkage", cluster)
    np.testing.assert_array_equal(module.discover_feature_groups(X), expected_labels)
    assert corr.shape == shape and alias.shape == shape and alias.ctypes.data == pointer
    # The corr scratch prefix was compacted, but aliases remain valid and were
    # neither resized behind their backs nor handed to SciPy as stale views.
    np.testing.assert_array_equal(alias.ravel()[:len(expected_values)], expected_values)
