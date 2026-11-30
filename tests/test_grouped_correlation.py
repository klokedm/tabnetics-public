"""Independent small-matrix and adversarial contracts for the opt-in kernel."""

import importlib.util
import json
import subprocess
import time
from dataclasses import FrozenInstanceError
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from tabnetics.feature_selection import grouped_correlation as kernel


def _fit(X, y, **kwargs):
    kwargs.setdefault("feature_ids", tuple(f"f{j:03d}" for j in range(X.shape[1])))
    return kernel.fit_grouped_correlation(X, y, **kwargs)


def _reference(X, y, ids, threshold, minimum=2, regression=False, protected=()):
    """Dense reference, deliberately no kernel helper or blocked implementation."""
    centered = X - X.mean(axis=0)
    norms = np.sqrt((centered**2).sum(axis=0))
    z = centered / np.where(norms > 0, norms, 1)
    correlation = np.abs(z.T @ z)
    classes = np.unique(y)
    if regression:
        target = y - y.mean()
        scores = (z.T @ target / np.linalg.norm(target)) ** 2
    else:
        scores = sum((y == c).sum() * z[y == c].mean(axis=0) ** 2 for c in classes)
    scores = np.round(np.clip(scores, 0, 1), 12)
    pending = sorted(range(len(ids)), key=lambda j: (-scores[j], ids[j]))
    groups = []
    while pending:
        group = [pending.pop(0)]
        for candidate in pending.copy():
            if all(
                correlation[candidate, member] > threshold + 1e-12 for member in group
            ):
                group.append(candidate)
                pending.remove(candidate)
        groups.append(group)
    retained = set(protected)
    for group in groups:
        retained.update(ids[j] for j in group[:minimum])
        if regression or len(group) <= minimum:
            continue
        for c in classes:
            inside, outside = z[y == c], z[y != c]
            location = np.abs(inside.mean(axis=0) - outside.mean(axis=0))
            location *= np.sqrt(len(inside) * len(outside) / len(y))
            scale = len(y) * np.abs(inside.var(axis=0) - outside.var(axis=0))
            for criterion in (location, scale):
                champion = min(
                    group, key=lambda j: (-round(float(criterion[j]), 12), ids[j])
                )
                retained.add(ids[champion])
    return (
        tuple(tuple(ids[j] for j in group) for group in groups),
        tuple(sorted(retained)),
        scores,
    )


@pytest.mark.parametrize("seed", [17, 29, 47])
@pytest.mark.parametrize("block", [1, 7, 256])
@pytest.mark.parametrize("regression", [False, True])
def test_dense_reference(seed, block, regression):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(48, 4))
    X = np.column_stack(
        [latent[:, j % 4] + 0.06 * rng.normal(size=48) for j in range(19)]
    )
    X = np.column_stack([X, np.ones(48), rng.normal(size=48)])
    y = latent[:, 0] if regression else np.tile([0, 1, 2], 16)
    ids = tuple(f"feature-{j:03d}" for j in range(X.shape[1]))
    fit = _fit(
        X,
        y,
        feature_ids=ids,
        block_size=block,
        problem_type="regression" if regression else "classification",
        protected_feature_ids=[ids[-3]],
    )
    groups, selected, scores = _reference(
        X, y, ids, 0.9, regression=regression, protected=[ids[-3]]
    )
    assert fit.groups == groups
    assert fit.selected_ids == selected
    np.testing.assert_allclose(fit.primary_scores, scores, atol=1e-12)
    assert 0 < fit.max_comparison_batch <= block
    assert sorted(name for group in fit.groups for name in group) == sorted(ids)
    corr = np.abs(np.corrcoef(X[:, :-2], rowvar=False))
    for group in fit.groups:
        for a, b in combinations(group, 2):
            assert corr[ids.index(a), ids.index(b)] > 0.9 + 1e-12


def test_chain_is_not_a_connected_component():
    u = np.array([-1, -1, 1, 1] * 8, dtype=float)
    v = np.array([-1, 1, -1, 1] * 8, dtype=float)
    angles = np.deg2rad([0, 20, 40, 60])
    X = u[:, None] * np.cos(angles) + v[:, None] * np.sin(angles)
    # Interior feature has highest target correlation; endpoints correlate .5.
    fit = _fit(X, X[:, 1], problem_type="regression")
    assert fit.groups[0][0] == "f001"
    assert len(fit.groups) >= 2
    corr = np.corrcoef(X, rowvar=False)
    for group in fit.groups:
        assert all(
            abs(corr[int(a[1:]), int(b[1:])]) > 0.9 for a, b in combinations(group, 2)
        )


@pytest.mark.parametrize(
    "correlation,grouped",
    [(0.9 - 1e-10, False), (0.9, False), (0.9 + 5e-13, False), (0.9 + 1e-10, True)],
)
def test_strict_threshold_deadband(correlation, grouped):
    u = np.array([-1.0, -1, 1, 1])
    v = np.array([-1.0, 1, -1, 1])
    X = np.column_stack([u, correlation * u + np.sqrt(1 - correlation**2) * v])
    fit = _fit(X, u, problem_type="regression")
    assert (len(fit.groups) == 1) is grouped


def test_duplicates_sign_ties_protection_and_threshold_one():
    u = np.arange(12, dtype=float)
    X = np.column_stack([u, -u, 2 * u, 1 + u, u, np.ones(12)])
    ids = ("z", "b", "c", "a", "protected", "constant")
    fit = _fit(
        X, u, feature_ids=ids, problem_type="regression", protected_feature_ids=["z"]
    )
    assert fit.groups == (("a", "b", "c", "protected", "z"), ("constant",))
    assert fit.selected_ids == ("a", "b", "constant", "z")
    all_fit = _fit(X, u, feature_ids=ids, threshold=1, problem_type="regression")
    assert all_fit.selected_ids == tuple(sorted(ids))
    assert len(all_fit.groups) == len(ids)


def test_later_stronger_proxy_wins():
    rng = np.random.default_rng(42)
    y = rng.normal(size=200)
    X = np.column_stack(
        [y + 0.2 * rng.normal(size=200), y, y + 0.01 * rng.normal(size=200)]
    )
    fit = _fit(X, y, problem_type="regression")
    assert fit.groups[0][0] == "f001"
    assert fit.selected_ids == ("f001", "f002")


def test_rare_class_champion_outside_primary_two():
    y = np.repeat([0, 1, 2], [124, 124, 8])
    noise = np.tile([-1.0, -1, 1, 1], 64)
    other = np.tile([-1.0, 1, -1, 1], 64)
    z = np.where(y == 0, -2.0, np.where(y == 1, 2.0, 0.0)) + 0.2 * noise
    X = np.column_stack([z, z, z + 0.8 * (y == 2) + 0.6 * other])
    fit = _fit(X, y)
    assert len(fit.groups) == 1
    assert fit.groups[0][:2] == ("f000", "f001")
    expected = _reference(X, y, fit.feature_ids, 0.9)
    assert fit.selected_ids == expected[1]
    assert "f002" in fit.selected_ids
    assert "location_champion" in dict(fit.retention_reasons)["f002"]


def test_scale_only_champion_outside_primary_two():
    rng = np.random.default_rng(2718)
    y = np.repeat([0, 1], 128)
    noise = rng.normal(size=len(y))
    for c in [0, 1]:
        noise[y == c] -= noise[y == c].mean()
    z = 0.5 * (2 * y - 1) + noise
    scale = 0.5 * (2 * y - 1) + noise * np.where(y == 1, 1.2, 1)
    X = np.column_stack([z, z, scale])
    fit = _fit(X, y)
    assert len(fit.groups) == 1
    assert fit.groups[0][:2] == ("f000", "f001")
    assert "f002" in fit.selected_ids
    assert "scale_champion" in dict(fit.retention_reasons)["f002"]


@pytest.mark.parametrize("mask_features", [False, True])
def test_masked_inputs_fail_closed(mask_features):
    X, y = np.ones((4, 2)), np.array([0, 0, 1, 1])
    if mask_features:
        X = np.ma.array(X, mask=False)
    else:
        y = np.ma.array(y, mask=False)
    with pytest.raises(ValueError, match="masked"):
        _fit(X, y)


def test_minimum_two_preserves_complementary_pair_but_not_all_conditional_signals():
    u = np.array([-1.0, -1, 1, 1] * 32)
    s = np.array([-1.0, 1, -1, 1] * 32)
    pair = np.column_stack([u + 0.05 * s, u - 0.05 * s])
    fit = _fit(pair, s > 0)
    assert len(fit.groups) == 1 and len(fit.selected_ids) == 2
    np.testing.assert_allclose(pair[:, 0] - pair[:, 1], 0.1 * s)
    # A duplicate of the first proxy ties on every marginal criterion. Stable
    # IDs can retain the duplicate and drop the complementary second proxy.
    expanded = np.column_stack([pair[:, 0], pair[:, 0], pair[:, 1]])
    limited = _fit(expanded, s > 0)
    assert limited.selected_ids == ("f000", "f001")


@pytest.mark.parametrize("seed", [17, 29, 47])
def test_rows_columns_classes_and_transform_invariance(seed):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1, 2], 32)
    z = rng.normal(size=(96, 4)) + y[:, None] * 0.3
    X = np.column_stack([z, z + rng.normal(0, 0.04, z.shape), np.ones(96)])
    ids = tuple(f"identity-{j}" for j in range(X.shape[1]))
    fit = _fit(X, y, feature_ids=ids, protected_feature_ids=[ids[6]])
    rows, cols = rng.permutation(len(y)), rng.permutation(len(ids))
    renamed = np.array(["zebra", "ant", "moth"])[y]
    changed = _fit(
        X[rows][:, cols],
        renamed[rows],
        feature_ids=[ids[j] for j in cols],
        protected_feature_ids=[ids[6]],
        block_size=1,
    )
    assert changed.groups == fit.groups and changed.selected_ids == fit.selected_ids
    original_scores = dict(zip(ids, fit.primary_scores))
    for name, score in zip(changed.feature_ids, changed.primary_scores):
        assert score == pytest.approx(original_scores[name], abs=1e-12)
    np.testing.assert_array_equal(
        fit.transform(X[:, cols], feature_ids=[ids[j] for j in cols]),
        X[:, fit.selected_indices],
    )
    old_state = repr(fit)
    result = fit.transform(X[:7] + 12345, feature_ids=ids)
    result[:] = 0
    assert repr(fit) == old_state
    assert not np.shares_memory(result, X)
    with pytest.raises(FrozenInstanceError):
        fit.reason = "changed"


@pytest.mark.parametrize("scale", [1e-308, 1e-300, 1.0, 1e300, 1e308])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_finite_extreme_inputs(scale, dtype):
    if dtype == np.float32 and (scale > 1e38 or scale < 1e-44):
        pytest.skip("outside finite nonzero float32 representability")
    X = (np.array([[-1.0, -1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, 1]]) * scale).astype(
        dtype
    )
    with np.errstate(all="raise"):
        fit = _fit(X, [0, 0, 1, 1])
    assert np.isfinite(fit.primary_scores).all()
    assert len(fit.selected_ids) == 3


@pytest.mark.parametrize(
    "rows,width,labels,problem,reason",
    [
        (0, 3, [], "classification", "preserved_all_insufficient_rows"),
        (1, 3, [0], "classification", "preserved_all_insufficient_rows"),
        (2, 3, [0, 1], "classification", "preserved_all_insufficient_class_support"),
        (4, 0, [0, 0, 1, 1], "classification", "fitted"),
        (4, 1, [0, 0, 1, 1], "classification", "fitted"),
        (4, 3, [0, 0, 0, 0], "classification", "preserved_all_degenerate_target"),
        (4, 3, [1, 1, 1, 1], "regression", "preserved_all_degenerate_target"),
    ],
)
def test_small_and_degenerate_passthrough(rows, width, labels, problem, reason):
    X = np.ones((rows, width))
    fit = _fit(X, labels, problem_type=problem)
    assert fit.reason == reason
    assert len(fit.selected_ids) == width
    assert fit.transform(X, feature_ids=fit.feature_ids).shape == X.shape


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 0},
        {"threshold": 1.1},
        {"threshold": np.nan},
        {"threshold": True},
        {"block_size": 0},
        {"block_size": 1.1},
        {"block_size": True},
        {"min_representatives": 1},
        {"min_representatives": True},
        {"min_class_count": 1},
        {"min_class_count": False},
        {"problem_type": "unknown"},
        {"feature_ids": ["a", "a"]},
        {"feature_ids": ["", "b"]},
        {"feature_ids": [1, 2]},
        {"feature_ids": ["a"]},
        {"protected_feature_ids": ["missing"]},
        {"protected_feature_ids": ["f000", "f000"]},
    ],
)
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        _fit(np.ones((4, 2)), [0, 0, 1, 1], **kwargs)


@pytest.mark.parametrize(
    "target",
    [
        [0, 1],
        [[0], [0], [1], [1]],
        [0, 0, 1, np.nan],
        [0, 0, 1, np.inf],
        ["a", "a", "b", ""],
        np.array([b"a", b"a", b"b", b""]),
        np.array([0, 0, 1, 1], dtype=object),
    ],
)
def test_invalid_labels_rejected(target):
    with pytest.raises(ValueError):
        _fit(np.ones((4, 2)), target)


@pytest.mark.parametrize(
    "X",
    [
        np.array([1, 2]),
        np.ones((2, 2, 2)),
        np.array([[1, np.nan]] * 4),
        np.array([[1, np.inf]] * 4),
        np.ones((4, 2), dtype=object),
        sparse.eye(4),
    ],
)
def test_invalid_matrices_rejected(X):
    with pytest.raises(ValueError):
        kernel.fit_grouped_correlation(X, [0, 0, 1, 1], feature_ids=["a", "b"])


@pytest.mark.parametrize("ids", [["a", "x"], ["a", "a"], ["a"], ["a", "b", "c"]])
def test_transform_schema_fails_closed(ids):
    fit = _fit(np.ones((4, 2)), [0, 0, 1, 1], feature_ids=["a", "b"])
    with pytest.raises(ValueError):
        fit.transform(np.ones((3, len(ids))), feature_ids=ids)


def test_fingerprint_binds_input_target_schema_and_policy():
    X = np.arange(24, dtype=float).reshape(8, 3)
    y = np.tile([0, 1], 4)
    fit = _fit(X, y)
    assert fit.training_sha256 == _fit(X.copy(), y.copy()).training_sha256
    changed = [
        _fit(X + 1, y),
        _fit(X, 1 - y),
        _fit(X, y, threshold=0.8),
        _fit(X, y, block_size=1),
        _fit(X, y, min_representatives=3),
        _fit(X, y, min_class_count=3),
        _fit(X, y, protected_feature_ids=["f002"]),
        _fit(X, y, feature_ids=["x", "y", "z"]),
    ]
    assert all(other.training_sha256 != fit.training_sha256 for other in changed)
    diagnostics = fit.diagnostics()
    assert diagnostics["promotion_eligible"] is False
    assert not any(
        key in diagnostics
        for key in ["groups", "feature_ids", "selected_ids", "labels", "X", "y"]
    )


def test_no_dense_correlation_helpers_or_square_allocation(monkeypatch):
    rng = np.random.default_rng(17)
    X = rng.normal(size=(24, 101))
    original_empty, original_zeros, original_ones = np.empty, np.zeros, np.ones

    def guard(fn):
        def wrapped(shape, *args, **kwargs):
            if isinstance(shape, tuple) and shape == (101, 101):
                raise AssertionError("p-by-p allocation")
            return fn(shape, *args, **kwargs)

        return wrapped

    def forbidden(*args, **kwargs):
        raise AssertionError("dense correlation helper")

    monkeypatch.setattr(np, "empty", guard(original_empty))
    monkeypatch.setattr(np, "zeros", guard(original_zeros))
    monkeypatch.setattr(np, "ones", guard(original_ones))
    monkeypatch.setattr(np, "corrcoef", forbidden)
    monkeypatch.setattr(np, "triu", forbidden)
    fit = _fit(X, np.tile([0, 1], 12), block_size=7)
    assert fit.max_comparison_batch <= 7
    assert fit.pair_tests == 101 * 100 // 2


def test_retention_reasons_are_complete_immutable_and_aggregate_only():
    X = np.tile(np.arange(8.0)[:, None], (1, 4))
    fit = _fit(X, np.tile([0, 1], 4), protected_feature_ids=["f003"])
    reasons = dict(fit.retention_reasons)
    assert tuple(reasons) == fit.selected_ids
    assert "explicit_protected" in reasons["f003"]
    assert all(isinstance(value, tuple) and value for value in reasons.values())
    counts = fit.diagnostics()["retention_reason_counts"]
    assert counts == {
        reason: sum(reason in value for value in reasons.values())
        for reason in {item for value in reasons.values() for item in value}
    }
    assert "retention_reasons" not in fit.diagnostics()
    index = fit.selected_indices
    index[:] = 0
    np.testing.assert_array_equal(fit.selected_indices, [0, 1, 3])


@pytest.mark.parametrize(
    "labels", [np.array([b"a", b"a", b"b", b"b"]), np.array([-123, -123, 999, 999])]
)
def test_nonempty_bytes_and_signed_class_bijections(labels):
    X = np.array([[-1.0, 2], [-2, 1], [1, -2], [2, -1]])
    fit = _fit(X, labels)
    canonical = _fit(X, [0, 0, 1, 1])
    assert fit.groups == canonical.groups and fit.selected_ids == canonical.selected_ids
    np.testing.assert_array_equal(fit.primary_scores, canonical.primary_scores)


@pytest.fixture
def diagnostic():
    path = (
        Path(__file__).resolve().parents[2]
        / "scripts/validation/diagnose_grouped_correlation.py"
    )
    spec = importlib.util.spec_from_file_location("grouped_diagnostic_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_diagnostic_width_prefix_and_independent_test_generation(diagnostic):
    for scenario in ["independent", "correlated"]:
        small = diagnostic._data(
            {"lane": "width", "scenario": scenario, "seed": 17, "width": 4, "rows": 64}
        )
        wide = diagnostic._data(
            {"lane": "width", "scenario": scenario, "seed": 17, "width": 15, "rows": 64}
        )
        np.testing.assert_array_equal(small[0], wide[0][:, :4])
        np.testing.assert_array_equal(small[1], wide[1])
    X, y, test, test_y, _ = diagnostic._data(
        {
            "lane": "signal",
            "scenario": "minority",
            "seed": 17,
            "width": 64,
            "rows": 256,
            "test_rows": 2048,
        }
    )
    assert not np.array_equal(X, test[:256])
    assert not np.array_equal(y, test_y[:256])
    assert diagnostic._array_identity((X, y)) != diagnostic._array_identity((X, 2 - y))


@pytest.mark.parametrize(
    "mode,status",
    [
        ("timeout", "timeout"),
        ("dense", "skipped_memory_budget"),
        ("prerequisite", "skipped_prerequisite_failed"),
    ],
)
def test_diagnostic_terminal_records_and_exact_resume(
    diagnostic, tmp_path, monkeypatch, mode, status
):
    args = SimpleNamespace(
        output=tmp_path, total_timeout=1200, timeout=1, dense_max_width=4000
    )
    job = {
        "method": "legacy" if mode == "dense" else "grouped",
        "width": 8000,
        "phase": "evaluate",
        "prerequisite_failed": mode == "prerequisite",
    }
    manifest = {
        "sources": diagnostic._sources(),
        "environment": diagnostic._environment(),
    }
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise subprocess.TimeoutExpired("child", 1)

    monkeypatch.setattr(diagnostic.subprocess, "run", timeout)
    first = diagnostic._run_job(job, args, manifest, time.monotonic())
    assert first["status"] == status
    second = diagnostic._run_job(job, args, manifest, time.monotonic())
    assert second == first and len(list(tmp_path.glob("*.json"))) == 1
    assert len(calls) == (1 if mode == "timeout" else 0)


def test_diagnostic_failed_preparation_keeps_requested_evaluation_ledger(
    diagnostic, tmp_path, monkeypatch
):
    def failed(job, args, manifest, started):
        return {
            "job": job,
            "status": "timeout"
            if job["phase"] == "prepare"
            else "skipped_prerequisite_failed",
        }

    monkeypatch.setattr(diagnostic, "_run_job", failed)
    monkeypatch.setattr(
        diagnostic.sys,
        "argv",
        ["diagnostic", "--output", str(tmp_path), "--lane", "signal", "--seeds", "17"],
    )
    diagnostic.main()
    summary = json.loads(next(tmp_path.glob("summary_*.json")).read_text())
    assert summary["denominators"]["prepare"] == {"requested": 15, "completed": 0}
    assert summary["denominators"]["evaluate"] == {"requested": 15, "completed": 0}
    evaluated = [r for r in summary["records"] if r["job"]["phase"] == "evaluate"]
    assert len(evaluated) == 15 and all(
        r["job"]["prerequisite_failed"] for r in evaluated
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["environment"] == diagnostic._environment()
    monkeypatch.setattr(diagnostic, "_environment", lambda: {"python": "different"})
    with pytest.raises(ValueError, match="resume_manifest_mismatch"):
        diagnostic.main()
