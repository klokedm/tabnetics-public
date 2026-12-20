import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from tabnetics.feature_selection import (
    BoundedScreen,
    load_feature_selection,
    parity_contrasts,
)


def verify(X, y, statistic, cutoff, **fit):
    screen = BoundedScreen(statistic=statistic, cutoff=cutoff, block_size=1)
    screen.fit(X, y, **fit)
    full = clone(screen).set_params(prune=False).fit(X, y, **fit)
    np.testing.assert_array_equal(screen.get_support(), full.get_support())
    assert np.all(
        full.scores_[screen.pruned_] <= screen.upper_bounds_[screen.pruned_] + 1e-14
    )
    assert np.all(screen.upper_bounds_[screen.pruned_] < cutoff)
    assert np.isnan(screen.scores_[screen.pruned_]).all()
    np.testing.assert_allclose(
        screen.scores_[~screen.pruned_], full.scores_[~screen.pruned_], atol=2e-14
    )
    restored = load_feature_selection(
        json.loads(json.dumps(screen.to_bundle(), allow_nan=False))
    )
    np.testing.assert_array_equal(screen.transform(X), restored.transform(X))
    return screen, full


def test_correlation_prefix_negative_suffix_and_normalization():
    rng = np.random.default_rng(16)
    y = np.tile([0, 1], 90)
    X = rng.normal(size=(len(y), 24))
    X[95:, 3] = y[95:] * 4 - 2
    X[:, 0] = y
    X[:, 1] = -y
    X[:, 2] = 0
    for order in [np.arange(len(y)), rng.permutation(len(y))]:
        for cutoff in [0.5, 0.95, 1.0]:
            screen, full = verify(X[order], y[order], "correlation", cutoff)
            assert screen.diagnostics_["skipped"] > 0
            assert np.isnan(full.scores_[2])
            assert not screen.pruned_[:2].any()
            assert screen.get_support()[:2].all()
            np.testing.assert_allclose(full.scores_[[0, 1]], [1, 1])
            expected = abs(np.corrcoef(X[:, 3], y)[0, 1])
            assert full.scores_[3] == pytest.approx(expected)


def test_auc_all_tied_missing_and_weighted_pairs():
    y = np.array([1, 0, 1, 0])
    w = np.array([1, 3, 2, 1])
    X = np.asarray(list(product([0, 1, np.nan], repeat=4))).T
    for cutoff in [0.5, 0.75, 5 / 6, 1.0]:
        screen, full = verify(X, y, "auc", cutoff, sample_weight=w)
        for j, x in enumerate(X.T):
            pairs = [
                (x[a], x[b], w[a] * w[b])
                for a, b in product([0, 2], [1, 3])
                if np.isfinite(x[a] + x[b])
            ]
            if not pairs:
                assert np.isnan(full.scores_[j])
                continue
            ratio = sum(
                m * (int(a > b) + 0.5 * int(a == b)) for a, b, m in pairs
            ) / sum(m for a, b, m in pairs)
            assert full.scores_[j] == pytest.approx(max(ratio, 1 - ratio))
    assert screen.diagnostics_["skipped"] > 0
    with pytest.raises(ValueError):
        screen.fit(X, y, sample_weight=w * 0.5)


def test_binary_prevalence_limit_and_equality():
    y = np.arange(8) % 2
    X = np.array(list(product([0, 1], repeat=8))).T
    screen, full = verify(X, y, "binary", 0.85)
    assert screen.pruned_[1]
    assert full.diagnostics_["invalid"] == 2
    for j in range(1, X.shape[1] - 1):
        assert full.scores_[j] == pytest.approx(
            abs(np.corrcoef(X[:, j], y)[0, 1]), abs=1e-15
        )
    exact, _ = verify(X, y, "binary", 1)
    assert len(exact.selection_order_) == 2
    with pytest.raises(ValueError):
        screen.fit(np.arange(8)[:, None], y)


def test_fixed_reference_deletion_matches_explicit_deletions_in_both_signs():
    rng = np.random.default_rng(8)
    groups = np.repeat(np.arange(3), 12)
    y = np.tile([-1, 1], 18)
    X = rng.normal(size=(36, 8))
    X[:, 0] = y
    X[:, 1] = -y
    X[:, 2] = np.where(groups == 0, 4 * y, -y)
    w = rng.integers(1, 5, size=36)
    fitted = BoundedScreen(statistic="deletion", cutoff=0.15).fit(
        X, y, groups=groups, sample_weight=w
    )

    def standardize(z):
        centered = z - np.average(z, axis=0, weights=w)
        return centered / np.sqrt(np.average(centered**2, axis=0, weights=w))

    signals = standardize(X) * standardize(y)[:, None]
    direct = np.stack(
        [
            np.average(signals[groups != g], axis=0, weights=w[groups != g])
            for g in np.unique(groups)
        ]
    )
    np.testing.assert_allclose(
        fitted.scores_, np.maximum(direct.min(axis=0), -direct.max(axis=0)), atol=1e-14
    )
    assert fitted.direction_.tolist()[:2] == [1, -1]
    assert not fitted.get_support()[2]
    with pytest.raises(ValueError):
        fitted.fit(X, y, groups=np.zeros_like(y))


def test_parity_requires_separate_budget_and_four_cells():
    X = np.array(list(product([-1, 1], repeat=2)))
    y = X[:, 0] * X[:, 1]
    assert BoundedScreen(cutoff=0.2).fit(X, y).transform(X).shape == (4, 0)
    z = parity_contrasts(X, y, pairs=[(1, 0)])[0]
    assert z.main == (0, 0) and z.interaction == 1 and z.balanced
    a = parity_contrasts(X, X[:, 0] + X[:, 1], pairs=[(0, 1)])[0]
    assert a.main == (1, 1) and a.interaction == 0
    w = [5, 1, 1, 1]
    with pytest.raises(ValueError):
        parity_contrasts(X, X[:, 0], pairs=[(0, 1)], sample_weight=w)
    b = parity_contrasts(X, X[:, 0], pairs=[(0, 1)], sample_weight=w, rebalance=True)[0]
    assert b.interaction == 0 and not b.balanced
    with pytest.raises(ValueError):
        parity_contrasts(X[:3], y[:3], pairs=[(0, 1)], rebalance=True)


def test_invalid_or_misaligned_inputs():
    y = pd.Series([0, 1, 0, 1])
    X = pd.DataFrame({"a": y})
    with pytest.raises(ValueError):
        BoundedScreen().fit(X, y[::-1])
    with pytest.raises(ValueError):
        BoundedScreen().fit(X, y, sample_weight=[0, 1, 1, 1])
    with pytest.raises(ValueError):
        BoundedScreen().fit(X, np.arange(4))
    with pytest.raises(ValueError):
        BoundedScreen(statistic="deletion").fit(X, y, groups=[None] * 4)
    with pytest.raises(ValueError):
        BoundedScreen().fit(np.ma.array(X), y)


@pytest.mark.parametrize(
    "groups", [["a", "a", "b", np.nan], [" ", "a", "b", "c"], [1, "1", 2, 2]]
)
def test_deletion_rejects_missing_or_mixed_sources(groups):
    with pytest.raises(ValueError):
        BoundedScreen(statistic="deletion").fit(
            [[0], [1], [1], [0]], [0, 0, 1, 1], groups=groups
        )
