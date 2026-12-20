from itertools import product

import numpy as np
import pytest
from tabnetics.pipeline.resampling import FitResamplingContext, ResamplingPolicy
from tabnetics.pipeline.training_allocation import (
    embargo_mask,
    midpoint_sample,
    pattern_folds,
    repair_folds,
    sample_unit_pairs,
)


def context(groups):
    return FitResamplingContext(
        len(groups),
        groups=groups,
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("groups",)),
    )


def test_connected_components_strict_cap_and_nesting():
    c = FitResamplingContext(
        6,
        groups=[0, 0, 1, 2, 3, 4],
        patient_ids=[0, 1, 1, 2, 3, 4],
        policy=ResamplingPolicy(
            kind="group", enforced_boundaries=("groups", "patient_ids")
        ),
    )
    old = set()
    for t in np.linspace(0, 1, 21):
        rows, d = midpoint_sample(c, t, costs=[1, 1, 8, 1, 1, 1], seed=8)
        assert old <= set(rows) and len({0, 1, 2} & set(rows)) in (0, 3)
        assert abs(d["spent"] - d["target"]) <= 5 + 1e-14
        old = set(rows)
    rows, d = midpoint_sample(c, 1, costs=[1, 1, 8, 1, 1, 1], cap=3)
    assert d["spent"] <= 3 and d["removed"] >= 1 and 2 not in rows
    with pytest.raises(ValueError):
        midpoint_sample(c, 0.5, strata=np.arange(6))
    with pytest.raises(ValueError):
        midpoint_sample(c, 0.5, strata=[])
    group = context([0, 0, 1, 1])
    assert len(midpoint_sample(group, 0.25)[0]) == 2


def test_repair_protects_classes_and_legal_moves():
    c = context(range(6))
    fold = np.array([0, 0, 0, 0, 1, 1])
    x = np.ones((6, 1))
    y = np.array([1, 0, 0, 0, 1, 0])
    fixed = np.eye(2, dtype=bool)[fold]
    a, d = repair_folds(c, fold, x, labels=y, allowed=fixed)
    assert np.array_equal(a, fold) and not d["target_met"] and d["local_stop"]
    a, d = repair_folds(c, fold, x, labels=y)
    assert a[0] == 0 and d["before"] > d["after"] == 0 and d["moves"] == 1
    assert np.array_equal(a, repair_folds(c, a, x, labels=y)[0])
    with pytest.raises(ValueError):
        repair_folds(c, fold, x, labels=[1, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        repair_folds(context([0, 1, 2, 3, 3, 4]), fold, x)


def test_embargo_checks_both_clocks_and_all_members():
    c = context([0, 0, 1, 2])
    keep = embargo_mask(
        c,
        [2, 9, 8, 10],
        forward_error=1,
        horizon=2,
        first_evaluation=13,
        backward_error=1,
    )
    assert keep.tolist() == [False, False, True, False]
    with pytest.raises(ValueError):
        embargo_mask(
            c,
            [2, 9, 8, 10],
            forward_error=1,
            horizon=[2, np.nan, 2, 2],
            first_evaluation=13,
            backward_error=1,
        )
    fixed = FitResamplingContext(
        4, timestamps=[1, 2, 3, 4], policy=ResamplingPolicy(kind="blocked_temporal")
    )
    with pytest.raises(ValueError):
        midpoint_sample(fixed, 0.5)


def test_diverse_patterns_and_infeasible_moves():
    g = np.repeat(np.arange(6), 2)
    c = context(g)
    xy = np.eye(2)[[0, 0, 0, 0, 1, 1]][g]
    ids, d = pattern_folds(c, xy, 2)
    assert np.array_equal(ids[::2], ids[1::2])
    for j in range(2):
        gram = np.eye(2) + xy[::2][ids[::2] == j].T @ xy[::2][ids[::2] == j]
        assert d["sizes"][j] == 6 and d["determinants"][j] == pytest.approx(
            np.linalg.det(gram)
        )
    with pytest.raises(ValueError):
        pattern_folds(c, xy, 2, allowed=np.zeros((len(g), 2), bool))


def test_bernoulli_edge_totals(monkeypatch):
    c = context([0, 0, 1])
    expected = 0
    for a, b in product([True, False], repeat=2):

        class Draw:
            def random(self, n, a=a, b=b):
                return np.where([a, b], 0, 0.95)

        monkeypatch.setattr(np.random, "default_rng", lambda _: Draw())
        kept, w = sample_unit_pairs(c, [[0, 1], [0, 2]], [0.25, 0.25, 0.5])
        expected += (0.25 if a else 0.75) * 0.5 * (w @ np.array([3, 5])[kept])
    assert expected == pytest.approx(8)
    with pytest.raises(ValueError):
        sample_unit_pairs(c, [[0, 1]], [0.25, 0.5, 0.5])


def test_no_rounded_clock_or_incomplete_coverage_claims():
    c = context([0, 1, 2, 3])
    with pytest.raises(ValueError):
        embargo_mask(
            c,
            [0, 1, 2, 3],
            forward_error=0,
            horizon=0,
            first_evaluation=2**53 + 1,
            backward_error=0,
        )
    with pytest.raises(ValueError):
        repair_folds(c, [0, 0, 1, 1], np.ones((4, 1)), labels=[0, 0, 1, 2])
    with pytest.raises(ValueError):
        sample_unit_pairs(c, [[False, 1]], [1] * 4)


def test_expensive_midpoint_against_fixed_count_and_deficit_queue():
    costs = np.array([1.0, 1.0, 1.0, 12.0, 1.0, 1.0])
    c = context(range(len(costs)))
    for seed in range(10):
        order = np.random.default_rng(seed).permutation(len(costs))
        rows, d = midpoint_sample(c, 0.5, seed=seed, costs=costs)
        assert np.array_equal(rows, np.sort(order[: len(rows)]))
        fixed = costs[order[:3]].sum()
        # One-stratum deficit queue keeps drawing until it reaches its quota.
        cumulative = costs[order].cumsum()
        deficit = cumulative[np.searchsorted(cumulative, d["target"])]
        miss = abs(d["spent"] - d["target"])
        assert miss <= min(abs(other - d["target"]) for other in (fixed, deficit))


def test_pattern_gain_cannot_replace_stratification():
    n = 12
    c = context(np.arange(n))
    mask = np.eye(2)[[0] * 9 + [1] * 3]
    f, details = pattern_folds(c, mask, 3, seed=1)
    # Construct the adverse label after allocation to expose its limitation.
    y = (f == 0).astype(int)
    simple = np.arange(n) % 3
    assert min(details["determinants"]) > 0
    assert np.std([y[f == i].mean() for i in range(3)]) >= np.std(
        [y[simple == i].mean() for i in range(3)]
    )
    assert np.unique(y[f != 0]).size == 1
