"""Small exact fixtures for conditional risk, label order and set coverage."""

from __future__ import annotations

import math

import numpy as np
import pytest
from tabnetics.classification.risk_policy import (
    RiskPolicy,
    _apply,
    _calibrate,
    _evaluate,
    _group_keys,
    _positions,
    _set_quantile,
)


@pytest.mark.parametrize(
    "kw",
    [
        {"mode": "aps"},
        {"group_axis": "other"},
        {"threshold_grid": (0.7, 0.2)},
        {"threshold_grid": (0.5, np.nan)},
        {"alpha": 0},
        {"min_stratum_size": True},
        {"assume_iid": 1},
        {"confidence_delta": 1.0},
        {"target_risk": False},
        {"calibration_fraction": float("inf")},
        {"random_state": -1},
    ],
)
def test_predeclared_policy(kw):
    with pytest.raises(ValueError):
        RiskPolicy(**kw)


def _rows(policy, p, y, keys, iid=True):
    return _calibrate(policy, p, y, keys, iid=iid, density_ratio=None, split={})[0]


def test_simultaneous_bound_includes_groups_and_grid_and_uses_accepted_count():
    policy = RiskPolicy(
        group_axis="groups",
        target_risk=0.25,
        confidence_delta=0.05,
        threshold_grid=(0.5, 0.75, 0.9),
        min_stratum_size=5,
        assume_iid=True,
    )
    p = np.repeat([[0.6, 0.4], [0.75, 0.25], [0.4, 0.6], [0.25, 0.75]], 80, axis=0)
    y = np.repeat([1, 0, 0, 1], 80)
    keys = _group_keys("groups", [1] * 320 + ["1"] * 320, 640)
    rows = _rows(policy, np.tile(p, (2, 1)), np.tile(y, 2), keys)
    assert len(rows) == 4
    for row in rows:
        assert row["count"] == 160 and row["accepted"] == 80
        assert row["threshold"] == 0.75 and row["risk"] == 0
        assert row["risk_upper"] == pytest.approx(
            math.sqrt(math.log(4 * 3 / 0.05) / (2 * 80))
        )
    labels = np.array(["alpha", "beta"])
    pred = _apply(
        policy,
        rows,
        "iid_selective_risk",
        np.array([[0.75, 0.25], [0.5, 0.5], [0.6, 0.4], [0.25, 0.75]]),
        labels,
        [keys[0], keys[0], "missing", keys[-1]],
    )
    assert pred.labels.tolist() == ["alpha", None, "alpha", "beta"]
    assert pred.reasons == ("", "below_threshold", "unknown_group", "")
    assert pred.ordinary.tolist() == ["alpha", "alpha", "alpha", "beta"]
    assert pred.applied.tolist() == [True, True, False, True]
    assert pred.abstained.tolist() == [False, True, False, False]
    assert pred.guarantee_status[2] == "not_available"
    report = _evaluate(
        policy, pred, ["alpha", "alpha", "alpha", "alpha"], ["a", "a", "b", "b"]
    )
    assert report["marginal"]["coverage"] == 0.5
    assert report["marginal"]["abstention_rate"] == 0.25
    assert report["marginal"]["paired_harms"] == 1
    assert report["marginal"]["selective_risk"] == 0.5
    assert report["marginal"]["worst_class_recall"] == 0.5
    assert report["marginal"]["fallback"] == 1
    assert report["marginal"]["coverage_lcb"] == pytest.approx(0.09761146)


def test_one_query_mass_and_finite_sample_rank():
    scores = np.array([0.6, 0.4, 0.1, 0.2])
    assert _set_quantile(scores, 0.1, None, None) == 1
    assert _set_quantile(scores, 0.4, None, None) == 0.4
    assert _set_quantile(scores, 0.4, np.ones(4), 1) == 0.4
    assert _set_quantile(scores, 0.4, np.ones(4), 2) == 0.6
    assert _set_quantile(scores, 0.4, np.array([1.0, 1.0, 3.0, 1.0]), 3) == 0.6


@pytest.mark.parametrize("mode", ["prediction_set", "selective"])
def test_row_and_class_permutation(mode):
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(3), size=200)
    y = rng.choice(3, size=len(p), p=[0.72, 0.19, 0.09])
    policy = RiskPolicy(
        mode=mode, min_stratum_size=5, target_risk=0.99, threshold_grid=(0.4,)
    )
    labels = np.array([-3, 5, 8])
    keys = [""] * len(p)
    rows = _rows(policy, p, y, keys, iid=False)
    assert all(r["threshold"] is not None for r in rows)
    first = _apply(policy, rows, "empirical_only", p, labels, keys)
    ix = rng.permutation(len(p))
    classes = np.array([2, 0, 1])
    q = p[ix][:, classes]
    second_rows = _rows(policy, q, np.argsort(classes)[y[ix]], keys, iid=False)
    other = _apply(policy, second_rows, "empirical_only", q, labels[classes], keys)
    np.testing.assert_array_equal(
        first.prediction_sets[ix][:, classes], other.prediction_sets
    )
    np.testing.assert_array_equal(first.labels[ix], other.labels)
    assert [rows[i]["threshold"] for i in classes] == [
        r["threshold"] for r in second_rows
    ]


def test_true_class_missing_in_calibration_disables_only_that_group():
    policy = RiskPolicy(group_axis="groups", mode="prediction_set", min_stratum_size=2)
    truth = np.array([0, 1, 2, 0, 1, 2, 0, 1, 1, 0])
    p = np.eye(3)[truth]
    keys = ["a"] * 6 + ["b"] * 4
    rows = _rows(policy, p, truth, keys)
    result = _apply(policy, rows, "empirical_only", p, np.arange(3), keys)
    assert result.applied.tolist() == [True] * 6 + [False] * 4
    assert result.abstained.tolist() == [True] * 6 + [False] * 4
    assert np.all(result.prediction_sets[:6])
    assert result.reasons[-1] == "insufficient_mondrian_stratum"


def test_duplicate_and_coerced_class_order_rejected():
    with pytest.raises(ValueError, match="class order"):
        _positions([0], [0, 0], 1)
    with pytest.raises(ValueError, match="typed class order"):
        _positions([1.0], [0, 1], 1)
