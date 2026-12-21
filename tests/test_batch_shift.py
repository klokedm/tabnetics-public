"""Statistics, independence checks and frozen inference for unlabeled batches."""

import json
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
import pytest
from tabnetics.pipeline import (
    JointViewClassifier,
    assess_batch_shift,
    load_joint_view_bundle,
)


def _exhaustive_p(a, b):
    """Enumerate all assignments at each distinct pooled cut after grouping ties."""
    pooled = a + b
    subsets = list(combinations(range(len(pooled)), len(a)))
    splits = sorted(set(pooled))[:-1]
    result = 1.0
    for rank in [1, 2, 3]:

        def distance(cut, rank=rank):
            below = sum(x <= cut for x in pooled)
            return (abs(below * 4 - len(pooled) * rank), -below)

        cut = min(splits, key=distance)
        count = sum(x <= cut for x in a)
        counts = [sum(pooled[i] <= cut for i in index) for index in subsets]
        p = (
            2
            * min(sum(v <= count for v in counts), sum(v >= count for v in counts))
            / len(subsets)
        )
        result = min(result, p)
    return min(1.0, result * 3 * 2)


@pytest.mark.parametrize(
    "a,b",
    [
        ([0, 0, 0, 2], [2, 2, 2, 2, 2, 2]),
        ([1, 2, 3, 5], [4, 6, 9, 12, 14, 14, 15]),
        ([1, 1, 2, 2, 3], [3, 3, 4, 9, 9]),
        ([1, 2, 3], [1, 1, 1, 1, 1]),
    ],
)
def test_conditional_tails_match_all_reallocations_at_pooled_quartiles(a, b):
    expected = _exhaustive_p(a, b)
    for left, right in ((a, b), (b, a)):
        x = np.asarray([*left, np.nan, np.nan])[:, None]
        y = np.asarray([*right, np.nan])[:, None]
        result = assess_batch_shift(x, y, min_samples=2)
        assert result["values"]["min_adjusted_p"] == pytest.approx(expected)


def test_bonferroni_includes_skipped_columns_and_coincident_cuts():
    x = np.zeros((20, 2))
    y = np.ones_like(x)
    y[:, 1] = np.nan
    report = assess_batch_shift(x, y)
    raw = 2 / comb(40, 20)
    assert report["status"] == "partial"
    assert report["shift_detected"] is True
    assert report["values"]["tested"] == report["values"]["insufficient"] == 1
    assert report["values"]["min_adjusted_p"] == pytest.approx(
        raw * 2 * 2 * 3, abs=1e-21
    )
    assert report["values"]["top"][0]["column"] == 0
    assert report["missingness"]["min_adjusted_p"] == pytest.approx(
        raw * 2 * 2, abs=1e-21
    )
    assert report["missingness"]["top"][0]["column"] == 1
    assert report["missingness"]["top"][0]["query_fraction"] == 1
    assert report["probabilities"] is report["predictions"] is None
    with_scores = assess_batch_shift(
        x,
        y,
        reference_proba=np.tile([0.0, 1.0], (20, 1)),
        query_proba=np.tile([1.0, 0.0], (20, 1)),
    )
    assert with_scores["values"]["min_adjusted_p"] == pytest.approx(
        raw * 3 * 2 * 3, abs=1e-21
    )
    assert with_scores["probabilities"]["min_adjusted_p"] == pytest.approx(
        raw * 3 * 2 * 3, abs=1e-21
    )
    assert with_scores["probabilities"]["flagged"] == 2


def test_output_shift_can_occur_without_marginal_input_shift():
    # A frozen score of feature agreement responds to a dependence change.
    x = np.tile([[0, 0], [1, 1]], (25, 1))
    y = np.tile([[0, 1], [1, 0]], (25, 1))

    def scores(z):
        match = z[:, 0] == z[:, 1]
        return np.column_stack((~match, match)).astype(float)

    r = assess_batch_shift(x, y, reference_proba=scores(x), query_proba=scores(y))
    assert r["status"] == "tested" and r["shift_detected"] is True
    assert r["missingness"]["flagged"] == r["values"]["flagged"] == 0
    assert r["probabilities"]["flagged"] == 2
    assert r["predictions"]["reference"]["counts"] == [0, 50]
    assert r["predictions"]["query"]["counts"] == [50, 0]
    assert r["predictions"]["query"]["dominant"] is True
    assert r["predictions"]["query"]["saturated"] is True


def test_dominance_threshold_and_ties_are_descriptive_even_with_no_shift():
    x = np.zeros((20, 2))
    p = np.tile([0.6, 0.2, 0.2], (20, 1))
    p[0] = [0.2, 0.4, 0.4]
    report = assess_batch_shift(x, x.copy(), reference_proba=p, query_proba=p.copy())
    assert report["shift_detected"] is False
    assert report["predictions"]["query"] == {
        "counts": [19, 1, 0],
        "dominant_fraction": 0.95,
        "saturated_fraction": 0.0,
        "tied_fraction": 0.05,
        "dominant": True,
        "saturated": False,
    }
    report = assess_batch_shift(
        x, x.copy(), reference_proba=p, query_proba=p.copy(), collapse_fraction=1
    )
    assert not report["predictions"]["query"]["dominant"]


def test_saturation_without_dominance_and_small_query():
    p = np.tile(np.eye(3), (10, 1))
    x = np.zeros((30, 2))
    report = assess_batch_shift(x, x.copy(), reference_proba=p, query_proba=p.copy())
    assert report["shift_detected"] is False
    assert report["predictions"]["query"]["saturated"] is True
    assert report["predictions"]["query"]["dominant"] is False
    small = assess_batch_shift(
        x, x[:2].copy(), reference_proba=p, query_proba=p[:2].copy()
    )
    assert small["status"] == "insufficient" and small["shift_detected"] is None
    for family in ("values", "missingness", "probabilities"):
        assert small[family]["tested"] == 0 and small[family]["min_adjusted_p"] is None
    assert small["predictions"]["query"]["dominant"] is None
    assert small["predictions"]["query"]["saturated"] is None
    assert small["predictions"]["reference"]["saturated"] is True
    assert not assess_batch_shift(x, x[:2].copy(), min_samples=2)["shift_detected"]


def test_missing_values_limit_the_observed_distribution_only():
    x = np.full((20, 2), np.nan)
    r = assess_batch_shift(x, x.copy())
    assert r["status"] == "partial"
    assert r["values"]["status"] == "insufficient"
    assert r["missingness"]["tested"] == 2 and r["shift_detected"] is False
    b = x.copy()
    b[:, 0] = 2
    r = assess_batch_shift(x, b)
    assert r["shift_detected"] is True
    assert r["missingness"]["flagged"] == 1
    assert r["values"]["insufficient"] == 2


def test_positions_and_stable_ties_across_wide_blocks():
    x = np.zeros((50, 10100))
    y = x.copy()
    y[:, -7:] = 1
    report = assess_batch_shift(x, y)
    assert report["values"]["flagged"] == 7
    assert [v["column"] for v in report["values"]["top"]] == list(range(10093, 10098))
    y[:, :] = 0
    assert report["values"]["top"][0]["query_fraction"] == 0


def test_holdout_batch_and_json_replay_cannot_mutate_predictor_or_input():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(
        rng.normal(size=(160, 3)),
        columns=["a", "b", "c"],
        index=[f"unit-{i}" for i in range(160)],
    )
    model = JointViewClassifier(classifiers=("lr",), budgets=(), cv=3).fit(
        x.iloc[:60], (x.iloc[:60, 0] > 0).astype(int)
    )
    data = json.dumps(model.to_bundle(), allow_nan=False)
    frozen = load_joint_view_bundle(data)
    a, b = x.iloc[60:110].copy(), x.iloc[110:].copy()
    b["a"] -= 10
    a.iloc[0, 2] = np.nan
    original = a.copy(), b.copy()
    p, q = frozen.predict_proba(a), frozen.predict_proba(b)
    p.flags.writeable = q.flags.writeable = False

    def report(left, right, p1, p2):
        return assess_batch_shift(left, right, reference_proba=p1, query_proba=p2)

    first = report(a, b, p, q)
    assert first["values"]["flagged"] >= 1
    assert first["probabilities"]["flagged"] == 2
    assert first["predictions"]["query"]["dominant"] is True
    assert report(a.iloc[::-1], b.iloc[::-1], p[::-1], q[::-1]) == first
    assert report(a, b, model.predict_proba(a), model.predict_proba(b)) == first
    encoded = json.dumps(first, allow_nan=False)
    assert json.loads(encoded) == first and "unit-" not in encoded
    for frame, before in zip((a, b), original, strict=True):
        pd.testing.assert_frame_equal(frame, before)
    assert json.dumps(model.to_bundle(), allow_nan=False) == data
    np.testing.assert_array_equal(frozen.predict_proba(b), q)


def test_aligned_probability_frames_and_rejected_ambiguous_orders():
    x = pd.DataFrame(np.zeros((12, 2)), columns=["a", "b"])
    y = x.copy()
    p = pd.DataFrame(np.tile([0.1, 0.9], (12, 1)), columns=[0, 1])
    q = p.copy()

    def report(x, y, p, q):
        return assess_batch_shift(x, y, reference_proba=p, query_proba=q)

    assert not report(x, y, p, q)["shift_detected"]
    for bad in (
        q.iloc[:, ::-1],
        q.iloc[::-1],
        q.to_numpy(),
        q.set_axis([1, 1], axis=1),
        q.set_axis(["0", "1"], axis=1),
        q.set_axis([0, np.nan], axis=1),
        q.set_axis([" ", "ok"], axis=1),
    ):
        with pytest.raises(ValueError):
            report(x, y, p, bad)
    for bad in (
        y.iloc[:, ::-1],
        y.to_numpy(),
        y.set_axis(["a", "a"], axis=1),
        y.set_axis([0] * len(y)),
        y.set_axis([*range(11), np.nan]),
    ):
        with pytest.raises(ValueError):
            report(x, bad, p, q)
    x.index = p.index = pd.RangeIndex(12, name="row")
    y.index = q.index = pd.RangeIndex(11, 23, name="row")
    with pytest.raises(ValueError, match="Overlapping"):
        report(x, y, p, q)
    y.index = q.index = pd.RangeIndex(12, 24, name="row")
    assert report(x, y, p, q)["status"] == "tested"


def test_reject_reused_rows_even_when_overlapping_views_are_non_contiguous():
    x = np.arange(60).reshape(30, 2)
    assert assess_batch_shift(x[::2], x[1::2])["status"] == "tested"
    for other in (x, x[::2], x[::-1]):
        with pytest.raises(ValueError, match="disjoint"):
            assess_batch_shift(x, other)
    p = np.tile([0.0, 1.0], (30, 1))
    with pytest.raises(ValueError, match="disjoint"):
        assess_batch_shift(x, x.copy(), reference_proba=p, query_proba=p)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0},
        {"alpha": 1},
        {"alpha": True},
        {"alpha": np.nan},
        {"min_samples": 1},
        {"min_samples": True},
        {"min_samples": 10.0},
        {"collapse_fraction": 0.5},
        {"collapse_fraction": True},
        {"collapse_fraction": 1.01},
        {"collapse_fraction": np.nan},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        assess_batch_shift([[0]], [[1]], **kwargs)


def test_invalid_batches_and_predictions():
    x = np.zeros((12, 1))
    p = np.tile([0.1, 0.9], (12, 1))
    for bad in (
        np.ma.array(x),
        [["one"]],
        np.full_like(x, np.inf),
        [],
        [[1, 2]],
        x.ravel(),
        [[2**53 + 1]],
        [[-(2**53 + 1)]],
    ):
        with pytest.raises(ValueError):
            assess_batch_shift(x, bad)
    for bad in (
        None,
        p[:-1],
        np.ma.array(p),
        np.tile([1, 0, 0], (12, 1)),
        p * 2,
        np.full_like(p, np.nan),
        -p,
        p[:, 0],
    ):
        for left, right in ((bad, p), (p, bad)):
            with pytest.raises(ValueError):
                assess_batch_shift(x, x.copy(), reference_proba=left, query_proba=right)
