"""Independent small enumerations of fixed-outcome diagnostics."""

from itertools import combinations, product

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from tabnetics.validation.classifier_regret import summarize_panel
from tabnetics.validation.diagnostics import (
    accuracy_sensitivity,
    auc_interval,
    harm_tail,
    selection_regret,
    source_auc,
)


def test_weighted_source_matrix_matches_direct_pair_sums():
    y = np.array([0, 0, 1, 0, 1, 0, 1])
    s = np.array([1, 2, 2, 1, 2, 2, 0])
    w = np.array([2, 5, 1, 0, 3, 1, 9])
    g = np.array([2, 1, 1, 2, 2, 0, 2])
    report = source_auc(y, s, g, sample_weight=w, pair_matrix=True)
    masses, wins = np.zeros((2, 3, 3))
    for i, j in product(np.flatnonzero(y), np.flatnonzero(1 - y)):
        masses[g[i], g[j]] += w[i] * w[j]
        wins[g[i], g[j]] += w[i] * w[j] * ((s[i] > s[j]) + (s[i] == s[j]) / 2)
    np.testing.assert_array_equal(report["pair_mass"], masses)
    np.testing.assert_array_equal(report["pair_credit"], wins)
    assert report["within_by_source"][0] is None
    assert report["pooled"] == pytest.approx(roc_auc_score(y, s, sample_weight=w))
    assert report["pooled_minus_within"] == pytest.approx(
        report["across_mass"] / masses.sum() * (report["across"] - report["within"])
    )


def test_source_mix_reversal_and_missing_strata():
    y = [0] * 10 + [1] * 10
    g = [0] * 9 + [1] + [0] + [1] * 9
    for sign, value in [(1, 0.9), (-1, 0.1)]:
        r = source_auc(y, sign * np.array(g), g)
        assert r["pooled"] == value
        assert r["source_macro"] == r["within"] == 0.5
    assert source_auc(y, g, [1] * 20)["across"] is None
    assert source_auc(y, g, y)["within"] is None


def test_interval_and_accuracy_extrema():
    lo, hi, y = [1, 1, 2, 2], [1, 3, 2, 3], np.array([0, 1, 1, 0])
    w = [1, 1, 2, 1]
    scores = [roc_auc_score(y, s, sample_weight=w) for s in product(*zip(lo, hi))]
    assert auc_interval(y, lo, hi, sample_weight=w) == pytest.approx(
        (min(scores), max(scores))
    )
    a, b = 1 - y, np.ones_like(y)
    for k in range(5):
        d = accuracy_sensitivity(y, a, b, max_flips=k)
        values = [
            np.mean(a == z) - np.mean(b == z)
            for z in product([0, 1], repeat=4)
            if (y != z).sum() <= k
        ]
        assert (d["lower"], d["upper"]) == (min(values), max(values))
    assert accuracy_sensitivity(y, a, a, max_flips=2)["lower"] == 0


def test_selection_and_execution_are_distinct():
    loss = {"fixed": 0.4, "chosen": 0.5, "retrospective": 0.2, "lost": None}
    d = selection_regret(loss, reference="fixed", selected="chosen", deployed_loss=0.6)
    assert d["failed"] == ["lost"]
    assert d["realized_gain"] == pytest.approx(-0.2)
    assert d["available_gain"] - d["selection_regret"] - d[
        "execution_loss"
    ] == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        selection_regret(loss, reference="fixed", selected="lost", deployed_loss=0.6)


def test_tail_including_tied_harms_and_improvements():
    harm = [-0.1, -0.3, -0.3, -0.5]
    for k in range(1, 5):
        d = harm_tail(harm, k=k)
        target = max(map(sum, combinations(harm, k)))
        assert d["tail_mean"] * k == pytest.approx(target)
        assert d["threshold_sum"] == pytest.approx(target)
    with pytest.raises(ValueError):
        harm_tail(harm, k=0)


def test_panel_tail_only_on_complete_pairs():
    def profile(ba):
        return {"status": "complete", "outer_ba": ba, "seconds": 0.0, "winner": "lr"}

    names = ["a", "b", "c"]
    rows = [
        {
            "dataset": name,
            "seed": 7,
            "tier": "same",
            "split_fingerprint": "split",
            "inner_split_sha256": "training",
            "profiles": {"lr": profile(0.5), "other": profile(v)},
        }
        for name, v in zip(names, [0.4, 0.7, 0.5])
    ]

    def result(k):
        return summarize_panel(
            rows,
            datasets=names,
            seeds=[7],
            profiles=["lr", "other"],
            control="lr",
            harm_tail_size=k,
        )["policies"]["other"]

    assert "harm_tail" not in result(None)
    assert result(1)["harm_tail"]["datasets"] == ["a"]
    rows[0]["profiles"]["other"]["status"] = "failed"
    assert result(1)["harm_tail"] is None


@pytest.mark.parametrize(
    "bad",
    [
        lambda: source_auc([1, 0], [1, 2], ["a"]),
        lambda: source_auc([1, 0], [1, 2], ["a", "b"], sample_weight=[0.0, 1.0]),
        lambda: source_auc([1, 0], [np.nan, 2], ["a", "b"]),
        lambda: auc_interval([0, 1], [2, 1], [1, 2]),
        lambda: auc_interval(
            [0, 1], [0.0, 0.0], np.ma.array([1, 1], mask=[True, False])
        ),
        lambda: accuracy_sensitivity([0, 1], [0, 2], [0, 1], max_flips=1),
    ],
)
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        bad()
