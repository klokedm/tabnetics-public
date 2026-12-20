"""Calibration, rank and action rules on separately supplied predictions."""

from itertools import combinations, product

import numpy as np
import pytest
from tabnetics.classification.actions import (
    allocate_reviews,
    common_action,
    measurement_value,
    rejection_region,
    switching_actions,
)
from tabnetics.classification.calibration import (
    BinCalibration,
    ConfusionTransport,
    ContextCorrection,
    PriorOdds,
    QuadraticCalibration,
)
from tabnetics.classification.uncertainty import (
    RankEnvelope,
    ambiguous_quantile,
    consensus_sets,
    replay_interval,
    tied_set,
)


def test_quadratic_preserves_endpoints_and_order_even_when_ranking_wrong():
    p = np.linspace(0, 1, 101)
    model = QuadraticCalibration.fit(p, (p < 0.8).astype(int), limit=0.6)
    q = model.transform(p)
    assert q[0] == 0 and q[-1] == 1 and abs(model.coefficient) <= 0.6
    assert np.all(np.diff(q) >= 0.004 - 1e-14)
    assert np.all(np.diff(q) <= 0.016 + 1e-14)
    assert QuadraticCalibration.fit([0, 1], [1, 0], limit=0.9).coefficient == 0
    with pytest.raises(ValueError):
        QuadraticCalibration.fit([0.5], [1], limit=1.0)


def test_prior_band_matches_identity_and_refuses_wide_cases():
    band = PriorOdds(0.5, 2)
    p = np.linspace(0, 1, 11)
    lo, hi = band.interval(p)
    np.testing.assert_allclose(hi - lo, 1.5 * p * (1 - p) / ((1 + p) * (1 - 0.5 * p)))
    q, valid = band.point(p, multiplier=1, max_width=0.2)
    assert np.isnan(q[~valid]).all() and not valid[5] and valid[0] and valid[-1]
    np.testing.assert_allclose(q[valid], p[valid])
    with pytest.raises(ValueError):
        band.point(p, multiplier=3, max_width=0.4)


def test_confusion_edges_unseen_classes_and_permutation():
    x = np.array([[0.9, 0.05, 0.05], [0.3, 0.7, 0], [0.5, 0.4, 0.1], [0.2, 0.7, 0.1]])
    y = np.array([1, 1, 2, 2])
    fit = ConfusionTransport.fit(x, y, edges=[(0, 1)], shrinkage=0.2)
    np.testing.assert_allclose(fit.matrix, [[0.6, 0, 0], [0.4, 1, 0], [0, 0, 1]])
    q = fit.transform(x)
    np.testing.assert_allclose(q.sum(axis=1), 1)
    perm = ConfusionTransport.fit(x[:, ::-1], 2 - y, edges=[(2, 1)], shrinkage=0.2)
    np.testing.assert_allclose(perm.transform(x[:, ::-1]), q[:, ::-1])


def test_context_correction_preserves_pooled_mass_when_errors_cancel():
    p = [0.5] * 6
    g = [0, 0, 1, 1, 1, 1]
    model = ContextCorrection.fit(p, [1, 1, 0, 0, 0, 1], g, lower=0.4, upper=0.6)
    adjusted = model.transform(p, g)
    assert 0 < model.shrinkage < 1
    assert adjusted.mean() == pytest.approx(0.5)
    assert adjusted[0] > adjusted[-1]
    np.testing.assert_array_equal(model.transform([0, 1], [0, 1]), [0.0, 1.0])
    with pytest.raises(ValueError):
        model.transform([0.5], [2])
    with pytest.raises(ValueError):
        ContextCorrection.fit(p, g, [0] * 6, lower=0.4, upper=0.6)


def test_label_error_uses_brier_risk_rather_than_midpoint():
    p = [0.1] * 5 + [0.9] * 5
    y = [1, 0, 0, 0, 0, 1, 1, 1, 0, 0]
    fit = BinCalibration.fit(p, y, cuts=[0.6], max_flips=1)
    assert fit.rates == (0.4, 0.5)
    for (lo, hi), rate in zip(fit.intervals, fit.rates):

        def risk(v, lo=lo, hi=hi):
            return max(v * v + (1 - 2 * v) * r for r in (lo, hi))

        assert risk(rate) <= min(risk(v) for v in np.linspace(0, 1, 101)) + 1e-12
    with pytest.raises(ValueError):
        BinCalibration.fit(p, y, cuts=[0.3, 0.7], max_flips=1)


def test_interval_rank_contains_every_endpoint_completion():
    lo = np.array([0.0, 0.1, 0.2])
    hi = np.array([0.1, 0.3, 0.2])
    for k in range(1, 5):
        a, b = RankEnvelope.fit(lo, hi, rank=k).sets([[0.1, 0.3]], [[0.2, 0.4]])
        for scores in product(*zip(lo, hi)):
            for queries in product([0.1, 0.2], [0.3, 0.4]):
                accepted = np.array([sum(s < q for s in scores) < k for q in queries])
                assert (a <= accepted).all() and (accepted <= b).all()


def test_ambiguous_quantile_equals_worst_corner_including_query_atom():
    scores = np.array([0.4, 0.1, 0.2])
    low = np.array([1.0, 0.5, 1.0])
    high = np.array([1.0, 2.0, 3.0])
    for alpha in [0.1, 0.25, 0.5, 0.75]:
        got = ambiguous_quantile(scores, low, high, alpha=alpha, query_upper=1.0)
        corners = []
        for mass in product(*zip(low, high)):
            order = np.argsort(scores)
            rank = np.searchsorted(
                np.cumsum(np.array(mass)[order]), (1 + sum(mass)) * (1 - alpha)
            )
            corners.append(np.r_[scores[order], np.inf][rank])
        assert got == max(corners)
    assert (
        ambiguous_quantile([1, 2, 3], [1] * 3, [1] * 3, alpha=0.25, query_upper=1) == 3
    )


def test_ties_use_one_uniform_per_query_and_replay():
    scores = [0.1, 0.3, 0.3, 0.3, 0.3, 0.9]
    queries = np.full((100, 2), 0.3)
    u = (np.arange(100) + 0.5) / 100
    a = tied_set(scores, queries, rank=2, uniforms=u)
    assert np.all(a[:, 0] == a[:, 1]) and a.mean() == 0.25
    assert tied_set(scores, queries, rank=2).all()
    np.testing.assert_array_equal(a, tied_set(scores, queries, rank=2, uniforms=u))
    with pytest.raises(ValueError):
        tied_set(scores, queries, rank=2, uniforms=[1] * 100)


def test_consensus_uses_no_independence_assumption():
    masks = np.array(list(product([False, True], repeat=3))).T[:, :, None]
    for r in range(1, 4):
        accepted = consensus_sets(masks, misses=r)
        assert r * (~accepted).sum() <= (~masks).sum()
    assert not consensus_sets(masks, misses=1)[0].any()
    assert consensus_sets(masks, misses=3).sum() == 7


def test_replay_interval_needs_mixed_term():
    lo, hi = replay_interval(
        [0], [0], quantile=0, center_error=0.1, scale_error=0.2, quantile_error=0.3
    )
    assert lo[0] <= -0.16 and hi[0] >= 0.16
    for v, d, e in product([-0.1, 0.1], [-0.2, 0.2], [-0.3, 0.3]):
        lo, hi = replay_interval(
            [2], [1], quantile=3, center_error=0.1, scale_error=0.2, quantile_error=0.3
        )
        assert lo[0] <= 2 + v - (1 + d) * (3 + e) and hi[0] >= 2 + v + (1 + d) * (3 + e)


def test_intersect_minimizers_and_rejection_ties():
    costs = [[0, 1], [1, 0], [0.25, 0.25]]
    decisions = common_action(
        [0, 0.25, 0.1, 0.75], [0.25, 0.75, 0.9, 0.95], costs=costs
    )
    np.testing.assert_array_equal(decisions, [0, 2, -1, 1])
    info = rejection_region(false_positive=2, false_negative=1, width=0.4)
    a, b = info["interval"]
    assert b - a == pytest.approx(0.4)
    assert (
        rejection_region(false_positive=1, false_negative=1, cost=0.5)["interval"]
        is None
    )


def test_bounded_review_matches_exhaustion():
    ordinary = np.array([0.2, 0.45, 0.9, 0.3, 0.3])
    review = np.array([0.3, 0.2, 0.8, 0.2, 0.2])
    for k in range(6):
        result = allocate_reviews(ordinary, review, slots=k)
        expected = max(
            sum((ordinary - review)[i] for i in subset)
            for n in range(k + 1)
            for subset in combinations(range(5), n)
        )
        assert result["saving"] == pytest.approx(expected)
        assert all(i != 0 for i in result["indices"])


def test_high_variance_same_action_has_no_measurement_value():
    gain, take = measurement_value([0.5, 0.5], [1, -1], [100, 1], price=0.2)
    np.testing.assert_array_equal(gain, [0, 0.5])
    np.testing.assert_array_equal(take, [False, True])


def test_switches_reset_on_gap_and_new_unit_and_refuse_ties():
    x = [1, 0, -0.5, -1, 1, 0, 0]
    u = [1] * 6 + [2]
    y = switching_actions(
        x,
        timestamps=[1, 2, 3, 4, 5, 11, 1],
        units=u,
        initial=0,
        threshold=0.5,
        maximum_gap=2,
    )
    np.testing.assert_array_equal(y, [1, 1, 1, 0, 1, 0, 0])
    with pytest.raises(ValueError):
        switching_actions(
            [1, 1], timestamps=[1, 1], units=[3, 3], initial=0, threshold=0.1
        )
    with pytest.raises(ValueError):
        switching_actions(
            [1, 1, 1], timestamps=[1, 2, 3], units=[3, 4, 3], initial=0, threshold=0.1
        )
