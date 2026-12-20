"""Training support, constrained resource allocation and ledger checks."""

from itertools import product

import numpy as np
import pytest
from tabnetics.auto_router.controls import (
    affine_guard,
    burst_capacity,
    commission_probe,
    completion_bounds,
    segment_support,
)
from tabnetics.auto_router.runtime import DescriptorOODGate


def test_segment_projection_can_veto_hollow_support_but_not_override_existing_gate():
    gate = DescriptorOODGate(
        ("u", "v"), np.zeros(2), np.ones(2), -np.ones(2), np.ones(2)
    )
    x = [[-1, -1], [1, 1]]
    for q, allowed in [([0, 0], True), ([-0.3, 0.5], False), ([2, 2], False)]:
        result = gate.evaluate(dict(zip(("u", "v"), q)), enabled=True)
        s = segment_support(q, x, gate_result=result, max_distance=0.1)
        assert s["supported"] is allowed
        assert s["segment_distance"] <= s["nearest_distance"]
    assert not segment_support([2, 2], x, gate_result=result, max_distance=100)[
        "supported"
    ]
    with pytest.raises(ValueError):
        segment_support([0], [[0], [0]], max_distance=1)


def test_descriptor_cost_and_veto():
    terms = {
        "utility": 0.8,
        "cost": 2.0,
        "extra_cost": 0.1,
        "worst_harm": 0.005,
        "harm_limit": 0.01,
    }
    assert commission_probe(**terms, available=True, gain=0.05)["commission"]
    assert not commission_probe(**terms, available=True, gain=0.03)["commission"]
    assert not commission_probe(**terms, available=False, gain=0.05)["commission"]
    terms["worst_harm"] = 0.2
    assert not commission_probe(**terms, available=True, gain=2.0)["commission"]


def test_partial_stop_never_hides_a_winner_or_tie():
    for values in product([-1.0, 0.0, 1.0], repeat=4):
        for order in [values, values[::-1]]:
            for i in range(5):
                d = completion_bounds(
                    order[:i], remaining=4 - i, lower=-1, upper=1, target_sum=1
                )
                assert not d["stop"] or sum(values) < 1
                assert d["lower_sum"] <= sum(values) <= d["upper_sum"]
                assert d["complete"] == (i == 4)
    d = completion_bounds(
        [1e16, 1, -1e16], remaining=1, lower=-1e16, upper=1e16, target_sum=1e16
    )
    assert not d["stop"]


def test_affine_gain_matches_all_error_corners():
    x, w, e = (
        np.array([4, 1, 1]),
        np.array([0.1, 1, -0.5]),
        np.array([0.05, 0.05, 0.01]),
    )
    d = affine_guard(x, w, intercept=-0.86, radii=e)
    exact = min((x + e * sign) @ w - 0.86 for sign in product([-1, 1], repeat=3))
    assert d["lower_gain"] == pytest.approx(exact)
    assert d["nominal"] > 0 and not d["switch"]


def test_correlated_demand():
    d = burst_capacity([0, 1, 10], tolerance=0.25, weights=[5.0, 4.0, 1.0])
    assert d["empirical"] <= d["bound"] <= 0.25
    assert d["overflow_at"] == 7
    assert burst_capacity([0], tolerance=0.1)["overflow_at"] == 1
    with pytest.raises(ValueError):
        burst_capacity([-2, 1], tolerance=0.5)
