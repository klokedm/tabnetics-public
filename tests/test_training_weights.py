from itertools import product

import numpy as np
import pytest
from tabnetics.pipeline.training_weights import (
    exchange_mass,
    limit_concentration,
    match_mass,
    repair_association,
    view_mass,
)


def test_exchange_clipping_and_global_reference():
    # One independent pair. Equal means at unit weights are the neutral reference.
    for target in (-2, 0, 1.5, 4):
        w, d = exchange_mass(
            [[1], [0]],
            [1, 1],
            [[0, 1]],
            target=[target],
            penalty=0.1,
            floor=0.4,
            ceiling=1.6,
        )
        assert w.sum() == pytest.approx(2)
        assert min(w) >= 0.4 and d["after"] <= d["before"]
        ref = np.r_[
            np.linspace(0.4, 1.6, 101), np.random.default_rng(42).uniform(0.4, 1.6, 200)
        ]
        assert (
            d["after"] + 0.1 * (w[0] - 1) ** 2
            <= min((ref - target) ** 2 + 0.1 * (ref - 1) ** 2) + 1e-14
        )
    assert d["clipped"] == 1 and w[0] == pytest.approx(1.6)
    with pytest.raises(ValueError):
        exchange_mass([[1], [0]], [0, 1], [[0, 1]], target=[0], penalty=0)


def test_unit_view_repetition_changes_only_perturbed_loss():
    w, d = view_mass(
        [0, 0, 0, 1], [0, 0, 1, 0], reliability=[5, 5, 4, 2], unit_weight=[2, 2, 2, 1]
    )
    v, _ = view_mass([0, 0, 1], [0, 1, 0], reliability=[5, 4, 2], unit_weight=[2, 2, 1])
    assert d == {"units": 2, "views": 3, "copies": 1}
    base = v @ [3, 1, 2]
    assert w @ [3, 3, 1, 2] == pytest.approx(base)
    assert w @ [4, 3, 1, 2] != pytest.approx(base)
    assert w @ [3, 3, 1, 2] != pytest.approx(np.mean([3, 3, 1, 2]) * 3)
    with pytest.raises(ValueError):
        view_mass([0, 0], [1, 1], reliability=[5, 4])


def test_neutral_interpolation_against_hard_cap():
    v = [0, 0, 1, 3]
    for cap, t in ((4, 0), (5.5, 0.5), (10, 1)):
        w, d = limit_concentration(v, squared_cap=cap)
        assert w.sum() == pytest.approx(4) and w @ w == pytest.approx(cap)
        assert d["fraction"] == pytest.approx(t)
    unchanged, _ = limit_concentration([2, 2], squared_cap=8)
    np.testing.assert_array_equal(unchanged, [2, 2])
    with pytest.raises(ValueError):
        limit_concentration(v, squared_cap=3.99)


def test_edges_without_overlap_choose_null_even_at_equality():
    a = np.array([2, 2, 2, -1])
    e = np.array([1, 2, 3, 1])
    t = match_mass(a, e, penalty=1)
    np.testing.assert_equal(t, [0.5, 0, 0, 0])
    assert np.all(t * (a - e) - t * t >= a - e - 1)
    with pytest.raises(ValueError):
        match_mass(a, e, penalty=0)


def test_rectangle_preserves_margins_and_reports_unresolved():
    y = [0, 0, 1, 1]
    g = [0, 1, 0, 1]
    for raw in product([1, 2, 7], repeat=4):
        w, d = repair_association(y, g, sample_weight=raw)
        for axis in (0, 1):
            np.testing.assert_allclose(
                w.reshape(2, 2).sum(axis), np.array(raw).reshape(2, 2).sum(axis)
            )
        assert abs(d["after"]) < 1e-12
    w, d = repair_association(y, g, sample_weight=[9, 1, 1, 9], floor_fraction=0.9)
    assert d["limited"] and 0 < d["after"] < d["before"]
    with pytest.raises(ValueError):
        repair_association(y[:3], g[:3])


def test_hard_clipping_at_the_same_effective_support_can_leave_less_bias():
    w, _ = limit_concentration([1, 1, 7, 9], squared_cap=90)
    # Symmetric hard clipping of both large weights followed by renormalization.
    clipped = np.array([3, 3, 6, 6])
    assert w.sum() == pytest.approx(clipped.sum()) and w @ w == pytest.approx(
        clipped @ clipped
    )
    contrast = np.array([0, 0, -1, 1])
    assert clipped @ contrast == 0 and w @ contrast > 0
