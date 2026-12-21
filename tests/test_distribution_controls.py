import pickle

import numpy as np
import pytest
from tabnetics.distribution.controls import (
    AtomCDF,
    JumpCDF,
    MomentBinner,
    SlopeQuantiles,
    interval_cdf_excess,
)


@pytest.mark.parametrize("tail", ["exponential", "lognormal"])
def test_atom_tail_and_unknown_all_zero_support(tail):
    x = np.arange(1.0, 5.0)[:, None]
    full = AtomCDF(tail=tail).fit(np.vstack((np.zeros((4, 1)), x)))
    pos = AtomCDF(tail=tail).fit(x)
    assert full.atom_mass_ == 0.5
    np.testing.assert_allclose(full.transform(x), 0.5 + 0.5 * pos.transform(x))
    np.testing.assert_array_equal(full.interval([[0.0]]), [[0.0], [0.5]])
    with pytest.raises(ValueError):
        full.fit([[0.0], [0.0]])


def test_adverse_shared_latent_and_monotone_thresholds():
    a, b = np.array([0.25, 0.75]), np.array([0.5, 0.5])
    result = interval_cdf_excess([0, 1], a, b, [-1], [2])
    expected = max(
        np.mean((a - y) ** 2 - (b - y) ** 2) for y in ([0, 0], [0, 1], [1, 1])
    )
    assert result.shared == expected
    assert result.midpoint < result.shared < result.conservative
    fixed = interval_cdf_excess([0, 1], a, b, [0], [0])
    assert fixed.shared == fixed.midpoint == fixed.conservative
    with pytest.raises(ValueError, match="ordered"):
        interval_cdf_excess([0, 1], a, b, [1], [0])


def test_empirical_plateau_has_positive_blended_slope_and_clipped_tails():
    x = np.array([0, 0, 0, 1, 1, 2, 4.0])[:, None]
    with pytest.raises(ValueError, match="continuous"):
        SlopeQuantiles().fit(x)
    model = SlopeQuantiles(knots=9, fraction=0.2, continuous=True).fit(x)
    assert np.min(np.diff(model.quantiles_)) >= model.min_increment_ - 1e-14
    np.testing.assert_allclose(model.inverse_transform(model.transform(x)), x)
    np.testing.assert_equal(model.transform([[-1.0], [100.0]]), [[0.0], [1.0]])
    with pytest.raises(ValueError, match="resolvable"):
        model.fit(np.ones_like(x))


def test_ties_uniform_score_matches_simpson_rule_and_midrank():
    model = JumpCDF().fit([[0.0], [1.0], [1.0], [2.0]])
    x = [[1.0], [1.5], [-10.0], [10.0]]
    mid = model.transform(x)[:, 0]
    np.testing.assert_allclose(mid, [0.5, 0.75, 0, 1])
    a, b = model.interval(x)
    y = 0.4 * np.ones(len(mid))
    quadrature = ((a - y) ** 2 + 4 * (mid - y) ** 2 + (b - y) ** 2) / 6
    np.testing.assert_allclose(model.integrated_square(x, y), quadrature)
    assert JumpCDF().fit([[2], [2]]).integrated_square([[2]], [0.5])[
        0
    ] == pytest.approx(1 / 12)


@pytest.mark.parametrize("budget", [0.0, 0.04, 0.2, 2.0, 10.0])
def test_adjacent_moment_loss_telescopes_with_protected_thresholds(budget):
    rng = np.random.default_rng(417)
    x = rng.integers(0, 20, size=(300, 1))
    w = rng.integers(0, 10, len(x)).astype(float)
    w[x[:, 0] == 9] = 0
    w /= w.sum()
    model = MomentBinner(budget, thresholds=(5.0, 8.0, 12.0)).fit(x, sample_weight=w)
    z = pickle.loads(pickle.dumps(model)).transform(x)[:, 0]
    assert w @ z == pytest.approx(w @ x[:, 0])
    assert w @ (x[:, 0] - z) ** 2 == pytest.approx(model.cost_)
    assert w @ (x[:, 0] ** 2 - z**2) == pytest.approx(model.cost_)
    assert model.cost_ <= budget
    np.testing.assert_equal(
        np.searchsorted(model.thresholds_, z, side="right"),
        np.searchsorted(model.thresholds_, x[:, 0], side="right"),
    )
