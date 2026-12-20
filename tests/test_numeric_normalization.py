import pickle

import numpy as np
import pytest
from sklearn.base import clone
from tabnetics.pipeline.normalization import (
    ChordScaler,
    ContrastScaler,
    MissingVarianceScaler,
    QuantileBendScaler,
    SlopeScaler,
)


@pytest.mark.parametrize(
    "model",
    [
        SlopeScaler(),
        MissingVarianceScaler(),
        QuantileBendScaler(),
        ChordScaler(),
    ],
)
def test_control_replay_is_fit_only(model):
    train = np.array(
        [[1.0, 3.0, 1.0], [1.0, 2.0, 1.0], [-1.0, 8.0, 1.0], [9.0, -2.0, 1.0]]
    )
    test = np.array([[2.0, 3.0, 0.0], [7.0, 8.0, 9.0]])
    fitted = clone(model).fit(train)
    expected = fitted.transform(test)
    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(restored.transform(test[:1]), expected[:1])
    np.testing.assert_array_equal(restored.transform(test[::-1]), expected[::-1])
    with pytest.raises(ValueError):
        restored.transform(test[:, :2])


def test_slope_bounds_against_saturation_and_no_compression():
    x = np.arange(-4.0, 5.0)[:, None]
    query = np.array([-1e6, -100.0, -1.0, 0.0, 1.0, 100.0, 1e6])[:, None]
    model = SlopeScaler(slope=0.2).fit(x)
    scaled = SlopeScaler(slope=1).fit(x).transform(query)
    got = model.transform(query)
    ratios = np.diff(got.ravel()) / np.diff(scaled.ravel())
    assert np.all((ratios >= 0.2) & (ratios <= 1))
    np.testing.assert_allclose(got, -got[::-1])
    assert np.clip(scaled, -1, 1)[-1] == np.clip(scaled, -1, 1)[-2]
    with pytest.raises(ValueError):
        SlopeScaler(slope=0).fit(x)


@pytest.mark.parametrize("alpha", [0.0, 0.25, 1.0])
def test_missing_variance_mask_and_population_moments(alpha):
    data = np.array([[1.0], [3.0], [np.nan], [np.nan], [np.nan]])
    model = MissingVarianceScaler(alpha=alpha).fit(data)
    z, mask = model.transform(data).T
    np.testing.assert_array_equal(mask, np.isnan(data[:, 0]))
    assert np.all(z[mask == 1] == 0)
    assert np.var(z) == pytest.approx(0.4 / (alpha + (1 - alpha) * 0.4))
    with pytest.raises(ValueError, match="entirely missing"):
        model.fit(np.full((3, 1), np.nan))


def test_quantile_bending_keeps_knots_and_linear_tails():
    x = np.array([0.0] * 7 + [1.0, 2.0, 4.0, 20.0, 25.0, 30.0])[:, None]
    linear = QuantileBendScaler(n_knots=5, max_bend=0).fit(x)
    bent = QuantileBendScaler(n_knots=5).fit(x)
    knots, probs, bend = bent.cells_[0]
    assert len(knots) < 5
    assert np.any(bend != 0)
    np.testing.assert_allclose(bent.transform(knots[:, None]).ravel(), probs)
    tails = [[-0.1], [31.0]]
    np.testing.assert_array_equal(bent.transform(tails), linear.transform(tails))
    assert np.all(
        np.diff(bent.transform(np.linspace(-2, 33, 500)[:, None]).ravel()) > 0
    )


def test_chord_uses_only_reflection_and_avoids_squared_overflow():
    model = ChordScaler(resolution=0.1).fit([[-1], [1]])
    x = np.array([-1e200, -1.0, 0.0, 1.0, 10.0, 1e200])
    first, second, tail = model.transform(x[:, None]).T
    np.testing.assert_allclose(first**2 + second**2, 1)
    np.testing.assert_array_equal(tail, [-1e200, 0, 0, 0, 0, 1e200])
    assert np.hypot(first[0] - first[-1], second[0] - second[-1]) <= 0.1
    with pytest.raises(ValueError):
        ChordScaler(radius=0).fit(x[:, None])


def _from_moments(a, b, c=0.0):
    axes = np.vstack((np.eye(2), -np.eye(2))) @ np.linalg.cholesky([[a, c], [c, b]]).T
    return axes @ np.array([[1.0, 1.0], [1.0, -1.0]])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_target_scale_reflection_and_budget(sign):
    x = _from_moments(16, 1)
    x[:, 1] *= sign
    scaler = ContrastScaler((0, 1), target=0.4).fit(x)
    out = scaler.transform(x)
    assert np.corrcoef(out.T)[0, 1] == pytest.approx(sign * 0.4)
    np.testing.assert_allclose(
        out[:, 0] + sign * out[:, 1], (x[:, 0] + sign * x[:, 1]) / x[:, 0].std()
    )
    with pytest.raises(ValueError, match="budget"):
        ContrastScaler((0, 1), max_gain=1).fit(x)


def test_nominal_minimax_preserves_sum_and_active_sources_without_replay_labels():
    x = np.vstack((_from_moments(16, 1), _from_moments(1, 1)))
    labels = np.repeat(["a", "b"], 4)
    nominal = ContrastScaler((0, 1), mode="minimax").fit(x, groups=labels)
    assert nominal.gain_ == pytest.approx(2)
    assert nominal.active_sources_ == ("a", "b")
    assert nominal.worst_correlation_ == pytest.approx(0.6)
    out = pickle.loads(pickle.dumps(nominal)).transform(x)
    np.testing.assert_allclose(x.sum(axis=1), out.sum(axis=1))
    for section in (out[:4], out[4:]):
        assert abs(np.corrcoef(section.T)[0, 1]) == pytest.approx(0.6)
    same = ContrastScaler(
        (0, 1), mode="minimax", uncertainty={"a": (0.5, 2), "b": (0.5, 2)}
    )
    assert same.fit(x, groups=labels).gain_ == pytest.approx(2)
    with pytest.raises(ValueError, match="singular"):
        nominal.fit(np.column_stack((x[:, 0], x[:, 0])), groups=labels)
    with pytest.raises(ValueError, match="every training source"):
        same.fit(x, groups=np.zeros(len(x)))


@pytest.mark.parametrize("reverse", [True, False])
def test_unequal_uncertainty_gain_both_root_branches(reverse):
    x = np.vstack((_from_moments(5, 1, 1), _from_moments(1, 5, 1), _from_moments(1, 1)))
    if reverse:
        x[:, 1] *= -1
    labels = np.repeat([0, 1, 2], 4)
    expected = np.sqrt((94 + 3 * np.sqrt(323)) / 77)
    for solver in ("crossing", "interval"):
        model = ContrastScaler(
            (0, 1),
            mode="minimax",
            uncertainty={0: (0.5, 2), 1: (1, 1), 2: (1, 1)},
            solver=solver,
        )
        model.fit(x, groups=labels)
        assert model.gain_ == pytest.approx(1 / expected if reverse else expected)
        assert model.active_sources_ == (0, 1)
        assert model.worst_correlation_ > 0.8


def test_minimax_agrees_with_direct_minimization_for_full_covariances():
    from scipy.optimize import minimize_scalar

    rng = np.random.default_rng(418)
    for _ in range(10):
        draws = rng.normal(size=(4, 2, 2))
        covariances = draws @ draws.transpose(0, 2, 1) + 0.1 * np.eye(2)
        x = np.vstack([_from_moments(c[0, 0], c[1, 1], c[0, 1]) for c in covariances])
        labels = np.repeat(np.arange(4), 4)
        factors = rng.uniform(1, 3, 4)
        bounds = {i: (1.0, p * p) for i, p in enumerate(factors)}

        def worst(t, covariances=covariances, factors=factors):
            a, b, c = covariances[:, 0, 0], covariances[:, 1, 1], covariances[:, 0, 1]
            rho = np.abs(a - t * t * b) / np.sqrt(
                (a + t * t * b) ** 2 - 4 * t * t * c * c
            )
            return np.max(factors * np.sqrt((1 + rho) / (1 - rho)))

        result = minimize_scalar(
            worst, method="bounded", bounds=(1e-4, 10), options={"xatol": 1e-11}
        )
        for solver in ("crossing", "interval"):
            scaler = ContrastScaler(
                (0, 1), mode="minimax", uncertainty=bounds, solver=solver
            )
            scaler.fit(x, groups=labels)
            assert scaler.gain_ == pytest.approx(result.x, rel=1e-6)
            assert worst(scaler.gain_) <= result.fun + 1e-8
