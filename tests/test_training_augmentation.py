import numpy as np
import pytest
from tabnetics.pipeline.training_augmentation import (
    contract_pairs,
    protected_jitter,
    prototype_mix,
    quadratic_mix,
    residual_orbit,
)


def check_mass(out, X, w):
    np.testing.assert_allclose(out.sample_weight.sum(), sum(w))
    charged = np.bincount(
        out.ancestors.ravel(), weights=out.debits.ravel(), minlength=len(w)
    )
    np.testing.assert_allclose(charged, w)
    assert out.diagnostics["units"] == len(set(out.unit_ids))
    assert np.all((out.ancestors >= 0) & (out.ancestors < len(X)))


def test_same_class_contraction_and_thin_rank_control():
    X = np.array([[9.0], [1.0], [2.0], [3.0]])
    y = [1, 1, 0, 0]
    w = [2, 1, 1, 1]
    result = contract_pairs(
        X, y, [[0, 1]], units=[0, 1, 2, 2], shrink=0.5, fraction=0.5, sample_weight=w
    )
    check_mass(result, X, w)
    np.testing.assert_allclose(result.sample_weight @ result.X, w @ X)
    np.testing.assert_allclose(
        result.sample_weight @ (result.X**2), w @ (X**2) - 2 * 0.5 * (1 - 0.5**2) * 16
    )
    for pairs in ([[0, 1]], [[0, 2]], [[0, 1], [0, 1]], [[0, 4]]):
        with pytest.raises(ValueError):
            contract_pairs(X, y, pairs, units=range(4), shrink=0, fraction=1)


def test_scalar_quadratic_chord_and_soft_responses():
    x = [[-1.0], [1.0]]

    def mix(q, budget):
        return quadratic_mix(
            x,
            [0, 1],
            [[0, 1]],
            units=[0, 1],
            quadratic=q,
            t=0.25,
            max_error=budget,
            fraction=1,
        )

    for q in ([[0]], [[1]]):
        out = mix(q, 0.75)
        check_mass(out, x, [1, 1])
        np.testing.assert_allclose(out.y, [[0.75, 0.25], [0.25, 0.75]])
    with pytest.raises(ValueError):
        mix([[1]], 0.749)
    with pytest.raises(ValueError):
        mix(lambda z: z**3, 0.75)


def test_hidden_rival_pocket_despite_prototype_margin():
    X = np.array([[-2, 0], [2, 0], [0, 0], [0, 10], [0, 11]], float)
    y = [1, 1, 0, 0, 0]
    out = prototype_mix(X, y, [[0, 1]], units=range(5), margin=5, t=0.5, fraction=0.5)
    check_mass(out, X, np.ones(5))
    # Nearest observed neighbor is a rival even though the fixed prototypes clear.
    np.testing.assert_array_equal(out.X[-1], X[2])
    assert out.y[-1] != y[2]
    with pytest.raises(ValueError):
        prototype_mix(X, y, [[0, 1]], units=range(5), margin=100, t=0.5, fraction=0.5)


def test_shared_box_limit_preserves_contrast_independent_clipping_fails():
    x = np.array([[0.9, 0.2], [0.0, 0.0]])
    kw = {
        "X": x,
        "y": [0, 1],
        "units": [0, 1],
        "columns": [0, 1],
        "step": 1,
        "lower": [0, 0],
        "upper": [1, 1],
    }
    out = protected_jitter(contrast=[1, 1], **kw)
    check_mass(out, x, [1, 1])
    np.testing.assert_allclose(out.X.sum(axis=1), x[out.ancestors[:, 0]].sum(axis=1))
    assert np.clip(x[0] + [1, -1], 0, 1).sum() != x[0].sum()
    assert not np.isclose((x[0] + [np.sqrt(0.02), 0]).sum(), x[0].sum())
    with pytest.raises(ValueError):
        protected_jitter(contrast=[0, 0], **kw)


def test_nuisance_orbit_and_orientation_counterexample():
    X = np.array([[3.0, -4.0, 9.0]])
    kw = {"X": X, "y": [1], "units": ["a"], "columns": [0, 1]}
    out = residual_orbit(residuals=[[2, -3]], isotropic=True, **kw)
    check_mass(out, X, [1])
    v = out.X[:, :2] - [1, -1]
    np.testing.assert_allclose(v.mean(axis=0), 0)
    np.testing.assert_allclose(v.T @ v, 26 * np.eye(2))
    assert not np.all(v[:, 0] > 0)  # an orientation-sensitive label is not preserved
    assert np.all(out.X[:, 2] == 9)
    for residual, ok in (([[2, -3]], False), ([[2, np.nan]], True), (None, True)):
        with pytest.raises(ValueError):
            residual_orbit(residuals=residual, isotropic=ok, **kw)


def test_held_out_rows_cannot_supply_an_ancestor():
    x = np.arange(24.0).reshape(12, 2)
    y = np.arange(12) % 2
    kw = {"units": np.arange(8), "shrink": 0.5, "fraction": 0.5}
    a = contract_pairs(x[:8], y[:8], [[1, 3]], **kw)
    x[8:] = 1e6
    y[8:] = 0
    b = contract_pairs(x[:8], y[:8], [[1, 3]], **kw)
    np.testing.assert_array_equal(a.X, b.X)
    assert a.ancestors.max() < 8
    with pytest.raises(ValueError):
        contract_pairs(x[:8], y[:8], [[0, 8]], **kw)
