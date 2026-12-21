import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from tabnetics.feature_selection import (
    ComplementarySelector,
    PairCoverageSelector,
    attenuated_cover,
    load_feature_selection,
)


def data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(90, 9))
    y = np.arange(90) % 3
    X[:, :3] += y[:, None]
    return pd.DataFrame(X, columns=list("abcdefghi")), pd.Series(y)


@pytest.mark.parametrize("method", ["partial", "area", "attenuation"])
def test_split_and_mask_replay(method):
    X, y = data()
    selector = ComplementarySelector(3, method=method)
    fitted = clone(selector).fit(X[:75], y[:75])
    support = fitted.get_support(indices=True)
    assert len(support) == 3
    raw = X.iloc[75:, support].to_numpy()
    np.testing.assert_array_equal(fitted.transform(X[75:]), raw)
    bundle = json.loads(json.dumps(fitted.to_bundle(), allow_nan=False))
    replay = load_feature_selection(bundle)
    np.testing.assert_array_equal(replay.transform(X[75:]), raw)
    with pytest.raises(ValueError):
        replay.transform(X.iloc[75:, ::-1])
    with pytest.raises(ValueError):
        load_feature_selection({**bundle, "indices": [0, 0]})
    with pytest.raises(ValueError):
        load_feature_selection({**bundle, "indices": [True]})
    with pytest.raises(ValueError):
        load_feature_selection({**bundle, "indices": [-1]})
    with pytest.raises(ValueError):
        load_feature_selection({**bundle, "indices": [100]})
    with pytest.raises(ValueError):
        load_feature_selection({**bundle, "allow_nan": 1})
    with pytest.raises(ValueError):
        fitted.fit(X, y[::-1])
    with pytest.raises(NotFittedError):
        fitted.transform(X)
    with pytest.raises(ValueError):
        fitted.fit(X.mask(X > 2), y)
    with pytest.raises(ValueError):
        fitted.fit(np.ma.array(X), y)


def test_partial_projection_training_trace_obeys_weighted_loss_identity():
    X, y = data()
    w = np.arange(1, 91, dtype=float)
    w /= w.sum()
    z = (X.to_numpy() - w @ X.to_numpy()) * np.sqrt(w[:, None])
    z /= np.linalg.norm(z, axis=0)
    fitted = ComplementarySelector(4, overlap=0.1, max_loss=0.02).fit(
        X, y, sample_weight=w
    )
    total = 0
    for j, c in fitted.projection_steps_:
        energy = np.sum(z**2, axis=0)
        norm = np.linalg.norm(z[:, j])
        k = z[:, j] / norm
        before = k @ z
        z -= z[:, j, None] * c
        after = k @ z
        lost = energy - np.sum(z**2, axis=0)
        np.testing.assert_allclose(lost, before**2 - after**2, atol=2e-15)
        assert np.all(lost <= 0.02 * energy + 2e-15)
        total += lost.sum()
    assert total == pytest.approx(fitted.diagnostics_["energy_removed"])
    assert fitted.diagnostics_["limited_updates"] > 0
    with pytest.raises(ValueError):
        fitted.fit(X, y, sample_weight=np.zeros(len(y)))


def test_affordable_surrogates_and_area_against_direct_residuals():
    rng = np.random.default_rng(6)
    y = np.arange(120) % 2
    a = y + 0.2 * rng.normal(size=len(y))
    X = np.column_stack(
        [a, -a, a + 0.05 * rng.normal(size=len(y)), y + rng.normal(size=len(y))]
    )
    no = ComplementarySelector(2, max_loss=0).fit(X, y)
    hard = ComplementarySelector(2, max_loss=1, overlap=0).fit(X, y)
    partial = ComplementarySelector(2, max_loss=0.1, overlap=0).fit(X, y)
    assert no.diagnostics_["energy_removed"] == pytest.approx(0, abs=1e-14)
    assert (
        0 < partial.diagnostics_["energy_removed"] < hard.diagnostics_["energy_removed"]
    )
    assert hard.selection_order_[-1] == 3
    area = ComplementarySelector(2, method="area").fit(X, y)
    z = X - X.mean(axis=0)
    z /= np.linalg.norm(z, axis=0)
    q = z[:, area.selection_order_[0]]
    direct = np.sum((z - np.outer(q, q @ z)) ** 2, axis=0) * area.relevance_
    assert area.selection_order_[1] == direct.argmax() == 3
    assert area.marginal_gains_[1] == pytest.approx(direct.max())


def test_attenuation_complementary_witnesses_costs_and_nulls():
    table = np.array([[0.9, 0.9, 0.89, 0], [0, 0, 0.01, 0.8]])
    z = attenuated_cover(sparse.csc_matrix(table), 3)
    assert z.order.tolist() == [0, 3, 2]
    np.testing.assert_allclose(z.gains, [0.9, 0.8, 0.091])
    np.testing.assert_allclose(z.remaining, np.prod(1 - table[:, z.order], axis=1))
    cheap = attenuated_cover(table, 1, costs=[9, 1, 1, 0.1])
    assert cheap.order.tolist() == [3]
    for args in ({"costs": [0] * 4}, {"mass": [1, -1]}):
        with pytest.raises(ValueError):
            attenuated_cover(table, 3, **args)
    with pytest.raises(ValueError):
        attenuated_cover(table * 2, 2)
    X, y = data()
    custom = ComplementarySelector(1, method="attenuation")
    with pytest.raises(ValueError):
        custom.fit(X, y, sample_weight=np.ones(len(y)))
    baseline = PairCoverageSelector(1).fit(X, y)
    custom.fit(X, y)
    np.testing.assert_array_equal(
        custom.selection_order_, [baseline.uncapped_scores_.argmax()]
    )


def test_reject_one_dimensional_and_nonreal_coverage():
    for table in ([1, 0], np.array([[0.5j]]), sparse.csr_matrix([[0.5j]])):
        with pytest.raises(ValueError):
            attenuated_cover(table, 1)
    with pytest.raises(ValueError):
        attenuated_cover([[1.0]], 1, mass=[1j])
