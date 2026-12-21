import pickle

import numpy as np
import pytest
from tabnetics.pipeline.compression import (
    PairFold,
    ProtectedSketch,
    margin_read,
    sum_ordered_terms,
)


def test_sign_selection_and_counterexample():
    x = np.array([[2.0, 2.0, 9.0], [3.0, -3.0, 8.0]])
    model = PairFold(((0, 1),)).fit(x, sample_weight=[4.0, 1.0])
    assert model.signs_[0] == 1
    assert model.defects_[0] == pytest.approx(18 / 5)
    np.testing.assert_equal(
        model.inverse_transform(model.transform(x)), [[2, 2, 9], [0, 0, 8]]
    )
    assert PairFold(((0, 1),)).fit(x).signs_[0] == -1
    # The low-energy sign of a difference can encode the entire class signal.
    near = np.array([[1.01, 0.99], [0.99, 1.01]])
    folded = PairFold(((0, 1),)).fit_transform(near)
    assert folded[0] == folded[1]
    with pytest.raises(ValueError, match="budget"):
        PairFold(((0, 1),), max_defect=0.0).fit(near)


def test_matching_and_signed_radius_stability():
    x = np.array([[3.0, 4.0, 5.0, 12.0], [-3.0, 0.0, 5.0, 0.0]])
    model = PairFold(((0, 1), (2, 3), (0, 3)), mode="radius").fit(x)
    assert len(model.pairs_) == 2
    z = pickle.loads(pickle.dumps(model)).transform(x)
    assert z[0, 0] == 5 and z[1, 0] == -3
    np.testing.assert_array_equal(
        model.inverse_transform(z), [[5, 0, 13, 0], [-3, 0, 5, 0]]
    )
    with pytest.raises(ValueError, match="anchor"):
        model.transform([[1e-12, 4.0, 5.0, 0.0]])
    with pytest.raises(ValueError, match="stable"):
        PairFold(((0, 1),), mode="radius").fit([[0.0, 2.0]])


def test_saved_direction_survives_approximate_inverse():
    x = np.random.default_rng(42).normal(size=(30, 7))
    w = np.arange(7, dtype=float)
    model = ProtectedSketch(w, 3).fit(x)
    z = model.transform(x)
    z[:, 1:] *= 2.0
    recovered = model.inverse_transform(z)
    np.testing.assert_allclose(z[:, 0], x @ w)
    np.testing.assert_allclose(recovered @ w, x @ w, atol=1e-12)
    np.testing.assert_allclose(model.sketch_.T @ w, 0, atol=1e-12)
    with pytest.raises(ValueError, match="nonzero"):
        ProtectedSketch(np.zeros(7), 2).fit(x)


def test_margin_width_and_second_read_accounting():
    x = np.array([[8.0, 1.0, 1.0], [1.0, 2.0, -2.0], [-1.0, 2.0, 2.0]])
    w = np.ones(3)
    result = margin_read(x, w, [0])
    assert np.all(result.lower <= x @ w) and np.all(result.upper >= x @ w)
    assert result.upper[0] == pytest.approx(10)
    np.testing.assert_array_equal(result.reread, [False, True, True])
    np.testing.assert_array_equal(result.positive, x @ w >= 0)
    assert result.initial_values == 9 and result.extra_values == 4


def test_lazy_tail_requires_declared_envelope_and_falls_back_on_empirical_decay():
    terms = [1.0, 0.5, 0.25, 0.125, 0.0625]
    read = sum_ordered_terms(iter(terms), declared_decay=(1.0, 0.5), tolerance=0.25)
    assert read.terms_used == 3
    assert abs(read.value - sum(terms)) <= read.tail_bound <= 0.25
    assert sum_ordered_terms([1.0, 0.5, 0.0, 99.0], tolerance=10.0).value == 100.5
    with pytest.raises(ValueError, match="violates"):
        sum_ordered_terms([1.0, 0.8], declared_decay=(1.0, 0.5))
