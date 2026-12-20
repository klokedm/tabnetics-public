import pickle

import numpy as np
import pytest
from scipy import sparse
from sklearn.isotonic import IsotonicRegression
from tabnetics.pipeline.encoding_controls import (
    BudgetTargetEncoder,
    SiblingEncoder,
    SignedTokenBuckets,
    calibrate_ordinal,
    match_or_unknown,
)


def test_typed_categories_grouped_holdout_and_replacement():
    x = [1, 1, 1, 1, "1", "1", True, True, None, None]
    groups = np.arange(len(x)) // 2
    y = np.array([0.0, 0.0, 1.0, 1.0, 0.6, 0.6, 0.25, 0.25, 1.0, 1.0])
    model = BudgetTargetEncoder(folds=3, max_change=0.1)
    oof = model.fit_transform(x, y, groups=groups)
    assert len(model.counts_) == 3
    np.testing.assert_array_equal(
        oof[4:, 1:], [[0, 1], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]]
    )
    ref = pickle.loads(pickle.dumps(model)).transform([1, "1", True, None, "unknown"])
    assert len(np.unique(ref[:3, 0])) == 3
    y[:2] = 1.0
    changed = model.fit_transform(x, y, groups=groups)
    np.testing.assert_array_equal(changed[:2], oof[:2])
    assert abs(model.transform([1])[0, 0] - ref[0, 0]) <= 0.1 + 1e-12
    np.testing.assert_array_equal(ref[-2:, 1:], [[1, 0], [0, 1]])


def test_sibling_centered_and_pruned_with_unknown_paths():
    levels = ["a", "b", "a"]
    fork = ((("a",), ("b", "c")),)
    model = SiblingEncoder(fork).fit(levels)
    x = model.transform(["a", "b", "c", None])
    assert 2 * x[0, 1] + x[1, 1] == pytest.approx(0.0)
    assert x[0, 1] - x[1, 1] == pytest.approx(1.0)
    np.testing.assert_array_equal(x[-2:, 2:], [[0, 1], [1, 0]])
    assert SiblingEncoder(fork, min_energy=0.25).fit_transform(levels).shape == (3, 3)
    with pytest.raises(ValueError):
        SiblingEncoder(((("a",), ("a",)),)).fit(levels)


def test_hash_inverse_under_two_identity_premise_and_odd_cycle():
    x = sparse.csr_matrix([[1, 2], [-3, 4]])
    model = SignedTokenBuckets(1).fit(x)
    z = model.transform(x)
    np.testing.assert_array_equal(model.inverse_transform(z).toarray(), x.toarray())
    assert z.multiply(z).sum() == 2 * x.multiply(x).sum()
    model.fit([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    assert model.unresolved_[0] and model.odd_cycles_ == (0,)
    with pytest.raises(ValueError, match="Decoding disabled"):
        model.inverse_transform(z)
    model.fit(np.eye(3))
    assert model.unresolved_[0] and not model.odd_cycles_


def test_highest_nominal_runner_up_is_insufficient():
    scores = [[0.9, 0.82, 0.78], [0.9, 0.82, 0.78], [0.2, 0.1, 0.05], [0.8, 0.8, 0.2]]
    radii = np.zeros_like(scores)
    radii[0] = [0.01, 0.02, 0.16]
    out = match_or_unknown(scores, radii, threshold=0.5)
    np.testing.assert_array_equal(out.argmax(axis=1), [3, 0, 3, 3])


def test_ordinal_repair_cost_and_fallback_match_external_reference():
    levels = ["a", "b", "c", "d", "e"]
    means = [7.0, 1.0, 2.0, 6.0, 4.0]
    weights = [3.0, 5.0, 1.0, 0.0, 4.0]
    ref = calibrate_ordinal(levels, means, weights, budget=100.0)
    assert not ref.fallback
    ordered = IsotonicRegression().fit_transform(
        np.arange(5), means, sample_weight=weights
    )
    np.testing.assert_allclose(ref.values, ordered[[0, 1, 2, 4]])
    assert ref.repair_cost == pytest.approx(weights @ (ordered - means) ** 2)
    assert ref.transform(["d"])[0, -1] == 1
    fallback = calibrate_ordinal(levels, means, weights, budget=0.0)
    assert fallback.fallback and fallback.transform(levels).shape == (5, 6)
