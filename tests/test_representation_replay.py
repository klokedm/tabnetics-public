"""Replay and weight semantics for explicitly fitted representation controls."""

import pickle

import numpy as np
import pytest
from scipy import sparse
from sklearn.base import clone
from tabnetics.distribution.controls import (
    AtomCDF,
    JumpCDF,
    MomentBinner,
    SlopeQuantiles,
)
from tabnetics.pipeline.compression import ProtectedSketch
from tabnetics.pipeline.encoding_controls import (
    BudgetTargetEncoder,
    SiblingEncoder,
    SignedTokenBuckets,
)


@pytest.mark.parametrize(
    "model,train,apply",
    [
        (AtomCDF(), [[0.0], [1.0], [2.0]], [[0.0], [15.0]]),
        (JumpCDF(), [[0.0], [0.0], [1.0]], [[0.0], [2.0]]),
        (SlopeQuantiles(continuous=True), [[0.0], [0.2], [1.0]], [[0.0], [2.0]]),
        (MomentBinner(0.1), [[0.0], [0.1], [1.0]], [[0.0], [2.0]]),
        (
            ProtectedSketch((1.0, 1.0), 1),
            [[1.0, 2.0], [3.0, 5.0]],
            [[2.0, 4.0], [-1.0, 1.0]],
        ),
        (SignedTokenBuckets(2), [[0.0, 1.0], [1.0, 1.0]], [[1.0, 0.0], [1.0, 3.0]]),
        (SiblingEncoder(((("a",), ("b",)),)), ["a", "b", "a"], ["a", None, "z"]),
    ],
)
def test_reload_predictions_are_independent_of_other_queries(model, train, apply):
    fitted = clone(model).fit(train)
    expected = fitted.transform(apply)
    got = pickle.loads(pickle.dumps(fitted)).transform(apply[::-1])
    if sparse.issparse(got):
        expected, got = expected.toarray(), got.toarray()
    np.testing.assert_allclose(got[::-1], expected)


@pytest.mark.parametrize("model", [AtomCDF(), JumpCDF(), MomentBinner(0.2)])
def test_zero_weight_does_not_change_fitted_support(model):
    train = [[0.0], [1.0], [3.0]]
    reference = clone(model).fit(train, sample_weight=[1.0, 2.0, 3.0])
    extra = clone(model).fit([*train, [100.0]], sample_weight=[1.0, 2.0, 3.0, 0.0])
    query = [*train, [2.0], [5.0], [90.0]]
    np.testing.assert_allclose(reference.transform(query), extra.transform(query))
    with pytest.raises(ValueError):
        model.fit(train, sample_weight=[0.0, -1.0, 2.0])


def test_grouped_target_rejects_bad_support_and_labels():
    model = BudgetTargetEncoder(folds=2)
    with pytest.raises(ValueError):
        model.fit_transform(["a", "a"], [0.0, 1.0], groups=[0, 0])
    with pytest.raises(ValueError):
        model.fit(["a", "b"], [0.0, 2.0])
