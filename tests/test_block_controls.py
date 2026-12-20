"""Opt-in block diagnostics and hostile missing/misaligned cases."""

import pickle
from itertools import product

import numpy as np
import pandas as pd
import pytest
from tabnetics.multiomics.controls import (
    SourceAgreement,
    disagreement_floor,
    local_assignment,
    retained_direction,
    shrink_disagreement,
)


def test_selective_agreement_exact_linear_control():
    a, b = np.array([[1.0, -1], [2, 5]]), np.array([[7.0, 0], [0, 2]])
    x, y = shrink_disagreement(a, b, penalty=[1, 0])
    np.testing.assert_allclose(x + y, a + b)
    np.testing.assert_allclose(x - y, (a - b) / np.array([[3], [1]]))
    assert x[0, 0] == pytest.approx(3)
    assert y[0, 0] == pytest.approx(5)
    np.testing.assert_array_equal(x[1], a[1])
    assert not np.allclose(0.75 * x + 0.25 * y, 0.75 * a + 0.25 * b)
    with pytest.raises(ValueError):
        shrink_disagreement(a, b, penalty=[-1, 0])
    with pytest.raises(ValueError):
        shrink_disagreement(
            pd.DataFrame(a), pd.DataFrame(b, index=[1, 0]), penalty=[0, 0]
        )
    with pytest.raises(ValueError):
        shrink_disagreement(a, b, penalty=[0])


def test_reversal_and_unknown_source():
    x, y, groups = [0, 2, 5, 7], [2, 0, 7, 5], ["a", "a", "b", "b"]
    r = SourceAgreement.fit(x, y, groups)
    assert r.between == pytest.approx(6.25)
    assert r.pooled > 0 and r.within == -1
    assert r.correlation > 0 and r.within_correlation == -1
    assert not r.supports(groups).any()
    w = [0.1, 0.2, 0.3, 0.4]
    r = SourceAgreement.fit(x, x, groups, sample_weight=w)
    assert r.pooled == pytest.approx(r.within + r.between)
    assert pickle.loads(pickle.dumps(r)).supports(["a", "c"]).tolist() == [True, False]
    assert not r.supports(groups, min_covariance=10).any()
    for g in (["a"] * 4, ["a", "a", "a", "b"], ["a", "b", "b", ""]):
        with pytest.raises(ValueError):
            SourceAgreement.fit(x, y, g)
    with pytest.raises(ValueError):
        SourceAgreement.fit(x, y, groups, sample_weight=[0, 1, 1, 1])


def test_floors_allow_zero_without_certifying_agreement():
    def bound(a, b):
        return disagreement_floor(
            [a], [b], left_classes=[1, 2, 3], right_classes=[1, 2, 3]
        )[0]

    vectors = [np.array(a) / 4 for a in product(range(5), repeat=3) if sum(a) == 4]
    floors = np.array([[0, 0, 0], [1, 1, 1], [2, 1, 0], [1, 0, 3], [3, 0, 0]]) / 4
    for a, b in product(floors, repeat=2):
        distances = [
            0.5 * abs(x - y).sum()
            for x in vectors
            for y in vectors
            if np.all(x >= a) and np.all(y >= b)
        ]
        assert bound(a, b) == min(distances)
    assert bound([0.5, 0, 0], [0, 0.5, 0]) == 0
    with pytest.raises(ValueError):
        bound([0.5, 0, 0.51], [0, 0, 0])
    with pytest.raises(ValueError):
        bound([-1, 1, 1], [0, 0, 0])
    for right in ([2, 1, 3], [1, 1, 3], [1.0, 2.0, 3.0], ["1", "2", "3"]):
        with pytest.raises(ValueError):
            disagreement_floor(
                [floors[0]], [floors[0]], left_classes=[1, 2, 3], right_classes=right
            )


def test_local_match_does_not_certify_three_cycle():
    costs = [[3, 0, 8], [8, 3, 0], [0, 8, 3]]

    def audit(e):
        return local_assignment(
            costs,
            [0, 1, 2],
            left_ids=["a", "b", "c"],
            right_ids=["u", "v", "w"],
            error=e,
            null_cost=9,
        )

    assert audit(0.49)["strictly_local"]
    assert audit(0.5)["worst_margin"] == 0 and not audit(0.5)["strictly_local"]
    assert audit(0.5)["checks"] == 6
    assert sum(costs[i][(i + 1) % 3] for i in range(3)) < np.trace(costs)


def test_null_matches_and_duplicate_ids():
    def audit(left=(1, 2), match=(-1, 1), price=3):
        return local_assignment(
            [[7, 6], [9, 1]],
            match,
            left_ids=left,
            right_ids=["a", "b"],
            error=0.5,
            null_cost=price,
        )

    assert audit()["unmatched"] == 1 and audit()["strictly_local"]
    assert not audit(price=7)["strictly_local"]
    with pytest.raises(ValueError):
        audit(left=(1, 1))
    for match in ((-2, 1), (2, 0), (1, 1), (0.1, 1)):
        with pytest.raises(ValueError):
            audit(match=match)


def test_radius_retains_only_observable_quantities():
    x = np.array([[3, 4], [1, -1], [1, 0]])
    y = np.array([12, 8, 0])
    q = np.column_stack([x, y])
    norm = np.linalg.norm(q, axis=1)
    result = retained_direction(x, full_norm=norm)
    movement = np.column_stack([result["direction"], np.zeros(3)]) - q / norm[:, None]
    np.testing.assert_allclose((movement**2).sum(axis=1), result["squared_movement"])
    assert retained_direction(x).keys() == {"norm", "direction"}
    with pytest.raises(ValueError):
        retained_direction([[0.0, 0]])
    with pytest.raises(ValueError):
        retained_direction(x, full_norm=[1, 1, 1])
