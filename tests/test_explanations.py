from itertools import product

import numpy as np
import pytest
from tabnetics.validation.explanations import (
    allocate_credit,
    coalition_interval,
    crossed_effects,
    missing_paths,
    permutation_movement,
)


def test_refit_requires_complete_table_and_reports_interaction():
    r = crossed_effects([[0, 0], [0, 1]])
    assert r["view"] == r["head"] == 0.5
    assert r["view_last"] == r["total"] == r["interaction"] == 1
    assert r["view_first"] == 0
    for a, b, c, d in product([0.0, 0.5, 1.0], repeat=4):
        r = crossed_effects([[a, c], [b, d]])
        assert r["view"] + r["head"] == d - a and r["view"] - r["head"] == b - c
    with pytest.raises(ValueError):
        crossed_effects([[0, np.nan], [0, 1]])


@pytest.mark.parametrize("effect", [-2, 0, 1])
def test_credit_is_signed_and_replication_preserves_group(effect):
    a = allocate_credit(effect, [2, 3])
    b = allocate_credit(effect, [1, 1, 1, 2])
    np.testing.assert_allclose(a, [b[:2].sum(), b[2:].sum()])
    assert a.sum() == pytest.approx(effect)
    for weights in ([0, 0], [1, -1], [np.inf, 0]):
        with pytest.raises(ValueError):
            allocate_credit(effect, weights)


def test_missing_paths_do_not_use_the_placeholder():
    def run(x):
        return missing_paths(
            x,
            [True, False],
            coefficient=-2,
            indicator=1,
            fill=3,
            baseline=1,
            fill_error=0.1,
        )

    a = run([np.nan, 2])
    b = run([1.0e60, 2])
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_allclose(a["observed"] + a["recording"], [-3, -2])
    np.testing.assert_allclose(a["recording_radius"], [0.2, 0])
    with pytest.raises(ValueError):
        run([2, np.nan])


def test_negative_permutation_cross_term_and_unavailable_donors():
    x = [0, 1]
    result = permutation_movement(x, [0, 3], [1, 0], coefficient=1)
    assert result == {"marginal": 1, "residual": 4, "proxy": 9, "mixed": -12}
    with pytest.raises(ValueError):
        permutation_movement(x, x, [0, 0], coefficient=1)


def test_intervals_keep_the_missing_denominator_and_nest():
    def run(effects):
        return coalition_interval(
            effects, [2, 1, 1], lower=[-1, -1, -2], upper=[1, 1, 2]
        )

    r = run([0.5, None, None])
    assert r["next_term"] == 2 and r["direction"] == 0
    assert r["known_contribution"] == 0.25 and r["unresolved_mass"] == 0.5
    for a, b in product([1.0, -1.0], [2.0, -2.0]):
        partial = run([0.5, None, b])
        full = run([0.5, a, b])
        assert (
            r["lower"]
            <= partial["lower"]
            <= full["lower"]
            <= full["upper"]
            <= partial["upper"]
            <= r["upper"]
        )
        assert full["next_term"] is None
    assert run([1, None, 1])["direction"] == 1
    assert run([-1, None, -1])["direction"] == -1
    assert run([1, 0, None])["direction"] == 0
    with pytest.raises(ValueError):
        run([0, 2, None])
