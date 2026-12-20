from itertools import product

import numpy as np
import pandas as pd
import pytest
from tabnetics.pipeline.input_audit import (
    alias_check,
    missing_direction,
    resolution_components,
    source_support,
    zero_variance_range,
)


def test_touching_nested_and_clean_points():
    x = [5, 2, 1.5, 7]
    assert len(set(x)) == 4
    assert len(set(np.rint(x))) == 3
    assert resolution_components(x, radius=[1, 2, 0.5, 0]) == 2
    assert resolution_components([1, 2, 3, 4], radius=0.49) == 4
    for radius in (None, -1, np.nan):
        with pytest.raises(ValueError):
            resolution_components(x, radius=radius)


def test_missing_direction_at_adverse_limits():
    for m, k in product(range(2, 12), range(7)):
        sign = missing_direction(m, 11, k, 7, errors_a=2, errors_b=1)
        assert (sign == 1) == ((m - 2) * 7 > (k + 1) * 11)
    assert missing_direction(4, 10, 1, 10, errors_a=2, errors_b=1) == 0
    assert missing_direction(0, 10, 6, 10, errors_a=2, errors_b=1) == -1


def test_confirm_alias_and_ignore_low_precision():
    x = np.arange(12)

    def check(z):
        return alias_check(np.c_[x, z], confirm=x >= 6, noise_variance=1e-5)

    assert check(x * 10 + 2)["suspected"]
    assert check(x * 1e-6)["suspected"] is None
    assert check(x * 0)["suspected"] is None
    z = x.copy()
    z[-1] += 1
    assert np.corrcoef(x, z)[0, 1] > 0.99 and not check(z)["suspected"]


def test_duplicating_source_preserves_grouped_mass():
    w = np.array([2, 2, 6, 17])
    a = source_support(np.arange(4), sample_weight=w)
    b = source_support([0, 1, 2, 3, 3], sample_weight=[2, 2, 6, 8.5, 8.5])
    assert b["row_effective"] > a["row_effective"]
    assert a["effective"] == b["effective"]
    expected = min(
        (v.sum() ** 2) / (v @ v) for v in (np.delete(w, i) for i in range(4))
    )
    assert a["deletion_min"] == b["deletion_min"] == pytest.approx(expected)
    assert source_support(["a", "a"])["deletion_min"] is None
    with pytest.raises(ValueError):
        source_support(pd.Series([1, 1]), sample_weight=pd.Series([1, 2])[::-1])


def test_dispersion_observed_and_censored_zeros():
    for x in ([1, 1, 1], [-3, 3], [2, -1, 1, 1]):
        result = zero_variance_range(x + [0] * 8)
        brute = [np.var(x + [0] * k) for k in range(9)]
        assert result["lower"] == pytest.approx(min(brute))
        assert result["upper"] >= max(brute) - 1e-14
        assert result["observed"] == pytest.approx(brute[-1])
    assert zero_variance_range([1, 0], sample_weight=[3, 8])["upper"] == pytest.approx(
        0.25
    )
    assert zero_variance_range([0, 0]) is None


def test_zero_variance_on_large_offset_and_fixed_false_alarm_budget():
    z = zero_variance_range([1e10, 1e10 + 1])
    assert z["upper"] == z["lower"] == 0.25
    rng = np.random.default_rng(42)
    # Clean points have spacing at least one unit. No false merging is allowed.
    for _ in range(25):
        clean = np.cumsum(rng.integers(1, 5, 12))
        assert resolution_components(clean, radius=0.4) == len(clean)
        jitter = np.column_stack((clean - 0.02, clean + 0.02)).ravel()
        assert resolution_components(jitter, radius=0.4) == len(clean)
        assert len(np.unique(jitter)) == 2 * len(clean)
