import pickle

import numpy as np
import pytest
from sklearn.base import clone
from tabnetics.pipeline.imputation import (
    ContractiveImputer,
    DonorCap,
    IntervalImputer,
    PhaseImputer,
    SharedErrorImputer,
    TotalImputer,
    reserve_bounds,
)

NA = np.nan


@pytest.mark.parametrize(
    "model",
    [
        ContractiveImputer(),
        ContractiveImputer(solver="single_step"),
        SharedErrorImputer(),
        TotalImputer((0, 1), 2, known_at_prediction=True),
        IntervalImputer(0, (1,), lipschitz=1),
    ],
)
def test_control_replay_preserves_observations_and_uses_frozen_state(model):
    train = np.array([[j, j, 2 * j] for j in range(10)], dtype=float)
    test = np.array([[NA, 2, 4], [1, NA, 2], [NA, NA, 3], [8, 8, 16]])
    fitted = clone(model).fit(train)
    expected = fitted.transform(test)
    known = ~np.isnan(test)
    np.testing.assert_array_equal(expected[known], test[known])
    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(restored.transform(test[::-1]), expected[::-1])
    np.testing.assert_array_equal(restored.transform(test[:1]), expected[:1])
    with pytest.raises(ValueError):
        restored.transform(test[:, :2])


def test_totals_bounds_and_reliability():
    x = [[2, 3, 5], [2, 3, 5]]
    model = TotalImputer(
        (0, 1),
        2,
        known_at_prediction=True,
        bounds=((0, 4), (0, 6)),
        reliability=(3.0, 1.0),
    ).fit(x)
    out = model.transform([[NA, NA, 9], [NA, NA, 10], [2, NA, 8]])
    np.testing.assert_array_equal(out, [[3, 6, 9], [4, 6, 10], [2, 6, 8]])
    for row in ([2, 1, 7], [NA, NA, 11], [3, NA, NA], [4, NA, 1]):
        with pytest.raises(ValueError):
            model.transform([row])
    with pytest.raises(ValueError, match="prediction-time"):
        TotalImputer((0, 1), 2).fit(x)


def test_interval_intersection_and_abstention():
    train = [[2, 0], [4, 2], [NA, 7]]
    model = IntervalImputer(0, (1,), lipschitz=1, error=1, bounds=(2, 4)).fit(train)
    out, width = model.transform_with_width([[NA, 1], [NA, NA]])
    np.testing.assert_array_equal(width, [1, NA])
    np.testing.assert_array_equal(out[:, 0], [3, NA])
    conflict = IntervalImputer(0, (1,), lipschitz=0).fit(train)
    assert np.isnan(conflict.transform([[NA, 1]])[0, 0])
    with pytest.raises(ValueError, match="No complete"):
        model.fit([[NA, 1], [1, NA]])


def test_contraction_stops_per_row_and_refuses_unmet_tolerance():
    x = np.arange(20.0)[:, None] * np.ones((1, 3))
    model = ContractiveImputer(contraction=0.98, ridge=0.01).fit(x)
    assert model.factor_ == pytest.approx(0.98)
    probe = [[NA, NA, 16.0], [1e5, NA, NA], [NA, NA, NA]]
    out, error = model.transform_with_error(probe)
    assert np.max(error) <= model.tol
    assert out[1, 0] == 1e5 and out[1, 1] <= 19
    np.testing.assert_allclose(out[2], x.mean(axis=0))
    ref = (
        ContractiveImputer(contraction=0.98, ridge=0.01, tol=1e-12)
        .fit(x)
        .transform(probe)
    )
    assert np.all(np.max(np.abs((out - ref) / model.scale_), axis=1) <= error + 1e-12)
    with pytest.raises(RuntimeError, match="tolerance"):
        ContractiveImputer(max_iter=1).fit(x).transform(probe)
    with pytest.raises(ValueError, match="contraction"):
        ContractiveImputer(contraction=1).fit(x)


def test_single_step_is_simultaneous_and_reports_remaining_error():
    from tabnetics.pipeline.numeric_stages import make_numeric_controls

    x = np.arange(20.0)[:, None] * np.ones((1, 3))
    query = np.array([[NA, NA, 16], [NA, 1e5, NA], [3, 5, 6], [NA, NA, NA]])
    single = ContractiveImputer(solver="single_step", max_iter=1)
    fitted = make_numeric_controls(imputer=single).fit(x)
    model = fitted.named_steps["imputer"]
    out, error = model.transform_with_error(query)
    missing = np.isnan(query)
    z = np.where(missing, 0.0, (query - model.center_) / model.scale_)
    one = np.clip(z @ model.weights_.toarray().T, model.lower_, model.upper_)
    expected = np.where(missing, one * model.scale_ + model.center_, query)
    np.testing.assert_allclose(out, expected)
    np.testing.assert_array_equal(out, fitted.transform(query))
    ref = ContractiveImputer(tol=1e-12).fit(x).transform(query)
    gap = np.max(np.abs((out - ref) / model.scale_), axis=1)
    assert 0 < gap[0] <= error[0] and error[0] > model.tol
    assert np.all(gap <= error + 1e-12)
    assert error[2] == error[3] == 0
    assert out[1, 1] == 1e5 and out[1, 0] == pytest.approx(19)
    with pytest.raises(ValueError, match="solver"):
        ContractiveImputer(solver="automatic").fit(x)


@pytest.mark.parametrize("model", [ContractiveImputer(), SharedErrorImputer()])
def test_missing_column_refusal_and_no_context(model):
    with pytest.raises(ValueError, match="Entirely missing"):
        model.fit([[NA], [NA], [NA]])
    np.testing.assert_allclose(model.fit([[1], [2], [3]]).transform([[NA]]), [[2]])


def test_internal_split_uses_held_block_and_shared_error_moment():
    x = np.array([[0, 0], [2, 1], [10, 0], [13, 1], [14, 0], [18, 1]], dtype=float)
    groups = np.repeat([0, 1, 2], 2)
    model = SharedErrorImputer(bins=2).fit(x, groups=groups)
    local = []
    global_err = []
    for group in range(3):
        train = x[groups != group]
        for target, context in x[groups == group]:
            local.append(train[train[:, 1] == context, 0].mean() - target)
            global_err.append(train[:, 0].mean() - target)
    a, b = np.array(local), np.array(global_err)
    expected = np.array([a @ a, b @ b, a @ b]) / len(a)
    np.testing.assert_allclose(model.moments_[0], expected)
    a, b, c = expected
    assert model.local_weight_[0] == pytest.approx(
        np.clip((b - c) / (a + b - 2 * c), 0, 1)
    )
    low = SharedErrorImputer(min_support=100).fit(x)
    assert low.local_weight_[0] == 0
    assert low.transform([[NA, 1]])[0, 0] == pytest.approx(x[:, 0].mean())
    assert model.transform([[NA, NA]])[0, 0] == pytest.approx(x[:, 0].mean())


@pytest.mark.parametrize(
    "method,expected",
    [
        ("constant", [2.5] * 3),
        ("affine", [0.0, 1.25, 2.5]),
        ("pointwise", [0.0, 1.0, 2.5]),
        ("polygon", [2.5] * 3),
    ],
)
def test_phase_two_group_witness_clone_and_reload(method, expected):
    cap = DonorCap(0.6, 0.5, method=method)
    model = PhaseImputer(0, (1, 2), radius=0.5, cap=cap)
    train = np.array([[1, 1, 0], [0, -1, 0]], dtype=float)
    model.fit(train, groups=["a", "b"], sample_weight=[3.0, 1.0])
    probe = np.array([[NA, -1, 0], [NA, 0, 0], [NA, 1, 0]])
    result, reserve = model.transform_with_reserve(probe)
    np.testing.assert_allclose(reserve, expected, atol=1e-6)
    assert result[-1, 0] == pytest.approx((4.5 + 0.5 * 2.5) / (5 + 2.5))
    duplicate = clone(model).fit(
        train[[0, 0, 1]], groups=["a", "a", "b"], sample_weight=[1.0, 2.0, 1.0]
    )
    np.testing.assert_allclose(duplicate.transform(probe), result)
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(model)).transform(probe), result
    )
    rotation = clone(model).fit(
        train[:, [0, 2, 1]], groups=["a", "b"], sample_weight=[3.0, 1.0]
    )
    np.testing.assert_allclose(
        rotation.transform(probe[:, [0, 2, 1]])[:, 0], result[:, 0], atol=1e-7
    )
    if method == "polygon":
        from fractions import Fraction

        assert Fraction(model.reserve_[0]) >= model.reserve_bounds_.upper


def test_disjoint_coalition_and_removal():
    groups = np.arange(4)
    x = [[1, 1, 0], [0, -1, 0], [1, 0, 1], [0, 0, -1]]
    cap = DonorCap(2 / 3, 0.0, coalition=2, deletions=1)
    model = PhaseImputer(0, (1, 2), radius=0.5, cap=cap).fit(x, groups=groups)
    assert model.reserve_[0] == pytest.approx(np.sqrt(10) / 4)
    query = [[NA, 1 / np.sqrt(10), 3 / np.sqrt(10)]]
    assert model.transform(query, unavailable=[1])[0, 0] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="budget"):
        model.transform(query, unavailable=[1, 3])
    with pytest.raises(ValueError, match="positive-mass groups"):
        model.fit(x, groups=[1, 1, 2, 2])


def test_reserve_bounds_for_negative_extrapolated_mass_and_fixed_slope():
    from fractions import Fraction as F
    from itertools import permutations

    rows = [(5, -3, -4), (5, -3, -4), (1, 1, 0), (2, 0, 2)]
    cap = DonorCap(
        F(3, 5),
        0,
        coalition=2,
        deletions=1,
        method="polygon",
        resolution=1,
        slope=(F(1, 4), -F(1, 8)),
    )
    radius = F(9, 10)
    bracket = reserve_bounds(rows, radius, cap)
    assert rows[0][0] + radius * sum(rows[0][1:]) < 0
    x, y = bracket.witness
    assert x * x + y * y <= 1 and 0 <= bracket.lower <= bracket.upper
    planes = [(0, -cap.slope[0], -cap.slope[1])]
    for a, b, _, r in permutations(rows):
        offset, u, v = [
            (1 / cap.limit - 1) * (i + j) - k for i, j, k in zip(a, b, r, strict=True)
        ]
        planes.append((offset, radius * u - cap.slope[0], radius * v - cap.slope[1]))
    for a, u, v in planes:
        assert bracket.upper >= a and (bracket.upper - a) ** 2 >= u * u + v * v
    assert bracket.lower == max(a + x * u + y * v for a, u, v in planes)
    assert all(isinstance(z, F) for z in [bracket.upper, bracket.lower])


def test_phase_requires_supported_donors_and_context():
    train = [[1, 1, 0], [3, -1, 0]]
    model = PhaseImputer(0, (1, 2), radius=0.5)
    with pytest.raises(ValueError, match="positive training mass"):
        model.fit(train, sample_weight=[0.0, 0.0])
    with pytest.raises(ValueError, match="group per row"):
        PhaseImputer(0, (1, 2), cap=DonorCap(0.5, 0.4)).fit(train)
    model.fit(train)
    assert model.transform([[NA, 0, 0]])[0, 0] == pytest.approx(2.0)
    assert np.isnan(model.transform([[NA, NA, 0]])[0, 0])
    with pytest.raises(ValueError, match="disk"):
        model.transform([[NA, 1, 1]])


def test_affine_coincident_dominant_groups_attain_origin_bound():
    model = PhaseImputer(0, (1, 2), radius=0.5, cap=DonorCap(0.4, 0.5, method="affine"))
    model.fit(
        [[1, 0.1, 0], [0, 0.1, 0], [0.5, 0.1, 0]],
        groups=[0, 1, 2],
        sample_weight=[3.0, 3.0, 1.0],
    )
    np.testing.assert_allclose(model.reserve_, [0.5, 0.025, 0], atol=1e-12)


def test_circle_prefix_reduction_matches_exhaustive_disjoint_assignments():
    from itertools import combinations

    rng = np.random.default_rng(415)
    for count in (4, 7):
        weights = rng.integers(1, 9, count)
        directions = rng.uniform(-0.6, 0.6, size=(count, 2))
        directions[1] = directions[0]
        weights[1] = weights[0]
        train = np.column_stack((rng.normal(size=count), directions))
        cap = DonorCap(0.55, 0.5, coalition=2, deletions=1)
        model = PhaseImputer(0, (1, 2), radius=0.7, cap=cap)
        model.fit(train, groups=np.arange(count), sample_weight=weights)
        exact = 0.0
        for pair in combinations(range(count), 2):
            for gone in set(range(count)) - set(pair):
                coeff = -weights.astype(float)
                coeff[list(pair)] += weights[list(pair)] / cap.limit
                coeff[gone] = 0
                exact = max(
                    exact, coeff.sum() + 0.7 * np.linalg.norm(coeff @ directions)
                )
        assert model.reserve_[0] == pytest.approx(exact, abs=1e-12)
