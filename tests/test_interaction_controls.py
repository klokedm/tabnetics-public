import pickle
from itertools import permutations

import numpy as np
import pytest
from tabnetics.pipeline.interactions import InteractionExpansion, ordered_history


def test_ordered_area_matches_full_tensor_reverses_and_coalesces_ties():
    x = np.array([[1.0, 2.0], [-1.0, 4.0], [1.0, 0.0]])
    for perm in permutations(range(3)):
        xy = x[list(perm)]
        area = ordered_history(xy, [0, 1, 2])
        full = xy.T @ np.triu(np.ones((3, 3)), 1) @ xy
        np.testing.assert_array_equal(area, [*x.sum(axis=0), full[0, 1] - full[1, 0]])
        assert ordered_history(xy[::-1], [0, 1, 2])[-1] == -area[-1]
    assert ordered_history(x, [0, 0, 0])[-1] == 0
    with pytest.raises(ValueError):
        ordered_history(x, [1, 0, 2])


def test_relative_only_removes_common_rotation():
    x = np.array([[1, 2, 3, 4], [-1, 0, 2, -1.0]])
    model = InteractionExpansion("relative", ((0, 1, 2, 3),)).fit(x)
    rot = np.array([[0, 1], [-1, 0]])
    rotated = np.column_stack((x[:, :2] @ rot, x[:, 2:] @ rot))
    out = model.transform(x)
    np.testing.assert_array_equal(out[:, :4], x)
    np.testing.assert_array_equal(out[:, 4:], model.transform(rotated)[:, 4:])
    assert not np.allclose(
        out[:, 4:], model.transform(np.column_stack((x[:, :2], x[:, 2:] @ rot)))[:, 4:]
    )
    np.testing.assert_allclose(
        np.sum(out[:, 4:] ** 2, axis=1),
        np.sum(x[:, :2] ** 2, axis=1) * np.sum(x[:, 2:] ** 2, axis=1),
    )


def test_odd_training_measure_and_reload():
    x = np.array([[1, 2], [3, 4], [5, 1.0], [2, -1]])
    w = np.array([1.0, 2.0, 3.0, 1.0])
    model = InteractionExpansion("odd", ((0, 1),)).fit(x, sample_weight=w)
    out = model.transform(x)
    assert w @ (x[:, 0] * out[:, 2]) == pytest.approx(0, abs=1e-12)
    assert abs(w @ (x[:, 1] * out[:, 2])) > 1
    np.testing.assert_allclose(
        pickle.loads(pickle.dumps(model)).transform(x[:2]), out[:2]
    )
    with pytest.raises(ValueError, match="pivot"):
        model.fit(np.zeros_like(x))


def test_product_avoids_overflow_and_rectangle_requires_cells():
    x = np.array([[1, 2], [-1, 2], [1e250, -1e250], [1e250, 1.0]])
    z = InteractionExpansion(
        "bounded", ((0, 1),), scale=1.0, include_slack=True
    ).fit_transform(x)
    np.testing.assert_allclose(z[:, 2], [1 / 3, -1 / 3, -0.5, 1e-250], atol=0.0)
    np.testing.assert_allclose(z[:, 3], 0.5 - abs(z[:, 2]))
    values = np.array([[1, 2, 3, 5], [1, 2, 3, np.nan]])
    model = InteractionExpansion("rectangle", ((0, 1, 2, 3),))
    out = model.fit_transform(values)
    np.testing.assert_equal(out[:, 4:], [[1, 1], [np.nan, 0]])
    np.testing.assert_equal(model.transform(values + [5, 6, 8, 9])[:, 4:], out[:, 4:])
