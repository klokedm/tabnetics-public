"""Adverse numerical and schema fixtures for optional inference checks."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from tabnetics.pipeline.replay_checks import (
    Coordinates,
    LinearHead,
    affine_swap,
    linear_ensemble,
    reachable_leaves,
    stored_correction,
    transport_affine,
)


def test_center_scale_and_fill_contract():
    old = Coordinates(("a", "b"), "fill=8", (4, -2), (3, 2))
    new = replace(old, center=(5, 2), scale=(1, 0.1))
    coef = np.array([[2, -5], [1, 0]])
    bias = np.array([0.5, -1])
    raw = np.array([[8, 3], [9, 0]])
    w, b = transport_affine(coef, bias, old=old, new=new)
    np.testing.assert_allclose(
        (raw - new.center) / new.scale @ w.T + b,
        (raw - old.center) / old.scale @ coef.T + bias,
    )
    for changed in [
        replace(new, features=("b", "a")),
        replace(new, input_identity="fill=0"),
        replace(new, scale=(1, 0)),
        replace(new, features=("a", "a")),
    ]:
        with pytest.raises(ValueError):
            transport_affine(coef, bias, old=old, new=changed)


def _head(bias):
    return LinearHead(("x",), ("no", "yes"), ((0.0,),), (bias,))


def _binary(heads, weights, output="labels"):
    return linear_ensemble(
        [[0]], heads, weights, features=["x"], classes=["no", "yes"], output=output
    )


@pytest.mark.parametrize(
    "weights", [[0.5, 0.25, 0.25], [0.6, 0.2, 0.2], [0.0, 0.0, 1.0], [0.25, 0.25, 0.5]]
)
def test_stop_matches_full_and_tie_is_deferred(weights):
    for biases in product([-1000.0, 0, 1000.0], repeat=3):
        heads = [_head(b) for b in biases]
        p, cost = _binary(heads, weights, "probabilities")
        label, steps = _binary(heads, weights)
        assert cost[0] == 3
        assert label[0] == ["no", "yes"][p[0].argmax()]
        if weights[0] == 0.5:
            assert steps[0] >= 2
        if weights[0] > 0.5 and biases[0]:
            assert steps[0] == 1
    assert _binary([_head(1000), _head(-1000)], [0.5, 0.5])[0].tolist() == ["no"]


def test_uncomputed_member_is_validated():
    h = _head(-3.0)
    for invalid in [
        None,
        replace(h, classes=h.classes[::-1]),
        replace(h, coef=((np.nan,),)),
        replace(h, features=("y",)),
    ]:
        with pytest.raises(ValueError):
            _binary([h, invalid], [1, 0])
    for w in [[1.0, 1.0], [1.1, -0.1], [np.nan, 1]]:
        with pytest.raises(ValueError):
            _binary([h, h], w)


def test_multiclass_partial_batches_reproduce_labels():
    rng = np.random.default_rng(42)
    heads = [
        LinearHead(("x", "y"), (4, 8, 2), rng.normal(size=(3, 2)), np.zeros(3))
        for _ in range(3)
    ]

    def run(output):
        return linear_ensemble(
            rng_input,
            heads,
            [0.7, 0.2, 0.1],
            features=("x", "y"),
            classes=[4, 8, 2],
            output=output,
        )

    rng_input = rng.normal(size=(150, 2))
    p, _ = run("probabilities")
    label, steps = run("labels")
    assert steps.min() == 1 and steps.max() == 3
    np.testing.assert_array_equal(label, np.array([4, 8, 2])[p.argmax(axis=1)])


def test_threshold_equality_float32_and_both_paths():
    a = 1.0
    b = np.nextafter(a, np.inf)
    assert np.float32(b) == a
    tree = {
        "feature": [0, -2, -2],
        "left": [1, -1, -1],
        "right": [2, -1, -1],
        "threshold_lower": [a, -2, -2],
        "threshold_upper": [a, -2, -2],
    }
    assert reachable_leaves([[a], [b], [a]], [[a], [b], [b]], **tree) == (
        (1,),
        (2,),
        (1, 2),
    )
    assert reachable_leaves(
        [[b]], [[b]], **{**tree, "threshold_upper": [b, -2, -2]}
    ) == ((1, 2),)
    for invalid in (
        {"left": [0, -1, -1]},
        {"right": [1, -1, -1]},
        {"feature": [1, -2, -2]},
        {"left": [-1, -1, -1], "right": [-1, -1, -1]},
    ):
        with pytest.raises(ValueError):
            reachable_leaves([[a]], [[b]], **{**tree, **invalid})


def test_affine_order_noop_and_signed_effect():
    x = np.arange(4.0)
    a, b, c, d, w = map(
        np.array,
        [[0, 2, 1, -1], [1, 1, 1, 2], [2, 1, 1, 3], [1, 2, 0, 1], [1, 0, -1, -2]],
    )
    delta = affine_swap(a, b, c, d, gain=w)
    np.testing.assert_allclose(
        delta, w * ((a * (c * x + d) + b) - (c * (a * x + b) + d))
    )
    assert delta[2] == 0 and delta[3] != 0


def test_lost_correction_and_inconsistent_bounds():
    r = stored_correction(
        [1, 0, -1],
        stored_reference=[1e16, 0, 4],
        stored_full=[1e16 + 1, 0, 3],
        full_error=[1, 0, 0.1],
        reference_error=[0, 0, 0.05],
    )
    assert not r[0]["sign_protected"] and r[0]["stored_change"] == 0
    assert r[1]["ratio_interval"] is None
    assert r[2]["sign_protected"] and r[2]["ratio_interval"] == pytest.approx(
        (0.85, 1.15)
    )
    with pytest.raises(ValueError):
        stored_correction(
            [1],
            stored_reference=[1],
            stored_full=[0],
            full_error=[0.1],
            reference_error=[0],
        )
