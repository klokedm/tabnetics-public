"""Independent small Brier problems and conditional fallback tests."""

import json
from dataclasses import asdict, replace
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog
from tabnetics.pipeline.guarded_blend import (
    PairCorrection,
    SpecialistBlend,
    availability_risk,
    fit_family_blend,
    fit_pair_correction,
    fit_specialist_blend,
    protect_margin,
)


def test_reference_margin_retains_good_and_bad_predictions():
    base = [[0.1, 0.9], [0.26, 0.74], [0.51, 0.49], [0.99, 0.01]]
    p = protect_margin(
        base,
        [[1.0, 0.0], [1, 0], [0, 1], [0, 1]],
        min_margin=0.4,
        reference_weight=0.72,
    )
    assert p.argmax(axis=1).tolist() == [1, 1, 1, 0]
    with pytest.raises(ValueError):
        protect_margin(base, base, min_margin=0.5, reference_weight=2 / 3)


def test_negative_triangle_and_joint_masses():
    d = np.array([[1.0, 1, 0], [-1, 0, 1], [0, -1, -1]])
    e = np.zeros(3)
    p = [0.5] * 3
    assert availability_risk(e, d, p)["risk"] == 2
    assert availability_risk(e, d, p, dependence="independent")["risk"] == 1.5
    for r in [0, 0.25, 0.5]:
        exact = availability_risk(e, d[:2], p[:2], dependence="fixed", joint=r)
        assert exact["risk"] == pytest.approx(2 - 2 * r)
    with pytest.raises(ValueError):
        availability_risk(e, d[:2], p[:2], dependence="fixed", joint=0.8)


@pytest.mark.parametrize("k", [2, 3])
def test_witness_agrees_with_linear_program(k):
    rng = np.random.default_rng(430)
    for _ in range(32):
        p = rng.integers(0, 11, size=k) / 10
        e = rng.normal(size=7)
        delta = rng.normal(size=(k, 7))
        result = availability_risk(e, delta, p)
        states = np.array(list(product([0, 1], repeat=k)))
        risk = np.sum((e + states @ delta) ** 2, axis=1)
        law = np.asarray(result["mass"])
        np.testing.assert_array_equal(result["masks"], states)
        np.testing.assert_allclose(law @ states, p, atol=1e-12)
        assert law.min() >= 0 and law.sum() == pytest.approx(1)
        optimum = linprog(
            -risk,
            A_eq=np.column_stack([states, np.ones(len(states))]).T,
            b_eq=np.r_[p, 1.0],
            method="highs",
        )
        assert optimum.success and result["risk"] == pytest.approx(-optimum.fun)


def _problem():
    rng = np.random.default_rng(431)
    members = {n: rng.dirichlet([1.0, 2.0, 3.0], 16) for n in "abcd"}
    return members, rng.integers(0, 3, size=16)


def test_stressed_fit_and_each_declared_availability_pattern():
    oof, y = _problem()
    p = np.array([0.5, 0.4, 0.7])
    fit = fit_specialist_blend(
        oof, y, backup="a", availability=dict(zip("bcd", p)), steps=4
    )
    assert (
        fit.stress_loss <= np.square(oof["a"] - np.eye(3)[y]).sum(axis=1).mean() + 1e-12
    )
    complete = fit.predict_proba(oof)
    for state in product((False, True), repeat=3):
        missing = tuple(name for name, absent in zip("bcd", state) if absent)
        subset = {n: v for n, v in oof.items() if n not in missing}
        pred = fit.predict_proba(subset, unavailable=missing)
        total = sum(v for v, absent in zip(fit.weights, state) if absent)
        assert np.max(np.abs(pred - complete)) <= total + 1e-12
        np.testing.assert_allclose(pred.sum(axis=1), 1)
        np.testing.assert_allclose(
            SpecialistBlend(**asdict(fit)).predict_proba(subset, unavailable=missing),
            pred,
        )
    with pytest.raises(ValueError):
        fit.predict_proba({"a": oof["a"]})
    with pytest.raises(ValueError):
        fit.predict_proba(oof, unavailable=("a",))
    oof["b"][1, 1] = np.nan
    with pytest.raises(ValueError):
        fit_specialist_blend(oof, y, backup="a", availability=dict(zip("bcd", p)))


def test_family_dispersion_preserved_under_split_mass():
    oof, y = _problem()
    fam = {"a": "x", "b": "x", "c": "z", "d": "q"}
    fit = fit_family_blend(oof, y, families=fam)
    p = fit.predict_proba(oof)
    variance = sum(
        mass * np.square(oof[n] - p).sum(axis=1).mean()
        for mass, n in zip(fit.weights, fit.names)
    )
    assert fit.within + fit.between == pytest.approx(variance)
    clone = {**oof, "a2": oof["a"]}
    copy = fit_family_blend(
        clone,
        y,
        families={**fam, "a2": "x"},
        member_mass={**dict.fromkeys(oof, 1.0), "a": 0.5, "a2": 0.5},
    )
    np.testing.assert_allclose(copy.predict_proba(clone), p)
    assert copy.within == pytest.approx(fit.within)
    assert copy.between == pytest.approx(fit.between)


def test_repair_only_the_declared_pair_preserves_zero_mass():
    oof, y = _problem()
    ref = oof["b"]
    ref[0] = [0, 0, 1]
    conditional = {(0, 1): (y == 0).astype(float)}
    fit = fit_pair_correction(ref, y, conditional)
    p = fit.predict_proba(ref, conditional)
    np.testing.assert_array_equal(p[:, 2], ref[:, 2])
    np.testing.assert_allclose(p[:, :2].sum(axis=1), ref[:, :2].sum(axis=1))
    assert np.square(p - np.eye(3)[y]).sum() <= np.square(ref - np.eye(3)[y]).sum()
    with pytest.raises(ValueError):
        fit.predict_proba(ref, {(1, 0): conditional[0, 1]})
    with pytest.raises(ValueError):
        fit_pair_correction(ref, y, {**conditional, (1, 2): conditional[0, 1]})


def test_frozen_records_survive_json_and_reject_invalid_contracts():
    oof, y = _problem()
    conditional = {(0, 1): (y == 0).astype(float)}
    specialists = fit_specialist_blend(
        oof, y, backup="a", availability=dict.fromkeys("bcd", 0.8), steps=3
    )
    family = fit_family_blend(oof, y, families=dict(zip("abcd", "xxyz")))
    correction = fit_pair_correction(oof["b"], y, conditional)
    for model, args in (
        (specialists, (oof,)),
        (family, (oof,)),
        (correction, (oof["b"], conditional)),
    ):
        record = json.loads(json.dumps(asdict(model), allow_nan=False))
        restored = type(model)(**record)
        assert restored == model
        record["weights"][0] = -1
        np.testing.assert_array_equal(
            restored.predict_proba(*args), model.predict_proba(*args)
        )
        for bad in [
            record["weights"],
            [np.nan] * len(model.weights),
            (),
            [True] * len(model.weights),
        ]:
            with pytest.raises(ValueError):
                replace(model, weights=bad)
        with pytest.raises(ValueError):
            replace(model, classes=1)
    for model, changes in [
        (specialists, {"weights": (0.25, 0.5, 0.5)}),
        (specialists, {"specialists": ("b", "c", "a")}),
        (specialists, {"stress_loss": np.inf}),
        (family, {"weights": (0, 0, 0, 0)}),
        (family, {"names": ("a", "b", "c", "a")}),
        (correction, {"pairs": ((0, 1), (1, 2)), "weights": (0.2, 0.1)}),
        (correction, {"pairs": ((1, 3),)}),
    ]:
        with pytest.raises(ValueError):
            replace(model, **changes)
    with pytest.raises(TypeError):
        specialists.predict_proba(oof, unavailable="b")


def test_pair_endpoints_stay_in_the_simplex_even_after_rounding():
    p = np.linspace(0, 1, 4097)
    ref = np.column_stack((p, np.zeros_like(p), 1 - p))
    for w in (0.0, 0.1, 0.2, 0.9, 1.0):
        corrected = PairCorrection(3, ((0, 1),), (w,)).predict_proba(
            ref, {(0, 1): np.ones_like(p)}
        )
        assert np.all((0 <= corrected) & (corrected <= 1))
        np.testing.assert_array_equal(corrected.sum(axis=1), 1.0)
