"""Independent calibration, protected partitions and portable numerical inference."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from tabnetics.classification.calibration import BrierShrinkage, fit_brier_shrinkage
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.pipeline import (
    JOINT_CALIBRATION_PURPOSE,
    JOINT_VIEW_PURPOSE,
    CalibratedJointViewClassifier,
    FitResamplingContext,
    JointViewClassifier,
    ResamplingPolicy,
    SafeBundleIntegrityError,
    SafeBundleSchemaError,
    SplitAssignment,
    load_calibrated_joint_view_bundle,
    load_joint_view_bundle,
)
from tabnetics.pipeline.bundle import _add_integrity


def _spec():
    return CalibratedJointViewClassifier(
        JointViewClassifier(
            classifiers=("lr", "nb"),
            budgets=(3,),
            rankers=("anova",),
            cv=3,
            random_state=5,
            selection_rule=ComparisonRule("stable_gain"),
        ),
        random_state=14,
    )


def _sample():
    rng = np.random.default_rng(202)
    x = rng.normal(size=(96, 7))
    y = np.tile(["z", "a", "m"], 32)
    x[::6, 4] = np.nan
    x[:, 1] += 2 * (y == "a")
    return x, y


def _fixed():
    return SplitAssignment(
        scope=JOINT_CALIBRATION_PURPOSE,
        split_id="reserve",
        train_indices=tuple(range(72)),
        test_indices=tuple(range(72, 96)),
    )


def _context(*assignments):
    return FitResamplingContext(
        96,
        policy=ResamplingPolicy(kind="stratified"),
        supplied_splits=assignments,
    )


def test_known_binary_optimum_cap_and_single_error():
    y = np.arange(10) % 2
    p = np.eye(2)[y] * 0.8 + 0.1
    p[:2] = p[:2, ::-1]
    mapping, report = fit_brier_shrinkage(p, y)
    # Pooled optimum is 1/4. Deleting either error leaves one miss in nine.
    assert report["weight"] == mapping.weight == pytest.approx(1 / 36)
    assert report["minimum_brier_gain"] > 0
    assert report["units_per_class"] == [5, 5]
    assert report["reason"] is None
    limited, _ = fit_brier_shrinkage(p, y, max_weight=0.01)
    assert limited.weight == 0.01
    p[1] = p[1, ::-1]
    mapping, report = fit_brier_shrinkage(p, y)
    assert report["reason"] == "no_stable_gain"
    assert mapping.weight == report["minimum_brier_gain"] == 0
    np.testing.assert_array_equal(mapping.transform(p), p)


def test_overconfidence_control_and_change_in_outcomes():
    # Training labels are used only to fit the map. All scores are saturated.
    y = np.arange(100) % 2
    predicted = y.copy()
    predicted[::5] = 1 - predicted[::5]
    fitted, _ = fit_brier_shrinkage(np.eye(2)[predicted], y)
    assert fitted.weight == pytest.approx(2 * 19 / 99)
    query = np.eye(2)[np.arange(40) % 2]
    adjusted = fitted.transform(query)
    np.testing.assert_array_equal(adjusted.argmax(1), query.argmax(1))
    target = query.copy()
    target[1::5] = target[1::5, ::-1]
    assert np.square(target - adjusted).sum() < np.square(target - query).sum()
    # If the same decisions become perfectly correct, shrinking hurts.
    assert np.square(query - adjusted).sum() > 0


def test_grouped_multiclass_agrees_with_independent_quadratic_interpolation():
    rng = np.random.default_rng(27)
    units = np.repeat(list("abcdef"), [4, 5, 7, 9, 12, 14])
    y = np.arange(len(units)) % 3
    prediction = y.copy()
    prediction[::4] = (prediction[::4] + 1) % 3
    p = np.eye(3)[prediction] * 0.88 + 0.12 * rng.dirichlet([1, 2, 1], len(y))
    mapping, info = fit_brier_shrinkage(p, y, units=units, max_weight=0.9)
    assert 0 < mapping.weight < 0.9
    assert info["units"] == 6 and info["units_per_class"] == [6] * 3

    def losses(w):
        errors = ((1 - w) * p + w / 3 - np.eye(3)[y]) ** 2
        means = [errors[units == unit].sum(axis=1).mean() for unit in np.unique(units)]
        return np.array(
            [np.mean(means), *[np.delete(means, i).mean() for i in range(6)]]
        )

    a, b, _ = np.polyfit([0, 0.5, 1], [losses(0), losses(0.5), losses(1)], 2)
    assert mapping.weight == pytest.approx(np.min(-b / (2 * a)))
    assert info["minimum_brier_gain"] == pytest.approx(
        min(losses(0) - losses(mapping.weight))
    )
    indices = rng.permutation(np.r_[0 : len(y), 0:4, 0:4])
    repeated, _ = fit_brier_shrinkage(
        p[indices], y[indices], units=units[indices], max_weight=0.9
    )
    assert repeated.weight == pytest.approx(mapping.weight)
    json.dumps(info, allow_nan=False)


def test_fallbacks_and_extreme_probabilities_preserve_labels_and_input():
    y = np.tile([0, 1], 6)
    p = np.eye(2)[1 - y]
    saved = p.copy()
    fitted, info = fit_brier_shrinkage(p, y)
    assert info["weight"] == 0.5
    np.testing.assert_array_equal(fitted.transform(p), p * 0.5 + 0.25)
    np.testing.assert_array_equal(p, saved)
    for matrix, options, why in (
        (p, {"max_weight": 0}, "zero_cap"),
        (p, {"units": y}, "insufficient_class_units"),
        (np.full_like(p, 0.5), {}, "no_probability_contrast"),
        (1 - p, {}, "no_stable_gain"),
        (p, {"max_weight": 1e-14}, "no_stable_gain"),
    ):
        model, report = fit_brier_shrinkage(matrix, y, **options)
        assert report["reason"] == why and model.weight == 0
        assert report["minimum_brier_gain"] == 0
        result = model.transform(matrix)
        np.testing.assert_array_equal(result, matrix)
        assert not np.shares_memory(result, matrix)
    almost = np.array([[0.5, 0.5], [np.nextafter(0.5, 0.0), np.nextafter(0.5, 1.0)]])
    q = BrierShrinkage(np.int64(2), np.nextafter(1.0, 0)).transform(almost)
    np.testing.assert_array_equal(q, almost)


@pytest.mark.parametrize("cap", [-0.1, 1, True, np.inf, np.nan, "0.5"])
def test_invalid_weight(cap):
    with pytest.raises(ValueError):
        BrierShrinkage(2, cap)
    with pytest.raises(ValueError):
        fit_brier_shrinkage(np.eye(2), [0, 1], max_weight=cap)


def test_invalid_or_misaligned_inputs():
    y = pd.Series([0, 1] * 4)
    p = pd.DataFrame(np.eye(2)[y])
    _, report = fit_brier_shrinkage(p, y, units=[1, 1, True, True, "1", "1", 1.0, 1.0])
    assert report["units_per_class"] == [4, 4]
    for a, b, g in (
        (p.iloc[::-1], y, None),
        (p, y.to_numpy(), y.iloc[::-1]),
        (p.set_axis([1] * 8), y, None),
        (p, y + 1, None),
        (p, y[:-1], None),
        (p, y, np.arange(7)),
        (p, y, np.ma.array(y, mask=True)),
        (p, y, [1, 2] * 3 + [None, 3]),
        (p, y, [1, 2] * 3 + [np.nan, 3]),
        (p * 0.9, y, None),
        (np.full_like(p, np.nan, dtype=float), y, None),
    ):
        with pytest.raises(ValueError):
            fit_brier_shrinkage(a, b, units=g)
    with pytest.raises(ValueError, match="columns"):
        BrierShrinkage(3, 0.2).transform(p)


def test_reserved_observations_cannot_affect_any_child_operation():
    x, y = _sample()
    context = _context(_fixed())
    model = _spec()
    split = model.calibration_split(x, y, resampling_context=context)
    assert split.train_indices == tuple(range(72))
    assert split.test_indices == tuple(range(72, 96))
    assert not hasattr(model, "estimator_")
    model.fit(x, y, resampling_context=context)
    # Replace values and labels only in the reserve. Make the model confidently wrong.
    altered, labels = x.copy(), y.copy()
    altered[72:] = x[:24]
    predicted = model.estimator_.predict(altered[72:])
    labels[72:] = model.classes_[(np.searchsorted(model.classes_, predicted) + 1) % 3]
    labels[72:78] = np.tile(model.classes_, 2)
    other = clone(model).fit(altered, labels, resampling_context=context)
    assert other.estimator_.to_bundle() == model.estimator_.to_bundle()
    assert other.estimator_.evidence_ == model.estimator_.evidence_
    assert other.calibration_["weight"] > 0
    assert other.calibration_["minimum_brier_gain"] > 0
    assert other.calibration_["training_rows"] == 72
    assert other.calibration_["calibration_rows"] == 24
    assert other.calibration_["split_fingerprint"] == split.fingerprint
    assert not hasattr(model.estimator, "classes_")
    json.dumps(other.calibration_, allow_nan=False)


def test_isolated_group_selection_and_replay_named_schema():
    x, y = _sample()
    index = [f"private-row-{i}" for i in range(len(x))]
    x = pd.DataFrame(x, index=index, columns=list("abcdefg"))
    y = pd.Series(y, index=index)
    groups = pd.Series([f"private-group-{i // 6}" for i in range(len(x))], index=index)
    query = x.iloc[-12:]
    y, x, groups = y.iloc[:-12], x.iloc[:-12], groups.iloc[:-12]
    model = _spec()
    split = model.calibration_split(x, y, groups=groups)
    train = groups.iloc[list(split.train_indices)]
    reserved = groups.iloc[list(split.test_indices)]
    assert set(train).isdisjoint(reserved)
    model.fit(x, y, groups=groups)
    assert model.calibration_["units"] == reserved.nunique()
    assert model.calibration_["units_per_class"] == [reserved.nunique()] * 3
    assert model.calibration_ == clone(model).fit(x, y, groups=groups).calibration_
    np.testing.assert_array_equal(model.classes_, ["a", "m", "z"])
    np.testing.assert_array_equal(model.feature_names_in_, x.columns)
    assert model.n_features_in_ == len(x.columns)
    payload = json.dumps(model.to_bundle(), allow_nan=False)
    assert "private-row" not in payload and "private-group" not in payload
    restored = load_calibrated_joint_view_bundle(payload)
    assert restored.to_bundle() == model.to_bundle()
    assert restored.split_fingerprint == split.fingerprint
    expected = model.estimator_.predict(query)
    for fitted in (model, restored):
        np.testing.assert_array_equal(fitted.predict(query), expected)
        p = fitted.predict_proba(query)
        np.testing.assert_array_equal(p, model.predict_proba(query))
        np.testing.assert_array_equal(fitted.classes_[p.argmax(axis=1)], expected)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        for wrong in (query.to_numpy(), query.iloc[:, ::-1]):
            with pytest.raises(ValueError, match="schema"):
                fitted.predict_proba(wrong)
    with pytest.raises(ValueError, match="row order"):
        model.fit(x, y.iloc[::-1], groups=groups)
    assert not hasattr(model, "calibration_")
    for action in (
        model.to_bundle,
        lambda: model.predict(query),
        lambda: model.predict_proba(query),
    ):
        with pytest.raises(NotFittedError):
            action()


def test_connected_protected_boundaries_determine_mass():
    x, y = _sample()
    # Two distinct groupings connect all six observations in each block.
    ids = np.arange(96) // 2
    batch = np.arange(96) // 3
    context = FitResamplingContext(
        96,
        groups=tuple(ids),
        batch_ids=tuple(batch),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups", "batch_ids")
        ),
    )
    model = _spec()
    split = model.calibration_split(x, y, resampling_context=context)
    for boundary in (ids, batch):
        assert set(boundary[list(split.train_indices)]).isdisjoint(
            boundary[list(split.test_indices)]
        )
    model.fit(x, y, resampling_context=context)
    assert 6 * model.calibration_["units"] == len(split.test_indices)


def test_supplied_inner_plan_must_belong_to_proper_training_rows():
    x, y = _sample()
    parts = tuple(
        SplitAssignment(
            JOINT_VIEW_PURPOSE,
            str(i),
            tuple(j for j in range(72) if j // 24 != i),
            tuple(j for j in range(72) if j // 24 == i),
        )
        for i in range(3)
    )
    context = _context(_fixed(), *parts)
    child = _spec().fit(x, y, resampling_context=context).estimator_
    assert len(child.evidence_["folds"]) == 3
    for extra, message in (
        (_fixed(), "only one"),
        (replace(parts[0], test_indices=(74,)), "proper training"),
        (replace(parts[0], test_indices=(1000,)), "proper training"),
        (
            replace(parts[0], parent_context_fingerprint="stale"),
            "different row context",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            _spec().fit(x, y, resampling_context=_context(_fixed(), extra))
    partial = replace(_fixed(), train_indices=tuple(range(70)), allow_unassigned=True)
    with pytest.raises(ValueError, match="every row"):
        _spec().fit(x, y, resampling_context=_context(partial))


def test_unsupported_partitions_and_options_fail_closed():
    x, y = _sample()
    model = _spec()
    for kwargs in (
        {"sample_weight": np.ones(len(y))},
        {
            "resampling_context": FitResamplingContext.iid(
                96, sample_weights=np.ones(96)
            )
        },
        {"groups": np.arange(96), "resampling_context": FitResamplingContext.iid(96)},
        {"resampling_context": FitResamplingContext(96, groups=tuple(range(96)))},
        {
            "resampling_context": FitResamplingContext(
                96,
                timestamps=tuple(range(96)),
                policy=ResamplingPolicy(kind="blocked_temporal"),
            )
        },
    ):
        with pytest.raises(ValueError):
            model.fit(x, y, **kwargs)
    for params in (
        {"max_weight": 1},
        {"random_state": True},
        {"calibration_fraction": 0},
        {"calibration_fraction": 1},
        {"calibration_fraction": np.nan},
    ):
        with pytest.raises(ValueError):
            clone(model).set_params(**params).calibration_split(x, y)
    with pytest.raises(TypeError, match="JointViewClassifier"):
        CalibratedJointViewClassifier(None).fit(x, y)
    y[-1] = "q"
    ctx = FitResamplingContext.iid(96).with_supplied_splits([_fixed()])
    with pytest.raises(ValueError, match="every class"):
        model.fit(x, y, resampling_context=ctx)


def test_stratified_disabled_adjustment_and_tamper_checks():
    x, y = _sample()
    model = _spec().set_params(max_weight=0).fit(x, y)
    assert model.calibration_["reason"] == "zero_cap"
    np.testing.assert_array_equal(
        model.estimator_.predict_proba(x), model.predict_proba(x)
    )
    bundle = model.to_bundle()
    with pytest.raises(ValueError):
        load_joint_view_bundle(bundle)
    bundle["weight"] = 0.3
    with pytest.raises(SafeBundleIntegrityError):
        load_calibrated_joint_view_bundle(bundle)
    bundle.pop("integrity")
    for field, value in (
        ("schema", "unexpected"),
        ("weight", True),
        ("weight", -0.2),
        ("weight", 1.0),
        ("split_fingerprint", "x" * 64),
        ("training_rows", []),
        ("predictor", []),
    ):
        with pytest.raises(SafeBundleSchemaError):
            load_calibrated_joint_view_bundle(_add_integrity({**bundle, field: value}))
    bundle["predictor"]["plan_fingerprint"] = "0" * 64
    with pytest.raises(SafeBundleIntegrityError):
        load_calibrated_joint_view_bundle(_add_integrity(bundle))
