"""Numerical, isolation and replay checks for opt-in outcome regression."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from tabnetics.pipeline import (
    FitResamplingContext,
    ResamplingPolicy,
    SafeBundleIntegrityError,
    SafeBundleSchemaError,
    TabneticsRegressor,
    TaskError,
    evaluate_task,
    get_task,
    load_outcome_bundle,
    paired_comparison,
    regression_metrics,
    resolve_cv,
    resolve_holdout,
)
from tabnetics.pipeline.bundle import _sha256_json


def sample():
    x = np.random.default_rng(42).normal(size=(60, 5))
    y = 2 * x[:, 2] - x[:, 0]
    x[::5, 0] = np.nan
    return pd.DataFrame(x, columns=list("abcde")), y


@pytest.mark.parametrize(
    "bad", [[1, np.nan], [0, np.inf], [True, False], ["1", "2"], [1j, 3j], [[1], [2]]]
)
def test_bad_target(bad):
    with pytest.raises(TaskError, match="finite_numeric_vector"):
        get_task("regression").validate_target(bad)


def test_no_classification_routing_or_sparse_fallback():
    x, y = sample()
    classes = get_task("classification")
    np.testing.assert_array_equal(classes.validate_target(["n", "y"]), ["n", "y"])
    with pytest.raises(ValueError):
        classes.validate_target(y)
    with pytest.raises(TaskError, match="unsupported_model"):
        TabneticsRegressor("lr").fit(x, y)
    with pytest.raises(TaskError, match="unsupported_metric"):
        get_task("regression").metric("roc_auc")
    with pytest.raises(TaskError, match="sparse"):
        TabneticsRegressor().fit(sparse.csr_matrix(x), y)
    with pytest.raises(TaskError, match="numeric"):
        TabneticsRegressor().fit(x.assign(meta="class"), y)


@pytest.mark.parametrize("model", ["ridge", "tree", "elastic_net"])
def test_scoring_shapes_and_serialization(model):
    x, y = sample()
    estimator = TabneticsRegressor(model, k=3).fit(x, y)
    pred = estimator.predict(x)
    assert pred.shape == (60,)
    assert estimator.get_feature_names_out().shape == (3,)
    replay = load_outcome_bundle(
        json.loads(json.dumps(estimator.to_safe_bundle(), allow_nan=False))
    )
    np.testing.assert_array_equal(replay.predict(x), pred)
    np.testing.assert_allclose(replay.predict(x.iloc[:1]), pred[:1])
    if model == "tree":
        z = estimator.transform(x)
        reference = DecisionTreeRegressor(max_depth=5, random_state=42).fit(z, y)
        np.testing.assert_array_equal(pred, reference.predict(z))
    with pytest.raises(ValueError):
        replay.predict(x[x.columns[::-1]])
    with pytest.raises(ValueError):
        replay.predict(x.to_numpy())
    with pytest.raises(ValueError):
        estimator.fit(x, y[:-1])
    with pytest.raises(NotFittedError):
        estimator.predict(x)


def test_tree_cycle_and_nonfinite_codec_rejection_even_with_new_digest():
    x, y = sample()
    bundle = TabneticsRegressor("tree").fit(x, y).to_safe_bundle()
    bundle["payload"]["state"]["left"][0] = 0
    with pytest.raises(SafeBundleIntegrityError):
        load_outcome_bundle(bundle)
    bundle["sha256"] = _sha256_json(bundle["payload"])
    with pytest.raises(SafeBundleSchemaError, match="edges"):
        load_outcome_bundle(bundle)
    bundle["payload"]["mean"][0] = np.nan
    with pytest.raises(SafeBundleSchemaError):
        load_outcome_bundle(bundle)


def test_weighted_means_selector_and_fit_exclude_zero_mass():
    x, y = sample()
    w = np.repeat([0.0, 1.0, 2.0], 20)
    model = TabneticsRegressor(k=2).fit(x, y, sample_weight=w)
    z = model.transform(x)
    np.testing.assert_allclose(
        model.predict(x), Ridge().fit(z, y, sample_weight=w).predict(z)
    )
    changed = x.copy()
    changed.iloc[:20, :] = 1000
    y[:20] = 1e6
    replay = TabneticsRegressor(k=2).fit(changed, y, sample_weight=w)
    np.testing.assert_allclose(replay.predict(x), model.predict(x))
    np.testing.assert_array_equal(model.get_feature_names_out(), ["a", "c"])
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=-w)
    with pytest.raises(TaskError, match="weights"):
        model.fit(
            x,
            y,
            sample_weight=w,
            resampling_context=FitResamplingContext.iid(60, sample_weights=np.ones(60)),
        )


@pytest.mark.parametrize("policy", ["group", "blocked_temporal"])
def test_protected_folds_refit_and_leakage_sentinel(policy):
    x, y = sample()
    context = FitResamplingContext(
        n_rows=len(x),
        groups=tuple(np.repeat(np.arange(6), 10)),
        timestamps=tuple(range(len(x))),
        policy=ResamplingPolicy(
            kind=policy, enforced_boundaries=("groups",) if policy == "group" else ()
        ),
    )
    plan = resolve_cv(
        context, np.zeros(len(y)), n_splits=3, seed=42, purpose="regression_cv"
    )
    held = list(plan.primary.test_indices)
    altered = x.copy()
    altered.iloc[held] = 1e8
    model = TabneticsRegressor(k=2)
    a = evaluate_task(model, x, y, n_splits=3, resampling_context=context)
    b = evaluate_task(
        model, altered, y, n_splits=3, resampling_context=context, refit=False
    )
    assert a.folds[0]["fit"] == b.folds[0]["fit"]
    assert a.folds[0]["split"] == plan.primary.fingerprint
    assert a.refit.fit_provenance_["context"]["n_rows"] == 60
    assert a.folds[0]["fit"]["context"]["n_rows"] == len(plan.primary.train_indices)
    assert a.folds[0]["metrics"]["mae"] != b.folds[0]["metrics"]["mae"]
    assert b.refit is None
    json.dumps(a.to_record(), allow_nan=False)
    with pytest.raises(TaskError, match="row_identity"):
        evaluate_task(model, x.iloc[::-1], y, n_splits=3, resampling_context=context)


def test_split_intervals_exclude_calibration_from_training_and_replay():
    x, y = sample()
    estimator = TabneticsRegressor(k=2, interval_coverage=0.8)
    context = FitResamplingContext.iid(len(x))
    split = resolve_holdout(
        context, np.zeros(len(x)), seed=42, purpose="regression_calibration"
    ).primary
    held = list(split.test_indices)
    x.iloc[held, 3] = 1e7
    estimator.fit(x, y)
    assert abs(estimator.mean_[3]) < 10
    residual = np.abs(y[held] - estimator.predict(x.iloc[held]))
    assert estimator.interval_radius_ == sorted(residual)[10]
    replay = load_outcome_bundle(estimator.to_safe_bundle())
    np.testing.assert_array_equal(
        replay.predict_interval(x), estimator.predict_interval(x)
    )
    with pytest.raises(TaskError, match="weighted_intervals"):
        estimator.fit(x, y, sample_weight=np.ones(len(x)))
    with pytest.raises(TaskError, match="insufficient_calibration"):
        TabneticsRegressor(interval_coverage=0.999).fit(x, y)


def test_metrics_direction_and_pair_identity():
    x, y = sample()
    assert regression_metrics([1, 1], [0, 2]) == {
        "mae": 1,
        "mse": 1,
        "rmse": 1,
        "r2": None,
    }
    assert regression_metrics([0, 2], [0, 0], sample_weight=[3, 1])["rmse"] == 1.0
    a = evaluate_task(TabneticsRegressor(), x, y)
    b = evaluate_task(TabneticsRegressor("tree"), x, y)
    for name, sign in [("rmse", -1), ("r2", 1)]:
        row = paired_comparison(a, b, name)[0]
        assert row["improvement"] == sign * (row["candidate"] - row["reference"])
    for other in (
        evaluate_task(TabneticsRegressor(), x, y[::-1]),
        evaluate_task(TabneticsRegressor(), x, y, seed=5),
    ):
        with pytest.raises(TaskError, match="identity"):
            paired_comparison(a, other, "rmse")


def test_positional_matrix_respects_labeled_weight_and_target_identity():
    x, y = sample()
    reversed_y = pd.Series(y).iloc[::-1]
    with pytest.raises(TaskError, match="row_identity"):
        TabneticsRegressor().fit(x.to_numpy(), reversed_y)
    with pytest.raises(TaskError, match="row_identity"):
        evaluate_task(
            TabneticsRegressor(), x.to_numpy(), y, sample_weight=abs(reversed_y)
        )


@pytest.mark.parametrize("policy", ["group", "blocked_temporal"])
def test_split_conformal_respects_protected_calibration(policy):
    x, y = sample()
    context = FitResamplingContext(
        n_rows=len(x),
        groups=tuple(np.repeat(np.arange(6), 10)),
        timestamps=tuple(range(len(x))),
        policy=ResamplingPolicy(
            kind=policy, enforced_boundaries=("groups",) if policy == "group" else ()
        ),
    )
    split = resolve_holdout(
        context, np.zeros(len(x)), seed=42, purpose="regression_calibration"
    ).primary
    held = list(split.test_indices)
    estimator = TabneticsRegressor(interval_coverage=0.8, k=2)
    a = estimator.fit(x, y, resampling_context=context)
    mean, center = a.mean_, a.predict(x)
    radius = a.interval_radius_
    y[held] += 1000
    x.iloc[held, 1] = 100
    b = estimator.fit(x, y, resampling_context=context)
    np.testing.assert_array_equal(mean, b.mean_)
    np.testing.assert_array_equal(center, b.predict(x))
    assert b.interval_radius_ > radius
