"""Cross-task regression tests for masked values and labeled row alignment."""

import numpy as np
import pandas as pd
import pytest
from tabnetics.pipeline import (
    SurvivalTarget,
    TabneticsRegressor,
    TabneticsSurvival,
    TaskError,
    evaluate_task,
    get_task,
    regression_metrics,
)
from tabnetics.survival import CensoringKM, concordance_index


def masked(values):
    result = np.ma.array(values, copy=True, mask=False)
    result.mask.flat[0] = True
    return result


@pytest.mark.parametrize("model", ["ridge", "interval", "cox", "cox_quadratic"])
def test_masks_rejected_before_selection_splits_and_inference(model):
    X = np.random.default_rng(42).normal(size=(80, 4))
    if model.startswith("cox"):
        estimator = TabneticsSurvival(model, k=2)
        y = SurvivalTarget(np.arange(1, 81), np.ones(len(X)))
    else:
        estimator = TabneticsRegressor(
            k=2, interval_coverage=0.8 if model == "interval" else None
        )
        y = X[:, 0].copy()
    bad = masked(X)
    for v in (0, 1e6):
        bad.data[0, 0] = v
        with pytest.raises(TaskError, match="masked_predictors"):
            estimator.fit(bad, y)
        with pytest.raises(TaskError, match="masked_predictors"):
            evaluate_task(estimator, bad, y, refit=False)
    w = masked(np.ones(len(X)))
    with pytest.raises(TaskError, match="masked_weights"):
        estimator.fit(X, y, sample_weight=w)
    with pytest.raises(TaskError, match="masked_weights"):
        evaluate_task(estimator, X, y, sample_weight=w, refit=False)
    estimator.fit(X, y)
    with pytest.raises(TaskError):
        estimator.predict(bad)
    if model == "interval":
        with pytest.raises(TaskError):
            estimator.predict_interval(bad)
    if model.startswith("cox"):
        with pytest.raises(TaskError):
            estimator.predict_survival_function(bad, [1.0, 2.0])
        with pytest.raises(TaskError):
            estimator.predict_survival_function(X, masked([1.0, 2.0]))


def test_constant_fractional_target_is_undefined_on_positive_mass_support():
    assert regression_metrics([0.1] * 3, [0.0] * 3)["r2"] is None
    scores = regression_metrics(
        [0.1, 0.1, 0.1, 7.0], [0.0] * 4, sample_weight=[1, 1, 1, 0]
    )
    assert scores["r2"] is None
    assert scores["mae"] == pytest.approx(0.1)
    assert regression_metrics([0.1, 0.1, 0.2], [0.1, 0.1, 0.2])["r2"] == 1.0


@pytest.mark.parametrize(
    "weights", [[], np.ones((3, 1)), masked([1.0, 1.0, 1.0]), ["1", "2", "3"]]
)
def test_all_metrics_enforce_weight_shape_and_type(weights):
    t = np.arange(1, 4)
    endpoint = SurvivalTarget(t, t > 0)
    with pytest.raises(TaskError):
        regression_metrics(t, t, sample_weight=weights)
    with pytest.raises(TaskError):
        concordance_index(endpoint, -t, sample_weight=weights)
    with pytest.raises(TaskError):
        CensoringKM(endpoint, sample_weight=weights)
    with pytest.raises(TaskError):
        CensoringKM(endpoint).brier_score(
            endpoint, [0.1] * 3, horizon=2, sample_weight=weights
        )


def test_masked_targets_and_predictions_rejected_across_tasks():
    t = np.arange(1, 4)
    endpoint = SurvivalTarget(t, t > 0)
    with pytest.raises(TaskError):
        get_task("classification").validate_target(masked(t))
    with pytest.raises(TaskError):
        SurvivalTarget(masked(t), t > 0)
    with pytest.raises(TaskError):
        SurvivalTarget(t, masked(t > 0))
    with pytest.raises(TaskError):
        regression_metrics(masked(t), t)
    with pytest.raises(TaskError):
        regression_metrics(t, masked(t))
    with pytest.raises(TaskError):
        concordance_index(endpoint, masked(-t))
    with pytest.raises(TaskError):
        CensoringKM(endpoint).brier_score(endpoint, masked([0.1] * 3), horizon=2)


@pytest.mark.parametrize("bad_index", [[3, 2, 1], [1.0, 2.0, 3.0]])
def test_labeled_metrics_require_exact_order_and_types(bad_index):
    t = pd.Series([1.0, 2.0, 3.0], index=[1, 2, 3])
    endpoint = SurvivalTarget(t, t > 0)
    probs = t / 4
    km = CensoringKM(endpoint, sample_weight=t)
    assert regression_metrics(t, t, sample_weight=t)["r2"] == 1
    assert concordance_index(endpoint, -t, sample_weight=t) == 1
    assert np.isfinite(km.brier_score(endpoint, probs, horizon=2, sample_weight=t))
    bad = pd.Series(probs.to_numpy(), index=bad_index)
    with pytest.raises(TaskError, match="row_identity"):
        regression_metrics(t, bad)
    with pytest.raises(TaskError, match="row_identity"):
        regression_metrics(t, t, sample_weight=bad)
    with pytest.raises(TaskError, match="row_identity"):
        concordance_index(endpoint, bad)
    with pytest.raises(TaskError, match="row_identity"):
        concordance_index(endpoint, -t, sample_weight=bad)
    with pytest.raises(TaskError, match="row_identity"):
        CensoringKM(endpoint, sample_weight=bad)
    with pytest.raises(TaskError, match="row_identity"):
        km.brier_score(endpoint, bad, horizon=2)
    with pytest.raises(TaskError, match="row_identity"):
        km.brier_score(endpoint, probs, horizon=2, sample_weight=bad)
