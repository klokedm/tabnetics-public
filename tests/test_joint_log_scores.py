"""Extreme scores, class order, and probability-space mixtures after safe replay."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score
from tabnetics.pipeline import (
    JointViewClassifier,
    JointViewPredictor,
    load_joint_view_bundle,
)
from tabnetics.pipeline.joint_bundle import ViewParameters


def _member(name, slopes, intercepts):
    return ViewParameters(
        name,
        "full",
        np.array([0]),
        np.zeros(1),
        np.zeros(1),
        np.ones(1),
        np.asarray(slopes, float)[:, None],
        np.asarray(intercepts, float),
        np.ones((len(slopes), 1)) if name == "nb" else None,
    )


def _predictor(k, *members):
    model = JointViewPredictor(
        np.arange(k) - 5,
        1,
        None,
        "a" * 64,
        members,
        (1.0,) if len(members) == 1 else (0.75, 0.25),
    )
    return load_joint_view_bundle(json.dumps(model.to_bundle(), allow_nan=False))


@pytest.mark.parametrize(
    "member",
    [
        _member("lr", [1], [0]),
        _member("nb", [-0.5, 0.5], [0, 0]),
    ],
)
def test_saturated_binary_probabilities_hide_a_resolved_margin(member):
    model = _predictor(2, member)
    x = np.array([7355, 8000, 20000, 102302], float)[:, None]
    p = model.predict_proba(x)
    assert np.array_equal(p, np.tile([0, 1], (4, 1)))
    odds = model.predict_log_odds(x)
    np.testing.assert_array_equal(odds, np.c_[-x, x])
    np.testing.assert_array_equal(model.predict_log_proba(x)[:, 0], -x[:, 0])
    np.testing.assert_array_equal(model.predict_log_odds(-x), -odds)
    y = [0, 1, 0, 1]
    assert roc_auc_score(y, p[:, 1]) == 0.5
    assert roc_auc_score(y, odds[:, 1]) == 0.75
    assert np.array_equal(model.predict(x), [-4] * 4)


def test_log_mixture_is_taken_after_mixing_probabilities():
    model = _predictor(2, _member("lr", [1], [0]), _member("elastic_net_lr", [2], [0]))
    x = np.array([[-1000.0], [-5.0], [0.0], [8.0], [1000.0]])
    logp = model.predict_log_proba(x)
    odds = model.predict_log_odds(x)
    np.testing.assert_allclose(np.exp(logp), model.predict_proba(x), atol=2e-16)
    np.testing.assert_allclose(
        odds[[0, -1], 1], [-1000 + np.log(0.75), 1000 - np.log(0.75)]
    )
    np.testing.assert_allclose(
        odds[1:4], logit(model.predict_proba(x[1:4])), atol=1e-12
    )
    assert np.isfinite(logp).all() and np.isfinite(odds).all()


@pytest.mark.parametrize("winner", range(4))
def test_exclude_the_dominant_class_without_cancellation(winner):
    slopes = np.zeros(4)
    slopes[winner] = 1
    model = _predictor(4, _member("lr", slopes, np.zeros(4)))
    x = np.array([[1000.0], [2000.0]])
    scores = model.predict_log_odds(x)
    np.testing.assert_allclose(scores[:, winner], x[:, 0] - np.log(3))
    np.testing.assert_allclose(np.delete(scores, winner, axis=1), np.tile(-x, (1, 3)))
    np.testing.assert_array_equal(model.predict(x), [winner - 5] * 2)


@pytest.mark.parametrize(
    "classifier", ["lr", "elastic_net_lr", "dlda", "nb", "diagonal_shrinkage"]
)
@pytest.mark.parametrize("k", [2, 3])
def test_fitted_and_reloaded_scores_use_the_same_columns_and_imputer(classifier, k):
    x, y = make_classification(
        n_samples=90, n_features=8, n_informative=6, n_classes=k, random_state=42
    )
    x = pd.DataFrame(x, columns=list("abcdefgh"))
    x.iloc[::4, 2] = np.nan
    model = JointViewClassifier(
        classifiers=(classifier,), budgets=(), cv=3, random_state=6
    )
    with pytest.raises(NotFittedError):
        model.predict_log_odds(x)
    with pytest.raises(NotFittedError):
        model.predict_log_proba(x)
    model.fit(x, np.array(["z", "a", "b"])[y])
    query = x.iloc[::5]
    replay = load_joint_view_bundle(json.dumps(model.to_bundle(), allow_nan=False))
    logs = model.predict_log_proba(query)
    odds = model.predict_log_odds(query)
    assert np.isfinite(odds).all() and odds.shape == logs.shape == (len(query), k)
    np.testing.assert_array_equal(logs, replay.predict_log_proba(query))
    np.testing.assert_array_equal(odds, replay.predict_log_odds(query))
    np.testing.assert_allclose(np.exp(logs), model.predict_proba(query), atol=1e-14)
    np.testing.assert_array_equal(model.classes_[odds.argmax(1)], model.predict(query))
    np.testing.assert_allclose(
        odds[0], model.predict_log_odds(query.iloc[:1])[0], atol=1e-12
    )
    for i in range(k):
        np.testing.assert_allclose(
            odds[:, i],
            logs[:, i] - np.logaddexp.reduce(np.delete(logs, i, axis=1), axis=1),
            atol=1e-12,
        )
    assert not hasattr(model, "decision_function")
    for response in (model.predict_log_odds, replay.predict_log_proba):
        with pytest.raises(ValueError, match="schema"):
            response(query.iloc[:, ::-1])
        with pytest.raises(ValueError, match="NaN"):
            response(np.ma.masked_array(query))


def test_unrepresentable_extremes_fail_loudly():
    model = _predictor(2, _member("lr", [10], [0]))
    for response in (model.predict_log_odds, model.predict_log_proba):
        with pytest.raises(FloatingPointError):
            response([[np.finfo(float).max]])
