"""Variance pooling must use the training rows and columns of a single view."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.pipeline import (
    CrossFittedJointViewClassifier,
    JointViewClassifier,
    load_calibrated_joint_view_bundle,
    load_joint_view_bundle,
)
from tabnetics.pipeline import joint_views as joint


def sample():
    rng = np.random.default_rng(951)
    x = rng.normal(size=(90, 9))
    x[:, 1] *= 1e-5
    x[:, 3] = 3
    x[::5, 5] = np.nan
    x[:, 8] *= 5
    return x, np.tile([0, 1, 2], 30)


def expected(x):
    v = np.var(x, axis=0)
    return np.sqrt(0.5 * v + 0.5 * v.mean()) if v.any() else np.ones(x.shape[1])


@pytest.mark.parametrize("name", ["lr", "elastic_net_lr"])
def test_training_only_scale_formula_in_every_fold_and_view(monkeypatch, name):
    x, y = sample()
    original = joint._PooledScaler.fit
    seen = []

    def record(self, X, *args, **kwargs):
        result = original(self, X, *args, **kwargs)
        np.testing.assert_allclose(result.scale_, expected(X))
        np.testing.assert_allclose(result.mean_, X.mean(0), atol=1e-12)
        seen.append(X.shape)
        return result

    monkeypatch.setattr(joint._PooledScaler, "fit", record)
    frame = pd.DataFrame(x, columns=list("abcdefghi"))
    spec = JointViewClassifier(
        classifiers=(name,),
        rankers=("anova",),
        budgets=(2,),
        shrink_logistic_variance=True,
        protect_scale=False,
        cv=3,
        random_state=5,
    )
    fit = clone(spec).fit(frame, y)
    assert seen[:-1] == [(60, 9), (60, 2)] * 3
    assert seen[-1][0] == len(y)
    assert fit.evidence_["shrink_logistic_variance"] is True
    member = fit.predictor_.members[0]
    filled = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(x)
    np.testing.assert_allclose(member.scale, expected(filled[:, member.columns]))
    stats = fit.evidence_["logistic_scaling"]
    assert set(stats) == {member.key}
    view = filled[:, member.columns]
    var = view.var(axis=0)
    scaled = view[:, var > 0] / member.scale[var > 0]
    assert stats[member.key] == pytest.approx(
        {
            "columns": len(var),
            "constant_columns": int((var == 0).sum()),
            "largest_variance_share": var.max() / var.sum(),
            "min_scaled_sd": scaled.std(axis=0).min(),
            "median_scaled_sd": np.median(scaled.std(axis=0)),
            "max_scaled_sd": scaled.std(axis=0).max(),
        }
    )
    assert "logistic_scaling" not in json.dumps(fit.to_bundle())
    query = frame.iloc[::3].copy()
    query.iloc[:, 1] += 0.3
    saved = load_joint_view_bundle(json.dumps(fit.to_bundle(), allow_nan=False))
    np.testing.assert_array_equal(saved.predict_proba(query), fit.predict_proba(query))
    np.testing.assert_array_equal(
        saved.predict_log_odds(query), fit.predict_log_odds(query)
    )
    with pytest.raises(ValueError, match="schema"):
        saved.predict_proba(query.iloc[:, ::-1])


def test_standard_scaling_remains_exact_and_shared_folds_cannot_change_policy():
    x, y = sample()
    base = JointViewClassifier(classifiers=("lr",), budgets=(), cv=3)
    usual = clone(base).fit(x, y)
    explicit = clone(base).set_params(shrink_logistic_variance=False).fit(x, y)
    assert usual.to_bundle() == explicit.to_bundle()
    assert "shrink_logistic_variance" not in usual.evidence_
    assert "logistic_scaling" not in usual.evidence_
    filled = SimpleImputer(strategy="median").fit_transform(x)
    np.testing.assert_array_equal(
        usual.predictor_.members[0].scale, StandardScaler().fit(filled).scale_
    )
    training = joint._prepare(base, x, y, None, None, None)
    with pytest.raises(ValueError, match="Logistic scaling"):
        clone(base).set_params(shrink_logistic_variance=True)._finish(training)
    for bad in (1, "yes", np.bool_(True), None):
        with pytest.raises(ValueError, match="boolean"):
            clone(base).set_params(shrink_logistic_variance=bad).fit(x, y)
    with pytest.raises(ValueError, match="requires a logistic"):
        clone(base).set_params(classifiers=("nb",), shrink_logistic_variance=True).fit(
            x, y
        )


def test_gaussian_scores_unchanged_under_both_numerical_options():
    x, y = sample()
    spec = JointViewClassifier(
        classifiers=("lr", "nb", "diagonal_shrinkage"),
        budgets=(),
        cv=3,
        stable_gaussian=True,
    )
    raw = joint._prepare(spec, x, y, None, None, None)
    other = joint._prepare(
        clone(spec).set_params(shrink_logistic_variance=True), x, y, None, None, None
    )
    for k in ("nb/full", "diagonal_shrinkage/full"):
        np.testing.assert_array_equal(raw.oof[k], other.oof[k])
    assert not np.allclose(raw.oof["lr/full"], other.oof["lr/full"])


def test_nested_grouped_selection_uses_the_same_unmodified_final_recipe():
    x, y = sample()
    groups = np.arange(len(y)) // 6
    model = JointViewClassifier(
        classifiers=("lr", "nb"),
        budgets=(3,),
        rankers=("anova",),
        selection_rule=ComparisonRule("stable_gain"),
        blend="equal_reference",
        cv=3,
        shrink_logistic_variance=True,
        stable_gaussian=True,
    )
    nested = CrossFittedJointViewClassifier(model).fit(x, y, groups=groups)
    assert (
        nested.estimator_.to_bundle()
        == clone(model).fit(x, y, groups=groups).to_bundle()
    )
    replay = load_calibrated_joint_view_bundle(
        json.dumps(nested.to_bundle(), allow_nan=False)
    )
    np.testing.assert_array_equal(
        replay.predict_proba(x[:10]), nested.predict_proba(x[:10])
    )


def test_constant_columns_and_single_feature_remain_finite():
    x, y = sample()
    model = JointViewClassifier(
        classifiers=("lr",), budgets=(), cv=3, shrink_logistic_variance=True
    )
    for z in (np.ones_like(x), x[:, :1], np.full_like(x, np.nan)):
        fitted = clone(model).fit(z, y)
        member = fitted.predictor_.members[0]
        np.testing.assert_allclose(member.scale, expected(np.nan_to_num(z)))
        assert np.isfinite(fitted.predict_proba(z)).all()
        stats = fitted.evidence_["logistic_scaling"]["lr/full"]
        if z.shape[1] == 1:
            assert stats["largest_variance_share"] == 1.0
            assert stats["median_scaled_sd"] == pytest.approx(1.0)
        else:
            assert stats["constant_columns"] == z.shape[1]
            assert stats["largest_variance_share"] is None
            assert stats["min_scaled_sd"] is stats["median_scaled_sd"] is None
            assert stats["max_scaled_sd"] is None
        json.dumps(stats, allow_nan=False)


def test_training_diagnostics_expose_suppression_without_using_query_values():
    x, y = sample()
    x[:, 0] *= 1e6
    fitted = JointViewClassifier(
        classifiers=("lr",),
        budgets=(),
        cv=3,
        shrink_logistic_variance=True,
        protect_scale=False,
    ).fit(x, y)
    before = json.dumps(fitted.evidence_["logistic_scaling"], allow_nan=False)
    report = fitted.evidence_["logistic_scaling"]["lr/full"]
    assert report["largest_variance_share"] > 0.99999
    assert report["constant_columns"] == 1
    assert report["median_scaled_sd"] < 1e-4
    fitted.predict_proba(np.ones_like(x) * 1e12)
    assert json.dumps(fitted.evidence_["logistic_scaling"], allow_nan=False) == before


@pytest.mark.parametrize("name", ["lr", "elastic_net_lr"])
def test_guard_reverts_the_entire_mixed_scale_view_to_standard_scaling(name):
    x, y = sample()
    x[:, 0] *= 1e6
    queries = x[::5]
    original = JointViewClassifier(classifiers=(name,), budgets=(), cv=3)
    ordinary = clone(original).fit(x, y)
    protected = clone(original).set_params(shrink_logistic_variance=True).fit(x, y)
    assert protected.protect_scale is True
    assert protected.to_bundle() == ordinary.to_bundle()
    np.testing.assert_array_equal(
        protected.predict_proba(queries), ordinary.predict_proba(queries)
    )
    info = protected.evidence_["logistic_scaling"][name + "/full"]
    assert info["guard"]["action"] == "ordinary_scale"
    assert info["guard"]["proposed_median_scaled_sd"] < 0.0001
    assert info["guard"]["at_risk_columns"] == 7
    assert info["median_scaled_sd"] == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["lr", "elastic_net_lr"])
def test_guard_uses_only_each_training_folds_labels_and_preserves_signal(
    monkeypatch, name
):
    from scipy.stats import f_oneway

    x, y = sample()
    rng = np.random.default_rng(16)
    x[:, 0] = (y + rng.normal(size=len(y)) * 0.2) * 1e-6
    x[:, 8] /= 5
    x[::12, 0] = np.nan
    tracker = []
    original = joint._PooledScaler.fit

    def checked(self, values, labels=None, **kwargs):
        result = original(self, values, labels, **kwargs)
        proposed = expected(values)
        scaled = np.std(values, axis=0) / proposed
        varying = scaled > 0
        small = varying & (scaled < 0.5)
        # Independent check using the direct F test, including all classes.
        _, p = f_oneway(*(values[labels == k][:, small] for k in np.unique(labels)))
        keep = np.flatnonzero(small)[p <= 0.05 / varying.sum()]
        np.testing.assert_array_equal(keep, [0])
        proposed[keep] = np.std(values[:, keep], axis=0)
        np.testing.assert_allclose(result.scale_, proposed, atol=1e-15)
        assert self.guard_["protected_signal_columns"] == 1
        tracker.append((len(labels), labels.copy()))
        return result

    monkeypatch.setattr(joint._PooledScaler, "fit", checked)
    spec = JointViewClassifier(
        classifiers=(name,),
        budgets=(),
        cv=3,
        random_state=8,
        shrink_logistic_variance=True,
        protect_scale=True,
    )
    fit = spec.fit(x, y)
    assert [n for n, _ in tracker] == [60, 60, 60, 90]
    np.testing.assert_array_equal(tracker[-1][1], y)
    summary = fit.evidence_["logistic_scaling"][name + "/full"]["guard"]
    assert summary["action"] == "preserve_signal"
    encoded = json.dumps(fit.to_bundle(), allow_nan=False)
    assert "protected_signal_columns" not in encoded
    replay = load_joint_view_bundle(encoded)
    np.testing.assert_array_equal(replay.predict_proba(x), fit.predict_proba(x))
    np.testing.assert_allclose(fit.predict_proba(x)[:1], fit.predict_proba(x[:1]))


def test_guarded_scaling_degenerate_inputs_and_shared_policy():
    x, y = sample()
    for data, labels, action in (
        (np.ones_like(x), y, "constant"),
        (x[:, :1], y, "pooled"),
        (np.eye(3), np.arange(3), "insufficient_support"),
    ):
        model = joint._PooledScaler(protect_scale=True).fit(data, labels)
        assert model.guard_["action"] == action
        np.testing.assert_allclose(model.scale_, StandardScaler().fit(data).scale_)
    for kw in ({"y": None}, {"y": y, "sample_weight": np.ones(len(y))}):
        with pytest.raises(ValueError, match="unweighted"):
            joint._PooledScaler(protect_scale=True).fit(x, **kw)
    blocked = JointViewClassifier(
        classifiers=("lr",),
        budgets=(),
        cv=3,
        shrink_logistic_variance=True,
        protect_scale=True,
    )
    shared = joint._prepare(blocked, x, y, None, None, None)
    with pytest.raises(ValueError, match="Logistic scaling"):
        clone(blocked).set_params(protect_scale=False)._finish(shared)
    for bad in (1, "yes", None, np.bool_(True)):
        with pytest.raises(ValueError, match="protect_scale"):
            clone(blocked).set_params(protect_scale=bad).fit(x, y)
