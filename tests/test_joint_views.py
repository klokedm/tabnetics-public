"""Joint search, single-member fallback, aligned probabilities and portable refits."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from tabnetics.benchmarks.joint_views import PROFILES, fit_joint_profiles
from tabnetics.classification.view_selection import choose_views
from tabnetics.pipeline import (
    JOINT_VIEW_PURPOSE,
    FitResamplingContext,
    JointViewClassifier,
    ResamplingPolicy,
    load_joint_view_bundle,
)
from tabnetics.pipeline import joint_views as joint
from tabnetics.pipeline.bundle import _add_integrity
from tabnetics.pipeline.resampling import materialize_scoring_plan


def sample(k=2):
    X, y = make_classification(
        n_samples=90, n_features=14, n_informative=6, n_classes=k, random_state=42
    )
    return X, np.array(["c", "a", "b"])[y]


def choice(a, b, y, **kwargs):
    return choose_views(
        {"x": a, "z": b},
        y,
        np.arange(len(y)) // 4,
        costs={"x": 1, "z": 1},
        rule="mean",
        blend=True,
        min_gain=kwargs.get("min_gain", 0.002),
        min_disagreement=kwargs.get("min_disagreement", 0.02),
    )


def test_complementary_predictions_require_ambiguity_and_measured_benefit():
    y = np.tile([0, 1, 0, 1], 3)
    a = np.tile([[0.4, 0.6], [0.1, 0.9], [0.9, 0.1], [0.2, 0.8]], (3, 1))
    b = np.tile([[0.9, 0.1], [0.6, 0.4], [0.9, 0.1], [0.2, 0.8]], (3, 1))
    weights, record = choice(a, b, y)
    assert weights == {"x": 0.5, "z": 0.5} and record["fallback"] is None
    assert record["comparisons"]["z"]["corrected"] == 3
    for other, opts, reason in (
        (a, {}, "insufficient_complementarity"),
        (b, {"min_disagreement": 0.9}, "insufficient_complementarity"),
        (b, {"min_gain": 0.9}, "gain_guard"),
        (1 - a, {}, "outside_paired_band"),
    ):
        weights, evidence = choice(a, other, y, **opts)
        assert weights == {"x": 1.0} and evidence["fallback"] == "no_supported_blend"
        assert evidence["comparisons"]["z"]["reason"] == reason
    for bad in (b[:-1], b * 2, b * 0, np.full_like(b, np.nan)):
        with pytest.raises(ValueError):
            choice(a, bad, y)


def _view_decision(values, *, rule="paired_prefer_full", blend=False):
    return choose_views(
        values,
        np.tile([0, 1, 0, 1], 3),
        np.repeat(np.arange(3), 4),
        costs=dict.fromkeys(values, 1.0),
        rule=rule,
        blend=blend,
        min_gain=0.002,
        min_disagreement=0.02,
    )


@pytest.mark.parametrize(
    "full_scores,expected,reason",
    [
        ((2, 3, 3), "lr/full", "full_within_paired_band"),
        ((2, 2, 2), "lr/anova:4", "outside_paired_band"),
        (None, "lr/anova:4", "full_unavailable"),
        ((4, 4, 4), "lr/full", "already_full"),
    ],
)
def test_prefer_full_uses_same_classifier_and_unchanged_paired_band(
    full_scores, expected, reason
):
    def predictions(correct):
        labels = np.tile([0, 1, 0, 1], (3, 1))
        for row, n in zip(labels, correct, strict=True):
            row[n:] = 1 - row[n:]
        return np.eye(2)[labels.ravel()]

    values = {"lr/anova:4": predictions([3] * 3), "nb/full": predictions([2, 3, 3])}
    if full_scores:
        values["lr/full"] = predictions(full_scores)
    _, paired = _view_decision(values, rule="paired")
    _, mean = _view_decision(values, rule="mean")
    assert "full_view_preference" not in paired and "full_view_preference" not in mean
    for data in (values, dict(reversed(values.items()))):
        weights, evidence = _view_decision(data)
        assert weights == {expected: 1.0}
        assert evidence["paired"] == paired["paired"]
        assert evidence["single"] == expected
        assert evidence["full_view_preference"] == {
            "paired_choice": paired["single"],
            "full_view": "lr/full",
            "competitive": expected == "lr/full",
            "reason": reason,
        }


def test_prefer_full_applies_blend_checks_after_primary_choice():
    full = np.tile([[0.4, 0.6], [0.1, 0.9], [0.9, 0.1], [0.2, 0.8]], (3, 1))
    other = np.tile([[0.9, 0.1], [0.6, 0.4], [0.9, 0.1], [0.2, 0.8]], (3, 1))
    values = {"lr/anova:4": other, "lr/full": full, "nb/full": 1 - full}
    weights, info = _view_decision(values, blend=True)
    assert info["paired"]["selected"] == "lr/anova:4"
    assert info["single"] == "lr/full"
    assert info["comparisons"]["nb/full"]["reason"] == "outside_paired_band"
    assert weights == {"lr/full": 0.5, "lr/anova:4": 0.5}


def test_prefer_full_keeps_width_rejection_and_grouped_replay():
    X, y = sample(3)
    X = np.tile(X, (1, 37))
    groups = np.arange(len(y)) // 3
    model = JointViewClassifier(
        classifiers=("dlda",),
        rankers=("anova",),
        budgets=(6,),
        cv=3,
        selection_rule="paired_prefer_full",
    ).fit(X[:75], y[:75], groups=groups[:75])
    assert model.weights_ == {"dlda/anova:6": 1}
    assert model.evidence_["rejected"]["dlda/full"] == "dense_covariance_width_over_512"
    assert model.evidence_["full_view_preference"]["reason"] == "full_unavailable"
    loaded = load_joint_view_bundle(json.dumps(model.to_bundle(), allow_nan=False))
    np.testing.assert_array_equal(
        loaded.predict_proba(X[75:]), model.predict_proba(X[75:])
    )


def test_prefer_full_shares_the_grouped_fit_and_preserves_ordinary_profiles():
    X, y = sample()
    model = JointViewClassifier(
        classifiers=("lr", "nb"),
        rankers=("anova",),
        budgets=(5,),
        cv=3,
        selection_rule="paired_prefer_full",
        random_state=7,
    )
    groups = np.arange(len(y)) // 3
    profiles, _ = fit_joint_profiles(model, X[:72], y[:72], groups=groups[:72])
    for key, result in profiles.items():
        reduced, blend = PROFILES[key]
        other = clone(model).set_params(budgets=(5,) if reduced else (), blend=blend)
        other.fit(X[:72], y[:72], groups=groups[:72])
        assert result.evidence_ == other.evidence_
        assert result.weights_ == other.weights_
        replay = load_joint_view_bundle(result.to_bundle())
        np.testing.assert_array_equal(
            replay.predict_proba(X[72:]), other.predict_proba(X[72:])
        )


@pytest.mark.parametrize(
    "name", ["lr", "elastic_net_lr", "dlda", "nb", "diagonal_shrinkage"]
)
@pytest.mark.parametrize("k", [2, 3])
def test_each_refit_roundtrips_with_held_out_rows_and_named_schema(name, k):
    X, y = sample(k)
    X[::4, 1] = np.nan
    frame = pd.DataFrame(X, columns=[f"m{j}" for j in range(X.shape[1])])
    model = JointViewClassifier(classifiers=(name,), budgets=(4,), cv=3, blend=True)
    model.fit(frame.iloc[:75], y[:75])
    replay = load_joint_view_bundle(json.dumps(model.to_bundle(), allow_nan=False))
    assert replay.plan_fingerprint == model.evidence_["plan_fingerprint"]
    assert np.array_equal(replay.classes_, np.unique(y))
    assert all(len(s) == 3 for s in model.evidence_["probability_sources"].values())
    assert len(model.selected_columns_) == len(model.weights_) <= 2
    for member in replay.members:
        np.testing.assert_array_equal(
            member.columns, model.selected_columns_[member.key]
        )
    test = frame.iloc[75:]
    np.testing.assert_array_equal(replay.predict(test), model.predict(test))
    np.testing.assert_allclose(replay.predict_proba(test), model.predict_proba(test))
    np.testing.assert_allclose(replay.predict_proba(test).sum(axis=1), 1)
    for wrong in (test.to_numpy(), test.iloc[:, ::-1], test.iloc[:, 1:]):
        with pytest.raises(ValueError, match="schema"):
            replay.predict(wrong)
    with pytest.raises(ValueError, match="row order"):
        model.fit(frame, pd.Series(y, index=frame.index[::-1]))
    with pytest.raises(NotFittedError):
        model.predict(test)


def test_shared_comparison_replays_independent_profiles_and_does_not_mutate(
    monkeypatch,
):
    X, y = sample()
    model = JointViewClassifier(
        classifiers=("lr", "diagonal_shrinkage"), budgets=(4,), cv=3
    )
    calls = []
    original = joint._cross_fit

    def track(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(joint, "_cross_fit", track)
    runs, seconds = fit_joint_profiles(model, X, y)
    assert len(calls) == 1 and not hasattr(model, "classes_")
    assert set(runs) == set(PROFILES)
    assert len({m.predictor_.plan_fingerprint for m in runs.values()}) == 1
    assert seconds["shared_oof"] > 0
    for key, (reduce, blend) in PROFILES.items():
        ref = (
            clone(model)
            .set_params(budgets=(4,) if reduce else (), blend=blend)
            .fit(X, y)
        )
        assert ref.weights_ == runs[key].weights_
        assert ref.evidence_ == runs[key].evidence_
        assert ref.to_bundle() == runs[key].to_bundle()
        np.testing.assert_array_equal(ref.predict(X), runs[key].predict(X))
    with pytest.raises(ValueError, match="reduced view"):
        fit_joint_profiles(clone(model).set_params(budgets=()), X, y)


def test_training_only_imputation_ranking_and_fit(monkeypatch):
    X, y = sample()
    X[:, 0] = np.arange(len(y))
    X[::4, 1] = np.nan
    folds = list(StratifiedKFold(3, shuffle=True, random_state=4).split(X, y))
    context = FitResamplingContext.iid(len(y))
    plan = materialize_scoring_plan(
        context, y=y, purpose=JOINT_VIEW_PURPOSE, index_pairs=folds, expected_n_splits=3
    )
    observed = []
    orig = joint._columns

    def observe(data, labels, view):
        if view == "full":
            observed.append((data.copy(), labels.copy()))
        return orig(data, labels, view)

    monkeypatch.setattr(joint, "_columns", observe)
    x = JointViewClassifier(classifiers=("lr",), budgets=(3, 8), cv=3)
    x.fit(X, y, resampling_context=context, plan=plan)
    for (train, valid), (a, b) in zip(folds, observed[:3], strict=True):
        assert not np.intersect1d(a[:, 0], X[valid, 0]).size
        expected = np.where(
            np.isnan(X[train]), np.nanmedian(X[train], axis=0), X[train]
        )
        np.testing.assert_allclose(a, expected)
        np.testing.assert_array_equal(b, y[train])
    before = x.evidence_["fold_columns"][0]
    changed = X.copy()
    changed[folds[0][1]] = 1e6
    other = clone(x).fit(changed, y, resampling_context=context, plan=plan)
    assert before == other.evidence_["fold_columns"][0]
    with pytest.raises(ValueError):
        clone(x).fit(X, np.roll(y, 1), resampling_context=context, plan=plan)
    bad = materialize_scoring_plan(
        context,
        y=y,
        purpose=JOINT_VIEW_PURPOSE,
        index_pairs=[folds[0]] * 3,
        expected_n_splits=3,
    )
    with pytest.raises(ValueError, match="one out-of-fold"):
        clone(x).fit(X, y, resampling_context=context, plan=bad)


@pytest.mark.parametrize("layout", ["C", "F", "strided", "dataframe"])
def test_full_view_refit_matches_row_major_training_folds(layout, monkeypatch):
    X, y = sample(3)
    X[::7, 3] = np.nan
    train, query = X[:75], X[75:]
    if layout == "strided":
        train = np.repeat(train, 2, axis=1)[:, ::2]
    elif layout == "dataframe":
        columns = [f"v{i}" for i in range(X.shape[1])]
        train = pd.DataFrame(np.asfortranarray(train), columns=columns)
        query = pd.DataFrame(query, columns=columns)
    else:
        train = np.array(train, order=layout)

    original = joint._fit_candidate
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    direct = original("lr", imputer.fit_transform(X[:75]), y[:75], 42)
    expected = direct.predict(imputer.transform(X[75:]))
    layouts = []

    def observe(name, data, labels, seed):
        layouts.append(data.flags.c_contiguous)
        return original(name, data, labels, seed)

    monkeypatch.setattr(joint, "_fit_candidate", observe)
    model = JointViewClassifier(
        classifiers=("lr",), budgets=(), cv=3, random_state=42
    ).fit(train, y[:75])
    assert layouts == [True] * 4
    member = model.predictor_.members[0]
    np.testing.assert_array_equal(member.center, direct[0].mean_)
    np.testing.assert_array_equal(member.scale, direct[0].scale_)
    np.testing.assert_array_equal(member.coefficients, direct[-1].coef_)
    np.testing.assert_array_equal(model.predict(query), expected)
    replay = load_joint_view_bundle(model.to_bundle())
    np.testing.assert_array_equal(replay.predict(query), expected)


def test_protected_group_cv_and_weight_contract(monkeypatch):
    X, y = sample()
    y = np.tile([0, 1], 45)
    groups = np.arange(len(y)) // 2
    X[:, 0] = groups
    observed = []
    original = joint._fit_candidate

    def track(name, data, labels, seed):
        observed.append(data[:, 0].copy())
        return original(name, data, labels, seed)

    monkeypatch.setattr(joint, "_fit_candidate", track)
    model = JointViewClassifier(
        classifiers=("lr",), budgets=(), cv=3, selection_rule="paired", blend=True
    )
    model.fit(X, y, groups=groups)
    assert model.evidence_["fallback"] == "single_candidate"
    assert len(observed) == 4
    for training in observed:
        assert np.all(np.unique(training, return_counts=True)[1] == 2)
    assert sorted(np.concatenate(observed[:-1]).tolist()) == sorted(groups.tolist() * 2)
    for args in (
        {"sample_weight": np.ones(90)},
        {
            "resampling_context": FitResamplingContext.iid(
                90, sample_weights=np.ones(90)
            )
        },
        {"resampling_context": FitResamplingContext(90, groups=tuple(groups))},
        {
            "resampling_context": FitResamplingContext(
                90,
                policy=ResamplingPolicy(kind="blocked_temporal"),
                timestamps=tuple(range(90)),
            )
        },
        {"resampling_context": FitResamplingContext.iid(90), "groups": groups},
    ):
        with pytest.raises(ValueError):
            clone(model).fit(X, y, **args)


def test_rejections_and_one_failed_fold_cannot_win(monkeypatch):
    X, y = sample()
    original = joint._fit_candidate

    def fail(name, data, labels, seed):
        if name == "lr":
            raise ValueError("unavailable")
        return original(name, data, labels, seed)

    monkeypatch.setattr(joint, "_fit_candidate", fail)
    model = JointViewClassifier(
        classifiers=("rbf_kernel_ridge", "lr", "nb"), budgets=(), blend=True
    ).fit(X, y)
    assert model.weights_ == {"nb/full": 1}
    rejected = model.evidence_["rejected"]
    assert "genuine_probability" in rejected["rbf_kernel_ridge/full"]
    assert "fold=0" in rejected["lr/full"]
    with pytest.raises(ValueError, match="No classifier"):
        JointViewClassifier(classifiers=("lr",)).fit(X, y)


def test_companion_failure_falls_back_to_successful_primary(monkeypatch):
    X, y = sample()

    def choose(*args, **kw):
        return {"lr/full": 0.75, "lr/anova:4": 0.25}, {"fallback": None}

    monkeypatch.setattr(joint, "choose_views", choose)
    orig = joint._fit_candidate

    def fail(name, data, labels, seed):
        if data.shape == (90, 4):
            raise ValueError("refit rejected")
        return orig(name, data, labels, seed)

    monkeypatch.setattr(joint, "_fit_candidate", fail)
    m = JointViewClassifier(classifiers=("lr",), budgets=(4,), cv=3, blend=True).fit(
        X, y
    )
    assert (
        m.weights_ == {"lr/full": 1}
        and m.evidence_["fallback"] == "companion_refit_failed"
    )
    assert "refit rejected" in m.evidence_["rejected"]["lr/anova:4"]


def test_bundle_rejects_recomputed_digest_with_invalid_lineage_or_model():
    X, y = sample()
    m = JointViewClassifier(classifiers=("lr",), budgets=()).fit(X, y)
    for field, value in (
        ("columns", [0, 0]),
        ("scale", [0.0] * 14),
        ("view", "anova:1"),
        ("model", "eval"),
        ("coefficients", [[True] * 14]),
        ("variances", []),
    ):
        state = m.to_bundle()
        state["members"][0][field] = value
        with pytest.raises(ValueError):
            load_joint_view_bundle(state)
        state.pop("integrity")
        with pytest.raises(ValueError):
            load_joint_view_bundle(_add_integrity(state))
    for field, value in [
        ("weights", [0.5]),
        ("plan_fingerprint", "bad"),
        ("n_features", True),
    ]:
        state = m.to_bundle()
        state.pop("integrity")
        state[field] = value
        with pytest.raises(ValueError):
            load_joint_view_bundle(_add_integrity(state))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"classifiers": ("ridge",)},
        {"classifiers": ("dlda", "shrinkage_lda")},
        {"budgets": (True,)},
        {"cv": 1},
        {"rankers": ("unknown",)},
        {"min_disagreement": np.nan},
        {"blend": 1},
        {"selection_rule": "wrong"},
        {"budgets": tuple(range(1, 14))},
    ],
)
def test_invalid_requests(kwargs):
    with pytest.raises(ValueError):
        JointViewClassifier(**kwargs).fit(*sample())


def test_labeled_targets_and_groups_bind_even_when_features_are_positional():
    X, y = sample()
    ctx = FitResamplingContext.iid(len(y))
    m = JointViewClassifier(classifiers=("lr",), budgets=(), cv=3)
    reversed_y = pd.Series(y, index=np.arange(len(y))[::-1])
    with pytest.raises(ValueError, match="Context row IDs"):
        m.fit(X, reversed_y, resampling_context=ctx)
    with pytest.raises(ValueError, match="row order"):
        m.fit(X, reversed_y, groups=pd.Series(np.arange(len(y)) // 2))
    with pytest.raises(ValueError, match="unmasked group"):
        m.fit(X, y, groups=np.ma.array(np.arange(len(y)), mask=True))
    with pytest.raises(ValueError, match="Context row IDs"):
        m.fit(
            X,
            pd.Series(y, index=np.arange(len(y), dtype=float)),
            resampling_context=ctx,
        )
