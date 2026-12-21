"""Nested selection, grouped calibration and all-data numerical replay."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from tabnetics.classification.calibration import fit_brier_shrinkage
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.pipeline import (
    JOINT_CROSS_CALIBRATION_PURPOSE,
    JOINT_VIEW_PURPOSE,
    CrossFittedJointViewClassifier,
    FitResamplingContext,
    JointViewClassifier,
    ResamplingPolicy,
    SplitAssignment,
    load_calibrated_joint_view_bundle,
)


def model(**options):
    return CrossFittedJointViewClassifier(
        JointViewClassifier(
            classifiers=("lr", "nb"),
            budgets=(3,),
            rankers=("anova",),
            selection_rule=ComparisonRule("stable_gain"),
            blend="equal_reference",
            cv=3,
            random_state=5,
        ),
        **options,
    )


def sample():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(90, 8))
    x[::5, 0] = np.nan
    y = np.tile(["second", "third", "first"], 30)
    x[:, 1] += 0.8 * (y == "first")
    return x, y


def explicit():
    idx = np.arange(90)
    return tuple(
        SplitAssignment(
            scope=JOINT_CROSS_CALIBRATION_PURPOSE,
            split_id=f"outer-{fold}",
            train_indices=tuple(idx[idx // 30 != fold]),
            test_indices=tuple(idx[idx // 30 == fold]),
        )
        for fold in range(3)
    )


def context(*splits, **overrides):
    options = {"policy": ResamplingPolicy(kind="stratified"), "supplied_splits": splits}
    return FitResamplingContext(90, **(options | overrides))


def test_pooled_gain_matches_closed_form_and_respects_units():
    y = np.arange(10) % 2
    p = np.eye(2)[y] * 0.8 + 0.1
    p[:2] = p[:2, ::-1]
    mapping, report = fit_brier_shrinkage(p, y, method="pooled")
    assert report["weight"] == mapping.weight == pytest.approx(0.25)
    assert fit_brier_shrinkage(p, y)[0].weight == pytest.approx(1 / 36)
    assert report["minimum_brier_gain"] == pytest.approx(
        np.mean(
            np.square(p - np.eye(2)[y]).sum(1)
            - np.square(mapping.transform(p) - np.eye(2)[y]).sum(1)
        )
    )
    repeated = np.r_[0:10, 0, 0, 0]
    again, diagnostic = fit_brier_shrinkage(
        p[repeated], y[repeated], units=repeated, method="pooled"
    )
    assert again.weight == pytest.approx(mapping.weight)
    assert diagnostic["units"] == 10
    for v in (None, False, "auto", ["pooled"]):
        with pytest.raises(ValueError, match="method"):
            fit_brier_shrinkage(p, y, method=v)
    assert (
        fit_brier_shrinkage(np.eye(2)[y], y, method="pooled")[1]["reason"]
        == "no_pooled_gain"
    )
    assert fit_brier_shrinkage(p, y, method="pooled", units=y)[0].weight == 0


@pytest.mark.parametrize("method", ["pooled", "conservative", "guarded"])
def test_direct_nested_oracle_and_full_refit(method):
    x, y = sample()
    ctx = context(*explicit())
    model_ = model(method=method)
    plan = model_.calibration_plan(x, y, resampling_context=ctx)
    assert is_classifier(model_) and not hasattr(model_, "estimator_")
    cls, codes = np.unique(y, return_inverse=True)
    reference = np.full((90, 3), np.nan)
    ids = np.empty(len(y), dtype=int)
    for i, split in enumerate(plan.splits):
        train, test = map(list, (split.train_indices, split.test_indices))
        ids[test] = i
        sub = clone(model_.estimator).fit(
            x[train],
            y[train],
            resampling_context=ctx.take(
                train, parent_split_fingerprint=split.fingerprint
            ),
        )
        reference[test] = sub.predict_proba(x[test])
    calibration, info = fit_brier_shrinkage(
        reference, codes, method=method, fold_ids=ids if method == "guarded" else None
    )
    expected = clone(model_.estimator).fit(x, y, resampling_context=ctx)
    fitted = clone(model_).fit(x, y, resampling_context=ctx)
    assert not hasattr(model_.estimator, "classes_")
    assert fitted.estimator_.to_bundle() == expected.to_bundle()
    report = fitted.calibration_
    assert report["split_fingerprint"] == plan.fingerprint
    assert (
        report["method"] == method
        and report["training_rows"] == report["calibration_rows"] == 90
    )
    assert all(report[k] == v for k, v in info.items())
    assert len(report["folds"]) == 3
    for fold, split in zip(report["folds"], plan.splits, strict=True):
        assert fold["split_fingerprint"] == split.fingerprint
        assert fold["training_rows"] == 60 and fold["assessment_rows"] == 30
        assert fold["inner_cv"] == 3 and len(fold["inner_plan"]) == 64
    query = x[::7]
    np.testing.assert_array_equal(fitted.classes_, cls)
    np.testing.assert_array_equal(fitted.predict(query), expected.predict(query))
    np.testing.assert_array_equal(
        fitted.predict_proba(query),
        calibration.transform(expected.predict_proba(query)),
    )
    assert not any(hasattr(fitted, k) for k in ("oof_", "fold_models_", "context_"))
    json.dumps(report, allow_nan=False)


def test_default_cross_fit_matches_guarded_and_preserves_explicit_pooled():
    x, y = sample()
    fitted = clone(model()).fit(x, y)
    assert fitted.method == fitted.calibration_["method"] == "guarded"
    guarded = model(method="guarded").fit(x, y)
    assert guarded.calibration_ == fitted.calibration_
    assert guarded.to_bundle() == fitted.to_bundle()
    prior = clone(fitted).set_params(method="pooled").fit(x, y)
    assert prior.calibration_["method"] == "pooled"
    assert prior.calibration_["weight"] >= fitted.calibration_["weight"]
    assert prior.estimator_.to_bundle() == fitted.estimator_.to_bundle()


def _guarded_example():
    # Unequal fold sizes, including repeated rows of several connected units.
    units = np.repeat(np.arange(42), 1 + np.arange(42) % 4)
    fold = np.repeat([2, 5, 8], [8, 14, 20])[units]
    codes = units % 3
    wrong = (units % 5 == 0) | (units % 7 == 0)
    p = np.eye(3)[(codes + wrong) % 3] * 0.94 + 0.02
    return p, codes, units, fold


def test_guarded_map_discounts_direction_and_checks_whole_fold_deletions():
    p, codes, units, fold = _guarded_example()
    mapping, report = fit_brier_shrinkage(
        p, codes, units=units, method="guarded", fold_ids=fold
    )
    one_hot = np.eye(3)[codes]
    direction = p - 1 / 3

    def average(values, mask):
        return np.array([values[units == j].mean() for j in np.unique(units[mask])])

    all_rows = np.ones(len(fold), dtype=bool)
    masks = [all_rows, *(fold != f for f in np.unique(fold))]
    a = (direction**2).sum(1)
    b = (direction * (p - one_hot)).sum(1)
    values = average(b, all_rows)
    penalty = values.std(ddof=1) / np.sqrt(len(values))
    opts = [average(b, m).mean() / average(a, m).mean() for m in masks]
    opts[0] -= penalty / average(a, all_rows).mean()
    assert 0 < mapping.weight < 0.5
    assert mapping.weight == pytest.approx(min(opts))
    assert report["units"] == 42 and report["assessment_folds"] == 3
    assert report["mean_direction"] == pytest.approx(values.mean())
    assert report["direction_penalty"] == pytest.approx(penalty)
    q = mapping.transform(p)
    gain = ((p - one_hot) ** 2 - (q - one_hot) ** 2).sum(1)
    assert report["minimum_brier_gain"] == pytest.approx(
        min(average(gain, m).mean() for m in masks)
    )
    _, first = np.unique(units, return_index=True)
    compact, _ = fit_brier_shrinkage(
        p[first], codes[first], method="guarded", fold_ids=fold[first]
    )
    assert compact.weight == pytest.approx(mapping.weight)
    assert (
        mapping.weight
        <= fit_brier_shrinkage(p, codes, units=units, method="pooled")[0].weight
    )
    capped, _ = fit_brier_shrinkage(
        p, codes, units=units, method="guarded", fold_ids=fold, max_weight=0.01
    )
    assert capped.weight == 0.01


def test_guarded_map_abstains_on_weak_direction_or_fold_disagreement():
    y = np.arange(60) % 2
    folds = np.arange(len(y)) // 20
    for wrong, reason in ((7, "weak_direction"), (20, "fold_disagreement")):
        p = np.eye(2)[y] * 0.8 + 0.1
        p[:wrong] = p[:wrong, ::-1]
        assert fit_brier_shrinkage(p, y, method="pooled")[0].weight > 0
        mapping, report = fit_brier_shrinkage(p, y, method="guarded", fold_ids=folds)
        assert mapping.weight == report["minimum_brier_gain"] == 0
        assert report["reason"] == reason
        np.testing.assert_array_equal(mapping.transform(p), p)


def test_guarded_map_rejects_missing_or_split_units_and_wrong_row_order():
    p, y, g, ids = _guarded_example()
    split = ids.copy()
    split[-1] = ids[0]
    for bad in (None, split, ids[:-1], np.zeros_like(ids), np.ma.array(ids)):
        with pytest.raises(ValueError):
            fit_brier_shrinkage(p, y, units=g, method="guarded", fold_ids=bad)
    with pytest.raises(ValueError, match="only used"):
        fit_brier_shrinkage(p, y, method="pooled", fold_ids=ids)
    with pytest.raises(ValueError, match="row order"):
        fit_brier_shrinkage(
            pd.DataFrame(p), y, method="guarded", fold_ids=pd.Series(ids).iloc[::-1]
        )


def test_outer_rows_and_labels_cannot_affect_their_own_model(monkeypatch):
    x, y = sample()
    ctx = context(*explicit())
    seen = []
    original = JointViewClassifier.fit

    def track(self, X, Y, **kwargs):
        out = original(self, X, Y, **kwargs)
        seen.append((kwargs["resampling_context"].row_ids, out.to_bundle()))
        return out

    monkeypatch.setattr(JointViewClassifier, "fit", track)
    a = model().fit(x, y, resampling_context=ctx)
    changed = x.copy()
    changed[:30] = np.arange(30)[:, None] * 20
    labels = y.copy()
    labels[:30] = np.roll(y[:30], 1)
    b = model().fit(changed, labels, resampling_context=ctx)
    assert len(seen) == 8 and seen[0][0] == tuple(range(30, 90))
    assert seen[0] == seen[4]
    assert seen[1][1]["members"] != seen[5][1]["members"]
    assert a.estimator_.to_bundle() != b.estimator_.to_bundle()


def test_connected_components_and_named_replay():
    x, y = sample()
    ids = tuple(f"private-row-{i}" for i in range(len(x)))
    x = pd.DataFrame(x, columns=list("abcdefgh"), index=ids)
    y = pd.Series(y, index=ids)
    first, second = np.arange(90) // 2, np.arange(90) // 3
    ctx = context(
        row_ids=ids,
        groups=tuple(first),
        batch_ids=tuple(second),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups", "batch_ids")
        ),
    )
    fitted = model(random_state=7)
    plan = fitted.calibration_plan(x, y, resampling_context=ctx)
    for train, test in plan.index_pairs():
        for unit in (first, second):
            assert not np.intersect1d(unit[list(train)], unit[list(test)]).size
    fitted.fit(x, y, resampling_context=ctx)
    assert fitted.calibration_["units"] == 15
    assert fitted.calibration_["units_per_class"] == [15] * 3
    np.testing.assert_array_equal(fitted.feature_names_in_, x.columns)
    assert fitted.n_features_in_ == 8
    encoded = json.dumps(fitted.to_bundle(), allow_nan=False)
    assert "private-row" not in encoded and "folds" not in encoded
    replay = load_calibrated_joint_view_bundle(encoded)
    assert (
        replay.to_bundle() == fitted.to_bundle()
        and replay.split_fingerprint == plan.fingerprint
    )
    q = x.iloc[::6]
    np.testing.assert_array_equal(replay.predict_proba(q), fitted.predict_proba(q))
    np.testing.assert_array_equal(replay.predict(q), fitted.predict(q))
    np.testing.assert_array_equal(
        replay.base.predict_log_odds(q), fitted.estimator_.predict_log_odds(q)
    )
    for obj in (replay, fitted):
        with pytest.raises(ValueError, match="schema"):
            obj.predict(q.iloc[:, ::-1])
    with pytest.raises(ValueError, match="row order"):
        fitted.fit(x, y.iloc[::-1], resampling_context=ctx)
    assert not hasattr(fitted, "feature_names_in_")


def test_group_argument_matches_corresponding_context():
    x, y = sample()
    groups = np.arange(90) // 6
    ctx = context(
        groups=tuple(groups),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups",)
        ),
    )
    a = model().fit(x, y, groups=groups)
    b = model().fit(x, y, resampling_context=ctx)
    assert a.calibration_ == b.calibration_
    assert a.to_bundle() == b.to_bundle()


def test_small_inner_folds_are_capped_without_changing_the_final_recipe():
    x, _ = sample()
    y = np.array([0] * 85 + [1] * 5)
    outer = model(max_weight=0).set_params(estimator__cv=5).fit(x, y)
    assert sorted(f["inner_cv"] for f in outer.calibration_["folds"]) == [3, 3, 4]
    assert outer.estimator_.cv == outer.estimator.cv == 5
    assert outer.calibration_["reason"] == "zero_cap"
    np.testing.assert_array_equal(
        outer.predict_proba(x), outer.estimator_.predict_proba(x)
    )
    with pytest.raises(ValueError, match="at least two independent units"):
        model(cv=2).set_params(estimator__cv=2).fit(x, np.array([0] * 88 + [1] * 2))


def test_connected_support_is_checked_before_search():
    x, y = sample()
    ctx = context(
        *explicit(),
        groups=tuple(np.arange(90) // 30),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups",)
        ),
    )
    # All occurrences of the last class in the first proper fit share a unit.
    y[60:] = np.tile(["first", "second"], 15)
    with pytest.raises(ValueError, match="independent units"):
        model().calibration_plan(
            x,
            y,
            resampling_context=replace(
                ctx, policy=replace(ctx.policy, require_class_coverage=False)
            ),
        )


@pytest.mark.parametrize("where", ["inner", "final", "order", "shape"])
def test_failed_refit_or_invalid_response_clears_state(monkeypatch, where):
    x, y = sample()
    fitted = model().fit(x, y)
    original = JointViewClassifier.fit

    def fail(self, X, Y, **kwargs):
        if (where == "inner" and len(Y) < 90) or (where == "final" and len(Y) == 90):
            raise RuntimeError("failed fit")
        out = original(self, X, Y, **kwargs)
        if where == "order":
            out.classes_ = out.classes_[::-1]
        return out

    monkeypatch.setattr(JointViewClassifier, "fit", fail)
    if where == "shape":
        monkeypatch.setattr(
            JointViewClassifier, "predict_proba", lambda self, X: np.ones((1, 3)) / 3
        )
    with pytest.raises((ValueError, RuntimeError)):
        fitted.fit(x, y)
    assert not any(k.endswith("_") for k in vars(fitted))
    for action in (
        fitted.to_bundle,
        lambda: fitted.predict_proba(x),
        lambda: fitted.predict(x),
    ):
        with pytest.raises(NotFittedError):
            action()


def test_reject_incomplete_repeated_wrong_scope_and_leaking_folds_before_fitting(
    monkeypatch,
):
    x, y = sample()
    a, b, c = explicit()
    large = replace(a, train_indices=a.train_indices[1:])
    group = np.arange(90) // 2
    group[30] = group[0]
    monkeypatch.setattr(
        JointViewClassifier, "fit", lambda *a, **kw: pytest.fail("rejected plan fitted")
    )
    for ctx in (
        context(a, b),
        context(a, b, replace(a, split_id="again")),
        context(
            large,
            b,
            c,
            policy=ResamplingPolicy(kind="stratified", require_full_coverage=False),
        ),
        context(a, b, replace(c, scope=JOINT_VIEW_PURPOSE)),
        context(a, b, replace(c, parent_context_fingerprint="other")),
        context(
            a,
            b,
            c,
            groups=tuple(group),
            policy=ResamplingPolicy(
                kind="stratified_group", enforced_boundaries=("groups",)
            ),
        ),
        context(a, b, c, policy=ResamplingPolicy(kind="supplied")),
        context(groups=tuple(group)),
        context(
            policy=ResamplingPolicy(kind="blocked_temporal"),
            timestamps=tuple(range(90)),
        ),
        context(sample_weights=tuple(np.ones(90))),
    ):
        with pytest.raises(ValueError):
            model().fit(x, y, resampling_context=ctx)


def test_refuse_invalid_controls_and_inputs():
    x, y = sample()
    for params in (
        {"cv": 1},
        {"cv": True},
        {"cv": 21},
        {"cv": 2.5},
        {"random_state": -1},
        {"method": "auto"},
        {"max_weight": 1},
        {"estimator__cv": True},
    ):
        with pytest.raises(ValueError):
            model().set_params(**params).fit(x, y)
    with pytest.raises(TypeError):
        CrossFittedJointViewClassifier(object()).fit(x, y)
    with pytest.raises(ValueError):
        model().fit(x, y, sample_weight=np.ones(len(x)))
    with pytest.raises(ValueError):
        model().fit(x, y, groups=np.arange(90), resampling_context=context())
    for bad_x, bad_y in (
        (np.ma.array(x), y),
        (x, np.ma.array(y)),
        (x, y[:-1]),
        (x, np.ones(90)),
    ):
        with pytest.raises(ValueError):
            model().fit(bad_x, bad_y)
