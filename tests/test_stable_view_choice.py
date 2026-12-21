"""Fold sensitivity on training predictions and the real joint refit path."""

import json
from itertools import permutations

import numpy as np
import pytest
from sklearn.base import clone
from tabnetics.classification.comparison import ComparisonRule
from tabnetics.classification.view_selection import choose_views
from tabnetics.pipeline import JointViewClassifier, load_joint_view_bundle

BASE = "lr/full"
SMALL = "lr/anova:2"


def _matrix(y, wrong=(), confidence=0.8):
    pred = y.copy()
    pred[list(wrong)] = 1 - pred[list(wrong)]
    return np.where(pred[:, None] == [0, 1], confidence, 1 - confidence)


def _choose(y, folds, matrices, **params):
    weights, info = choose_views(
        matrices,
        y,
        folds,
        costs=dict.fromkeys(matrices, 1),
        rule=ComparisonRule("stable_gain", **params),
        blend=False,
        min_gain=0.0,
        min_disagreement=0.0,
    )
    assert weights == {info["single"]: 1.0}
    json.dumps(info, allow_nan=False)
    return info["single"], info["comparison"]


def test_gain_from_one_fold_cannot_force_a_switch():
    y = np.arange(12) % 2
    folds = np.repeat([10, 3, 5], 4)
    name, info = _choose(y, folds, {BASE: _matrix(y, [0, 1]), SMALL: _matrix(y)})
    assert name == BASE and info["reason"] == "no_stable_gain"
    trial = info["trials"][SMALL]
    assert info["folds"] == [3, 5, 10]
    assert trial["ba_gain"] == pytest.approx(1 / 6)
    assert trial["omitted_ba_gains"] == pytest.approx([0.25, 0.25, 0])
    assert trial["reason"] == "insufficient_ba_gain"


def test_repeated_improvement_and_strict_margin_with_deterministic_ties():
    y = np.arange(12) % 2
    folds = np.repeat(np.arange(3), 4)
    p = {BASE: _matrix(y, [0, 4, 8]), SMALL: _matrix(y)}
    assert _choose(y, folds, p, margin=0.249)[0] == SMALL
    assert _choose(y, folds, p, margin=0.25)[0] == BASE
    p["nb/full"] = p[SMALL]
    for order in permutations(p):
        assert _choose(y, folds, {k: p[k] for k in order})[0] == "nb/full"
    p["nb/full"] = _matrix(y, confidence=0.6)
    assert _choose(y, folds, p)[0] == SMALL


def test_equal_recall_gains_from_different_class_counts_use_the_loss_tiebreak():
    # Exact worst gains are (2/4 - 1/3)/3 and (-1/3 + 2/2 - 1/2)/3.
    # Both are 1/18, despite different floating-point summation errors.
    y = np.array([0, 0, 2, 2, 1, 1, 0, 2, 0, 1, 1, 0, 0, 0, 1, 2, 2])
    folds = np.repeat([0, 1], [7, 10])
    one = np.eye(3)
    values = {
        BASE: one[[0, 0, 2, 2, 2, 2, 2, 1, 2, 2, 1, 2, 1, 0, 0, 2, 1]],
        "nb/full": 0.2 + 0.4 * one[[0, 0, 1, 1, 1, 1, 0, 0, 0, 2, 0, 0, 0, 2, 1, 1, 1]],
        SMALL: one[[1, 0, 2, 1, 1, 1, 1, 2, 0, 2, 1, 0, 0, 2, 2, 2, 1]],
    }
    for order in permutations(values):
        winner, report = _choose(y, folds, {k: values[k] for k in order}, margin=0.05)
        full = report["trials"]["nb/full"]
        reduced = report["trials"][SMALL]
        for trial in (full, reduced):
            assert trial["reason"] is None
            assert min(trial["omitted_ba_gains"]) == pytest.approx(1 / 18)
        assert min(full["omitted_brier_gains"]) > min(reduced["omitted_brier_gains"])
        assert winner == "nb/full"


def test_numerical_brier_ties_use_the_full_input_preference():
    y = np.arange(12) % 2
    folds = np.repeat(np.arange(3), 4)
    p = {
        BASE: _matrix(y, [0, 4, 8]),
        SMALL: _matrix(y, confidence=0.8 + 1e-14),
        "nb/full": _matrix(y, confidence=0.8),
    }
    assert _choose(y, folds, p)[0] == "nb/full"
    p[SMALL] = _matrix(y, confidence=0.8 + 1e-8)
    assert _choose(y, folds, p)[0] == SMALL


def test_brier_guard_includes_single_fold_removals():
    y = np.arange(12) % 2
    folds = np.repeat(np.arange(3), 4)
    base = _matrix(y, [0, 1, 2, 3], confidence=0.99)
    base[4:] = _matrix(y[4:], [0, 2, 4, 6], confidence=0.61)
    q = _matrix(y, confidence=0.51)
    q[[5, 9]] = _matrix(y[[5, 9]], [0, 1], confidence=0.999)
    who, info = _choose(y, folds, {BASE: base, SMALL: q})
    trial = info["trials"][SMALL]
    assert trial["ba_gain"] > 0 and min(trial["omitted_ba_gains"]) > 0
    assert trial["brier_gain"] > 0 and min(trial["omitted_brier_gains"]) < 0
    assert who == BASE and trial["reason"] == "brier_increase"


def test_report_matches_explicit_deletions_with_unequal_multiclass_folds():
    rng = np.random.default_rng(744)
    y = np.tile([0, 1, 2, 1], 10)
    folds = np.repeat([8, 2, 5, 9], [3, 8, 14, 15])
    p, q = rng.dirichlet([1, 1, 1], (2, len(y)))
    _, info = _choose(y, folds, {BASE: p, SMALL: q})
    trial = info["trials"][SMALL]
    ba, brier = [], []

    def metrics(a, mask):
        hit = a.argmax(axis=1) == y
        accuracy = np.mean([hit[mask & (y == i)].mean() for i in range(3)])
        loss = np.sum((a[mask] - np.eye(3)[y[mask]]) ** 2, axis=1).mean()
        return accuracy, loss

    for dropped in [-1, *info["folds"]]:
        mask = folds != dropped
        a, b = metrics(p, mask), metrics(q, mask)
        ba.append(b[0] - a[0])
        brier.append(a[1] - b[1])
    assert [trial["ba_gain"], *trial["omitted_ba_gains"]] == pytest.approx(ba)
    assert [trial["brier_gain"], *trial["omitted_brier_gains"]] == pytest.approx(brier)


def test_reference_must_be_full_and_complete():
    y = np.arange(8) % 2
    folds = np.repeat(np.arange(4), 2)
    p = {BASE: _matrix(y)}
    assert _choose(y, folds, p)[0] == BASE
    with pytest.raises(ValueError, match="full-input"):
        _choose(y, folds, {SMALL: p[BASE]}, reference=SMALL)
    with pytest.raises(ValueError, match="fixed reference"):
        _choose(y, folds, {SMALL: p[BASE]})
    with pytest.raises(ValueError, match="Every class"):
        _choose(y, y, p)
    with pytest.raises(ValueError, match="unmasked"):
        _choose(y, np.ma.array(folds, mask=True), p)
    with pytest.raises(ValueError, match="complete aligned"):
        _choose(y, folds, {BASE: np.full((len(y), 2), np.nan)})
    with pytest.raises(ValueError, match="margin"):
        _choose(y, folds, p, margin=np.nan)
    with pytest.raises(ValueError, match="aligned integer"):
        ComparisonRule("stable_gain").choose({BASE: [1, 1]}, p, y)


def test_fold_safe_selection_grouped_replay_and_missing_reference():
    rng = np.random.default_rng(417)
    groups = np.repeat(np.arange(15), 6)
    y = np.tile(["a", "b", "c"], 30)
    x = rng.normal(size=(90, 12))
    x[:, 0] += 2 * (y == "a")
    x[::9, 3] = np.nan
    spec = JointViewClassifier(
        classifiers=("lr", "nb"),
        rankers=("anova",),
        budgets=(2,),
        cv=3,
        selection_rule=ComparisonRule("stable_gain", margin=0.01),
    )
    child = clone(spec).fit(x, y, groups=groups)
    assert child.evidence_ == spec.fit(x, y, groups=groups).evidence_
    assert len(child.weights_) == 1
    assert len(child.evidence_["comparison"]["trials"]) == 3
    saved = load_joint_view_bundle(json.dumps(child.to_bundle(), allow_nan=False))
    fresh = rng.normal(size=(19, 12))
    np.testing.assert_array_equal(
        saved.predict_proba(fresh), child.predict_proba(fresh)
    )
    missing = clone(spec).set_params(classifiers=("nb",))
    with pytest.raises(ValueError, match="fixed reference"):
        missing.fit(x, y, groups=groups)
    with pytest.raises(ValueError, match="blend=False"):
        clone(spec).set_params(blend=True).fit(x, y, groups=groups)


def _mix(y, folds, matrices, rule=None, blend="equal_reference", protect=False):
    return choose_views(
        matrices,
        y,
        folds,
        costs=dict.fromkeys(matrices, 1),
        rule=rule if rule is not None else ComparisonRule("stable_gain"),
        blend=blend,
        protect_recall=protect,
        min_gain=1,
        min_disagreement=1,
    )


def test_equal_reference_uses_the_same_eligible_winner_and_keeps_reference_first():
    y = np.arange(12) % 2
    folds = np.repeat(np.arange(3), 4)
    base = _matrix(y, [0, 4, 8])
    better = _matrix(y)
    p = {BASE: base, SMALL: better, "nb/full": _matrix(y, confidence=0.55)}
    for order in permutations(p):
        values = {n: p[n] for n in order}
        weights, info = _mix(y, folds, values)
        assert list(weights.items()) == [(BASE, 0.5), (SMALL, 0.5)]
        assert info["comparison"] == _choose(y, folds, values)[1]
        assert info["single"] == SMALL and info["fallback"] is None
        record = info["equal_reference"]
        assert record["reference"] == BASE and record["challenger"] == SMALL
        assert record["saturated_fraction"] == 0
        mix = (base + better) / 2
        assert record["brier"] == pytest.approx(
            ((mix - np.eye(2)[y]) ** 2).sum(1).mean()
        )
        assert record["ba"] == pytest.approx(np.mean(mix.argmax(1) == y))
        json.dumps(info, allow_nan=False)
    weights, info = _mix(y, folds, {BASE: better, SMALL: base})
    assert weights == {BASE: 1.0} and info["fallback"] == "no_stable_gain"
    assert info["equal_reference"]["challenger"] is None
    counts = info["equal_reference"]["oof_by_class"]
    assert counts["reference"] == counts["single"] == counts["mixture"]
    with pytest.raises(ValueError, match="fixed reference"):
        _mix(y, folds, {SMALL: better})
    with pytest.raises(ValueError, match="complete aligned"):
        _mix(y, folds, {BASE: base, SMALL: better[:-1]})
    for rule in ("paired", ComparisonRule("cycle")):
        with pytest.raises(ValueError, match="stable_gain"):
            _mix(y, folds, p, rule)
    for blend in ("yes", 1, None, ["equal_reference"]):
        with pytest.raises(ValueError, match="blend"):
            _mix(y, folds, p, blend=blend)


def test_equal_reference_shows_lost_minority_recall_even_with_no_saturation():
    # The half mixture ties on every positive. The first class wins each tie.
    y = np.tile([0, 0, 0, 1], 3)
    folds = np.repeat(np.arange(3), 4)
    ref = np.tile([0.875, 0.125], (len(y), 1))
    other = np.eye(2)[y] * 0.75 + 0.125
    weights, info = _mix(y, folds, {BASE: ref, SMALL: other})
    assert weights == {BASE: 0.5, SMALL: 0.5}
    record = info["equal_reference"]
    assert record["saturated_fraction"] == 0
    assert record["ba"] == 0.5 and info["single_ba"] == 1
    assert record["oof_by_class"] == {
        "support": [9, 3],
        "reference": {"predicted": [12, 0], "correct": [9, 0]},
        "single": {"predicted": [9, 3], "correct": [9, 3]},
        "mixture": {"predicted": [12, 0], "correct": [9, 0]},
    }
    guarded, info = _mix(y, folds, {BASE: ref, SMALL: other}, protect=True)
    assert guarded == {SMALL: 1.0}
    assert info["fallback"] == "class_recall_loss"
    assert info["equal_reference"] == record
    assert info["recall_guard"]["vetoed_classes"] == [1]
    assert info["recall_guard"]["proposed_weights"] == weights
    json.dumps(info, allow_nan=False)


def test_equal_reference_class_counts_match_multiclass_decisions():
    y = np.tile([0, 0, 0, 1, 1, 2], 3)
    folds = np.repeat(np.arange(3), 6)
    ref = np.tile([0.8, 0.1, 0.1], (len(y), 1))
    other = np.eye(3)[y] * 0.55 + 0.15
    other[y == 1] = [0.05, 0.9, 0.05]
    _, info = _mix(y, folds, {BASE: ref, SMALL: other})
    record = info["equal_reference"]
    counts = record["oof_by_class"]
    assert counts["support"] == [9, 6, 3]
    assert counts["mixture"] == {"predicted": [12, 6, 0], "correct": [9, 6, 0]}
    for role, score in (("single", info["single_ba"]), ("mixture", record["ba"])):
        recall = np.array(counts[role]["correct"]) / counts["support"]
        assert recall.mean() == pytest.approx(score)
    json.dumps(record, allow_nan=False)
    guarded, info = _mix(y, folds, {BASE: ref, SMALL: other}, protect=True)
    assert guarded == {SMALL: 1.0}
    assert info["recall_guard"]["vetoed_classes"] == [2]


def test_guard_keeps_exactly_half_and_flags_an_unsafe_refit_fallback():
    y = np.tile([0, 0, 1, 1], 3)
    folds = np.repeat(np.arange(3), 4)
    reference = np.tile([0.9, 0.1], (len(y), 1))
    challenger = _matrix(y, confidence=0.95)
    challenger[3::4] = [0.2, 0.8]
    weights, info = _mix(y, folds, {BASE: reference, SMALL: challenger}, protect=True)
    assert weights == {BASE: 0.5, SMALL: 0.5}
    assert info["recall_guard"] == {
        "support": [6, 6],
        "proposed_weights": weights,
        "single_correct": [6, 6],
        "primary_correct": [6, 0],
        "mixture_correct": [6, 3],
        "vetoed_classes": [],
        "unsafe_fallback_classes": [1],
    }


def test_ordinary_blend_veto_when_average_recall_hides_a_lost_class():
    y = np.tile([0, 0, 1, 1], 3)
    folds = np.repeat(np.arange(3), 4)
    first = np.where(y[:, None] == 0, [0.0, 1.0], [0.499, 0.501])
    second = np.where(y[:, None] == 0, [1.0, 0.0], [0.51, 0.49])
    p = {BASE: first, SMALL: second}

    def choose(**options):
        return choose_views(
            p,
            y,
            folds,
            costs=dict.fromkeys(p, 1),
            rule="mean",
            blend=True,
            min_gain=0.002,
            min_disagreement=0.02,
            **options,
        )

    original, old_info = choose(protect_recall=False)
    assert original == {BASE: 0.5, SMALL: 0.5}
    guarded, info = choose()
    assert (guarded, info) == choose(protect_recall=True)
    assert guarded == {BASE: 1.0}
    assert info["comparisons"] == old_info["comparisons"]
    assert info["recall_guard"]["single_correct"] == [0, 6]
    assert info["recall_guard"]["mixture_correct"] == [6, 0]
    assert info["recall_guard"]["vetoed_classes"] == [1]
    for bad in (1, "yes", None, np.bool_(True)):
        with pytest.raises(ValueError, match="protect_recall"):
            choose(protect_recall=bad)


def test_companion_failure_cannot_deploy_collapsing_reference(monkeypatch):
    from tabnetics.pipeline import joint_views

    x = np.random.default_rng(42).normal(size=(60, 4))
    y = np.tile([0, 0, 0, 1], 15)
    original_cv = joint_views._cross_fit
    original_fit = joint_views._fit_candidate

    def scores(*args, **kwargs):
        oof, *other = original_cv(*args, **kwargs)
        oof[BASE][:] = [0.9, 0.1]
        oof["lr/anova:1"][:] = _matrix(y, confidence=0.99)
        return oof, *other

    def fail(name, values, *args, **kwargs):
        if values.shape == (60, 1):
            raise RuntimeError("deliberate companion failure")
        return original_fit(name, values, *args, **kwargs)

    spec = JointViewClassifier(
        classifiers=("lr",),
        budgets=(1,),
        rankers=("anova",),
        cv=3,
        selection_rule=ComparisonRule("stable_gain"),
        blend="equal_reference",
    )
    assert spec.protect_recall is True
    monkeypatch.setattr(joint_views, "_cross_fit", scores)
    spec.fit(x, y)
    assert spec.weights_ == {BASE: 0.5, "lr/anova:1": 0.5}
    assert "recall_guard" not in json.dumps(spec.to_bundle())
    monkeypatch.setattr(joint_views, "_fit_candidate", fail)
    with pytest.raises(ValueError, match="violates the recall check"):
        spec.fit(x, y)
    assert not hasattr(spec, "predictor_")
    spec.set_params(protect_recall=False).fit(x, y)
    assert spec.weights_ == {BASE: 1.0}
    assert spec.evidence_["fallback"] == "companion_refit_failed"


def test_equal_reference_refits_two_members_and_protects_the_primary(monkeypatch):
    from tabnetics.pipeline import joint_views

    rng = np.random.default_rng(2029)
    groups = np.arange(90) // 6
    y = np.arange(90) % 2
    x = rng.normal(size=(90, 600))
    x[:, 0] = y + rng.normal(scale=0.04, size=len(y))
    spec = JointViewClassifier(
        classifiers=("lr",),
        budgets=(1,),
        rankers=("anova",),
        selection_rule=ComparisonRule("stable_gain", margin=0.01),
        blend="equal_reference",
        protect_recall=False,
        cv=3,
        random_state=5,
    )
    fitted = clone(spec).fit(x, y, groups=groups)
    assert fitted.weights_ == {BASE: 0.5, "lr/anova:1": 0.5}
    assert (
        fitted.evidence_["comparison"]
        == clone(spec)
        .set_params(blend=False)
        .fit(x, y, groups=groups)
        .evidence_["comparison"]
    )
    restored = load_joint_view_bundle(json.dumps(fitted.to_bundle(), allow_nan=False))
    assert "oof_by_class" not in json.dumps(fitted.to_bundle())
    query = rng.normal(size=(18, x.shape[1]))
    expected = sum(m.probabilities(query) for m in restored.members) / 2
    np.testing.assert_array_equal(expected, fitted.predict_proba(query))
    np.testing.assert_allclose(
        np.exp(restored.predict_log_proba(query)), expected, atol=1e-14
    )
    original = joint_views._fit_candidate
    broken = 1

    def fail(name, X, *args, **kwargs):
        if X.shape == (len(y), broken):
            raise RuntimeError("deliberate refit failure")
        return original(name, X, *args, **kwargs)

    monkeypatch.setattr(joint_views, "_fit_candidate", fail)
    fitted.fit(x, y, groups=groups)
    assert (
        fitted.weights_ == {BASE: 1.0}
        and fitted.evidence_["fallback"] == "companion_refit_failed"
    )
    assert "deliberate refit failure" in fitted.evidence_["rejected"]["lr/anova:1"]
    np.testing.assert_array_equal(
        fitted.predict_proba(query), restored.members[0].probabilities(query)
    )
    broken = x.shape[1]
    with pytest.raises(ValueError, match="Primary refit"):
        fitted.fit(x, y, groups=groups)
    assert not hasattr(fitted, "predictor_")
