"""Grid guard, fold isolation and refit behavior."""

from fractions import Fraction

import numpy as np
import pytest
from tabnetics.classification import pair_blend as blend
from tabnetics.feature_selection import PairCoverageSelector
from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResamplingPolicy,
    materialize_scoring_plan,
    resolve_cv,
)


def test_reference_deletion_and_objective_exhaustively():
    rng = np.random.default_rng(101)
    y = np.repeat(np.arange(3), [2, 4, 5])
    for _ in range(12):
        a, b = rng.dirichlet(np.ones(3), size=(2, len(y)))
        score = blend.fit_blend_score(y, a, b)
        means, maxima = [], []
        for step in range(17):
            mixture = (
                (16 - step) * np.rint(4096 * a) + step * np.rint(4096 * b)
            ) / 65536
            losses = np.square(mixture - np.eye(3)[y]).sum(axis=1)
            mean, worst = Fraction(0), Fraction(0)
            for label in range(3):
                rows = [Fraction(x) for x in losses[y == label]]
                mean += sum(rows) / len(rows)
                for i in range(len(rows)):
                    remaining = rows[:i] + rows[i + 1 :]
                    worst = max(worst, sum(remaining) / len(remaining))
            means.append(mean)
            maxima.append(worst)
        allowed = [i for i in range(17) if maxima[i] <= maxima[0]]
        assert score.step == min(allowed, key=means.__getitem__)
        assert Fraction(score.balanced, score.denominator) == means[score.step]
        assert Fraction(score.worst, score.denominator) == maxima[score.step]


def test_worst_class_guard_vetoes_improvement_in_mean():
    y = np.repeat([0, 1], 2)
    a = np.array([[0.75, 0.25], [0.75, 0.25], [0.25, 0.75], [0.25, 0.75]])
    # Perfect on class zero with a small loss on class one.
    b = np.array([[1.0, 0.0], [1.0, 0.0], [0.3, 0.7], [0.3, 0.7]])
    assert blend.fit_blend_score(y, a, b).step == 0
    assert blend.fit_blend_score(y, b, b).step == 0
    assert blend.fit_blend_score(y, a, np.eye(2)[y]).step == 16
    with pytest.raises(ValueError, match="stochastic"):
        blend.fit_blend_score(y, a, b / 2)
    with pytest.raises(ValueError, match="two or more"):
        blend.fit_blend_score(y[:3], a[:3], b[:3])


def _plan(context, y, pairs):
    return materialize_scoring_plan(
        context,
        y=y,
        purpose=blend.BLEND_PURPOSE,
        index_pairs=pairs,
        expected_n_splits=len(pairs),
    )


def test_grouped_plan_refits_each_selector_and_imputer(monkeypatch):
    y = np.tile(["b", "a", "c"], 9)
    X = np.random.default_rng(393).normal(size=(len(y), 30))
    X[:, 0] = np.arange(len(y))
    X[::4, 1] = np.nan
    context = FitResamplingContext(
        n_rows=len(y),
        groups=tuple(np.repeat(np.arange(9), 3)),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups",)
        ),
    )
    pairs = resolve_cv(
        context, y, n_splits=3, seed=3, purpose=blend.BLEND_PURPOSE
    ).index_pairs()
    seen = []
    fit = PairCoverageSelector.fit

    def trace(self, values, labels):
        train = values[:, 0].astype(int)
        seen.append((train.tolist(), self.n_features))
        np.testing.assert_array_equal(labels, y[train])
        missing = np.isnan(X[train, 1])
        np.testing.assert_array_equal(values[missing, 1], np.nanmedian(X[train, 1]))
        return fit(self, values, labels)

    monkeypatch.setattr(PairCoverageSelector, "fit", trace)
    plan = _plan(context, y, pairs)
    with pytest.raises(ResamplingContractError):
        blend.fit_pair_blend(X, np.roll(y, 1), context=context, plan=plan)
    with pytest.raises(ValueError, match="exactly one"):
        blend.fit_pair_blend(
            X, y, context=context, plan=_plan(context, y, [pairs[0]] * 3)
        )
    assert seen == []
    fitted = blend.fit_pair_blend(X, y, context=context, plan=plan, guard="fold")
    assert seen == [(list(t), len(t) // 2) for t, _ in pairs] + [(list(range(27)), 13)]
    assert fitted.plan_fingerprint == plan.fingerprint
    assert fitted.score.balanced <= fitted.score.baseline
    assert fitted.score.worst <= fitted.score.baseline_worst
    p = fitted.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_array_equal(fitted.predict(X), np.unique(y)[p.argmax(axis=1)])


def test_paired_deletion_detects_local_reversals_within_a_class():
    y = [0, 0, 1, 1]
    full = [[0.2, 0.8], [0.9, 0.1], [0.2, 0.8], [0.2, 0.8]]
    # The first improvement hides the second loss until that same first
    # row is excluded in both arms. Their independent worst rows differ.
    selected = [[1.0, 0.0], [0.7, 0.3], [0.0, 1.0], [0.0, 1.0]]
    assert blend.fit_blend_score(y, full, selected).step > 0
    assert blend.fit_blend_score(y, full, selected, deletion_groups=y).step == 0
    assert blend.fit_blend_score(y, full, np.eye(2)[y], deletion_groups=y).step == 16


def test_score_rejects_missing_or_misaligned_inputs():
    y = np.repeat([0, 1], 2)
    full = np.eye(2)[y]
    with pytest.raises(ValueError, match="Masked"):
        blend.fit_blend_score(y, np.ma.array(full), full)
    with pytest.raises(ValueError, match="homogeneous"):
        blend.fit_blend_score([0, "0", "1", 1], full, full)
    with pytest.raises(ValueError, match="one deletion group"):
        blend.fit_blend_score(y, full, full, deletion_groups=[0, 1])
    with pytest.raises(ValueError, match="at least two"):
        blend.fit_blend_score(y, full, full, deletion_groups=[0, 1, 0, 0])


def test_reject_weighted_context_before_fitting():
    y = np.tile([0, 1], 4)
    context = FitResamplingContext.iid(8, sample_weights=np.ones(8))
    pairs = resolve_cv(
        context, y, n_splits=2, seed=3, purpose=blend.BLEND_PURPOSE
    ).index_pairs()
    with pytest.raises(ValueError, match="sample weights"):
        blend.fit_pair_blend(
            np.eye(8), y, context=context, plan=_plan(context, y, pairs)
        )
