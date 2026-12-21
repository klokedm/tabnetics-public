"""Opt-in cross-fitted full and capped views with an integer Brier loss guard."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array

from tabnetics.core.compat import make_logistic_regression
from tabnetics.core.rank_geometry import classification_labels
from tabnetics.feature_selection import PairCoverageSelector
from tabnetics.pipeline.resampling import validate_scoring_plan

BLEND_PURPOSE = "pair_coverage_blend_cv"
_SCALE = 4096
_STEPS = 16


@dataclass(frozen=True)
class BlendScore:
    """Integer objectives, all using the same denominator per fit.

    Divide balanced totals by denominator * class count. Divide the
    deletion bounds by denominator only. Smaller is better for both.
    """

    paired: bool
    step: int
    denominator: int
    baseline: int
    balanced: int
    baseline_worst: int
    worst: int

    @property
    def weight(self):
        return self.step / _STEPS


def _quantize(values, shape):
    if np.ma.isMaskedArray(values):
        raise ValueError("Masked probabilities cannot be scored")
    p = check_array(values, dtype=np.float64)
    if (
        p.shape != shape
        or np.any(p < 0)
        or np.any(p > 1)
        or not np.allclose(p.sum(axis=1), 1.0, atol=1e-8, rtol=0)
    ):
        raise ValueError("Expected aligned row-stochastic probability matrices")
    return np.rint(p * _SCALE).astype(np.int64)


def fit_blend_score(y, full, selected, *, deletion_groups=None):
    """Choose a grid weight from class-aligned out-of-fold predictions.

    Both probability matrices must have columns in np.unique(y) order.
    Round coordinates to 1/4096 before scoring. The grid includes the full
    view at step zero. A tie favors the smaller selected-view weight.
    Supply one deletion_groups ID per row to require no loss increase in each group when
    dropping the same observation from both arms.
    """
    y = classification_labels(y)
    classes, codes, counts = np.unique(y, return_inverse=True, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError("Single-deletion scoring requires two or more rows per class")
    shape = (len(y), len(classes))
    a = _quantize(full, shape)
    b = _quantize(selected, shape)
    target = np.zeros_like(a)
    target[np.arange(len(y)), codes] = _SCALE
    # Row errors fit int64. Use unbounded Python integers for the reductions
    # involving class counts and the common denominator.
    if len(classes) * (_STEPS * _SCALE) ** 2 > np.iinfo(np.int64).max:
        raise ValueError("Too many class coordinates for int64")
    groups = [np.flatnonzero(codes == c) for c in range(len(classes))]
    d = math.lcm(*[size for g in groups for size in (len(g), len(g) - 1)])

    blocks = []
    if deletion_groups is not None:
        ids = classification_labels(deletion_groups)
        if len(ids) != len(y):
            raise ValueError("Expected one deletion group per row")
        blocks = [np.flatnonzero(ids == label) for label in np.unique(ids)]
        if min(map(len, blocks)) < 2:
            raise ValueError("Deletion groups must have at least two rows each")

    def row_losses(w):
        return np.square((_STEPS - w) * a + w * b - _STEPS * target).sum(axis=1)

    baseline = row_losses(0)

    def scores(errors):
        balanced = worst = 0
        for group in groups:
            losses = errors[group].tolist()
            total = sum(losses)
            balanced += (d // len(group)) * total
            worst = max(worst, (d // (len(group) - 1)) * (total - min(losses)))
        return balanced, worst

    base, limit = scores(baseline)
    step, best, worst = 0, base, limit
    for w in range(1, _STEPS + 1):
        errors = row_losses(w)
        if blocks:
            # For each possible common deletion, the remaining change is
            # sum(delta) - delta[deleted]. The smallest delta is worst.
            delta = errors - baseline
            if any(sum(delta[g].tolist()) > int(delta[g].min()) for g in blocks):
                continue
        loss, bound = scores(errors)
        if bound <= limit and loss < best:
            step, best, worst = w, loss, bound
    return BlendScore(
        bool(blocks), step, d * (_STEPS * _SCALE) ** 2, base, best, limit, worst
    )


@dataclass
class FittedPairBlend:
    """The two refits and a weight trained only on out-of-fold predictions."""

    full: Pipeline
    selected: Pipeline
    guard: str
    score: BlendScore
    plan_fingerprint: str

    @property
    def classes_(self):
        return self.full.classes_

    def predict_proba(self, X):
        """Blend the unrounded probability outputs of the two refits."""
        w = self.score.weight
        if w == 0:
            return self.full.predict_proba(X)
        if w == 1:
            return self.selected.predict_proba(X)
        return (1 - w) * self.full.predict_proba(X) + w * self.selected.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _fit_views(X, y, seed, n_features):
    def fit(*transforms):
        model = make_logistic_regression(
            C=1.0,
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
            max_iter=3000,
            random_state=seed,
        )
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            *transforms,
            StandardScaler(),
            model,
        ).fit(X, y)

    k = min(n_features, max(1, len(y) // 2))
    return fit(), fit(PairCoverageSelector(k))


def fit_pair_blend(X, y, *, context, plan, n_features=500, seed=0, guard="fold"):
    """Fit on raw numeric features with a Tabnetics scoring split plan.

    Every fold learns both views afresh, with a marker cap equal to the
    smaller of n_features and half its training rows. Provide one validation
    occurrence per row and every class in each training partition. See
    fit_blend_score. The worst-class guard always applies. The additional
    paired deletion comparison protects each validation fold ("fold") or
    class ("class"). Set guard="worst" to omit the paired comparison.
    """
    if (
        isinstance(n_features, bool)
        or not isinstance(n_features, (int, np.integer))
        or n_features < 1
    ):
        raise ValueError("n_features must be a positive integer")
    if guard not in ("worst", "fold", "class"):
        raise ValueError("guard must be worst, fold or class")
    plan = validate_scoring_plan(plan, context=context, y=y, purpose=BLEND_PURPOSE)
    if context.sample_weights:
        raise ValueError("The pair blend does not support sample weights")
    if np.ma.isMaskedArray(X):
        raise ValueError("Use NaN for missing observations")
    X = check_array(X, dtype=np.float64, ensure_all_finite="allow-nan")
    y = classification_labels(y)
    if y.shape != (len(X),):
        raise ValueError("Expected one target per row")
    classes = np.unique(y)
    folds = [(np.asarray(i), np.asarray(j)) for i, j in plan.index_pairs()]
    if not np.array_equal(
        np.sort(np.concatenate([j for _, j in folds])), np.arange(len(y))
    ):
        raise ValueError("Expected exactly one validation prediction per row")
    if any(not np.array_equal(np.unique(y[i]), classes) for i, _ in folds):
        raise ValueError("Each training fold must contain every class")
    a = np.empty((len(y), len(classes)))
    b = np.empty_like(a)
    fold_ids = np.empty(len(y), dtype=int)
    if guard == "fold" and any(len(valid) < 2 for _, valid in folds):
        raise ValueError("Each validation fold must contain at least two rows")
    for i, (train, valid) in enumerate(folds):
        fold_ids[valid] = i
        full, selected = _fit_views(X[train], y[train], seed, n_features)
        a[valid] = full.predict_proba(X[valid])
        b[valid] = selected.predict_proba(X[valid])
    ids = {"worst": None, "class": y, "fold": fold_ids}[guard]
    score = fit_blend_score(y, a, b, deletion_groups=ids)
    full, selected = _fit_views(X, y, seed, n_features)
    return FittedPairBlend(full, selected, guard, score, plan.fingerprint)
