import numpy as np
import pytest

from tabnetics.classification.calibrated_multiclass import (
    CALIBRATION_PURPOSE, fit_calibrated_multiclass_blend,
)
from tabnetics.pipeline.resampling import (
    FitResamplingContext, ResamplingContractError, ResamplingPolicy, materialize_scoring_plan, resolve_cv,
)


@pytest.fixture
def training():
    y = np.tile(["rare", "other", "third"], 12)
    X = np.random.default_rng(10).normal(size=(len(y), 20))
    context = FitResamplingContext(n_rows=len(y), groups=tuple(np.repeat(np.arange(12), 3)),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("groups",)))
    cv = resolve_cv(context, y, n_splits=3, seed=5, purpose=CALIBRATION_PURPOSE)
    return X, y, context, cv.index_pairs()


def bind(y, context, pairs):
    return materialize_scoring_plan(context, y=y, purpose=CALIBRATION_PURPOSE,
                                    index_pairs=pairs, expected_n_splits=len(pairs))


def test_fit_calibrates_fold_views_and_preserves_external_class_labels(training):
    X, y, context, pairs = training
    calls = []

    def views(train, valid):
        assert set(np.asarray(context.groups)[train]).isdisjoint(np.asarray(context.groups)[valid])
        calls.append((tuple(train), tuple(valid)))
        axes = np.argsort(X[train].var(axis=0))[-8:]
        center = X[train][:, axes].mean(axis=0)
        return X[train][:, axes] - center, X[valid][:, axes] - center

    plan = bind(y, context, pairs)
    model = fit_calibrated_multiclass_blend(X, y, context=context, calibration_plan=plan, fold_views=views, seed=5)
    probabilities = model.predict_proba(X[:6])
    assert calls == list(pairs)
    assert model.calibration_plan_fingerprint == plan.fingerprint
    assert len(model.members.estimators) == 2
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
    np.testing.assert_array_equal(model.predict(X[:6]), np.unique(y)[probabilities.argmax(axis=1)])


def test_duplicate_validation_rows_fail_before_building_views(training):
    X, y, context, pairs = training
    plan = bind(y, context, (pairs[0], pairs[0], pairs[2]))
    with pytest.raises(ValueError, match="exactly one validation prediction"):
        fit_calibrated_multiclass_blend(X, y, context=context, calibration_plan=plan,
                                       fold_views=lambda *_: pytest.fail("invalid plan reached fitting"), seed=5)


def test_reusing_plan_for_changed_labels_fails_before_building_views(training):
    X, y, context, pairs = training
    plan = bind(y, context, pairs)
    with pytest.raises(ResamplingContractError):
        fit_calibrated_multiclass_blend(X, np.roll(y, 1), context=context, calibration_plan=plan,
                                       fold_views=lambda *_: pytest.fail("changed labels reached fitting"), seed=5)
