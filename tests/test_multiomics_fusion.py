import numpy as np
import pytest

from tabnetics.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline
from tabnetics.pipeline.resampling import FitResamplingContext, ResamplingPolicy


def assays():
    rng = np.random.default_rng(9)
    y = np.tile(["a", "b"], 36)
    x = rng.normal(size=(len(y), 8))
    x[:, 0] += 2 * (y == "b")
    x[:, 5] -= y == "b"
    x[::7, :4] = np.nan
    x[1::8, 4:] = np.nan
    return x, y


def pipeline():
    return DistributionFeatureSelectionPipeline(DFFSConfig(
        multiomics_feature_blocks={"a": (0, 1, 2, 3), "b": (4, 5, 6, 7)}, random_seed=27,
    ))


def test_late_fusion_uses_only_observed_assays_and_inner_training_rows(monkeypatch):
    from tabnetics.pipeline.multiomics import MultiOmicsClassifier
    from tabnetics.pipeline.resampling import resolve_cv

    x, y = assays()
    context = FitResamplingContext(
        n_rows=len(y), groups=tuple(np.repeat(np.arange(12), 6)),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("groups",)),
    )
    fit_inputs = []
    orig = MultiOmicsClassifier._fit_views

    def trace(model, X, labels):
        fit_inputs.append(X.copy())
        return orig(model, X, labels)

    monkeypatch.setattr(MultiOmicsClassifier, "_fit_views", trace)
    model = pipeline().fit_multiomics(x, y, feature_budgets={"a": 2, "b": 1},
                                      transforms={"b": "rank"}, cv=3, resampling_context=context)
    assert len(model.selected_indices_["a"]) == 2
    assert len(model.selected_indices_["b"]) == 1
    assert np.isclose(model.weights_.sum(), 1)
    assert len(fit_inputs) == 4
    plan = resolve_cv(context, y, n_splits=3, seed=27, purpose="multiomics_fusion_oof", stratified=True)
    for fit, (train, valid) in zip(fit_inputs[1:], plan.index_pairs(), strict=True):
        train, valid = np.asarray(train), np.asarray(valid)
        assert not set(np.asarray(context.groups)[train]) & set(np.asarray(context.groups)[valid])
        np.testing.assert_equal(fit, x[train])
    rows = x[2:5].copy()
    rows[0, :4] = np.nan
    rows[1, 4:] = np.nan
    rows[2, :] = np.nan
    predicted = model.predict_proba(rows)
    np.testing.assert_allclose(predicted[0], model.views_["b"].predict_proba(rows[:1, 4:])[0])
    np.testing.assert_allclose(predicted[1], model.views_["a"].predict_proba(rows[1:2, :4])[0])
    np.testing.assert_allclose(predicted[2], model.prior_)
    np.testing.assert_allclose(predicted[0], model.predict_proba(rows[:1])[0])


def test_ipf_fits_selected_blocks_with_declared_penalties():
    x, y = assays()
    model = pipeline().fit_multiomics(x, y, feature_budgets={"a": 2, "b": 1},
                                      fusion="ipf", penalty_factors={"a": 0.5, "b": 2.0})
    assert model.model_.penalty_factors == [0.5, 2.0]
    assert all(i < 4 for i in model.selected_indices_["a"])
    assert all(i >= 4 for i in model.selected_indices_["b"])
    assert model.model_.n_features_in_ == 3
    np.testing.assert_allclose(model.predict_proba(x[:2]).sum(axis=1), 1)


def test_unrepresented_assay_is_omitted_and_budgets_require_named_blocks():
    x, y = assays()
    x[y == "b", 4:] = np.nan
    model = pipeline().fit_multiomics(x, y, feature_budgets={"a": 2, "b": 1}, cv=3)
    assert set(model.views_) == {"a"}
    patient = x[2:3].copy()
    patient[:, :4] = np.nan
    np.testing.assert_allclose(model.predict_proba(patient)[0], model.prior_)
    with pytest.raises(ValueError, match="budget for each"):
        pipeline().fit_multiomics(x, y, feature_budgets={"a": 2})


def test_assay_without_out_of_fold_evidence_receives_zero_weight():
    x, y = assays()
    x[6:, 4:] = np.nan
    context = FitResamplingContext(
        n_rows=len(y), groups=tuple(np.repeat(np.arange(12), 6)),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("groups",)),
    )
    model = pipeline().fit_multiomics(x, y, feature_budgets={"a": 2, "b": 2},
                                      cv=3, resampling_context=context)
    assert set(model.views_) == {"a", "b"}
    np.testing.assert_equal(model.weights_, [1, 0])
    assert len(model.oof_plan_fingerprint_) == 64
    patient = x[2:3].copy()
    patient[:, :4] = np.nan
    np.testing.assert_allclose(model.predict_proba(patient)[0], model.prior_)


def test_multiclass_probabilities_follow_fitted_classes_and_refit_clears_state():
    x, _ = assays()
    y = np.tile(["red", "green", "blue"], 24)
    model = pipeline().fit_multiomics(x, y, feature_budgets={"a": 2, "b": 2}, cv=3)
    np.testing.assert_equal(model.classes_, ["blue", "green", "red"])
    proba = model.predict_proba(x)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_equal(model.predict(x), model.classes_[proba.argmax(axis=1)])
    model.set_params(fusion="ipf").fit(x, y == "red")
    assert not hasattr(model, "weights_")
    assert not hasattr(model, "oof_plan_fingerprint_")
