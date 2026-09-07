"""Train-only selector witnesses, not portfolio promotion evidence."""

import numpy as np
import pytest
from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.config import FeatureSelectorConfig, MNPOConfig
from tabnetics.feature_selection.fold_candidates import (
    FoldCandidateContractError,
    FoldCandidateFactory,
)
from tabnetics.feature_selection.mnpo.portfolio import (
    evaluate_candidate_library,
    runtime_race_candidates,
)


def selector(**overrides):
    config = {'enabled_methods': ['anova_f'], 'n_bootstrap_iterations': 1,
              'correlation_threshold': 1.0, 'variance_threshold': 0.0,
              'inner_cv_splits': 3, 'inner_cv_repeats': 1, 'mirror_descent_steps': 10,
              'use_robust_oracle': False, 'diversity_oracle_mode': 'categorical'}
    config.update(overrides)
    return FeatureSelector(**config)


def data():
    rng = np.random.default_rng(24)
    return rng.normal(size=(60, 30)), np.tile([0, 1], 30)


@pytest.mark.parametrize('change', ['labels', 'values'])
def test_validation_perturbation_cannot_change_training_library(change):
    X, y = data()
    train, validation = np.arange(40), np.arange(40, 60)
    original = FoldCandidateFactory(selector(), X, y, 3)
    first = original.for_candidate('anova_f', train, validation)
    changed_X, changed_y = X.copy(), y.copy()
    if change == 'labels':
        changed_y[validation] = 1 - changed_y[validation]
    else:
        changed_X[validation] = 1000 + 500 * changed_X[validation]
    modified = FoldCandidateFactory(selector(), changed_X, changed_y, 3)
    second = modified.for_candidate('anova_f', train, validation)
    np.testing.assert_array_equal(first.selected_original_indices, second.selected_original_indices)
    np.testing.assert_array_equal(first.X_train, second.X_train)
    assert first.fit_fingerprint == second.fit_fingerprint
    assert original.diagnostics()['input_sha256'] != modified.diagnostics()['input_sha256']
    if change == 'values':
        assert not np.allclose(first.X_validation, second.X_validation)
    else:
        assert not np.array_equal(first.y_validation, second.y_validation)


def test_factory_snapshots_inputs_configuration_and_fitted_parent_is_not_cloned():
    X, y = data()
    parent = selector()
    parent._score_cache = object()
    parent.scaler_ = object()
    factory = FoldCandidateFactory(parent, X, y, 3)
    parent.enabled_methods.clear()
    X[:] = 999
    y[:] = 0
    result = factory.for_candidate('anova_f', np.arange(40), np.arange(40, 60))
    assert result is not None and np.unique(result.y_train).size == 2
    np.testing.assert_allclose(result.X_train.mean(axis=0), 0, atol=1e-12)


def test_cache_binds_row_order_and_reuses_consensus_library():
    X, y = data()
    factory = FoldCandidateFactory(selector(), X, y, 3)
    train, validation = np.arange(40), np.arange(40, 60)
    first = factory.for_candidate('anova_f', train, validation)
    assert factory.for_candidate('legacy_consensus', train, validation) is not None
    assert factory.diagnostics()['library_fits'] == 1
    assert factory.diagnostics()['cache_hits'] == 1
    second = factory.for_candidate('anova_f', train[::-1], validation)
    assert factory.diagnostics()['library_fits'] == 2
    assert first.fit_fingerprint != second.fit_fingerprint
    assert factory.for_candidate('absent', train, validation) is None


def test_oversized_cache_entry_refits_without_retaining_it():
    X, y = data()
    factory = FoldCandidateFactory(selector(), X, y, 3, max_cache_bytes=1)
    for _ in range(2):
        assert factory.for_candidate('anova_f', np.arange(40), np.arange(40, 60)) is not None
    diagnostics = factory.diagnostics()
    assert diagnostics['library_fits'] == diagnostics['uncached_oversize_fits'] == 2
    assert diagnostics['cache_serialized_bytes'] == 0


@pytest.mark.parametrize('kwargs,match', [
    ({'diakrino_prior_sidecar_path': '/not/read'}, 'static_sidecar'),
    ({'enabled_methods': ['diakrino_prior']}, 'static_sidecar'),
    ({'wrapper_refine_enabled': True}, 'wrapper_unsupported'),
])
def test_unsupported_fitted_paths_reject_before_running(kwargs, match):
    X, y = data()
    with pytest.raises(FoldCandidateContractError, match=match):
        FoldCandidateFactory(selector(**kwargs), X, y, 3)


def test_provider_requires_explicit_row_subset_capability_and_composes_indices():
    X, y = data()
    with pytest.raises(FoldCandidateContractError, match='cannot_subset_rows'):
        FoldCandidateFactory(selector(), X, y, 3, resampling_plan_provider=lambda **kw: [])
    observed = []
    def provider(**request):
        observed.append(request['source_row_indices'])
        return []
    provider.supports_source_row_indices = True
    factory = FoldCandidateFactory(selector(), X, y, 3, resampling_plan_provider=provider)
    bound = factory._fold_provider(np.array([9, 3, 6, 1]))
    bound(y=y[[6, 9]], source_row_indices=np.array([2, 0]))
    np.testing.assert_array_equal(observed[0], [6, 9])
    with pytest.raises(FoldCandidateContractError, match='identity_mismatch'):
        bound(y=y[:2])


@pytest.mark.parametrize('train,validation', [([0, 1], [1, 2]), ([0, 0], [2, 3]),
                                           ([0.0, 1.0], [2, 3]), ([0, 99], [2, 3])])
def test_invalid_split_identity_rejects(train, validation):
    X, y = data()
    factory = FoldCandidateFactory(selector(), X, y, 3)
    with pytest.raises(FoldCandidateContractError):
        factory.for_candidate('anova_f', train, validation)


def _missing_fixture():
    X, y = data()
    factory = FoldCandidateFactory(selector(), X, y, 3)
    real = factory.for_candidate
    def missing(name, train, validation):
        if name == 'disappears' and validation[0] >= 20:
            return None
        return real('anova_f', train, validation)
    factory.for_candidate = missing
    candidates = {name: {'selected_indices': np.array([0]), 'score_vector': np.ones(X.shape[1])}
                  for name in ['disappears', 'complete']}
    splits = [(np.arange(20, 60), np.arange(20)), (np.arange(40), np.arange(40, 60))]
    return X, y, factory, candidates, splits


def test_missing_hard_fold_cannot_improve_candidate_mean_or_break_signal_alignment():
    X, y, factory, candidates, splits = _missing_fixture()
    evaluation = evaluate_candidate_library(
        X, y, candidates, get_inner_cv_splits_fn=lambda X, y: splits,
        fit_and_score_fold_fn=lambda Xt, yt, Xv, yv, **kw: (0.8, np.full((len(yv), 2), 0.5)),
        augment_training_data_fn=None, use_robust_oracle=False,
        complexity_use_runtime_penalty=False, prediction_classes=np.array([0, 1]),
        fold_candidate_factory=factory,
    )
    missing, complete = evaluation['disappears'], evaluation['complete']
    assert np.isnan(missing['performance_mean'])
    assert missing['expected_folds'] == 2 and missing['usable_folds'] == 1
    assert not missing['complete_fold_eligible'] and complete['complete_fold_eligible']
    assert np.isnan(missing['prediction_signal'][20:]).all()
    np.testing.assert_array_equal(missing['prediction_row_ids'], complete['prediction_row_ids'])


def test_racing_discards_incomplete_candidates_even_below_minimum_keep():
    X, y, factory, candidates, splits = _missing_fixture()
    kept, meta = runtime_race_candidates(
        X, y, candidates, get_inner_cv_splits_fn=lambda X, y: splits,
        fit_and_score_fold_fn=lambda *args: (0.8, np.zeros(20)),
        runtime_racing_enabled=True, runtime_racing_mode='single_stage',
        runtime_racing_proxy_splits=2, runtime_racing_keep_fraction=1,
        runtime_racing_min_candidates=1, runtime_racing_runtime_weight=0,
        runtime_racing_stages=2, runtime_racing_confidence_bound='none', runtime_racing_delta=0.1,
        fold_candidate_factory=factory,
    )
    assert set(kept) == {'complete'}
    assert meta['runtime_racing_proxy_scores']['disappears']['proxy_missing_folds'] == 1


def test_actual_selector_uses_factory_and_config_round_trips():
    config = FeatureSelectorConfig(mnpo=MNPOConfig(oracle_fit_mode='fold_local'))
    assert FeatureSelector.from_config(config).oracle_fit_mode == 'fold_local'
    X, y = data()
    instance = selector(oracle_fit_mode='fold_local')
    selected, result = instance.fit_transform(X, y, 3)
    assert result.config['oracle_fit_mode'] == 'fold_local'
    np.testing.assert_array_equal(selected, X[:, result.selected_feature_indices])
    assert instance.mnpo_diagnostics_['fold_candidate_factory']['library_fits'] == 3
    assert all(item['complete_fold_eligible'] for item in
               instance.mnpo_diagnostics_['fold_candidate_coverage'].values())


@pytest.mark.parametrize('performance_mode', ['single', 'multi_model_oracles'])
@pytest.mark.parametrize('racing', [False, True])
def test_actual_multimodel_failed_fit_rejects_not_finite_zero(monkeypatch, performance_mode, racing):
    from tabnetics.feature_selection import cv
    class FailedModel:
        def fit(self, X, y):
            raise RuntimeError('deliberate_failed_model')
    monkeypatch.setattr(cv, '_get_eval_model', lambda *args: FailedModel())
    X, y = data()
    instance = selector(oracle_fit_mode='fold_local', eval_models_enabled=True,
                        performance_oracle_mode=performance_mode,
                        runtime_racing_enabled=racing, runtime_racing_min_candidates=1)
    # The compatibility zero-substitution default is intentionally still False.
    assert instance.eval_failure_strict_mode is False
    with pytest.raises(FoldCandidateContractError, match='no_complete_candidates'):
        instance.fit_transform(X, y, 3)


def test_robust_failure_metadata_cannot_reuse_successful_unaugmented_score():
    X, y, factory, candidates, splits = _missing_fixture()
    def scorer(Xt, yt, Xv, yv, **kwargs):
        failed = float(np.max(np.abs(Xt)) > 50)
        return 0.8, np.zeros(len(yv)), {'lr_l2': 0.8, '_evaluation_failures_total': failed}
    evaluation = evaluate_candidate_library(
        X, y, {'complete': candidates['complete']},
        get_inner_cv_splits_fn=lambda X, y: splits, fit_and_score_fold_fn=scorer,
        augment_training_data_fn=lambda X, y: (X + 100, y), use_robust_oracle=True,
        complexity_use_runtime_penalty=False, fold_candidate_factory=factory,
    )
    assert not evaluation['complete']['complete_fold_eligible']
    assert np.isnan(evaluation['complete']['robustness'])


def test_partial_supplied_child_plan_rejects_instead_of_dropping_denominator():
    X, y = data()
    def provider(**request):
        return [(np.array([0, 1]), np.array([2, 3]))]
    provider.supports_source_row_indices = True
    factory = FoldCandidateFactory(selector(), X, y, 3, resampling_plan_provider=provider)
    with pytest.raises(FoldCandidateContractError, match='expected=2:actual=1'):
        factory._fold_provider(np.arange(40))(y=y[:40], n_splits=2, n_repeats=1)


def test_missing_conformal_fold_cannot_improve_efficiency_denominator():
    X, y = data()
    factory = FoldCandidateFactory(selector(use_conformal_efficiency=True), X, y, 3)
    splits = [(np.setdiff1d(np.arange(60), val), val)
              for val in np.array_split(np.arange(60), 4)]
    calls = []
    def scorer(Xt, yt, Xv, yv):
        calls.append(1)
        available = len(calls) < 4
        return 0.8, np.zeros(len(yv)), {
            'conformal_efficiency_method': 'split',
            'conformal_efficiency_applied': available,
            'conformal_singleton_rate': 0.9 if available else float('nan'),
            'conformal_coverage': 0.95 if available else float('nan'),
        }
    evaluation = evaluate_candidate_library(
        X, y, {'anova_f': {'selected_indices': np.array([0]), 'score_vector': np.ones(30)}},
        get_inner_cv_splits_fn=lambda X, y: splits, fit_and_score_fold_fn=scorer,
        augment_training_data_fn=None, use_robust_oracle=False,
        complexity_use_runtime_penalty=False, fold_candidate_factory=factory,
    )['anova_f']
    assert evaluation['usable_folds'] == 4
    assert evaluation['conformal_singleton_rates'].size == 3
    assert not evaluation['complete_fold_eligible']
    assert np.isnan(evaluation['performance_mean'])
