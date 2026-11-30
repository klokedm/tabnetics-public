"""Supplied raw identity through train-only grouped upstream preparation."""

from dataclasses import replace
import pickle

import numpy as np
import pandas as pd
import pytest

from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory, FoldCandidateContractError
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, capture_raw_fold_config
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline, DFFSReproducibleModel
from tabnetics.pipeline.resampling import FitResamplingContext
from tabnetics.pipeline.bundle import create_safe_dffs_bundle, UnsupportedSafeBundleStateError


def config(**overrides):
    options = dict(random_seed=329, n_final_features=4, enabled_methods=("anova_f",),
        fs_correlation_mode="grouped", fs_oracle_fit_mode="fold_local",
        fs_inner_cv_splits=2, fs_inner_cv_repeats=1, use_robust_oracle=False,
        prefilter_top_k=7, max_dist_features=4, fs_correlation_threshold=0.9,
        model_candidates=("lr",), include_elastic_net_model=False,
        include_rf_model=False, include_knn_model=False, include_svm_linear_model=False,
        include_dlda_model=False, include_nb_model=False)
    options.update(overrides)
    return DFFSConfig(**options)


def data():
    rng = np.random.default_rng(329)
    y = np.tile(np.arange(5), 16)
    X = rng.normal(size=(80, 12)) + y[:, None] * np.linspace(-1, 1, 12)
    return pd.DataFrame(X, columns=tuple(f"measured-{i}" for i in range(12))), y


def provider(X, y, cfg=None, rows=None, context=None):
    cfg = config() if cfg is None else cfg
    return RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=329,
        context=context or FitResamplingContext.iid(len(y)), feature_names=tuple(X.columns),
        dataset_name="grouped").bind(np.arange(len(y)) if rows is None else rows)


def factory(prov, outer_ids=None, limit=256 * 1024 * 1024):
    ids = prov.scope.feature_names if outer_ids is None else outer_ids
    columns = [prov.scope.feature_names.index(name) for name in ids]
    selector = prov.new_selector()
    selector.correlation_protected_feature_ids = tuple(
        name for name in selector.correlation_protected_feature_ids if name in ids)
    return FoldCandidateFactory(selector, np.nan_to_num(prov.scope.X[prov.rows][:, columns]), prov.scope.y[prov.rows],
        prov.scope.config.n_final_features, feature_ids=ids, input_provider=prov, max_cache_bytes=limit)


@pytest.mark.parametrize("change", ["values", "labels", "metadata", "outer_protections"])
def test_grouped_heldout_and_outer_rank_changes_do_not_seed_training_fit(change):
    X, y = data()
    cfg = config(fs_correlation_protected_feature_ids=("measured-0", "measured-11"))
    train, valid = np.arange(60), np.arange(60, 80)
    first = factory(provider(X, y, cfg)).for_candidate("anova_f", train, valid)
    context = FitResamplingContext.iid(80)
    outer = None
    if change == "values":
        X.iloc[60:] += 999
    elif change == "labels":
        y[60:] = (y[60:] + 1) % 5
    elif change == "metadata":
        context = replace(context, row_ids=tuple(range(60)) + tuple(range(160, 180)))
    else:
        outer = tuple(X.columns[1:])
    second = factory(provider(X, y, cfg, context=context), outer).for_candidate("anova_f", train, valid)
    assert first.fit_fingerprint == second.fit_fingerprint
    np.testing.assert_array_equal(first.X_train, second.X_train)
    assert first.selected_feature_lineage == second.selected_feature_lineage


def test_grouped_empty_columns_and_protection_removals_keep_original_coordinates():
    X, y = data()
    X.iloc[:, 0] = np.nan
    X.iloc[:, 1] = 1.0
    cfg = config(use_rank_prefilter=False, fs_correlation_protected_feature_ids=("measured-0", "measured-1"))
    prov = provider(X, y, cfg)
    fitted = prov.fit(np.arange(60))
    assert fitted.replay.imputer.keep_empty_features
    assert fitted.protected_removed_by_rank == 0
    assert fitted.protected_removed_by_variance == 2
    assert "measured-0" not in fitted.feature_ids
    assert all(item.source_positions[0] >= 2 for item in fitted.axis)
    np.testing.assert_array_equal(fitted.train, fitted.replay.transform(X.iloc[:60]))
    with pytest.raises(FoldCandidateContractError, match="replay_feature_identity"):
        prov.transform(fitted, np.arange(60, 80), feature_ids=tuple(reversed(fitted.feature_ids)))
    model = factory(prov, limit=1)
    model.for_candidate("anova_f", np.arange(60), np.arange(60, 80))
    assert model.diagnostics()["cache_serialized_bytes"] == 0
    assert model.diagnostics()["upstream_protected_removals_across_fits"] == {"rank": 0, "variance": 2}


def test_grouped_canonical_rank_is_invariant_to_supplied_column_permutation():
    X, y = data()
    order = np.random.default_rng(9).permutation(X.shape[1])
    first = provider(X, y).fit(np.arange(60))
    second = provider(X.iloc[:, order], y).fit(np.arange(60))
    assert set(first.feature_ids) == set(second.feature_ids)
    for name in first.feature_ids:
        np.testing.assert_allclose(first.train[:, first.feature_ids.index(name)],
                                   second.train[:, second.feature_ids.index(name)], atol=1e-14)


def test_grouped_reordered_fs_rows_and_rank_protection_removal():
    X, y = data()
    rows = np.arange(79, -1, -2)
    train = np.arange(30)
    initial = provider(X, y, config(prefilter_top_k=2), rows=rows).fit(train)
    removed = next(name for name in X.columns if name not in initial.feature_ids)
    cfg = config(prefilter_top_k=2, fs_correlation_protected_feature_ids=(removed,))
    prov = provider(X, y, cfg, rows=rows)
    fitted = prov.fit(train)
    assert fitted.protected_removed_by_rank == 1
    assert fitted.protected_removed_by_variance == 0
    assert fitted.fit_sha256 == prov.scope.training_fingerprint(rows[train])
    np.testing.assert_array_equal(fitted.train, fitted.replay.transform(X.iloc[rows[train]]))


def test_grouped_scalar_before_fs_distribution_replays_with_supplied_ids():
    X, y = data()
    prov = provider(X, y, config(df_stage_position="before_fs", folding_method="none"))
    fitted = prov.fit(np.arange(60))
    assert fitted.replay.distribution_plan["n_input_features"] > 0
    np.testing.assert_array_equal(fitted.train, fitted.replay.transform(X.iloc[:60]))
    assert np.isfinite(prov.transform(fitted, np.arange(60, 80), feature_ids=fitted.feature_ids)).all()


@pytest.mark.parametrize("entry", ["training", "evaluation"])
def test_grouped_default_outer_suffix_and_trusted_replay(entry):
    X, y = data()
    X.iloc[:, 0] = np.nan
    owner = DistributionFeatureSelectionPipeline(config())
    if entry == "training":
        components = owner._fit_components(X, y)
        runtime = components.runtime_model
        snapshot = components.config_snapshot
        with pytest.raises(UnsupportedSafeBundleStateError):
            create_safe_dffs_bundle(components)
    else:
        result = owner.run_pre_split(X, y, X.iloc[:15] + 2, y[:15], capture_artifacts=True)
        runtime = DFFSReproducibleModel.from_json_dict(result.model_bundle, trusted_legacy_pickle=True)
        snapshot = result.config_snapshot
    assert runtime.folding_meta["folding_applied"]
    assert runtime.stage2_ratio_meta["stage2_ratio_features_applied"]
    assert snapshot["upstream_fold_contract"]["scope"] == "raw_grouped_upstream_selector_utility"
    assert snapshot["upstream_fold_contract"]["fs_row_count"] == 32
    assert snapshot["grouped_execution"]["whole_pipeline_nested"] is False
    restored = DFFSReproducibleModel.from_json_dict(runtime.to_json_dict(), trusted_legacy_pickle=True)
    ids = tuple(X.columns)
    np.testing.assert_array_equal(runtime.transform(X, feature_ids=ids), restored.transform(X, feature_ids=ids))
    np.testing.assert_array_equal(runtime.predict(X, feature_ids=ids), restored.predict(X, feature_ids=ids))
    assert b"RawNumericFitScope" not in pickle.dumps(runtime)
    assert owner._raw_fold_input_provider is None


def test_grouped_missing_substituted_duplicate_ids_and_optional_components_fail_closed():
    X, y = data()
    owner = DistributionFeatureSelectionPipeline(config())
    with pytest.raises(ValueError, match="requires_supplied"):
        owner._fit_components(X.to_numpy(), y)
    with pytest.raises(ValueError):
        owner._fit_components(X, y, feature_ids=("wrong",) + tuple(X.columns[1:]))
    with pytest.raises(ValueError):
        owner._fit_components(X.to_numpy(), y, feature_ids=("duplicate",) * X.shape[1])
    with pytest.raises(FoldCandidateContractError, match="pre_selector_folding"):
        capture_raw_fold_config(config(df_stage_position="before_fs"))
    prov = provider(X, y)
    selector = prov.new_selector()
    selector.variance_threshold += 1
    with pytest.raises(FoldCandidateContractError, match="outer_derived_selector_config"):
        FoldCandidateFactory(selector, X, y, 4, feature_ids=tuple(X.columns), input_provider=prov)


def test_grouped_pipeline_exception_restores_previous_provider(monkeypatch):
    X, y = data()
    owner = DistributionFeatureSelectionPipeline(config())
    previous = object()
    owner._raw_fold_input_provider = previous
    def fail(*args, **kwargs):
        assert owner._raw_fold_input_provider is not previous
        raise RuntimeError("selector failed")
    monkeypatch.setattr(owner, "_choose_selector_candidate", fail)
    with pytest.raises(RuntimeError, match="selector failed"):
        owner._fit_components(X, y)
    assert owner._raw_fold_input_provider is previous


def test_grouped_default_selector_methods_and_robust_oracle():
    X, y = data()
    cfg = config(enabled_methods=DFFSConfig().enabled_methods, use_robust_oracle=True,
                 prefilter_top_k=600, n_final_features=50, fs_inner_cv_splits=3)
    components = DistributionFeatureSelectionPipeline(cfg)._fit_components(X, y)
    selector = components.runtime_model.selector
    selector = getattr(selector, "base_selector", None) or selector
    assert selector.mnpo_diagnostics_["fold_candidate_factory"]["library_fits"] > 0
    assert selector.mnpo_diagnostics_["fold_candidate_factory"]["scope"] == "raw_grouped_upstream_selector_utility"
