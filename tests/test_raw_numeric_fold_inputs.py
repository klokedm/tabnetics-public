"""Raw upstream leakage and replay witnesses; no portfolio promotion evidence."""

from dataclasses import replace
import pickle

import numpy as np
import pytest

from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory, FoldCandidateContractError
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, capture_raw_fold_config, raw_fold_provider_scope
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline, DFFSReproducibleModel
from tabnetics.pipeline.resampling import FitResamplingContext, SplitAssignment


def config(**overrides):
    options = dict(random_seed=327, n_final_features=4, enabled_methods=("anova_f",),
        fs_oracle_fit_mode="fold_local", fs_diversity_oracle_mode="categorical",
        fs_inner_cv_splits=2, fs_inner_cv_repeats=1, use_robust_oracle=False,
        prefilter_top_k=7, max_dist_features=4, fs_correlation_threshold=1.0,
        model_candidates=("lr",), include_elastic_net_model=False,
        include_rf_model=False, include_knn_model=False, include_svm_linear_model=False,
        include_dlda_model=False, include_nb_model=False)
    options.update(overrides)
    return DFFSConfig(**options)


def data():
    rng = np.random.default_rng(327)
    y = np.tile(np.arange(5), 16)
    X = rng.normal(size=(80, 12)) + y[:, None] * np.linspace(-1, 1, 12)
    return X, y


def provider(X, y, cfg=None, rows=None, context=None):
    cfg = config() if cfg is None else cfg
    scope = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=327,
        context=context or FitResamplingContext.iid(len(y)),
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="dataset")
    return scope.bind(np.arange(len(y)) if rows is None else rows)


def factory(prov, limit=256 * 1024 * 1024):
    return FoldCandidateFactory(prov.new_selector(), prov.scope.X[prov.rows],
        prov.scope.y[prov.rows], prov.scope.config.n_final_features,
        input_provider=prov, max_cache_bytes=limit)


@pytest.mark.parametrize("change", ["values", "labels", "metadata"])
@pytest.mark.parametrize("position", ["after_fs", "before_fs"])
def test_heldout_changes_leave_upstream_training_state_and_seed_unchanged(change, position):
    X, y = data()
    train, validation = np.arange(60), np.arange(60, 80)
    cfg = config(df_stage_position=position, apply_cdf_transform=False)
    context = FitResamplingContext.iid(len(y))
    first_provider = provider(X, y, cfg, context=context)
    first = factory(first_provider).for_candidate("anova_f", train, validation)
    if change == "values":
        X[validation] = X[validation] * 100 + 999
    elif change == "labels":
        y[validation] = (y[validation] + 1) % 5
    else:
        ids = list(context.row_ids)
        ids[60:] = list(range(160, 180))
        context = replace(context, row_ids=tuple(ids))
    second_provider = provider(X, y, cfg, context=context)
    second = factory(second_provider).for_candidate("anova_f", train, validation)
    assert first.fit_fingerprint == second.fit_fingerprint
    assert first.selected_feature_lineage == second.selected_feature_lineage
    np.testing.assert_array_equal(first.X_train, second.X_train)
    assert first_provider.identity_sha256 != second_provider.identity_sha256


def test_reused_native_vine_uses_only_the_raw_fold_training_rows(monkeypatch):
    from tabnetics.feature_selection import copula

    native = copula.Vinecop
    if native is None:
        pytest.skip("pyvinecopulib is required for the native vine leakage sentinel")
    seen = []

    class RecordingVine:
        @staticmethod
        def from_data(values, **kwargs):
            seen.append(values.copy())
            return native.from_data(values, **kwargs)

    monkeypatch.setattr(copula, "Vinecop", RecordingVine)
    X, y = data()
    train, validation = np.arange(60), np.arange(60, 80)
    cfg = config(enabled_methods=("copula_knockoff",), fs_copula_reuse_fitted_vine=True,
                 fs_copula_knockoff_draws=2, fs_copula_derandomize_runs=2, fs_copula_vine_num_threads=1)
    first = factory(provider(X, y, cfg))._library(train, validation)
    X[validation] = X[validation] * 100 + 999
    y[validation] = (y[validation] + 1) % 5
    second = factory(provider(X, y, cfg))._library(train, validation)

    assert len(seen) == 2
    assert seen[0].shape[0] == len(train)
    np.testing.assert_array_equal(seen[0], seen[1])
    assert first[3].fit_sha256 == second[3].fit_sha256
    before = first[0].method_results["copula_knockoff"][0]
    after = second[0].method_results["copula_knockoff"][0]
    assert before["copula_completed_outer_runs"] == after["copula_completed_outer_runs"] == 2
    assert before["copula_run_diagnostics"] == after["copula_run_diagnostics"]
    np.testing.assert_array_equal(before["selected_indices"], after["selected_indices"])
    np.testing.assert_array_equal(before["copula_derandomized_e_values"], after["copula_derandomized_e_values"])


def test_preallocated_hsic_design_excludes_raw_heldout_inputs(monkeypatch):
    from tabnetics.feature_selection.methods import hsic

    seen = []

    class RecordingLasso(hsic.Lasso):
        def fit(self, X, y, *args, **kwargs):
            assert not self.copy_X and X.flags.f_contiguous
            seen.append((X.copy(), y.copy()))
            return super().fit(X, y, *args, **kwargs)

    monkeypatch.setattr(hsic, "Lasso", RecordingLasso)
    X, y = data()
    train, validation = np.arange(60), np.arange(60, 80)
    cfg = config(enabled_methods=("hsic_lasso",), fs_hsic_lasso_preallocate_design=True)
    first = factory(provider(X, y, cfg))._library(train, validation)
    X[validation] = X[validation] * 100 + 999
    y[validation] = (y[validation] + 1) % 5
    second = factory(provider(X, y, cfg))._library(train, validation)

    assert len(seen) == 2
    assert seen[0][0].shape[0] == len(train) ** 2
    np.testing.assert_equal(seen[0], seen[1])
    assert first[3].fit_sha256 == second[3].fit_sha256
    np.testing.assert_equal(first[0].method_results["hsic_lasso"], second[0].method_results["hsic_lasso"])


@pytest.mark.parametrize("method", ["none", "pls_da", "rff", "tensor_sketch"])
def test_before_fs_df_folding_fit_replay_and_component_lineage(method):
    X, y = data()
    cfg = config(df_stage_position="before_fs", folding_method=method, folding_n_components=8,
                 cdf_reliability_gate=False)
    prov = provider(X, y, cfg)
    fitted = prov.fit(np.arange(60))
    assert any(plan["applied"] for plan in fitted.replay.distribution_plan["feature_plans"])
    np.testing.assert_array_equal(fitted.train, fitted.replay.transform(X[:60]))
    heldout = prov.transform(fitted, np.arange(60, 80))
    assert heldout.shape[1] == fitted.train.shape[1]
    if method != "none":
        assert all(item.kind == method + "_component" for item in fitted.axis)
        expected_parents = tuple(fitted.replay.prefilter_indices)
        assert all(item.source_positions == expected_parents for item in fitted.axis)
        result = factory(prov).for_candidate("anova_f", np.arange(60), np.arange(60, 80))
        assert result.selected_original_indices.size == 0
        assert result.feature_space == "generated_upstream_components"
        assert result.X_train.shape[1] > 0 and result.selected_feature_lineage


def test_imputer_mapping_tracks_different_missing_columns_and_raw_heldout_values():
    X, y = data()
    X[:40, 0] = np.nan
    X[40:, 1] = np.nan
    prov = provider(X, y, config(use_rank_prefilter=False, prefilter_variance_floor_enabled=False))
    first, second = prov.fit(np.arange(40)), prov.fit(np.arange(40, 80))
    assert first.axis[0].source_positions == (1,)
    assert second.axis[0].source_positions == (0,)
    assert not any(item.source_positions == (0,) for item in first.axis)
    assert not any(item.source_positions == (1,) for item in second.axis)
    replayed = prov.transform(first, np.arange(40, 80))
    assert replayed.shape == (40, 11) and np.isfinite(replayed).all()


def test_row_mapping_snapshot_and_bounded_cache():
    X, y = data()
    rows = np.arange(79, -1, -2)
    context = FitResamplingContext.iid(80, row_ids=tuple(range(1000, 1080)))
    cfg = config()
    prov = provider(X, y, cfg, rows, context)
    model = factory(prov)
    train, val = np.arange(30), np.arange(30, 40)
    first = model.for_candidate("anova_f", train, val)
    np.testing.assert_array_equal(first.y_train, y[rows[train]])
    cfg.prefilter_top_k = 1
    X[:] = -999
    y[:] = -1
    second = model.for_candidate("anova_f", train, val)
    np.testing.assert_array_equal(first.X_train, second.X_train)
    assert model.diagnostics()["cache_hits"] == 1
    assert model.diagnostics()["cache_serialized_bytes"] <= model.diagnostics()["cache_limit_bytes"]
    assert model.diagnostics()["upstream"]["raw_snapshot_serialized_bytes_outside_cache"] > 0
    tiny = factory(prov, limit=1)
    for _ in range(2):
        tiny.for_candidate("anova_f", train, val)
    assert tiny.diagnostics()["uncached_oversize_fits"] == 2
    assert tiny.diagnostics()["cache_serialized_bytes"] == 0


def test_provider_scope_restores_previous_value_even_on_error():
    owner = DistributionFeatureSelectionPipeline(config())
    previous = object()
    owner._raw_fold_input_provider = previous
    with pytest.raises(RuntimeError):
        with raw_fold_provider_scope(owner, object()):
            raise RuntimeError("witness")
    assert owner._raw_fold_input_provider is previous


@pytest.mark.parametrize("option", [dict(batch_correction="center_scale"),
    dict(enable_ratio_features=True), dict(enable_face_domain_projection=True),
    dict(enable_maqc_pairing=True), dict(regime_gating_enabled=True)])
def test_unsupported_upstream_compositions_fail_closed(option):
    with pytest.raises(FoldCandidateContractError, match="unsupported_composition"):
        capture_raw_fold_config(config(**option))


@pytest.mark.parametrize("position", ["after_fs", "before_fs"])
def test_default_active_outer_fit_has_separate_state_and_trusted_replay(position):
    X, y = data()
    X[:, 0] = np.nan
    cfg = config(df_stage_position=position)
    owner = DistributionFeatureSelectionPipeline(cfg)
    components = owner._fit_components(X, y)
    runtime = components.runtime_model
    selector = getattr(runtime.selector, "base_selector", None) or runtime.selector
    diagnostics = selector.mnpo_diagnostics_["fold_candidate_factory"]
    assert diagnostics["scope"] == "raw_numeric_upstream_selector_utility"
    assert diagnostics["upstream"]["fs_row_count"] == 32
    assert runtime.folding_meta["folding_applied"]
    assert runtime.stage2_ratio_meta["stage2_ratio_features_applied"]
    assert getattr(owner, "_raw_fold_input_provider", None) is None
    assert not hasattr(selector, "_fold_input_provider")
    assert b"RawNumericFitScope" not in pickle.dumps(runtime)
    assert b"RawNumericFoldInputProvider" not in pickle.dumps(runtime)
    assert 0 not in components.selected_model_input_indices
    assert all(0 not in item["source_positions"] for item in components.config_snapshot["upstream_outer_selected_lineage"])
    restored = DFFSReproducibleModel.from_json_dict(runtime.to_json_dict(), trusted_legacy_pickle=True)
    np.testing.assert_array_equal(restored.transform(X), runtime.transform(X))
    np.testing.assert_array_equal(restored.predict(X), runtime.predict(X))


def test_pipeline_restores_provider_after_selector_failure(monkeypatch):
    X, y = data()
    owner = DistributionFeatureSelectionPipeline(config())
    previous = object()
    owner._raw_fold_input_provider = previous

    def fail(*args, **kwargs):
        assert owner._raw_fold_input_provider is not previous
        raise RuntimeError("injected selector failure")

    monkeypatch.setattr(owner, "_choose_selector_candidate", fail)
    with pytest.raises(RuntimeError, match="injected selector failure"):
        owner._fit_components(X, y)
    assert owner._raw_fold_input_provider is previous


def test_supervised_rank_and_pls_are_refitted_from_training_labels():
    rng = np.random.default_rng(30)
    y = np.tile([0, 1], 40)
    alternate = np.tile([0, 0, 1, 1], 20)
    X = np.column_stack([y, alternate]).astype(float) + rng.normal(0, 0.01, (80, 2))
    first = provider(X, y, config(prefilter_top_k=1)).fit(np.arange(60))
    second = provider(X, alternate, config(prefilter_top_k=1)).fit(np.arange(60))
    assert first.axis[0].source_positions == (0,)
    assert second.axis[0].source_positions == (1,)
    X, y = data()
    shuffled = y.copy()
    shuffled[:60] = rng.permutation(shuffled[:60])
    cfg = config(df_stage_position="before_fs", apply_cdf_transform=False, use_rank_prefilter=False)
    first = provider(X, y, cfg).fit(np.arange(60))
    second = provider(X, shuffled, cfg).fit(np.arange(60))
    assert first.replay.folding_meta["folding_applied"]
    assert not np.allclose(first.train, second.train)


@pytest.mark.parametrize("mode", ["gmm", "rank_transform"])
def test_before_fs_distribution_fallback_replays_training_state(monkeypatch, mode):
    from tabnetics.pipeline.pipeline import DistributionFitter
    original = DistributionFitter.audit_data

    def multimodal(self, values):
        return replace(original(self, values), is_multimodal=True)

    monkeypatch.setattr(DistributionFitter, "audit_data", multimodal)
    X, y = data()
    cfg = config(df_stage_position="before_fs", folding_method="none",
                 multimodal_fallback=mode, cdf_reliability_gate=False)
    prov = provider(X, y, cfg)
    fitted = prov.fit(np.arange(60))
    plans = fitted.replay.distribution_plan["feature_plans"]
    assert any(plan["family"] == "multimodal_fallback_" + mode for plan in plans)
    np.testing.assert_array_equal(fitted.train, fitted.replay.transform(X[:60]))
    assert np.isfinite(prov.transform(fitted, np.arange(60, 80))).all()


def test_raw_nested_row_mapping_and_alignment_errors():
    X, y = data()
    rows = np.arange(79, -1, -2)
    prov = provider(X, y, rows=rows)
    observed = []

    def nested(**request):
        observed.append(rows[request["source_row_indices"]])
        return []

    nested.supports_source_row_indices = True
    model = FoldCandidateFactory(prov.new_selector(), X[rows], y[rows], 4,
        input_provider=prov, resampling_plan_provider=nested)
    bound = model._fold_provider(np.asarray([9, 3, 6, 1]))
    bound(y=y[rows[[6, 9]]], source_row_indices=np.asarray([2, 0]))
    np.testing.assert_array_equal(observed[0], rows[[6, 9]])
    with pytest.raises(FoldCandidateContractError, match="alignment"):
        FoldCandidateFactory(prov.new_selector(), X[rows], y[rows][::-1], 4, input_provider=prov)
    changed_selector = prov.new_selector()
    changed_selector.variance_threshold += 1
    with pytest.raises(FoldCandidateContractError, match="outer_derived_selector_config"):
        FoldCandidateFactory(changed_selector, X[rows], y[rows], 4, input_provider=prov)


def test_source_runtime_config_and_row_order_bind_training_fingerprints(monkeypatch):
    from tabnetics.pipeline import fold_inputs
    X, y = data()
    train = np.arange(60)
    original = provider(X, y)
    expected = original.scope.training_fingerprint(train)
    changed_config = provider(X, y, config(prefilter_top_k=3))
    assert changed_config.scope.training_fingerprint(train) != expected
    assert original.scope.training_fingerprint(train[::-1]) != expected
    original_identity = fold_inputs._implementation_identity()
    for changed in (("changed-source", original_identity[1]), (original_identity[0], "changed-runtime")):
        monkeypatch.setattr(fold_inputs, "_implementation_identity", lambda: changed)
        assert provider(X, y).scope.training_fingerprint(train) != expected


def test_default_selector_methods_and_outer_evaluation_replay():
    X, y = data()
    cfg = config(enabled_methods=DFFSConfig().enabled_methods, prefilter_top_k=600,
                 n_final_features=50, fs_inner_cv_splits=3, use_robust_oracle=True)
    owner = DistributionFeatureSelectionPipeline(cfg)
    result = owner.run_pre_split(X, y, X[:15] + 2, y[:15], capture_artifacts=True)
    assert result.config_snapshot["upstream_fold_contract"]["fs_row_count"] == 32
    restored = DFFSReproducibleModel.from_json_dict(result.model_bundle, trusted_legacy_pickle=True)
    predictions = restored.predict(X[:15] + 2)
    assert owner._safe_balanced_accuracy(y[:15], predictions) == result.balanced_accuracy
    assert getattr(owner, "_raw_fold_input_provider", None) is None


def test_training_fingerprint_isolates_temporal_metadata_and_supplied_splits():
    X, y = data()
    train = np.arange(60)
    inside = SplitAssignment("inner", "inside", tuple(range(40)), tuple(range(40, 60)))
    outside = SplitAssignment("inner", "outside", tuple(range(60)), tuple(range(60, 80)))
    context = replace(FitResamplingContext.iid(80), timestamps=tuple(range(80)),
                      supplied_splits=(inside, outside))

    def fingerprint(ctx):
        return provider(X, y, context=ctx).scope.training_fingerprint(train)

    expected = fingerprint(context)
    assert fingerprint(replace(context, timestamps=tuple(range(60)) + tuple(range(160, 180)))) == expected
    assert fingerprint(replace(context, timestamps=(-1,) + tuple(range(1, 80)))) != expected
    assert fingerprint(replace(context, policy=replace(context.policy, temporal_gap=1))) != expected
    assert fingerprint(replace(context, supplied_splits=(replace(inside, split_id="changed"), outside))) != expected
    assert fingerprint(replace(context, supplied_splits=(inside, replace(outside, split_id="changed")))) == expected
    assert fingerprint(replace(context, supplied_splits=(replace(inside, parent_context_fingerprint="heldout"), outside))) == expected


@pytest.mark.parametrize("mode", ["robust", "quantile"])
def test_alternative_base_scalers_replay_fold_training_state(mode):
    X, y = data()
    fitted = provider(X, y, config(scaler_mode=mode)).fit(np.arange(60))
    np.testing.assert_array_equal(fitted.train, fitted.replay.transform(X[:60]))
