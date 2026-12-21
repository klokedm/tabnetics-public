"""Real public grouped pipeline and trusted serving identity coverage."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tabnetics.feature_selection import FeatureSelectorConfig
from tabnetics.feature_selection.registry import METHOD_REGISTRY
from tabnetics.pipeline.grouped_identity import (
    GroupedIdentity,
    validate_grouped_runtime,
)
from tabnetics.pipeline.pipeline import (
    DFFSConfig,
    DFFSReproducibleModel,
    DistributionFeatureSelectionPipeline,
)


def grouped_data():
    rng = np.random.default_rng(17)
    y = np.tile([0, 1], 40)
    X = rng.normal(size=(80, 9))
    X[:, 0] = 1
    X[:, 1] += y * 3
    X[:, 2] = X[:, 1] + rng.normal(scale=0.02, size=80)
    X[:, 3] = X[:, 1] + rng.normal(scale=0.03, size=80)
    return pd.DataFrame(
        X,
        columns=[
            "constant",
            "signal",
            "copy_a",
            "copy_b",
            "age",
            "mass",
            "height",
            "temp",
            "count",
        ],
    ), y


def grouped_config(**kwargs):
    options = {
        "random_seed": 17,
        "fs_fraction": 1.0,
        "n_final_features": 4,
        "enabled_methods": ("anova_f",),
        "selection_strategy": "legacy_voting",
        "fs_correlation_mode": "grouped",
        "use_rank_prefilter": False,
        "apply_cdf_transform": False,
        "folding_method": "none",
        "stage2_ratio_augmentation_enabled": False,
        "model_candidates": ("lr",),
        "include_elastic_net_model": False,
        "include_rf_model": False,
        "include_knn_model": False,
        "include_svm_linear_model": False,
        "include_dlda_model": False,
        "include_nb_model": False,
        "fs_max_selected_features_cap": 2,
    }
    options.update(kwargs)
    return DFFSConfig(**options)


def test_grouped_boundary_preserves_all_requested_lanes():
    X, _ = grouped_data()
    config = grouped_config(enabled_methods=tuple(METHOD_REGISTRY))
    pipeline = DistributionFeatureSelectionPipeline(config)
    frame, ids = pipeline._grouped_boundary(X)
    pd.testing.assert_frame_equal(frame, X)
    assert ids == tuple(X.columns)
    assert config.enabled_methods == tuple(METHOD_REGISTRY)
    assert "pathway_group_sparse_lasso" in config.enabled_methods


def test_legacy_boundary_and_default_mode_are_unchanged():
    assert DFFSConfig().fs_correlation_mode == "legacy"
    X, _ = grouped_data()
    config = grouped_config(
        fs_correlation_mode="legacy",
        enabled_methods=tuple(METHOD_REGISTRY),
    )
    checked, ids = DistributionFeatureSelectionPipeline(config)._grouped_boundary(X)
    assert checked is X and ids is None


def test_real_fit_components_variance_cap_and_outer_schema_replay():
    X, y = grouped_data()
    components = DistributionFeatureSelectionPipeline(
        grouped_config(fs_correlation_protected_feature_ids=("constant", "signal"))
    )._fit_components(X, y)
    record = validate_grouped_runtime(
        components.runtime_model,
        components.source_schema,
        components.model_input_schema,
    )
    assert record.protected_removed_by_variance == 1
    assert len(record.variance_keep_indices) == X.shape[1] - 1
    assert len(record.selected_indices) == 2
    runtime = components.runtime_model
    scaled = runtime.scaler_base.transform(runtime.imputer.transform(X.to_numpy()))
    final_indices = [
        record.prefilter_indices[record.variance_keep_indices[i]]
        for i in record.selected_indices
    ]
    np.testing.assert_allclose(components.transform(X), scaled[:, final_indices])
    np.testing.assert_allclose(
        components.transform(X.iloc[:, ::-1], alignment="reorder"),
        components.transform(X),
    )
    with pytest.raises(ValueError):
        components.predict(X.to_numpy())
    with pytest.raises(ValueError):
        components.predict(X.rename(columns={"signal": "substitute"}))
    with pytest.raises(ValueError):
        runtime.predict(X.to_numpy())
    np.testing.assert_array_equal(
        runtime.predict(X), runtime.predict(X.to_numpy(), feature_ids=X.columns)
    )
    restored = DFFSReproducibleModel.from_json_dict(
        runtime.to_json_dict(), trusted_legacy_pickle=True
    )
    np.testing.assert_allclose(restored.transform(X), components.transform(X))
    restored.selector.base_selector.correlation_threshold = 0.8
    with pytest.raises((ValueError, RuntimeError), match="policy"):
        restored.predict(X)


@pytest.mark.parametrize("entry", ["run", "run_pre_split", "_fit_components"])
def test_real_public_named_and_supplied_ids(entry):
    X, y = grouped_data()
    pipe = DistributionFeatureSelectionPipeline(grouped_config())
    if entry == "run_pre_split":
        result = pipe.run_pre_split(
            X.to_numpy()[:60],
            y[:60],
            X.to_numpy()[60:],
            y[60:],
            feature_ids=X.columns,
            capture_artifacts=True,
        )
    elif entry == "run":
        result = pipe.run(
            X.to_numpy(), y, feature_ids=X.columns, capture_artifacts=True
        )
    else:
        components = pipe._fit_components(X.to_numpy(), y, feature_ids=X.columns)
        assert components.grouped_identity.input_feature_ids == tuple(X.columns)
        return
    assert result.config_snapshot["grouped_execution"]["origin"] == "supplied"
    assert "artifact_error" not in result.model_bundle
    restored = DFFSReproducibleModel.from_json_dict(
        result.model_bundle, trusted_legacy_pickle=True
    )
    assert restored.transform(X).shape == (80, 2)


def test_rank_mapping_and_heldout_independence():
    X, y = grouped_data()
    config = grouped_config(use_rank_prefilter=True, prefilter_top_k=6)
    first = DistributionFeatureSelectionPipeline(config).run_pre_split(
        X[:60], y[:60], X[60:], y[60:], capture_artifacts=True
    )
    second = DistributionFeatureSelectionPipeline(config).run_pre_split(
        X[:60], y[:60], X[60:] * 100, 1 - y[60:], capture_artifacts=True
    )
    a = GroupedIdentity.from_record(first.model_bundle["grouped_identity"])
    b = GroupedIdentity.from_record(second.model_bundle["grouped_identity"])
    assert len(a.prefilter_indices) == 6
    assert a == b


@pytest.mark.parametrize(
    "option,value",
    [
        ("enable_ratio_features", True),
        ("enable_face_domain_projection", True),
        ("typed_input_enabled", True),
        ("auto_router_enabled", True),
        ("folding_method", "pca"),
    ],
)
def test_unsupported_composition_rejected_before_fit(option, value):
    X, y = grouped_data()
    with pytest.raises(ValueError, match="unsupported_composition"):
        DistributionFeatureSelectionPipeline(
            grouped_config(df_stage_position="before_fs", **{option: value})
        ).run(X, y)


def test_invalid_options_nested_authority_and_identity_tampering():
    with pytest.raises(ValueError):
        grouped_config(fs_correlation_threshold=True)
    with pytest.raises(ValueError, match="conflicts"):
        DFFSConfig(fs_config=FeatureSelectorConfig(correlation_mode="grouped"))
    nested = grouped_config(fs_config=FeatureSelectorConfig())
    selector = DistributionFeatureSelectionPipeline(nested)._build_feature_selector(
        seed=17, enabled_methods=("anova_f",)
    )
    assert selector.correlation_mode == "grouped"
    X, y = grouped_data()
    components = DistributionFeatureSelectionPipeline(grouped_config())._fit_components(
        X, y
    )
    record = components.grouped_identity
    with pytest.raises(ValueError):
        replace(record, selected_indices=(True, 1))
    with pytest.raises(ValueError):
        replace(record, protected_removed_by_rank=True)
    with pytest.raises(ValueError):
        replace(record, prefilter_indices=list(record.prefilter_indices))
    components.runtime_model.prefilter_indices = (
        components.runtime_model.prefilter_indices[::-1]
    )
    with pytest.raises(ValueError):
        components.predict(X)


def test_nontrivial_rank_variance_cap_composition_and_missing_imputation():
    X, y = grouped_data()
    X["count"] = 0.0
    X.loc[79, "count"] = 1.0
    cfg = grouped_config(
        use_rank_prefilter=True,
        prefilter_top_k=8,
        prefilter_variance_floor_mode_freq=0.98,
        fs_correlation_protected_feature_ids=tuple(X.columns),
    )
    components = DistributionFeatureSelectionPipeline(cfg)._fit_components(X, y)
    record = components.grouped_identity
    assert len(record.prefilter_indices) == 8
    assert len(record.variance_keep_indices) == 6
    assert len(record.selected_indices) == 2
    assert record.protected_removed_by_rank == 1
    assert record.protected_removed_by_variance == 2
    scaled = components.runtime_model.scaler_base.transform(
        components.runtime_model.imputer.transform(X)
    )
    final = [
        record.prefilter_indices[record.variance_keep_indices[i]]
        for i in record.selected_indices
    ]
    np.testing.assert_allclose(components.transform(X), scaled[:, final])
    X["constant"] = np.nan
    X.loc[0, "age"] = np.nan
    missing_fit = DistributionFeatureSelectionPipeline(
        grouped_config()
    )._fit_components(X, y)
    assert missing_fit.grouped_identity.input_feature_ids == tuple(X.columns)
    assert np.isfinite(missing_fit.transform(X)).all()


@pytest.mark.parametrize("entry", ["run", "run_pre_split", "_fit_components"])
def test_public_masked_target_rejected(entry):
    X, y = grouped_data()
    target = np.ma.array(y, mask=False)
    target.mask[0] = True
    pipe = DistributionFeatureSelectionPipeline(grouped_config())
    with pytest.raises(ValueError, match="masked_target"):
        if entry == "run_pre_split":
            pipe.run_pre_split(X[:60], target[:60], X[60:], y[60:])
        else:
            getattr(pipe, entry)(X, target)


def test_actual_public_fold_local_grouping():
    X, y = grouped_data()
    cfg = grouped_config(
        selection_strategy="mnpo_portfolio",
        fs_oracle_fit_mode="fold_local",
        fs_inner_cv_splits=2,
        fs_inner_cv_repeats=1,
        use_robust_oracle=False,
    )
    components = DistributionFeatureSelectionPipeline(cfg)._fit_components(X, y)
    assert components.grouped_identity.fitted_policy[0] == "grouped"
    assert components.config_snapshot["fs_oracle_fit_mode"] == "fold_local"
    selector = components.runtime_model.selector
    selector = getattr(selector, "base_selector", None) or selector
    assert selector.mnpo_diagnostics_["fold_candidate_factory"]["library_fits"] > 0
    diagnostics = selector.correlation_prefilter_fit_.diagnostics()
    assert len(diagnostics["training_sha256"]) == 64
    assert (
        diagnostics["scope"] == "supplied_selector_input_feature_ids_and_training_rows"
    )
    assert diagnostics["promotion_eligible"] is False
    assert components.transform(X).shape[0] == len(y)


def test_runtime_kernel_state_and_json_map_tampering_rejected():
    X, y = grouped_data()
    runtime = (
        DistributionFeatureSelectionPipeline(grouped_config())
        ._fit_components(X, y)
        .runtime_model
    )
    payload = runtime.to_json_dict()
    payload["stages"]["prefilter_indices"][0] = False
    with pytest.raises(ValueError, match="integer_map"):
        DFFSReproducibleModel.from_json_dict(payload, trusted_legacy_pickle=True)
    runtime.selector.base_selector.correlation_prefilter_fit_ = None
    with pytest.raises(ValueError, match="kernel_fitted_state"):
        runtime.predict(X)


@pytest.mark.parametrize(
    "kind",
    ["unnamed", "integer_names", "duplicate_names", "object", "sparse", "masked"],
)
def test_public_invalid_input_contracts(kind):
    from scipy import sparse

    X, y = grouped_data()
    if kind == "unnamed":
        invalid = X.to_numpy()
    elif kind == "integer_names":
        invalid = X.set_axis(range(X.shape[1]), axis=1)
    elif kind == "duplicate_names":
        invalid = X.set_axis(["same"] * X.shape[1], axis=1)
    elif kind == "object":
        invalid = X.astype(object)
    elif kind == "sparse":
        invalid = sparse.csr_matrix(X)
    else:
        invalid = np.ma.array(X, mask=False)
    with pytest.raises((TypeError, ValueError)):
        DistributionFeatureSelectionPipeline(grouped_config()).run(invalid, y)


def test_presplit_order_and_explicit_names_must_agree():
    X, y = grouped_data()
    pipe = DistributionFeatureSelectionPipeline(grouped_config())
    with pytest.raises(ValueError, match="schema_order"):
        pipe.run_pre_split(X[:60], y[:60], X[60:].iloc[:, ::-1], y[60:])
    with pytest.raises(ValueError, match="ids_conflict"):
        pipe.run(X, y, feature_ids=list(X.columns)[::-1])


def test_nested_conversion_cannot_fall_back_to_legacy():
    X, y = grouped_data()
    with pytest.raises(ValueError, match="conversion_failed"):
        DistributionFeatureSelectionPipeline(
            grouped_config(fs_config={"correlation_mode": "grouped"})
        )._fit_components(X, y)


def test_actual_maqc_candidate_grouped_identity():
    X, y = grouped_data()
    config = grouped_config(
        enable_maqc_pairing=True,
        maqc_pairing_method_sets=(("anova_f",), ("mutual_information",)),
        maqc_pairing_method_set_names=("anova", "mi"),
    )
    result = DistributionFeatureSelectionPipeline(config).run(
        X, y, capture_artifacts=True
    )
    assert result.config_snapshot["grouped_execution"]["n_selected_features"] == 2


def test_unsorted_requested_protected_ids_remain_valid():
    X, y = grouped_data()
    components = DistributionFeatureSelectionPipeline(
        grouped_config(fs_correlation_protected_feature_ids=("signal", "age"))
    )._fit_components(X, y)
    assert components.grouped_identity.requested_protected_feature_ids == (
        "signal",
        "age",
    )
    assert components.transform(X).shape[1] == 2


def test_cap_map_cannot_hide_noninteger_mutation():
    X, y = grouped_data()
    runtime = (
        DistributionFeatureSelectionPipeline(grouped_config())
        ._fit_components(X, y)
        .runtime_model
    )
    runtime.selector._selected = runtime.selector._selected.astype(float)
    with pytest.raises(ValueError, match="integer_map"):
        runtime.to_json_dict()


@pytest.mark.parametrize("field", ["source_schema", "model_input_schema"])
def test_grouped_components_cannot_serve_with_missing_schema(field):
    X, y = grouped_data()
    components = DistributionFeatureSelectionPipeline(grouped_config())._fit_components(
        X, y
    )
    setattr(components, field, None)
    with pytest.raises(ValueError, match="missing_schema"):
        components.predict(X.iloc[:, ::-1], alignment="reorder")


@pytest.mark.parametrize("entry", ["_fit_components", "run", "run_pre_split"])
@pytest.mark.parametrize("rank_enabled", [True, False])
@pytest.mark.parametrize("variant", ["constant", "missing_protected"])
def test_grouped_rank_column_order_invariance(entry, rank_enabled, variant):
    X, y = grouped_data()
    protected = ()
    if variant == "missing_protected":
        X["constant"] = np.nan
        X.loc[[1, 7, 19], "age"] = np.nan
        protected = ("signal", "constant", "age")
    config = grouped_config(
        use_rank_prefilter=rank_enabled,
        prefilter_top_k=6,
        fs_correlation_protected_feature_ids=protected,
    )
    reference = None
    for order in (
        list(range(9)),
        list(reversed(range(9))),
        [3, 0, 8, 1, 5, 2, 7, 4, 6],
    ):
        moved = X.iloc[:, order]
        pipeline = DistributionFeatureSelectionPipeline(config)
        if entry == "_fit_components":
            components = pipeline._fit_components(moved, y)
            runtime = components.runtime_model
        else:
            if entry == "run":
                result = pipeline.run(moved, y, capture_artifacts=True)
            else:
                result = pipeline.run_pre_split(
                    moved[:60], y[:60], moved[60:], y[60:], capture_artifacts=True
                )
            runtime = DFFSReproducibleModel.from_json_dict(
                result.model_bundle, trusted_legacy_pickle=True
            )
        record = runtime.grouped_identity
        retained = frozenset(
            record.model_input_feature_ids[i] for i in record.prefilter_indices
        )
        observed = (
            retained,
            record.selected_feature_ids,
            runtime.predict_proba(moved),
            record.protected_removed_by_rank,
            record.protected_removed_by_variance,
        )
        if reference is None:
            reference = observed
        else:
            assert observed[:2] == reference[:2]
            np.testing.assert_allclose(observed[2], reference[2], atol=1e-12, rtol=0)
            assert observed[3:] == reference[3:]
