"""Fit the selected policy on training rows without computing test metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import numpy as np

from tabnetics.classification.backends import (
    NumericClassifierFold,
)
from tabnetics.datasets.schema import DatasetSchema, FeatureRole, SchemaContractError
from tabnetics.feature_selection.prefilter import (
    apply_batch_correction_model,
    fit_batch_correction_model,
)

from ..fold_inputs import (
    RawNumericFitScope,
    capture_raw_fold_config,
    numeric_axis,
    raw_fold_provider_scope,
)
from ..grouped_identity import (
    build_grouped_identity,
    mapped_ids,
    validate_grouped_runtime,
)
from ..numeric_stage_graph import (
    fit_numeric_base,
    fit_numeric_routing,
    variance_floor_mask,
)
from ..numeric_stages import MedianStage
from ..preprocessing import (
    FeatureSelectorRuntimeFacts,
    TypedInputCapabilityError,
    is_sparse_input,
)
from ..resampling import (
    FitResamplingContext,
    ResamplingContractError,
    coerce_sample_weights,
    ensure_fit_resampling_context,
    resolve_fit_subsample,
    typed_scalar_key,
)
from .reporting import _json_safe

if TYPE_CHECKING:
    from ..pipeline import (
        DistributionFeatureSelectionPipeline,
        FittedPipelineComponents,
    )


def fit_training_rows(
    pipeline: DistributionFeatureSelectionPipeline,
    X: Any,
    y: np.ndarray,
    dataset_name: str = "dataset",
    seed: Optional[int] = None,
    batch_labels: Optional[Sequence[Any]] = None,
    *,
    runtime_model_type,
    result_type,
    sample_weight: Optional[Sequence[float]] = None,
    schema: DatasetSchema | None = None,
    resampling_context: Optional[FitResamplingContext] = None,
    feature_ids: Optional[Sequence[str]] = None,
    _classifier_fold_validation: Optional[np.ndarray] = None,
    _classifier_fold_batches: Optional[Sequence[Any]] = None,
) -> FittedPipelineComponents | NumericClassifierFold:
    """Fit reusable state on all supplied rows without evaluation artifacts.

    ``X_apply`` below is an inference transform view of the *same* training
    matrix unless an inner classifier fold supplies raw validation features.
    In that case only the two numeric representations are returned and the
    caller owns classifier fitting. The apply view has no labels and is never used
    for metrics or policy selection.  Selector and classifier policy are
    chosen exclusively by their configured training-only CV routines.
    """

    raw_fold_config = capture_raw_fold_config(pipeline.config)
    X, grouped_ids = pipeline._grouped_boundary(X, feature_ids=feature_ids, schema=schema)
    if grouped_ids is not None and np.ma.isMaskedArray(y):
        raise ValueError("grouped_masked_target_unsupported")
    seed = int(pipeline.config.random_seed if seed is None else seed)
    y_arr = np.asarray(y).ravel()
    if y_arr.ndim != 1 or y_arr.size < 2:
        raise ValueError("fit_components requires a non-empty one-dimensional label vector.")

    cls_cfg = pipeline._classification_cfg()
    unsupported: list[str] = []
    if bool(getattr(cls_cfg, "native_categorical_stage2_enabled", False)):
        unsupported.append("native_categorical_stage2")
    if _classifier_fold_validation is None and bool(getattr(cls_cfg, "posthoc_calibration_enabled", False)):
        unsupported.append("posthoc_calibration")
    if str(getattr(pipeline.config, "multiomics_adapter", "none") or "none").strip().lower() != "none":
        unsupported.append("multiomics_adapter")
    if bool(getattr(pipeline.config, "auto_router_enabled", False)):
        unsupported.append("auto_router")
    if str(getattr(pipeline.config, "meta_learning_selector_mode", "none") or "none").strip().lower() != "none":
        unsupported.append("meta_learning_selector")
    if unsupported:
        raise TypedInputCapabilityError(
            "train_only_components_unsupported_composition",
            "The train-only estimator refuses options whose fitted inference "
            "state is not yet replayable without an evaluation split or external artifact.",
            diagnostics={"unsupported": sorted(unsupported)},
        )

    typed_requested = pipeline._typed_frontend_requested(X, schema=schema)
    # This is a transform target only, not a hidden holdout.  The helper
    # fits its preprocessor exactly once on X and returns a same-row apply
    # view used by downstream transform-oriented helpers.
    X_train_arr, X_apply_arr, typed_preprocessor, typed_preprocessing = (
        pipeline._prepare_typed_train_test_inputs(
            X_train=X,
            X_test=X,
            schema=schema,
        )
    )
    if X_train_arr.ndim != 2 or X_apply_arr.ndim != 2:
        raise ValueError("fit_components requires a two-dimensional feature matrix.")
    if int(X_train_arr.shape[0]) != int(y_arr.size):
        raise ValueError(
            f"Row mismatch: X has {X_train_arr.shape[0]} rows but y has {y_arr.size}."
        )
    if int(X_train_arr.shape[1]) != int(X_apply_arr.shape[1]):
        raise ValueError("Training and inference-transform views have incompatible feature widths.")

    source_schema = (
        typed_preprocessor.input_schema_
        if typed_preprocessor is not None
        else DatasetSchema.from_input(X)
    )
    # The numeric core only changes values (imputation/scaling), not the
    # feature contract.  Retaining this schema binds ordinary DataFrame
    # names and dtypes at inference and in the safe-bundle manifest.
    model_input_schema = (
        typed_preprocessor.get_output_schema(output_mode="numeric")
        if typed_preprocessor is not None
        else source_schema
    )
    if typed_requested and typed_preprocessor is None:
        raise RuntimeError("Typed fit requested but no fitted preprocessor was created.")

    supplied_weights = (
        tuple()
        if sample_weight is None
        else coerce_sample_weights(
            sample_weight,
            n_rows=int(y_arr.size),
            field_name="sample_weight",
            require_positive_mass=True,
        )
    )
    if resampling_context is None:
        fit_context = FitResamplingContext.iid(
            int(y_arr.size),
            sample_weights=supplied_weights or None,
        )
    else:
        fit_context = ensure_fit_resampling_context(
            resampling_context,
            n_rows=int(y_arr.size),
        )
        if supplied_weights and tuple(fit_context.sample_weights) != tuple(supplied_weights):
            raise ResamplingContractError(
                "sample_weight does not match resampling_context.sample_weights.",
                code="sample_weight_context_mismatch",
                diagnostics={"n_rows": int(y_arr.size)},
            )

    if batch_labels is None:
        batch_arr = (
            np.asarray(fit_context.batch_ids, dtype=object)
            if fit_context.batch_ids
            else None
        )
    else:
        batch_arr = np.asarray(list(batch_labels), dtype=object).ravel()
        if int(batch_arr.size) != int(y_arr.size):
            raise ValueError(
                f"batch_labels has {batch_arr.size} rows but X has {y_arr.size} rows."
            )
        if fit_context.batch_ids and tuple(
            typed_scalar_key(value) for value in batch_arr.tolist()
        ) != tuple(typed_scalar_key(value) for value in fit_context.batch_ids):
            raise ResamplingContractError(
                "batch_labels and resampling_context.batch_ids describe different row metadata.",
                code="batch_identity_mismatch",
                diagnostics={"n_rows": int(y_arr.size)},
            )

    factory = None if _classifier_fold_validation is not None else pipeline._classifier_fold_factory(
        X, y_arr, seed, fit_context, dataset_name, typed=typed_requested, batches=batch_arr,
    )

    pipeline._active_resampling_plans = {}
    pipeline._active_fit_resampling_context = fit_context
    discoveries = (
        pipeline._full_family_ebh(X, y_arr, fit_context, batch_labels)
        if _classifier_fold_validation is None else None
    )
    pipeline._active_fs_resampling_context = None
    pipeline._typed_feature_selector_runtime = None
    pipeline._typed_feature_selector_admission = {}
    fit_sample_weight = (
        None
        if not fit_context.sample_weights
        else np.asarray(fit_context.sample_weights, dtype=float)
    )
    pipeline._sample_weight_provenance = {
        "sample_weight_requested": bool(fit_sample_weight is not None),
        "sample_weight_feature_selection_consumed": False,
        "sample_weight_stage2_fit_consumed": False,
        "sample_weight_stage2_cv_consumed": False,
        "sample_weight_posthoc_calibration_consumed": False,
        "sample_weight_metrics_consumed": False,
    }
    pipeline._typed_feature_selector_sample_weight_requested = bool(
        fit_sample_weight is not None
    )
    if typed_requested:
        pipeline._typed_feature_selector_runtime = FeatureSelectorRuntimeFacts(
            input_is_sparse=bool(is_sparse_input(X)),
            input_has_categorical=bool(
                source_schema is not None
                and any(
                    feature.role is FeatureRole.CATEGORICAL
                    for feature in source_schema.features
                )
            ),
            input_has_missing=bool(
                typed_preprocessor is not None
                and getattr(typed_preprocessor, "input_has_missing_", False)
            ),
            sample_weight_requested=False,
            structured_resampling_requested=fit_context.policy.kind != "iid",
            fold_local_adapter=str(
                typed_preprocessing.get("adapter", "numeric") or "numeric"
            ),
            structured_output_required=False,
        )

    rng = np.random.default_rng(seed)
    n_features = int(X_train_arr.shape[1])
    raw_fold_scope = None
    if raw_fold_config is not None:
        if typed_requested:
            from tabnetics.feature_selection.candidate_preparation import (
                FoldCandidateContractError,
            )
            raise FoldCandidateContractError("raw_fold_typed_input_unsupported")
        raw_fold_scope = RawNumericFitScope(
            raw_fold_config, X_train_arr, y_arr, seed=seed, context=fit_context,
            feature_names=(grouped_ids if grouped_ids is not None else source_schema.feature_names),
            dataset_name=dataset_name,
        )
    median_stage, X_train_imp = MedianStage.fit(
        X_train_arr, keep_empty_features=grouped_ids is not None,
    )
    imputer = median_stage.estimator
    X_apply_imp = (np.asarray(X_train_imp, dtype=float).copy() if _classifier_fold_validation is None
                   else median_stage.transform(_classifier_fold_validation))

    batch_model, batch_fit_meta = fit_batch_correction_model(
        X_train_imp,
        batch_labels=batch_arr,
        mode=str(getattr(pipeline.config, "batch_correction", "none") or "none"),
        combat_prior_strength=float(
            getattr(pipeline.config, "batch_correction_combat_prior_strength", 8.0)
            or 8.0
        ),
        cdf_center_n_quantiles=int(
            getattr(pipeline.config, "batch_correction_cdf_n_quantiles", 33) or 33
        ),
        cdf_center_clip_quantiles=(
            float(getattr(pipeline.config, "batch_correction_cdf_clip_low", 0.01) or 0.01),
            float(getattr(pipeline.config, "batch_correction_cdf_clip_high", 0.99) or 0.99),
        ),
    )
    X_train_imp, X_apply_imp, batch_apply_meta = apply_batch_correction_model(
        X_train_imp,
        X_apply_imp,
        model=batch_model,
        batch_labels_train=batch_arr,
        batch_labels_test=(batch_arr if _classifier_fold_validation is None else _classifier_fold_batches),
    )
    X_train_model_input, X_apply_model_input, face_meta = (
        pipeline._maybe_apply_face_domain_projection(
            X_train_imp=X_train_imp,
            y_train=y_arr,
            X_test_imp=X_apply_imp,
            dataset_name=str(dataset_name),
            seed=seed,
        )
    )
    X_train_model_input, X_apply_model_input, ratio_meta = (
        pipeline._ratio_feature_generation(
            X_train_imp=X_train_model_input,
            y_train=y_arr,
            X_test_imp=X_apply_model_input,
            seed=seed,
            face_projection_applied=bool(
                face_meta.get("face_projection_applied", False)
            ),
        )
    )

    identity_breaks: list[str] = []
    if bool(face_meta.get("face_projection_applied", False)):
        identity_breaks.append("face_projection")
    if bool(ratio_meta.get("ratio_features_applied", False)):
        identity_breaks.append("ratio_generation")
    if int(X_train_model_input.shape[1]) != int(n_features):
        identity_breaks.append("feature_width_changed")
    if pipeline._df_stage_position() != "after_fs" and str(
        getattr(pipeline.config, "folding_method", "pls_da") or "pls_da"
    ).strip().lower() != "none":
        identity_breaks.append("pre_fs_folding")

    numeric_base = fit_numeric_base(
        pipeline, X_train_model_input, X_apply_model_input, y_arr, seed, rng,
        measure_time=False,
    )
    scaler_base = numeric_base.scaler
    df_stage_position = pipeline._df_stage_position()
    dist_meta = numeric_base.metadata
    folding_prefilter_k = getattr(pipeline.config, "folding_prefilter_k", None)
    prefilter_top_k_override = None
    if str(
        getattr(pipeline.config, "folding_method", "pls_da") or "pls_da"
    ).strip().lower() != "none" and folding_prefilter_k is not None:
        try:
            prefilter_top_k_override = int(max(1, int(folding_prefilter_k)))
        except (TypeError, ValueError, OverflowError):
            prefilter_top_k_override = None
    numeric_routing = fit_numeric_routing(
        pipeline, numeric_base, y_arr, seed,
        top_k_override=prefilter_top_k_override, feature_ids=grouped_ids,
    )
    X_train_fs_input = numeric_routing.train
    X_apply_fs_input = numeric_routing.apply
    prefilter_idx = numeric_routing.prefilter_indices
    X_train_prefilter_raw = numeric_routing.raw_train
    X_apply_prefilter_raw = numeric_routing.raw_apply
    X_train_prefilter_base = numeric_routing.base_train
    X_apply_prefilter_base = numeric_routing.base_apply
    post_df_source_space = numeric_routing.source_space
    folding_meta = numeric_routing.folding_metadata

    if fit_context.policy.kind == "iid":
        fs_idx_local = pipeline._sample_fs_indices(
            y_arr,
            fs_fraction=pipeline.config.fs_fraction,
            seed=seed,
            use_balanced=pipeline.config.use_balanced_fs_subsample,
            min_per_class=pipeline.config.fs_min_per_class,
        )
    else:
        fs_idx_local = np.asarray(
            resolve_fit_subsample(
                fit_context,
                y_arr,
                fraction=float(pipeline.config.fs_fraction),
                seed=seed,
                balanced=bool(pipeline.config.use_balanced_fs_subsample),
                min_per_class=int(pipeline.config.fs_min_per_class),
            ),
            dtype=int,
        )
    fs_context = fit_context.take(
        fs_idx_local,
        parent_split_fingerprint=fit_context.fingerprint,
    )
    X_fs = np.asarray(X_train_fs_input[fs_idx_local], dtype=float)

    variance_keep_indices = np.arange(X_train_fs_input.shape[1], dtype=int)
    if bool(getattr(pipeline.config, "prefilter_variance_floor_enabled", True)):
        threshold = float(
            getattr(pipeline.config, "prefilter_variance_floor_threshold", 1e-6)
        )
        mode_frequency = float(
            getattr(pipeline.config, "prefilter_variance_floor_mode_freq", 0.99)
        )
        keep_mask = variance_floor_mask(
            X_train_fs_input, threshold=threshold, mode_frequency=mode_frequency,
        )
        if bool(np.any(keep_mask)) and not bool(np.all(keep_mask)):
            variance_keep_indices = np.flatnonzero(keep_mask).astype(int)
            X_fs = X_fs[:, keep_mask]
            X_train_fs_input = X_train_fs_input[:, keep_mask]
            X_apply_fs_input = X_apply_fs_input[:, keep_mask]
            if X_train_prefilter_raw.shape[1] == keep_mask.size:
                X_train_prefilter_raw = X_train_prefilter_raw[:, keep_mask]
                X_apply_prefilter_raw = X_apply_prefilter_raw[:, keep_mask]
                X_train_prefilter_base = X_train_prefilter_base[:, keep_mask]
                X_apply_prefilter_base = X_apply_prefilter_base[:, keep_mask]

    selector_feature_ids = None
    if grouped_ids is not None:
        pref_ids = mapped_ids(grouped_ids, prefilter_idx, name="P")
        selector_feature_ids = mapped_ids(pref_ids, variance_keep_indices, name="V", output_width=X_fs.shape[1])
    raw_fold_provider = None if raw_fold_scope is None else raw_fold_scope.bind(
        fs_idx_local, parent_split_fingerprint=fs_context.parent_split_fingerprint,
    )
    with raw_fold_provider_scope(pipeline, raw_fold_provider), pipeline._classifier_fold_context(factory):
        candidate = pipeline._choose_selector_candidate(
            representation_only=_classifier_fold_validation is not None,
            X_fs=X_fs,
            y_fs=y_arr[fs_idx_local],
            selector_feature_ids=selector_feature_ids,
            X_train_full=X_train_fs_input,
            X_test_full=X_apply_fs_input,
            y_train_full=y_arr,
            seed=seed,
            dataset_name=str(dataset_name),
            fit_resampling_context=fit_context,
            fs_resampling_context=fs_context,
            post_df_source_raw_train=X_train_prefilter_raw,
            post_df_source_raw_test=X_apply_prefilter_raw,
            post_df_source_base_train=X_train_prefilter_base,
            post_df_source_base_test=X_apply_prefilter_base,
            post_df_source_space=post_df_source_space,
        )
    if _classifier_fold_validation is not None:
        selected = np.asarray(candidate["selected_indices"], dtype=int)
        selected_axis = variance_keep_indices[selected]
        if pipeline._df_stage_position() != "after_fs" and folding_meta.get("folding_applied"):
            space, indices = "folded_components", selected_axis.tolist()
        elif face_meta.get("face_projection_applied") or ratio_meta.get("ratio_features_applied"):
            space, indices = "engineered_model_input", prefilter_idx[selected_axis].tolist()
        else:
            space = "raw_input"
            indices = [median_stage.source_positions[i] for i in prefilter_idx[selected_axis]]
        suffix = candidate["numeric_suffix"]
        selector_mode = candidate.get("selector_mode", "configured")
        selection_rows = fs_idx_local.tolist()
        if selector_mode != "configured":
            selection_rows = list(range(len(y_arr))) if selector_mode == "fast_univariate_filter" else []
        return NumericClassifierFold(suffix.train, suffix.apply, {
            "selected_feature_space": space,
            "selected_feature_indices": indices,
            "selector_mode": selector_mode,
            "fs_local_indices": selection_rows,
            "stage2_width": suffix.train.shape[1],
            "stage2_ratio_pairs": suffix.ratio_metadata.get("stage2_ratio_pairs", []),
        })
    model = candidate["model"]
    model_name = str(candidate["model_name"])
    model_cv_meta = dict(candidate.get("model_cv_meta") or {})
    if bool(model_cv_meta.get("model_cv_sample_weight_cv_routed", False)):
        pipeline._sample_weight_provenance["sample_weight_stage2_cv_consumed"] = True
    X_train_selected = np.asarray(candidate["X_train_sel"], dtype=float)
    final_balance = pipeline._apply_final_training_balance(
        X_train_selected,
        y_arr,
        seed=int(seed),
        fit_context=fit_context,
        sample_weight=fit_sample_weight,
        callsite="fit_components_final_fit",
    )
    if final_balance is None:
        final_X_train = X_train_selected
        final_y_train = y_arr
        final_sample_weight = fit_sample_weight
    else:
        final_X_train = final_balance.X
        final_y_train = final_balance.y
        final_sample_weight = final_balance.sample_weight
        model_cv_meta["training_balance_final_fit_provenance"] = (
            final_balance.provenance.to_dict()
        )
    final_weight_route = pipeline._fit_estimator(
        model,
        final_X_train,
        final_y_train,
        sample_weight=final_sample_weight,
    )
    if final_sample_weight is not None:
        pipeline._sample_weight_provenance["sample_weight_stage2_fit_consumed"] = True
    base_descriptor = pipeline._inspect_selected_classifier(
        model,
        final_X_train,
        model_cv_meta=model_cv_meta,
        effective_model_name=model_name,
        sample_weight_requested=final_sample_weight is not None,
        sample_weight_routed_observation=final_weight_route,
    )
    final_descriptor = pipeline._inspect_selected_classifier(
        model,
        final_X_train,
        model_cv_meta=model_cv_meta,
        effective_model_name=model_name,
        requested_device=base_descriptor.requested_device,
        sample_weight_requested=final_sample_weight is not None,
        sample_weight_routed_observation=final_weight_route,
    )
    descriptor_metadata = pipeline._fitted_descriptor_metadata(
        base_descriptor=base_descriptor,
        final_descriptor=final_descriptor,
    )

    if df_stage_position == "after_fs":
        folding_meta = dict(candidate.get("_folding_meta", {}) or {})
        pipeline._last_folding_state = dict(candidate.get("_folding_state", {}) or {})
        post_df_meta = dict(candidate.get("_post_df_meta", {}) or {})
        if post_df_meta:
            dist_meta = pipeline._annotate_distribution_stage_meta(
                post_df_meta,
                stage_position="after_fs",
                source_space=str(
                    post_df_meta.get("df_stage_source_space", post_df_source_space)
                ),
            )

    selected_local = np.asarray(candidate.get("selected_indices", tuple()), dtype=int)
    selected_model_input_indices: Tuple[int, ...] = tuple()
    if not bool(face_meta.get("face_projection_applied", False)) and not (
        df_stage_position != "after_fs"
        and bool(folding_meta.get("folding_applied", False))
    ):
        selected_model_input_indices = tuple(
            int(prefilter_idx[variance_keep_indices[index]])
            for index in selected_local
            if 0 <= index < variance_keep_indices.size
            and 0 <= variance_keep_indices[index] < prefilter_idx.size
        )
    if raw_fold_scope is not None and selected_model_input_indices:
        selected_model_input_indices = tuple(
            median_stage.source_positions[index] for index in selected_model_input_indices
        )
    selected_feature_schema: Dict[str, Any] = {}
    if model_input_schema is not None and selected_model_input_indices:
        source_to_model_identity = bool(
            source_schema is not None
            and source_schema.n_features == model_input_schema.n_features
            and source_schema.feature_names == model_input_schema.feature_names
        )
        if not identity_breaks or raw_fold_scope is not None:
            try:
                selected_feature_schema = model_input_schema.select(
                    selected_model_input_indices,
                    operation="feature_selection_output",
                ).to_record()
            except (SchemaContractError, ValueError, IndexError) as exc:
                selected_feature_schema = {
                    "status": "unavailable",
                    "reason": type(exc).__name__,
                }
        if not source_to_model_identity:
            selected_model_input_indices = tuple()

    # Candidate evaluation owns the fitted post-selection ratio route as a
    # nested record.  Preserve it verbatim so runtime replay augments the
    # selected matrix to the exact width used by the final classifier.
    stage2_ratio_meta = dict(candidate.get("stage2_ratio_meta") or {})
    face_state = dict(getattr(pipeline, "_last_face_projection_state", {}) or {})
    folding_state = dict(getattr(pipeline, "_last_folding_state", {}) or {})
    fitted_selector = candidate.get("_fitted_selector")
    if fitted_selector is None:
        raise RuntimeError("Feature-selection fit did not produce a reusable selector.")
    runtime_model = runtime_model_type(
        n_input_features=int(n_features),
        imputer=imputer,
        batch_model=batch_model if isinstance(batch_model, dict) else None,
        face_meta=face_meta,
        face_pca=face_state.get("pca_model"),
        face_lda=face_state.get("lda_model"),
        ratio_meta=ratio_meta,
        scaler_base=scaler_base,
        distribution_plan=dict(getattr(pipeline, "_last_distribution_plan", {}) or {}),
        prefilter_indices=tuple(
            int(value) for value in np.asarray(prefilter_idx, dtype=int).ravel().tolist()
        ),
        folding_meta=folding_meta,
        folding_transformer=folding_state.get("transformer"),
        folding_standardize_mean=folding_state.get("standardize_mean"),
        folding_standardize_scale=folding_state.get("standardize_scale"),
        selector=fitted_selector,
        stage2_ratio_meta=stage2_ratio_meta,
        classifier_model=model,
        variance_keep_indices=tuple(
            int(value) for value in variance_keep_indices.tolist()
        ),
        metadata={
            "dataset_name": str(dataset_name),
            "seed": int(seed),
            "n_train": int(y_arr.size),
            "model_name": model_name,
            "training_only": True,
            "evaluation_metrics_emitted": False,
            "classification_final_fitted_descriptor": _json_safe(
                descriptor_metadata.get("classification_final_fitted_descriptor", {})
            ),
        },
    )
    if grouped_ids is not None:
        runtime_model.grouped_identity = build_grouped_identity(
            runtime_model, input_feature_ids=grouped_ids,
            model_input_feature_ids=model_input_schema.feature_names,
            protected_feature_ids=pipeline.config.fs_correlation_protected_feature_ids,
        )
        validate_grouped_runtime(runtime_model, source_schema, model_input_schema)
    snapshot = pipeline._config_snapshot()
    snapshot.update(pipeline._feature_budget_snapshot(candidate, selected_model_input_indices))
    if raw_fold_provider is not None:
        snapshot["upstream_fold_contract"] = raw_fold_provider.diagnostics()
        outer_axis = numeric_axis(
            median_stage, numeric_routing, variance_keep_indices,
            snapshot["upstream_fold_contract"]["outer_training_sha256"],
        )
        snapshot["upstream_outer_selected_lineage"] = [
            vars(outer_axis[int(index)]) for index in selected_local
        ]
    if runtime_model.grouped_identity is not None:
        snapshot["grouped_execution"] = runtime_model.grouped_identity.aggregate_record()
    snapshot.update(
        {
            "train_only_components": True,
            "fit_context": _json_safe(
                fit_context.to_metadata(
                    sample_weights_consumed=fit_sample_weight is not None,
                    sample_weight_usage=(
                        "stage2_cv_and_final_fit"
                        if fit_sample_weight is not None
                        else "not_requested"
                    ),
                )
            ),
            "typed_preprocessing": _json_safe(typed_preprocessing),
            "classification_selected_identity": _json_safe(
                model_cv_meta.get("classification_selected_identity", {})
            ),
            "classification_final_fitted_descriptor": _json_safe(
                descriptor_metadata.get("classification_final_fitted_descriptor", {})
            ),
            "variance_keep_indices": [
                int(value) for value in variance_keep_indices.tolist()
            ],
        }
    )
    fit_provenance = {
        "schema_version": "tabnetics_train_only_components_v1",
        "training_only": True,
        "evaluation_metrics_emitted": False,
        "n_fit_rows": int(y_arr.size),
        "fit_context_fingerprint": str(fit_context.fingerprint),
        "fit_policy": "configured_training_cv_then_full_refit",
        "sample_weight_provenance": _json_safe(pipeline._sample_weight_provenance),
        "batch_resampling": pipeline._batch_metadata(fit_context, batch_arr is not None),
        "batch_fit": _json_safe(batch_fit_meta),
        "batch_apply": _json_safe(batch_apply_meta),
        "distribution_stage": _json_safe(dist_meta),
        "feature_selection": _json_safe(
            candidate.get("fs_selection_summary", {})
        ),
        "classifier_selection": _json_safe(model_cv_meta),
        "training_balance": _json_safe(
            {
                "config": pipeline._training_balance_cfg().to_dict(),
                "final_fit": dict(
                    getattr(pipeline, "_training_balance_final_provenance", {}) or {}
                ),
            }
        ),
    }
    if discoveries is not None:
        indices = selected_model_input_indices if not identity_breaks else None
        fit_provenance["full_family_ebh"] = discoveries.to_record(indices or None)
    if pipeline.config.fs_skip_infeasible_grouped_copula:
        fs_diagnostics = candidate.get("fs_diagnostics", {})
        parent = fs_diagnostics.get("config", {}).get("resampling", {})
        nested = fs_diagnostics.get("mnpo_diagnostics", {}).get("fold_candidate_factory") or {}
        fit_provenance["feature_selection"]["copula_group_exclusions"] = {
            "selector_input": parent.get("copula_group_floor"),
            "fold_candidates": nested.get("copula_group_exclusions", {}),
        }
    classes = np.asarray(getattr(model, "classes_", np.unique(y_arr))).ravel()
    if classes.size < 2:
        raise RuntimeError("The fitted classifier does not expose a valid class order.")
    return result_type(
        runtime_model=runtime_model,
        grouped_identity=runtime_model.grouped_identity,
        classes=classes,
        fit_resampling_context=fit_context,
        config_snapshot=_json_safe(snapshot),
        model_name=model_name,
        source_schema=source_schema,
        model_input_schema=model_input_schema,
        selected_feature_schema=_json_safe(selected_feature_schema),
        typed_preprocessor=typed_preprocessor,
        typed_sparse_dense_max_elements=int(
            getattr(pipeline.config, "typed_sparse_dense_max_elements", 0) or 0
        ),
        variance_keep_indices=tuple(
            int(value) for value in variance_keep_indices.tolist()
        ),
        selected_model_input_indices=selected_model_input_indices,
        fit_provenance=_json_safe(fit_provenance),
    )
