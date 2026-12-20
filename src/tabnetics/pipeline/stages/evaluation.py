"""Run an explicit outer partition and collect its evaluation result."""

from __future__ import annotations

import datetime as _dt
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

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
    validate_grouped_input,
)
from ..numeric_stage_graph import fit_numeric_base, fit_numeric_routing
from ..numeric_stages import MedianStage
from ..preprocessing import (
    FeatureSelectorRuntimeFacts,
    FoldLocalPreprocessor,
    TypedInputCapabilityError,
    is_sparse_input,
)
from ..resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResolvedSplitPlan,
    coerce_sample_weights,
    require_supported_resampling,
    resolve_fit_subsample,
    typed_scalar_key,
)
from .pairing import NestedPairingEvaluationError
from .reporting import (
    _json_safe,
)

if TYPE_CHECKING:
    from ..pipeline import DistributionFeatureSelectionPipeline, PipelineRunResult


def evaluate_partition(
    pipeline: DistributionFeatureSelectionPipeline,
    X_train: Any,
    y_train: np.ndarray,
    X_test: Any,
    y_test: np.ndarray,
    dataset_name: str = "dataset",
    seed: Optional[int] = None,
    split_indices_train: Optional[Sequence[int]] = None,
    split_indices_test: Optional[Sequence[int]] = None,
    batch_labels_train: Optional[Sequence[Any]] = None,
    batch_labels_test: Optional[Sequence[Any]] = None,
    *,
    runtime_model_type,
    result_type,
    sample_weight_train: Optional[Sequence[float]] = None,
    sample_weight_test: Optional[Sequence[float]] = None,
    schema: DatasetSchema | None = None,
    resampling_context: Optional[FitResamplingContext] = None,
    resolved_outer_split: Optional[ResolvedSplitPlan] = None,
    capture_artifacts: bool = False,
    capture_diagnostics: bool = False,
    _meta_learning_resolution: Optional[Dict[str, Any]] = None,
    _capture_evaluation_predictions: bool = False,
    _evaluation_prediction_sink: Optional[Any] = None,
    _nested_pairing_reentrancy: bool = False,
    feature_ids: Optional[Sequence[str]] = None,
) -> PipelineRunResult:
    """Run DF+FS pipeline on an explicit train/test split.

    This is primarily used for protocol overlays (e.g., repeated nested CV audits)
    where the caller controls the split and the pipeline must not re-split.

    """
    raw_fold_config = capture_raw_fold_config(pipeline.config)
    X_train, grouped_ids = pipeline._grouped_boundary(X_train, feature_ids=feature_ids, schema=schema)
    if grouped_ids is not None:
        if np.ma.isMaskedArray(y_train) or np.ma.isMaskedArray(y_test):
            raise ValueError("grouped_masked_target_unsupported")
        X_test = validate_grouped_input(X_test, feature_ids)
        if tuple(X_test.columns) != grouped_ids:
            raise ValueError("grouped_train_test_schema_order_mismatch")
    seed = int(pipeline.config.random_seed if seed is None else seed)
    rng = np.random.default_rng(seed)

    typed_requested = pipeline._typed_frontend_requested(X_train, schema=schema)
    y_train_arr = np.asarray(y_train).ravel()
    y_test_arr = np.asarray(y_test).ravel()
    raw_train_shape = tuple(
        int(value)
        for value in getattr(X_train, "shape", np.asarray(X_train).shape)
    )
    raw_test_shape = tuple(
        int(value)
        for value in getattr(X_test, "shape", np.asarray(X_test).shape)
    )
    if len(raw_train_shape) != 2:
        raise ValueError(f"Expected 2D X_train, got shape {raw_train_shape}")
    if len(raw_test_shape) != 2:
        raise ValueError(f"Expected 2D X_test, got shape {raw_test_shape}")
    if raw_train_shape[1] != raw_test_shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_train has {raw_train_shape[1]} "
            f"features but X_test has {raw_test_shape[1]}."
        )
    if raw_train_shape[0] != y_train_arr.shape[0]:
        raise ValueError(
            f"Row mismatch: X_train has {raw_train_shape[0]} rows but y_train has {y_train_arr.shape[0]}."
        )
    if raw_test_shape[0] != y_test_arr.shape[0]:
        raise ValueError(
            f"Row mismatch: X_test has {raw_test_shape[0]} rows but y_test has {y_test_arr.shape[0]}."
        )
    if batch_labels_train is None:
        batch_train_arr = None
    else:
        batch_train_arr = np.asarray(list(batch_labels_train), dtype=object).ravel()
        if int(batch_train_arr.size) != int(raw_train_shape[0]):
            raise ValueError(
                f"batch_labels_train has {batch_train_arr.size} rows but X_train has {raw_train_shape[0]}."
            )
    if batch_labels_test is None:
        batch_test_arr = None
    else:
        batch_test_arr = np.asarray(list(batch_labels_test), dtype=object).ravel()
        if int(batch_test_arr.size) != int(raw_test_shape[0]):
            raise ValueError(
                f"batch_labels_test has {batch_test_arr.size} rows but X_test has {raw_test_shape[0]}."
            )
    if bool(
        getattr(
            pipeline._classification_cfg(),
            "native_categorical_stage2_enabled",
            False,
        )
    ):
        if not typed_requested:
            raise TypedInputCapabilityError(
                "native_stage2_typed_input_required",
                "Native categorical Stage-2 routing requires the opt-in typed DataFrame boundary.",
                diagnostics={"typed_requested": False},
            )
        if bool(is_sparse_input(X_train)) or bool(is_sparse_input(X_test)):
            raise TypedInputCapabilityError(
                "native_stage2_sparse_unavailable",
                "Native categorical Stage-2 routing does not support sparse input.",
            )
    (
        full_resampling_context,
        fit_resampling_context,
        outer_split_plan,
        train_idx_out,
        test_idx_out,
    ) = pipeline._prepare_pre_split_resampling(
        y_train=y_train_arr,
        y_test=y_test_arr,
        split_indices_train=split_indices_train,
        split_indices_test=split_indices_test,
        batch_labels_train=batch_train_arr,
        batch_labels_test=batch_test_arr,
        sample_weight_train=sample_weight_train,
        sample_weight_test=sample_weight_test,
        resampling_context=resampling_context,
        resolved_outer_split=resolved_outer_split,
    )
    pipeline._active_resampling_plans: Dict[str, Any] = {}
    pipeline._active_fit_resampling_context = fit_resampling_context
    classifier_fold_factory = pipeline._classifier_fold_factory(
        X_train, y_train_arr, seed, fit_resampling_context, dataset_name,
        typed=typed_requested, batches=batch_train_arr,
    )
    discoveries = pipeline._full_family_ebh(X_train, y_train_arr, fit_resampling_context, batch_labels_train)
    pipeline._active_fs_resampling_context = None
    pipeline._typed_feature_selector_runtime: FeatureSelectorRuntimeFacts | None = None
    pipeline._typed_feature_selector_admission: Dict[str, Any] = {}
    nested_pairing_raw_context = pipeline._prepare_nested_pairing_raw_context(
        X_train=X_train,
        y_train=y_train_arr,
        schema=schema,
        batch_labels=batch_train_arr,
        fit_resampling_context=fit_resampling_context,
        dataset_name=dataset_name,
        seed=seed,
        configured_methods=tuple(str(method) for method in pipeline.config.enabled_methods),
        reentrancy_guard=bool(_nested_pairing_reentrancy),
    )
    typed_preprocessor: FoldLocalPreprocessor | None = None
    source_input_schema: DatasetSchema | None = None
    model_input_schema: DatasetSchema | None = None
    typed_preprocessing: Dict[str, Any] = {}
    if typed_requested:
        (
            X_train_arr,
            X_test_arr,
            typed_preprocessor,
            typed_preprocessing,
        ) = pipeline._prepare_typed_train_test_inputs(
            X_train=X_train,
            X_test=X_test,
            schema=schema,
        )
        source_input_schema = typed_preprocessor.input_schema_
        model_input_schema = typed_preprocessor.get_output_schema(
            output_mode="numeric"
        )
    else:
        X_train_arr = np.asarray(X_train, dtype=float)
        X_test_arr = np.asarray(X_test, dtype=float)
        if grouped_ids is not None:
            source_input_schema = DatasetSchema.from_input(X_train)
            model_input_schema = source_input_schema

    if X_train_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_train, got shape {X_train_arr.shape}")
    if X_test_arr.ndim != 2:
        raise ValueError(f"Expected 2D X_test, got shape {X_test_arr.shape}")
    if X_train_arr.shape[1] != X_test_arr.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: X_train has {X_train_arr.shape[1]} "
            f"features but X_test has {X_test_arr.shape[1]}."
        )
    if X_train_arr.shape[0] != y_train_arr.shape[0]:
        raise ValueError(
            f"Row mismatch: X_train has {X_train_arr.shape[0]} rows but y_train has {y_train_arr.shape[0]}."
        )
    if X_test_arr.shape[0] != y_test_arr.shape[0]:
        raise ValueError(
            f"Row mismatch: X_test has {X_test_arr.shape[0]} rows but y_test has {y_test_arr.shape[0]}."
        )
    fit_sample_weight = (
        None
        if not fit_resampling_context.sample_weights
        else np.asarray(
            coerce_sample_weights(
                fit_resampling_context.sample_weights,
                n_rows=int(y_train_arr.size),
                field_name="fit_sample_weights",
                require_positive_mass=True,
            ),
            dtype=float,
        )
    )
    test_sample_weight = (
        None
        if not full_resampling_context.sample_weights
        else np.asarray(
            coerce_sample_weights(
                tuple(
                    full_resampling_context.sample_weights[index]
                    for index in outer_split_plan.primary.test_indices
                ),
                n_rows=int(y_test_arr.size),
                field_name="test_sample_weights",
                require_positive_mass=True,
            ),
            dtype=float,
        )
    )
    pipeline._sample_weight_provenance = {
        "sample_weight_requested": bool(fit_sample_weight is not None),
        "sample_weight_feature_selection_consumed": False,
        "sample_weight_stage2_fit_consumed": False,
        "sample_weight_stage2_cv_consumed": False,
        "sample_weight_posthoc_calibration_consumed": False,
        "sample_weight_metrics_consumed": bool(test_sample_weight is not None),
    }
    pipeline._typed_feature_selector_sample_weight_requested = bool(
        fit_sample_weight is not None
    )
    if typed_requested:
        pipeline._typed_feature_selector_runtime = FeatureSelectorRuntimeFacts(
            input_is_sparse=bool(is_sparse_input(X_train)),
            input_has_categorical=bool(
                source_input_schema is not None
                and any(
                    feature.role is FeatureRole.CATEGORICAL
                    for feature in source_input_schema.features
                )
            ),
            input_has_missing=bool(
                typed_preprocessor is not None
                and getattr(typed_preprocessor, "input_has_missing_", False)
            ),
            # Feature selection remains intentionally unweighted.  The
            # Stage-2 classifier contract records its separate consumption.
            sample_weight_requested=False,
            structured_resampling_requested=(
                fit_resampling_context.policy.kind != "iid"
            ),
            fold_local_adapter=str(
                typed_preprocessing.get("adapter", "numeric") or "numeric"
            ),
            structured_output_required=False,
        )
    native_stage2_context = pipeline._prepare_native_categorical_stage2_context(
        typed_requested=typed_requested,
        preprocessor=typed_preprocessor,
        X_train=X_train,
        X_test=X_test,
        source_schema=source_input_schema,
        fit_resampling_context=fit_resampling_context,
        sample_weight_requested=bool(fit_sample_weight is not None),
    )
    if native_stage2_context is not None:
        typed_preprocessing.setdefault("preprocessor", {})[
            "native_categorical_route"
        ] = {
            "available": True,
            "status": "context_prepared_before_selector_cv",
            "reason": "selected_view_pending_numeric_feature_selection",
            "pipeline_route": "native_categorical_singleton_pending_selection",
            "adapter_identity": native_stage2_context.adapter.adapter_identity,
            "canonical_name": native_stage2_context.classifier_name,
            "source_schema_fingerprint": native_stage2_context.bridge.source_schema_fingerprint,
            "numeric_schema_fingerprint": native_stage2_context.bridge.numeric_schema_fingerprint,
            "native_schema_fingerprint": native_stage2_context.bridge.native_schema_fingerprint,
        }
    if fit_resampling_context.policy.kind != "iid":
        dist_cfg = getattr(pipeline, "dist_fitter", None)
        dist_cfg = getattr(dist_cfg, "config", pipeline.config.dist_config)
        if bool(getattr(dist_cfg, "use_cv", False)):
            require_supported_resampling(
                fit_resampling_context,
                callsite="distribution_selector_cv_after_finite_filter",
                supported_policies=tuple(),
            )
        if bool(getattr(dist_cfg, "mnpo_include_preq", False)):
            require_supported_resampling(
                fit_resampling_context,
                callsite="distribution_selector_preq_after_finite_filter",
                supported_policies=tuple(),
            )
    if full_resampling_context.batch_ids:
        expected_train_batch = tuple(
            full_resampling_context.batch_ids[index]
            for index in outer_split_plan.primary.train_indices
        )
        expected_test_batch = tuple(
            full_resampling_context.batch_ids[index]
            for index in outer_split_plan.primary.test_indices
        )
        if batch_train_arr is not None and tuple(
            typed_scalar_key(value) for value in batch_train_arr.tolist()
        ) != tuple(typed_scalar_key(value) for value in expected_train_batch):
            raise ResamplingContractError(
                "batch_labels_train is not aligned with the resolved split context.",
                code="batch_identity_mismatch",
                diagnostics={"partition": "train", "n_rows": len(expected_train_batch)},
            )
        if batch_test_arr is not None and tuple(
            typed_scalar_key(value) for value in batch_test_arr.tolist()
        ) != tuple(typed_scalar_key(value) for value in expected_test_batch):
            raise ResamplingContractError(
                "batch_labels_test is not aligned with the resolved split context.",
                code="batch_identity_mismatch",
                diagnostics={"partition": "test", "n_rows": len(expected_test_batch)},
            )

    if _meta_learning_resolution is None:
        active_config, meta_learning_resolution = pipeline._resolve_meta_learning_runtime_config(
            X_train_arr,
            y_train_arr,
        )
        if active_config is not None:
            if typed_requested:
                raise TypedInputCapabilityError(
                    "typed_meta_learning_runtime_unavailable",
                    "The meta-learning runtime overlay cannot yet preserve the "
                    "fitted typed preprocessor and its lineage. Disable the overlay "
                    "or use the legacy numeric input route until #236 provides a "
                    "replayable fitted bundle.",
                    diagnostics={
                        "source_schema_fingerprint": (
                            ""
                            if source_input_schema is None
                            else source_input_schema.fingerprint
                        ),
                    },
                )
            delegated = pipeline._new_pipeline(active_config)
            return delegated.run_pre_split(
                X_train=X_train_arr,
                y_train=y_train_arr,
                X_test=X_test_arr,
                y_test=y_test_arr,
                dataset_name=dataset_name,
                seed=seed,
                # The resolved plan indexes positions in its full-row
                # context.  The caller may instead have supplied durable
                # external row IDs, which are only appropriate at the
                # public boundary and would fail the delegated contract.
                split_indices_train=outer_split_plan.primary.train_indices,
                split_indices_test=outer_split_plan.primary.test_indices,
                batch_labels_train=batch_train_arr,
                batch_labels_test=batch_test_arr,
                sample_weight_train=fit_sample_weight,
                sample_weight_test=test_sample_weight,
                resampling_context=full_resampling_context,
                resolved_outer_split=outer_split_plan,
                capture_artifacts=bool(capture_artifacts),
                capture_diagnostics=bool(capture_diagnostics),
                _meta_learning_resolution=meta_learning_resolution,
            )
    meta_learning_resolution = dict(_meta_learning_resolution or {})

    n_total = int(full_resampling_context.n_rows)
    n_features = int(X_train_arr.shape[1])

    raw_fold_scope = None
    if raw_fold_config is not None:
        if typed_requested:
            from tabnetics.feature_selection.candidate_preparation import (
                FoldCandidateContractError,
            )
            raise FoldCandidateContractError("raw_fold_typed_input_unsupported")
        raw_fold_scope = RawNumericFitScope(
            raw_fold_config, X_train_arr, y_train_arr, seed=seed, context=fit_resampling_context,
            feature_names=(grouped_ids if grouped_ids is not None else
                           source_input_schema.feature_names if source_input_schema is not None
                           else tuple(f"f{i}" for i in range(X_train_arr.shape[1]))),
            dataset_name=dataset_name,
        )
    median_stage, X_train_imp = MedianStage.fit(
        X_train_arr, keep_empty_features=grouped_ids is not None,
    )
    imputer = median_stage.estimator
    X_test_imp = median_stage.transform(X_test_arr)

    study_train, study_test = batch_train_arr, batch_test_arr
    study_key = pipeline.config.multiomics_study_key
    if (pipeline.config.multiomics_adapter != "none" and pipeline.config.multiomics_integrator in {"mint", "mint_inductive"}
            and study_key != "batch_ids"):
        study_labels = getattr(full_resampling_context, study_key)
        if not study_labels:
            raise ValueError(f"multiomics_study_key={study_key!r} requires aligned resampling context metadata")
        study_train = np.asarray(getattr(fit_resampling_context, study_key), dtype=object)
        study_test = np.asarray(study_labels, dtype=object)[list(outer_split_plan.primary.test_indices)]
    X_train_imp, X_test_imp, multiomics_meta = pipeline._apply_multiomics_adapter_train_test(
        X_train_imp,
        y_train_arr,
        X_test_imp,
        seed=seed,
        batch_labels_train=study_train,
        batch_labels_test=study_test,
    )

    batch_model, batch_fit_meta = fit_batch_correction_model(
        X_train_imp,
        batch_labels=batch_train_arr,
        mode=str(getattr(pipeline.config, "batch_correction", "none") or "none"),
        combat_prior_strength=float(
            getattr(pipeline.config, "batch_correction_combat_prior_strength", 8.0) or 8.0
        ),
        cdf_center_n_quantiles=int(
            getattr(pipeline.config, "batch_correction_cdf_n_quantiles", 33) or 33
        ),
        cdf_center_clip_quantiles=(
            float(getattr(pipeline.config, "batch_correction_cdf_clip_low", 0.01) or 0.01),
            float(getattr(pipeline.config, "batch_correction_cdf_clip_high", 0.99) or 0.99),
        ),
    )
    X_train_imp, X_test_imp, batch_apply_meta = apply_batch_correction_model(
        X_train_imp,
        X_test_imp,
        model=batch_model,
        batch_labels_train=batch_train_arr,
        batch_labels_test=batch_test_arr,
    )

    X_train_model_input, X_test_model_input, face_meta = pipeline._maybe_apply_face_domain_projection(
        X_train_imp=X_train_imp,
        y_train=y_train_arr,
        X_test_imp=X_test_imp,
        dataset_name=str(dataset_name),
        seed=seed,
    )

    X_train_model_input, X_test_model_input, ratio_meta = pipeline._ratio_feature_generation(
        X_train_imp=X_train_model_input,
        y_train=y_train_arr,
        X_test_imp=X_test_model_input,
        seed=seed,
        face_projection_applied=bool(face_meta.get("face_projection_applied", False)),
    )

    identity_breaks: List[str] = []
    if bool(face_meta.get("face_projection_applied", False)):
        identity_breaks.append("face_projection")
    if bool(ratio_meta.get("ratio_features_applied", False)):
        identity_breaks.append("ratio_generation")
    if bool(multiomics_meta.get("multiomics_adapter_applied", False)):
        identity_breaks.append("multiomics_adapter")
    if int(X_train_model_input.shape[1]) != int(n_features):
        identity_breaks.append("feature_width_changed")
    if pipeline._df_stage_position() != "after_fs" and str(
        getattr(pipeline.config, "folding_method", "pls_da") or "pls_da"
    ).strip().lower() != "none":
        identity_breaks.append("pre_fs_folding")

    numeric_base = fit_numeric_base(
        pipeline, X_train_model_input, X_test_model_input, y_train_arr, seed, rng,
        measure_time=True,
    )
    scaler_base = numeric_base.scaler
    df_stage_position = pipeline._df_stage_position()
    dist_meta = numeric_base.metadata
    dist_summaries = numeric_base.summaries
    dist_time_sec = numeric_base.distribution_seconds

    fs_start = pipeline._timer()
    folding_prefilter_k = getattr(pipeline.config, "folding_prefilter_k", None)
    prefilter_top_k_override = None
    if str(getattr(pipeline.config, "folding_method", "pls_da") or "pls_da").strip().lower() != "none":
        if folding_prefilter_k is not None:
            try:
                prefilter_top_k_override = int(max(1, int(folding_prefilter_k)))
            except Exception:
                prefilter_top_k_override = None
    numeric_routing = fit_numeric_routing(
        pipeline, numeric_base, y_train_arr, seed,
        top_k_override=prefilter_top_k_override, feature_ids=grouped_ids,
    )
    X_train_fs_input = numeric_routing.train
    X_test_fs_input = numeric_routing.apply
    prefilter_idx = numeric_routing.prefilter_indices
    if native_stage2_context is not None:
        native_stage2_context = native_stage2_context.with_selector_numeric_positions(
            np.asarray(prefilter_idx, dtype=int).ravel().tolist()
        )
    post_df_source_raw_train = numeric_routing.raw_train
    post_df_source_raw_test = numeric_routing.raw_apply
    post_df_source_base_train = numeric_routing.base_train
    post_df_source_base_test = numeric_routing.base_apply
    post_df_source_space = numeric_routing.source_space
    folding_meta = numeric_routing.folding_metadata

    if fit_resampling_context.policy.kind == "iid":
        fs_idx_local = pipeline._sample_fs_indices(
            y_train_arr,
            fs_fraction=pipeline.config.fs_fraction,
            seed=seed,
            use_balanced=pipeline.config.use_balanced_fs_subsample,
            min_per_class=pipeline.config.fs_min_per_class,
        )
    else:
        fs_idx_local = np.asarray(
            resolve_fit_subsample(
                fit_resampling_context,
                y_train_arr,
                fraction=float(pipeline.config.fs_fraction),
                seed=int(seed),
                balanced=bool(pipeline.config.use_balanced_fs_subsample),
                min_per_class=int(pipeline.config.fs_min_per_class),
            ),
            dtype=int,
        )
    fs_resampling_context = fit_resampling_context.take(
        fs_idx_local,
        parent_split_fingerprint=outer_split_plan.primary.fingerprint,
    )
    X_fs = X_train_fs_input[fs_idx_local]
    y_fs = y_train_arr[fs_idx_local]

    raw_fold_provider = None if raw_fold_scope is None else raw_fold_scope.bind(
        fs_idx_local, parent_split_fingerprint=fs_resampling_context.parent_split_fingerprint,
    )
    with raw_fold_provider_scope(pipeline, raw_fold_provider), pipeline._classifier_fold_context(classifier_fold_factory):
        fs_result = pipeline._run_feature_selection(
            X_fs,
            y_fs,
            X_train_fs_input,
            X_test_fs_input,
            y_train_arr,
            y_test_arr,
            seed,
            selector_feature_ids=(None if grouped_ids is None else mapped_ids(grouped_ids, prefilter_idx, name="P", output_width=X_fs.shape[1])),
            dataset_name=str(dataset_name),
            fit_resampling_context=fit_resampling_context,
            fs_resampling_context=fs_resampling_context,
            post_df_source_raw_train=post_df_source_raw_train,
            post_df_source_raw_test=post_df_source_raw_test,
            post_df_source_base_train=post_df_source_base_train,
            post_df_source_base_test=post_df_source_base_test,
            post_df_source_space=post_df_source_space,
            sample_weight_train=fit_sample_weight,
            sample_weight_test=test_sample_weight,
            native_stage2_context=native_stage2_context,
            nested_pairing_raw_context=nested_pairing_raw_context,
            capture_evaluation_predictions=bool(_capture_evaluation_predictions),
        )
    # Nested BBC consumes this through an internal callback while the clone
    # is still on the stack. It is never placed on PipelineRunResult.
    evaluation_prediction_capture = fs_result.pop(
        "_evaluation_prediction_capture", None
    )
    if bool(_capture_evaluation_predictions):
        if not isinstance(evaluation_prediction_capture, Mapping):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_capture_missing",
                "The requested private nested-evaluation capture was not produced.",
            )
        if not callable(_evaluation_prediction_sink):
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_sink_missing",
                "Private nested-evaluation capture requires an in-memory callback sink.",
            )
        try:
            _evaluation_prediction_sink(evaluation_prediction_capture)
        except NestedPairingEvaluationError:
            raise
        except Exception as exc:
            raise NestedPairingEvaluationError(
                "nested_pairing_prediction_sink_failed",
                "The private nested-evaluation callback rejected a fold capture.",
                diagnostics={"exception_type": type(exc).__name__},
            ) from exc
    native_stage2_route = dict(fs_result.get("native_stage2_route") or {})
    if typed_preprocessor is not None and native_stage2_route:
        typed_preprocessing.setdefault("preprocessor", {})[
            "native_categorical_route"
        ] = _json_safe(native_stage2_route)
    fs_time_sec = float(pipeline._timer() - fs_start)
    late_folding_meta = dict(fs_result.pop("_folding_meta", {}) or {})
    late_folding_state = dict(fs_result.pop("_folding_state", {}) or {})
    if df_stage_position == "after_fs":
        dist_summaries = list(fs_result.pop("_post_df_summaries", []) or [])
        post_df_meta = dict(fs_result.pop("_post_df_meta", {}) or {})
        folding_meta = late_folding_meta
        pipeline._last_folding_state = dict(late_folding_state or {})
        dist_meta = pipeline._annotate_distribution_stage_meta(
            post_df_meta,
            stage_position="after_fs",
            source_space=str(post_df_meta.get("df_stage_source_space", post_df_source_space)),
        )
        dist_time_sec = float(fs_result.pop("_post_df_time_sec", 0.0) or 0.0)
        fs_time_sec = float(max(0.0, fs_time_sec - dist_time_sec))

    selected_local = np.asarray(fs_result["selected_indices"], dtype=int)
    selected_model_input_indices: Tuple[int, ...] = tuple()
    if bool(face_meta.get("face_projection_applied", False)) or (
        df_stage_position != "after_fs" and bool(folding_meta.get("folding_applied", False))
    ):
        selected_original = tuple()
    else:
        active_input_indices = np.asarray(
            fs_result.get(
                "variance_floor_active_input_indices",
                np.arange(len(prefilter_idx), dtype=int),
            ),
            dtype=int,
        ).ravel()
        selected_model_input_indices = tuple(
            int(prefilter_idx[active_input_indices[index]])
            for index in selected_local
            if 0 <= index < active_input_indices.size
            and 0 <= active_input_indices[index] < len(prefilter_idx)
        )
        selected_original = selected_model_input_indices
        # The downstream classifier receives this final set, which can
        # differ from the selector's pre-cap/top-k count in every arm.
        # Emit a count that is cryptographically consistent with the
        # original-index identity recorded alongside the result.
        fs_result["selected_features"] = len(selected_model_input_indices)

    if raw_fold_scope is not None and selected_model_input_indices:
        selected_model_input_indices = tuple(
            median_stage.source_positions[index] for index in selected_model_input_indices
        )
        selected_original = selected_model_input_indices
    selected_feature_schema: Dict[str, Any] = {}
    if model_input_schema is not None:
        pipeline_preserves_model_identity = not bool(identity_breaks) or (
            raw_fold_scope is not None and bool(selected_model_input_indices)
        )
        source_to_model_identity = bool(
            source_input_schema is not None
            and source_input_schema.n_features == model_input_schema.n_features
            and source_input_schema.feature_names == model_input_schema.feature_names
        )
        if pipeline_preserves_model_identity and selected_model_input_indices:
            try:
                selected_feature_schema = model_input_schema.select(
                    selected_model_input_indices,
                    operation="feature_selection_output",
                ).to_record()
            except (SchemaContractError, ValueError, IndexError) as exc:
                selected_feature_schema = {
                    "status": "unavailable",
                    "reason": str(type(exc).__name__),
                }
        elif not pipeline_preserves_model_identity:
            selected_feature_schema = {
                "status": "unavailable",
                "reason": "pipeline_feature_identity_changed",
                "identity_breaks": list(identity_breaks),
            }
        if not source_to_model_identity:
            # The legacy integer field cannot represent one-to-many text/date
            # expansion or dropped non-model columns. Preserve only the richer
            # model-input schema instead of reporting a false raw-column index.
            selected_original = tuple()

    grouped_run_identity = None
    if grouped_ids is not None:
        grouped_run_identity = build_grouped_identity(
            SimpleNamespace(
                n_input_features=n_features, selector=fs_result["_fitted_selector"],
                prefilter_indices=prefilter_idx,
                variance_keep_indices=fs_result["variance_floor_active_input_indices"],
            ), input_feature_ids=grouped_ids, model_input_feature_ids=model_input_schema.feature_names,
            protected_feature_ids=pipeline.config.fs_correlation_protected_feature_ids,
        )
    snapshot = pipeline._config_snapshot()
    snapshot.update(pipeline._feature_budget_snapshot(fs_result, selected_original))
    if raw_fold_provider is not None:
        snapshot["upstream_fold_contract"] = raw_fold_provider.diagnostics()
        outer_axis = numeric_axis(
            median_stage, numeric_routing, fs_result["variance_floor_active_input_indices"],
            snapshot["upstream_fold_contract"]["outer_training_sha256"],
        )
        snapshot["upstream_outer_selected_lineage"] = [
            vars(outer_axis[int(index)]) for index in selected_local
        ]
    if grouped_run_identity is not None:
        snapshot["grouped_execution"] = grouped_run_identity.aggregate_record()
    sample_weight_requested = bool(fit_sample_weight is not None)
    resampling_trace = {
        "schema_version": "1.0",
        "full_context": full_resampling_context.to_metadata(
            sample_weights_consumed=sample_weight_requested,
            sample_weight_usage=(
                "stage2_fit_calibration_and_metrics"
                if sample_weight_requested
                else "not_consumed"
            ),
        ),
        "fit_context": fit_resampling_context.to_metadata(
            sample_weights_consumed=sample_weight_requested,
            sample_weight_usage=(
                "stage2_cv_fit_and_calibration"
                if sample_weight_requested
                else "not_consumed"
            ),
        ),
        "outer_plan": outer_split_plan.to_metadata(),
        "inner_plans": dict(
            getattr(pipeline, "_active_resampling_plans", {}) or {}
        ),
    }
    if discoveries is not None:
        indices = selected_original if not identity_breaks else None
        snapshot["full_family_ebh"] = discoveries.to_record(indices or None)
    snapshot["resampling"] = _json_safe(resampling_trace)
    snapshot["sample_weight_provenance"] = _json_safe(
        fs_result.get("sample_weight_provenance", {})
    )
    if source_input_schema is not None and model_input_schema is not None:
        snapshot["typed_preprocessing"] = _json_safe(typed_preprocessing)
        snapshot["input_schema"] = source_input_schema.to_record()
        snapshot["model_input_schema"] = model_input_schema.to_record()
        snapshot["selected_feature_schema"] = _json_safe(selected_feature_schema)
        snapshot["selected_model_input_indices"] = [
            int(index) for index in selected_model_input_indices
        ]
        snapshot["typed_feature_selector_admission"] = _json_safe(
            fs_result.get("typed_feature_selector_admission", {})
        )
        if native_stage2_route:
            snapshot["native_categorical_stage2_route"] = _json_safe(
                native_stage2_route
            )
    snapshot["df_stage_position_effective"] = str(dist_meta.get("df_stage_position", df_stage_position))
    snapshot["df_stage_source_space"] = str(dist_meta.get("df_stage_source_space", "model_input"))
    pipeline._record_selection_metadata(snapshot, fs_result)
    for key, val in face_meta.items():
        snapshot[str(key)] = val
    for key, val in ratio_meta.items():
        snapshot[str(key)] = val
    for key, val in folding_meta.items():
        snapshot[str(key)] = val
    for key, val in multiomics_meta.items():
        snapshot[str(key)] = val
    snapshot["batch_resampling"] = pipeline._batch_metadata(fit_resampling_context, batch_train_arr is not None)
    for key, val in batch_fit_meta.items():
        snapshot[str(key)] = val
    for key, val in batch_apply_meta.items():
        snapshot[str(key)] = val
    for key, val in meta_learning_resolution.items():
        snapshot[str(key)] = val

    model_bundle: Dict[str, Any] = {}
    if bool(capture_artifacts):
        try:
            if typed_preprocessor is not None:
                raise TypedInputCapabilityError(
                    "typed_inference_bundle_pending",
                    "The current reproducible bundle accepts only the legacy "
                    "numeric matrix. A typed fitted preprocessor must be packaged "
                    "with the final estimator by the #236 inference-bundle work.",
                )
            stage2_ratio_meta = {
                str(k): v
                for k, v in fs_result.items()
                if str(k).startswith("stage2_ratio_")
            }
            face_state = dict(pipeline._last_face_projection_state or {})
            folding_state = dict(pipeline._last_folding_state or {})
            fitted_selector = fs_result.get("_fitted_selector")
            fitted_model = fs_result.get("_fitted_model")
            if fitted_selector is None or fitted_model is None:
                raise RuntimeError("Missing fitted selector/model state from feature-selection stage.")
            model_bundle_obj = runtime_model_type(
                grouped_identity=grouped_run_identity,
                n_input_features=int(n_features),
                imputer=imputer,
                batch_model=batch_model if isinstance(batch_model, dict) else None,
                face_meta=face_meta,
                face_pca=face_state.get("pca_model"),
                face_lda=face_state.get("lda_model"),
                ratio_meta=ratio_meta,
                scaler_base=scaler_base,
                distribution_plan=dict(pipeline._last_distribution_plan or {}),
                prefilter_indices=tuple(int(i) for i in np.asarray(prefilter_idx, dtype=int).ravel().tolist()),
                folding_meta=folding_meta,
                folding_transformer=folding_state.get("transformer"),
                folding_standardize_mean=folding_state.get("standardize_mean"),
                folding_standardize_scale=folding_state.get("standardize_scale"),
                selector=fitted_selector,
                stage2_ratio_meta=stage2_ratio_meta,
                classifier_model=fitted_model,
                variance_keep_indices=tuple(
                    int(value)
                    for value in np.asarray(
                        fs_result.get(
                            "variance_floor_active_input_indices",
                            tuple(),
                        ),
                        dtype=int,
                    ).ravel().tolist()
                ),
                metadata={
                    "dataset_name": str(dataset_name),
                    "seed": int(seed),
                    "n_train": int(X_train_arr.shape[0]),
                    "n_test": int(X_test_arr.shape[0]),
                    "model_name": str(fs_result.get("model_name", "")),
                    "selected_features_count": int(fs_result.get("selected_features", 0) or 0),
                    "selected_feature_indices_original": [
                        int(i) for i in tuple(selected_original)
                    ],
                    "resampling": _json_safe(resampling_trace),
                    "classification_selected_identity": _json_safe(
                        fs_result.get("classification_selected_identity", {})
                    ),
                    "classification_base_fitted_descriptor": _json_safe(
                        fs_result.get("classification_base_fitted_descriptor", {})
                    ),
                    "classification_final_fitted_descriptor": _json_safe(
                        fs_result.get("classification_final_fitted_descriptor", {})
                    ),
                    "classification_fitted_probability_kind": str(
                        fs_result.get(
                            "classification_fitted_probability_kind",
                            "unknown",
                        )
                    ),
                    "classification_fitted_probability_source": str(
                        fs_result.get(
                            "classification_fitted_probability_source",
                            "unavailable",
                        )
                    ),
                },
            )
            model_bundle = model_bundle_obj.to_json_dict()
        except Exception as exc:
            if grouped_ids is not None:
                raise
            model_bundle = {
                "schema_version": "1.0",
                "artifact_type": "df_fs_model_bundle",
                "artifact_error": str(type(exc).__name__),
                "artifact_error_message": str(exc),
                "dataset_name": str(dataset_name),
                "seed": int(seed),
            }

    run_diagnostics: Dict[str, Any] = {
        "schema_version": "1.0",
        "artifact_type": "df_fs_resampling_trace",
        "dataset_name": str(dataset_name),
        "seed": int(seed),
        "resampling": _json_safe(resampling_trace),
    }
    if bool(capture_diagnostics):
        classifier_oracle_meta: Dict[str, Any] = {}
        for key, val in fs_result.items():
            key_s = str(key)
            if key_s.startswith("_"):
                continue
            if (
                key_s.startswith("model_cv_")
                or key_s.startswith("classification_")
                or key_s.startswith("mnpo_")
                or key_s.startswith("maqc_pairing_")
            ):
                classifier_oracle_meta[key_s] = _json_safe(val)
        if isinstance(fs_result.get("native_stage2_route"), Mapping):
            classifier_oracle_meta["native_categorical_stage2_route"] = (
                _json_safe(fs_result["native_stage2_route"])
            )

        run_diagnostics = _json_safe({
            "schema_version": "1.0",
            "artifact_type": "df_fs_run_diagnostics",
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "dataset_name": str(dataset_name),
            "seed": int(seed),
            "resampling": _json_safe(resampling_trace),
            "split": {
                "train_indices": [int(i) for i in train_idx_out],
                "test_indices": [int(i) for i in test_idx_out],
                "n_train": int(X_train_arr.shape[0]),
                "n_test": int(X_test_arr.shape[0]),
            },
            "metrics": {
                "accuracy": float(fs_result.get("accuracy", float("nan"))),
                "balanced_accuracy": float(fs_result.get("balanced_accuracy", float("nan"))),
                "macro_f1": float(fs_result.get("macro_f1", float("nan"))),
                "hybrid_score": float(fs_result.get("hybrid_score", float("nan"))),
                "roc_auc": float(fs_result.get("roc_auc", float("nan"))),
                "log_loss": float(fs_result.get("log_loss", float("nan"))),
                "model_name": str(fs_result.get("model_name", "")),
            },
            "timing_seconds": {
                "distribution_fit": float(dist_time_sec),
                "feature_selection_plus_classification": float(fs_time_sec),
                "distribution_transform_only": float(dist_meta.get("transform_time_sec", 0.0) or 0.0),
            },
            "pipeline_stages": {
                "imputation": {
                    "strategy": "median",
                    "statistics": _json_safe(np.asarray(getattr(imputer, "statistics_", np.array([])), dtype=float)),
                },
                "batch_correction_fit": _json_safe(batch_fit_meta),
                "batch_correction_apply": _json_safe(batch_apply_meta),
                "face_projection": _json_safe(face_meta),
                "ratio_stage1": _json_safe(ratio_meta),
                "distribution_stage": {
                    "summary": _json_safe(dist_meta),
                    "transform_plan": _json_safe(dict(pipeline._last_distribution_plan or {})),
                    "feature_summaries": [
                        pipeline._distribution_record(summary) for summary in list(dist_summaries or [])
                    ],
                },
                "prefilter": {
                    "selected_indices_after_prefilter": [
                        int(i) for i in np.asarray(prefilter_idx, dtype=int).ravel().tolist()
                    ],
                    "selected_count": int(np.asarray(prefilter_idx, dtype=int).size),
                },
                "folding_stage": _json_safe(folding_meta),
                "feature_selection": {
                    "selected_indices_local": [
                        int(i) for i in np.asarray(fs_result.get("selected_indices", tuple()), dtype=int).ravel().tolist()
                    ],
                    "selected_indices_original": [int(i) for i in tuple(selected_original)],
                    "selection_summary": _json_safe(fs_result.get("fs_selection_summary", {})),
                    "detailed": _json_safe(fs_result.get("fs_diagnostics", {})),
                },
                "classifier_selection": _json_safe(classifier_oracle_meta),
            },
        })

    if source_input_schema is not None and model_input_schema is not None:
        run_diagnostics["typed_input"] = _json_safe(
            {
                "preprocessing": typed_preprocessing,
                "input_schema": source_input_schema.to_record(),
                "model_input_schema": model_input_schema.to_record(),
                "selected_feature_schema": selected_feature_schema,
                "selected_model_input_indices": [
                    int(index) for index in selected_model_input_indices
                ],
                "feature_selector_admission": fs_result.get(
                    "typed_feature_selector_admission", {}
                ),
            }
        )

    return result_type(
        dataset_name=str(dataset_name),
        seed=seed,
        n_samples_total=n_total,
        n_features_total=(
            int(source_input_schema.n_features)
            if source_input_schema is not None
            else n_features
        ),
        n_train=int(X_train_arr.shape[0]),
        n_test=int(X_test_arr.shape[0]),
        n_fs_subset=int(len(fs_idx_local)),
        accuracy=float(fs_result["accuracy"]),
        balanced_accuracy=float(fs_result["balanced_accuracy"]),
        macro_f1=float(fs_result["macro_f1"]),
        hybrid_score=float(fs_result["hybrid_score"]),
        roc_auc=float(fs_result.get("roc_auc", float("nan"))),
        log_loss=float(fs_result.get("log_loss", float("nan"))),
        roc_curve_type=str(fs_result.get("roc_curve_type", "unavailable")),
        roc_auc_source=str(fs_result.get("roc_auc_source", "unavailable")),
        roc_curve_points=tuple(
            (
                float(pt[0]),
                float(pt[1]),
            )
            for pt in (fs_result.get("roc_curve_points") or tuple())
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ),
        roc_curves_by_method=dict(fs_result.get("roc_curves_by_method") or {}),
        selected_features_count=int(fs_result["selected_features"]),
        selected_feature_indices_original=selected_original,
        model_name=str(fs_result["model_name"]),
        fs_time_sec=float(fs_time_sec),
        selector_time_sec=fs_result.get("selector_time_sec"),
        dist_time_sec=float(dist_time_sec),
        transform_time_sec=float(dist_meta["transform_time_sec"]),
        n_dist_features_fitted=int(dist_meta["n_fitted"]),
        n_dist_features_transformed=int(dist_meta["n_transformed"]),
        n_dist_rejected=int(dist_meta["n_rejected"]),
        n_dist_skipped_unreliable=int(dist_meta["n_skipped_unreliable"]),
        n_dist_skipped_block_cv=int(dist_meta["n_skipped_block_cv"]),
        n_low_gof_downweighted=int(dist_meta["n_downweighted"]),
        mean_dist_stability_weight=float(dist_meta["mean_stability_weight"]),
        cdf_block_gating_time_sec=float(dist_meta["cdf_block_gating_time_sec"]),
        cdf_block_gating_budget_hit=bool(dist_meta["cdf_block_gating_budget_hit"]),
        cdf_block_gating_blocks_evaluated=int(dist_meta["cdf_block_gating_blocks_evaluated"]),
        cdf_block_gating_blocks_applied=int(dist_meta["cdf_block_gating_blocks_applied"]),
        split_indices_train=train_idx_out,
        split_indices_test=test_idx_out,
        distribution_summaries=dist_summaries,
        config_snapshot=snapshot,
        model_bundle=model_bundle,
        run_diagnostics=run_diagnostics,
        classification_fitted_probability_kind=str(
            fs_result.get("classification_fitted_probability_kind", "unknown")
        ),
        classification_fitted_probability_source=str(
            fs_result.get(
                "classification_fitted_probability_source", "unavailable"
            )
        ),
        classification_final_fitted_descriptor=dict(
            fs_result.get("classification_final_fitted_descriptor") or {}
        ),
        resampling_context_fingerprint=str(full_resampling_context.fingerprint),
        fit_context_fingerprint=str(fit_resampling_context.fingerprint),
        outer_split_fingerprint=str(outer_split_plan.primary.fingerprint),
        resampling_policy=_json_safe(full_resampling_context.policy.to_record()),
        leakage_audit=_json_safe(outer_split_plan.primary.audit.to_dict()),
        resampling_trace=_json_safe(resampling_trace),
        input_schema=(
            {} if source_input_schema is None else source_input_schema.to_record()
        ),
        model_input_schema=(
            {} if model_input_schema is None else model_input_schema.to_record()
        ),
        selected_feature_schema=_json_safe(selected_feature_schema),
        typed_preprocessing=_json_safe(typed_preprocessing),
    )
