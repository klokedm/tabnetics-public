"""Execution of one dataset/seed pair and its configured ablations."""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np

from tabnetics.core.errors import DatasetIntegritySkipError
from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS
from tabnetics.datasets.validation_catalog import CATALOG
from tabnetics.pipeline.pipeline import DistributionFeatureSelectionPipeline
from tabnetics.validation.core.provenance import (
    bind_materialized_input_split_fingerprints,
    build_materialized_dataset_input_identity,
)

from .ablations import _build_ablation_configs
from .dataset_resolution import _benchmark_dataset_promotion_metadata
from .matched_protocols import _sota_row_metadata, _validate_sota_matched_execution
from .nested_cv import _protocol_audit_note_nestedcv, _run_nestedcv_audit
from .pipeline_workers import _execution_module_closure_from
from .profile_resolution import _build_base_config, _resolve_maqc_pairing_method_sets_from_args
from .run_summary import _compare_to_sota, _protocol_gap_note
from .task_progress import _count_timeout_failures, _emit_progress_event, _is_timeout_error_message


def execute_dataset_seed(
    ds_id: str,
    seed: int,
    args: argparse.Namespace,
    progress_queue: Optional[Any],
    *,
    load_dataset: Callable[..., Any],
    run_pipeline: Callable[..., Any],
    add_matched_configuration: Callable[..., Dict[str, Dict[str, Any]]],
    capture_closure: Callable[[], Mapping[str, Any]],
) -> Dict[str, Any]:
    """Run a seed with the caller's readers, protocol selection and pipeline executor."""
    spec = BENCHMARK_DATASETS[ds_id]
    promotion_meta = _benchmark_dataset_promotion_metadata(spec)
    task_start_ts = time.time()
    failures: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    model_bundles: List[Dict[str, Any]] = []
    run_diagnostics: List[Dict[str, Any]] = []
    nested_execution_module_closures: List[Mapping[str, Any]] = []
    execution_module_closure_complete = True
    _emit_progress_event(
        progress_queue,
        {
            "event": "task_start",
            "dataset_id": ds_id,
            "tier": str(spec.tier),
            "seed": int(seed),
            "pid": int(os.getpid()),
            "ts": float(task_start_ts),
        },
    )

    def _emit_task_done(status: str) -> None:
        _emit_progress_event(
            progress_queue,
            {
                "event": "task_done",
                "dataset_id": ds_id,
                "tier": str(spec.tier),
                "seed": int(seed),
                "status": str(status),
                "rows_count": int(len(rows)),
                "failures_count": int(len(failures)),
                "timeout_failures": int(_count_timeout_failures(failures)),
                "elapsed_sec": float(max(0.0, time.time() - task_start_ts)),
            },
        )

    def _record_pipeline_execution_closure(value: Any) -> None:
        nonlocal execution_module_closure_complete
        closure = _execution_module_closure_from(value)
        if closure is not None:
            nested_execution_module_closures.append(closure)
            return
        # A task-process closure covers direct execution. A missing closure is
        # material only when the hard-timeout route may have executed code in a
        # child process whose module table is otherwise invisible here.
        if (
            bool(getattr(args, "max_workers", 1) > 1)
            and float(getattr(args, "task_timeout_sec", 0.0) or 0.0) > 0.0
        ):
            execution_module_closure_complete = False

    def _task_result(materialized_input_identity: Mapping[str, Any] | None) -> Dict[str, Any]:
        return {
            "rows": rows,
            "failures": failures,
            "model_bundles": model_bundles,
            "run_diagnostics": run_diagnostics,
            "materialized_input_identity": materialized_input_identity,
            "execution_module_closure": capture_closure(),
            "nested_execution_module_closures": nested_execution_module_closures,
            "execution_module_closure_complete": execution_module_closure_complete,
        }

    try:
        X, y, data_source, effective_tier, batch_labels, batch_label_meta = load_dataset(
            spec,
            seed=seed,
            allow_synthetic_fallback=args.allow_synthetic_fallback,
            sample_cap=args.synthetic_sample_cap,
            feature_cap=args.synthetic_feature_cap,
            dataset_integrity_policy=str(getattr(args, "dataset_integrity_policy", "error")),
            dataset_min_classes=int(getattr(args, "dataset_min_classes", 2) or 2),
            dataset_min_class_count=int(getattr(args, "dataset_min_class_count", 1) or 1),
            source_policy=str(promotion_meta["source_policy"]),
            batch_label_policy=str(getattr(args, "batch_label_policy", "none") or "none"),
        )
    except DatasetIntegritySkipError as exc:
        failures.append(
            {
                "dataset_id": ds_id,
                "seed": seed,
                "status": "skipped_dataset_integrity",
                "error": str(exc),
            }
        )
        _emit_task_done("skipped_dataset_integrity")
        return _task_result(None)
    except Exception as exc:
        failures.append({"dataset_id": ds_id, "seed": seed, "error": str(exc)})
        _emit_task_done("dataset_load_error")
        return _task_result(None)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    materialized_input_identity = build_materialized_dataset_input_identity(
        dataset_id=ds_id,
        seed=int(seed),
        data_source=str(data_source),
        source_identity={
            "benchmark_source_kind": str(getattr(spec, "source_kind", "") or ""),
            "validation_dataset_id": str(
                getattr(spec, "validation_dataset_id", "") or ""
            ),
            "validation_loader_kind": str(
                getattr(
                    CATALOG.get(str(getattr(spec, "validation_dataset_id", "") or "")),
                    "loader_kind",
                    "",
                )
                or ""
            ),
            "source_policy": str(promotion_meta["source_policy"]),
            "synthetic_sample_cap": int(args.synthetic_sample_cap),
            "synthetic_feature_cap": int(args.synthetic_feature_cap),
        },
        X=X,
        y=y,
        batch_labels=batch_labels,
    )


    grouped_schema_manifest = None
    if getattr(args, "fs_correlation_mode", "legacy") == "grouped":
        from .grouped_feature_schema import bind_grouped_feature_schema

        try:
            X = bind_grouped_feature_schema(
                X, dataset_id=ds_id, seed=seed,
                manifest=getattr(args, "grouped_feature_schema_manifest", ""),
            )
            grouped_schema_manifest = X.attrs["grouped_feature_schema"]
        except (ValueError, OSError, TypeError) as exc:
            failures.append({"dataset_id": ds_id, "seed": seed, "status": "failed_grouped_feature_schema", "error": str(exc)})
            _emit_task_done("failed_grouped_feature_schema")
            return _task_result(materialized_input_identity)
    base_cfg = _build_base_config(args=args, spec=spec, seed=seed)
    configs = _build_ablation_configs(base_cfg, profile=args.ablation_profile)

    # Optional: evaluate the baseline stack with a typed per-dataset
    # published-classifier protocol.  Family proxies and unavailable rules are
    # deliberately distinguished from a faithful reproduction in every record.
    matched_config_protocols: Dict[str, Dict[str, Any]] = {}
    if bool(getattr(args, "use_sota_matched_classifiers", False)):
        matched_config_protocols = add_matched_configuration(ds_id, seed, base_cfg, configs, failures)

    maqc_names, maqc_method_sets = _resolve_maqc_pairing_method_sets_from_args(args)
    enable_maqc = bool(getattr(args, "enable_maqc_pairing", False))
    maqc_all_configs = bool(getattr(args, "maqc_pairing_all_configs", False))

    for config_name, cfg in configs:
        matched_protocol = matched_config_protocols.get(str(config_name))
        cfg.multiomics_feature_blocks = dict(
            batch_label_meta.get("multiomics_feature_blocks", {}) or {}
        ) or None
        if enable_maqc and (config_name == "baseline" or maqc_all_configs):
            cfg.enable_maqc_pairing = True
            cfg.maqc_pairing_method_sets = maqc_method_sets
            cfg.maqc_pairing_method_set_names = maqc_names
        else:
            cfg.enable_maqc_pairing = False
            cfg.maqc_pairing_method_sets = tuple()
            cfg.maqc_pairing_method_set_names = tuple()
        try:
            result = run_pipeline(
                cfg=cfg,
                X=X,
                y=y,
                batch_labels=batch_labels,
                dataset_name=ds_id,
                seed=seed,
                timeout_sec=float(args.task_timeout_sec),
                quiet_worker_logs=bool(args.quiet_worker_logs),
                use_hard_kill=bool(getattr(args, "max_workers", 1) > 1),
                capture_artifacts=True,
                capture_diagnostics=True,
            )
        except Exception as exc:
            _record_pipeline_execution_closure(exc)
            err_txt = str(exc)
            failure = {
                "dataset_id": ds_id,
                "seed": seed,
                "config": config_name,
                "error": err_txt,
            }
            if matched_protocol is not None:
                failure["sota_matched_protocol"] = dict(matched_protocol)
            failures.append(failure)
            _emit_progress_event(
                progress_queue,
                {
                    "event": "config_timeout" if _is_timeout_error_message(err_txt) else "config_error",
                    "dataset_id": ds_id,
                    "seed": int(seed),
                    "config": str(config_name),
                    "error": err_txt,
                },
            )
            continue

        _record_pipeline_execution_closure(result)


        matched_execution_metadata: Dict[str, str] = {}
        if matched_protocol is not None:
            matched_execution_metadata, execution_error = _validate_sota_matched_execution(
                matched_protocol,
                model_name=result.model_name,
            )
            if execution_error is not None:
                failures.append(
                    {
                        "dataset_id": ds_id,
                        "seed": int(seed),
                        "config": str(config_name),
                        "status": "skipped_sota_matched_invalid_execution",
                        "error": execution_error,
                        "sota_matched_protocol": dict(matched_protocol),
                        **matched_execution_metadata,
                    }
                )
                continue

        sanity_ok = (
            result.selected_features_count > 0
            and np.isfinite(result.balanced_accuracy)
            and np.isfinite(result.macro_f1)
        )

        effective_enabled_methods = list(result.config_snapshot.get("effective_enabled_methods", []) or [])
        if not effective_enabled_methods:
            effective_enabled_methods = list(result.config_snapshot.get("enabled_methods", []) or [])
        conformal_method = str(
            result.config_snapshot.get("classifier_conformal_method", "split") or "split"
        ).strip().lower()
        mapie_requested = bool(result.config_snapshot.get("classifier_conformal_enabled", False)) and (
            conformal_method in {"aps", "raps", "cross"}
        )
        mapie_applied = bool(result.config_snapshot.get("classifier_conformal_mapie_applied", False))

        row = {
            "dataset_id": ds_id,
            "dataset_name": spec.display_name,
            "tier": spec.tier,
            "effective_tier": effective_tier,
            "domain": str(getattr(spec, "domain", "genomics") or "genomics"),
            "platform": str(getattr(spec, "platform", "cDNA") or "cDNA"),
            "seed": seed,
            "config": config_name,
            "protocol": "holdout",
            **_sota_row_metadata(matched_protocol),
            **matched_execution_metadata,
            "data_source": data_source,
            "batch_label_policy": str(batch_label_meta.get("batch_label_policy", "none")),
            "batch_label_policy_reason": str(
                batch_label_meta.get("batch_label_policy_reason", "unknown")
            ),
            "batch_labels_available": int(bool(batch_label_meta.get("batch_labels_available", False))),
            "batch_labels_n_unique": int(batch_label_meta.get("batch_labels_n_unique", 0) or 0),
            "multiomics_feature_blocks_available": int(
                bool(batch_label_meta.get("multiomics_feature_blocks_available", False))
            ),
            "multiomics_feature_blocks_source_reason": str(
                batch_label_meta.get("multiomics_feature_blocks_source_reason", "unknown")
            ),
            "multiomics_adapter_mode": str(
                result.config_snapshot.get(
                    "multiomics_adapter_mode",
                    result.config_snapshot.get("multiomics_adapter", "none"),
                )
                or "none"
            ),
            "multiomics_integrator": str(
                result.config_snapshot.get("multiomics_integrator", "mb_plsda") or "mb_plsda"
            ),
            "multiomics_adapter_applied": int(
                bool(result.config_snapshot.get("multiomics_adapter_applied", False))
            ),
            "multiomics_adapter_reason": str(
                result.config_snapshot.get("multiomics_adapter_reason", "disabled") or "disabled"
            ),
            "multiomics_n_blocks": int(
                result.config_snapshot.get("multiomics_n_blocks", 0) or 0
            ),
            "multiomics_latent_dim": int(
                result.config_snapshot.get("multiomics_latent_dim", 0) or 0
            ),
            "validation_pipeline": str(spec.validation_pipeline or ""),
            "validation_scenario": str(spec.validation_scenario or ""),
            "promotion_eligible": int(promotion_meta["promotion_eligible"]),
            "promotion_blocker": str(promotion_meta["promotion_blocker"]),
            "source_policy": str(promotion_meta["source_policy"]),
            "n_samples_total": result.n_samples_total,
            "n_features_total": result.n_features_total,
            "n_train": result.n_train,
            "n_test": result.n_test,
            "max_train_samples": result.config_snapshot.get("max_train_samples"),
            "n_fs_subset": result.n_fs_subset,
            "resampling_context_fingerprint": result.resampling_context_fingerprint,
            "fit_context_fingerprint": result.fit_context_fingerprint,
            "outer_split_fingerprint": result.outer_split_fingerprint,
            "resampling_policy": dict(result.resampling_policy or {}),
            "leakage_audit": dict(result.leakage_audit or {}),
            "accuracy": result.accuracy,
            "balanced_accuracy": result.balanced_accuracy,
            "macro_f1": result.macro_f1,
            "hybrid_score": result.hybrid_score,
            "roc_auc": result.roc_auc,
            "roc_curve_type": result.roc_curve_type,
            "roc_auc_source": result.roc_auc_source,
            "roc_curve_points": [[float(p[0]), float(p[1])] for p in result.roc_curve_points],
            "roc_curves_by_method": dict(result.roc_curves_by_method or {}),
            "selected_features": result.selected_features_count,
            "selected_feature_indices_original": [
                int(i) for i in tuple(result.selected_feature_indices_original or tuple())
            ],
            "model": result.model_name,
            "fs_time_sec": result.fs_time_sec,
            "selector_time_sec": getattr(result, "selector_time_sec", None),
            "dist_time_sec": result.dist_time_sec,
            "transform_time_sec": result.transform_time_sec,
            "n_dist_features_fitted": result.n_dist_features_fitted,
            "n_dist_features_transformed": result.n_dist_features_transformed,
            "n_dist_rejected": result.n_dist_rejected,
            "n_dist_skipped_unreliable": result.n_dist_skipped_unreliable,
            "n_dist_skipped_block_cv": result.n_dist_skipped_block_cv,
            "n_low_gof_downweighted": result.n_low_gof_downweighted,
            "mean_dist_stability_weight": result.mean_dist_stability_weight,
            "cdf_block_gating_time_sec": result.cdf_block_gating_time_sec,
            "cdf_block_gating_budget_hit": int(bool(result.cdf_block_gating_budget_hit)),
            "cdf_block_gating_blocks_evaluated": result.cdf_block_gating_blocks_evaluated,
            "cdf_block_gating_blocks_applied": result.cdf_block_gating_blocks_applied,
            "sota_holdout_bal_acc_low": spec.sota_holdout_bal_acc[0],
            "sota_holdout_bal_acc_high": spec.sota_holdout_bal_acc[1],
            "sota_inflated_bal_acc_low": spec.sota_inflated_bal_acc[0],
            "sota_inflated_bal_acc_high": spec.sota_inflated_bal_acc[1],
            "sota_source_confidence": str(getattr(spec, "sota_source_confidence", "proxy") or "proxy"),
            "sota_claim_scope": str(getattr(spec, "sota_claim_scope", "positioning_only") or "positioning_only"),
            "sota_holdout_status": _compare_to_sota(result.balanced_accuracy, *spec.sota_holdout_bal_acc, dataset_id=spec.dataset_id),
            "sota_inflated_status": _compare_to_sota(result.balanced_accuracy, *spec.sota_inflated_bal_acc, dataset_id=spec.dataset_id),
            # Backward-compatible aliases: keep existing downstream tooling working.
            "sota_bal_acc_low": spec.sota_holdout_bal_acc[0],
            "sota_bal_acc_high": spec.sota_holdout_bal_acc[1],
            "sota_status": _compare_to_sota(result.balanced_accuracy, *spec.sota_holdout_bal_acc, dataset_id=spec.dataset_id),
            "protocol_gap_note": _protocol_gap_note(spec),
            "sanity_ok": int(bool(sanity_ok)),
            "enabled_methods_source": str(result.config_snapshot.get("enabled_methods_source", "")),
            "maqc_pairing_enabled": int(bool(result.config_snapshot.get("maqc_pairing_enabled", False))),
            "maqc_pairing_selected_fs_name": str(result.config_snapshot.get("maqc_pairing_selected_fs_name", "")),
            "maqc_pairing_selected_cv_score": (
                float(result.config_snapshot.get("maqc_pairing_selected_cv_score"))
                if isinstance(result.config_snapshot.get("maqc_pairing_selected_cv_score", None), (int, float, np.floating))
                else float("nan")
            ),
            "maqc_pairing_candidate_count": int(result.config_snapshot.get("maqc_pairing_candidate_count", 0) or 0),
            "maqc_pairing_evaluated_count": int(result.config_snapshot.get("maqc_pairing_evaluated_count", 0) or 0),
            "maqc_pairing_failed_count": int(result.config_snapshot.get("maqc_pairing_failed_count", 0) or 0),
            "classifier_conformal_enabled": int(
                bool(result.config_snapshot.get("classifier_conformal_enabled", False))
            ),
            "classifier_conformal_applied": int(
                bool(result.config_snapshot.get("classifier_conformal_applied", False))
            ),
            "df_stage_position": str(
                result.config_snapshot.get("df_stage_position_effective", result.config_snapshot.get("df_stage_position", "before_fs"))
            ),
            "df_stage_source_space": str(
                result.config_snapshot.get("df_stage_source_space", "model_input")
            ),
            "classifier_conformal_skip_reason": str(
                result.config_snapshot.get("classifier_conformal_skip_reason", "")
            ),
            "classifier_conformal_coverage": (
                float(result.config_snapshot.get("classifier_conformal_coverage"))
                if isinstance(result.config_snapshot.get("classifier_conformal_coverage", None), (int, float, np.floating))
                else float("nan")
            ),
            "classifier_conformal_set_size_mean": (
                float(result.config_snapshot.get("classifier_conformal_set_size_mean"))
                if isinstance(result.config_snapshot.get("classifier_conformal_set_size_mean", None), (int, float, np.floating))
                else float("nan")
            ),
            "classifier_conformal_singleton_rate": (
                float(result.config_snapshot.get("classifier_conformal_singleton_rate"))
                if isinstance(result.config_snapshot.get("classifier_conformal_singleton_rate", None), (int, float, np.floating))
                else float("nan")
            ),
            "classifier_conformal_prediction_sets": list(
                result.config_snapshot.get("classifier_conformal_prediction_sets", []) or []
            ),
            "classifier_conformal_method": str(conformal_method),
            "classifier_conformal_mapie_applied": int(
                bool(mapie_applied)
            ),
            "classifier_conformal_mapie_enabled": int(
                bool(result.config_snapshot.get("classifier_conformal_mapie_enabled", False))
            ),
            "classifier_conformal_mapie_method": str(
                result.config_snapshot.get("classifier_conformal_mapie_method", "")
            ),
            "classifier_conformal_mapie_skip_reason": str(
                result.config_snapshot.get("classifier_conformal_mapie_skip_reason", "")
            ),
            "regime_policy_applied": int(
                bool(result.config_snapshot.get("regime_policy_applied", False))
            ),
            "regime_policy_mode": str(
                result.config_snapshot.get("regime_policy_mode", "")
            ),
            "regime_policy_bypass_mode": str(
                result.config_snapshot.get("regime_policy_bypass_mode", "")
            ),
            "regime_policy_trigger_low_p_over_n": int(
                bool(result.config_snapshot.get("regime_policy_trigger_low_p_over_n", False))
            ),
            "regime_policy_trigger_very_hard": int(
                bool(result.config_snapshot.get("regime_policy_trigger_very_hard", False))
            ),
            "regime_policy_p_over_n": (
                float(result.config_snapshot.get("regime_policy_p_over_n"))
                if isinstance(result.config_snapshot.get("regime_policy_p_over_n"), (int, float, np.floating))
                else float("nan")
            ),
            "feature_budget": result.config_snapshot.get("feature_budget", {}),
            "fs_cap_applied": int(bool(result.config_snapshot.get("fs_cap_applied", False))),
            "fs_cap_max_allowed": int(
                (result.config_snapshot.get("fs_cap_meta", {}) or {}).get("max_allowed", 0) or 0
            ),
            "fs_ipss_use_eats_threshold": int(
                bool(result.config_snapshot.get("fs_ipss_use_eats_threshold", False))
            ),
            "selection_strategy": str(
                result.config_snapshot.get("selection_strategy", "mnpo_portfolio")
                or "mnpo_portfolio"
            ),
            "fs_stability_threshold_method": str(
                result.config_snapshot.get("fs_stability_threshold_method", "fixed")
            ),
            "fs_stability_target_pfer": float(
                result.config_snapshot.get("fs_stability_target_pfer", 1.0) or 1.0
            ),
            "effective_enabled_methods": list(effective_enabled_methods),
            "selector_predicted_profile": str(
                result.config_snapshot.get("selector_predicted_profile", "")
            ),
            "selector_raw_profile": str(
                result.config_snapshot.get("selector_raw_profile", "")
            ),
            "selector_confidence": (
                float(result.config_snapshot.get("selector_confidence"))
                if isinstance(result.config_snapshot.get("selector_confidence", None), (int, float, np.floating))
                else float("nan")
            ),
            "selector_used": int(bool(result.config_snapshot.get("selector_used", False))),
            "selector_abstain": int(bool(result.config_snapshot.get("selector_abstain", False))),
        }
        row["telemetry_effective_methods_populated"] = int(len(effective_enabled_methods) > 0)
        row["telemetry_effective_methods_missing"] = int(len(effective_enabled_methods) == 0)
        row["telemetry_mapie_requested"] = int(bool(mapie_requested))
        row["telemetry_mapie_activation_mismatch"] = int(bool(mapie_requested and not mapie_applied))
        _batch_apply_meta = {}
        if isinstance(result.run_diagnostics, dict):
            _batch_apply_meta = (
                ((result.run_diagnostics.get("pipeline_stages") or {}).get("batch_correction_apply") or {})
                if isinstance(result.run_diagnostics.get("pipeline_stages"), dict)
                else {}
            )
        row["batch_correction_mode_applied"] = str(
            _batch_apply_meta.get("batch_correction_mode_applied", "")
        )
        row["batch_correction_apply_reason"] = str(
            _batch_apply_meta.get("batch_correction_apply_reason", "")
        )
        rows.append(row)
        run_key = f"{ds_id}__seed{int(seed)}__config_{str(config_name)}__protocol_holdout"
        if isinstance(result.model_bundle, dict) and result.model_bundle:
            bundle = dict(result.model_bundle)
            bundle["dataset_id"] = str(ds_id)
            bundle["dataset_name"] = str(spec.display_name)
            bundle["seed"] = int(seed)
            bundle["config"] = str(config_name)
            bundle["protocol"] = "holdout"
            if grouped_schema_manifest is not None:
                bundle["grouped_feature_schema_manifest"] = grouped_schema_manifest
                bundle["grouped_execution"] = result.config_snapshot.get("grouped_execution")
            bundle.update(_sota_row_metadata(matched_protocol))
            bundle.update(matched_execution_metadata)
            bundle["run_key"] = str(run_key)
            model_bundles.append(bundle)
        if isinstance(result.run_diagnostics, dict) and result.run_diagnostics:
            diag = dict(result.run_diagnostics)
            diag["dataset_id"] = str(ds_id)
            diag["dataset_name"] = str(spec.display_name)
            diag["seed"] = int(seed)
            diag["config"] = str(config_name)
            diag["protocol"] = "holdout"
            if grouped_schema_manifest is not None:
                diag["grouped_feature_schema_manifest"] = grouped_schema_manifest
                diag["grouped_execution"] = result.config_snapshot.get("grouped_execution")
            diag.update(_sota_row_metadata(matched_protocol))
            diag.update(matched_execution_metadata)
            diag["run_key"] = str(run_key)
            run_diagnostics.append(diag)

        # Optional protocol audit overlay: repeated nested CV on the strict-holdout training split.
        if (
            bool(getattr(args, "enable_nestedcv_audit", False))
            and (bool(getattr(args, "nestedcv_audit_all_configs", False)) or config_name == "baseline")
            and int(result.n_train) < int(getattr(args, "nestedcv_min_n_train", 0))
        ):
            train_idx = np.asarray(result.split_indices_train, dtype=int)
            if train_idx.size:
                X_pool = DistributionFeatureSelectionPipeline._take_input_rows(X, train_idx)
                y_pool = np.asarray(y)[train_idx]
            else:
                X_pool = X
                y_pool = np.asarray(y)

            nested_row = dict(row)
            nested_row["protocol"] = "nestedcv"
            nested_row["dataset_name"] = f"{spec.display_name} (NestedCV Audit)"
            nested_row["protocol_gap_note"] = _protocol_audit_note_nestedcv()
            nested_row["sota_holdout_status"] = "audit"
            nested_row["sota_inflated_status"] = "audit"
            nested_row["sota_status"] = "audit"

            nested_metrics = _run_nestedcv_audit(
                X_pool=X_pool,
                y_pool=y_pool,
                cfg=cfg,
                ds_id=ds_id,
                seed=seed,
                args=args,
            )
            nested_row.update(nested_metrics)

            sanity_nested = (
                int(nested_row.get("nestedcv_skipped", 0)) == 0
                and np.isfinite(float(nested_row.get("balanced_accuracy", float("nan"))))
                and np.isfinite(float(nested_row.get("macro_f1", float("nan"))))
            )
            nested_row["sanity_ok"] = int(bool(sanity_nested))
            rows.append(nested_row)
    split_fingerprints = [
        str(row.get("outer_split_fingerprint", "") or "")
        for row in rows
        if str(row.get("outer_split_fingerprint", "") or "")
    ]
    materialized_input_identity = bind_materialized_input_split_fingerprints(
        materialized_input_identity,
        split_fingerprints,
    )
    _emit_task_done("ok" if rows else "no_successful_rows")
    return _task_result(materialized_input_identity)
