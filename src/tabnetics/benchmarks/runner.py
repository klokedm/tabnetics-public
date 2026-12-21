"""Coordinate the benchmark CLI and validate execution provenance before and after tasks."""

from __future__ import annotations

from tabnetics.core.runtime import configure_runtime_environment

configure_runtime_environment()

import argparse
import inspect
import multiprocessing as mp  # noqa: F401 - worker start-method compatibility
import sys
import threading
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from tabnetics.benchmarks.artifacts import create_timestamped_run_dir
from tabnetics.classification.backends import STAGE2_SCORERS as STAGE2_SCORERS
from tabnetics.core.compat import Parallel as Parallel
from tabnetics.core.compat import delayed
from tabnetics.core.errors import DatasetIntegritySkipError as DatasetIntegritySkipError
from tabnetics.datasets.loaders import _require_hf_bundle_configuration, load_feature_selection_dataset
from tabnetics.datasets.validation_catalog import CATALOG
from tabnetics.domains.bio import infer_prefilter_data_domain as infer_prefilter_data_domain
from tabnetics.pipeline.pipeline import (
    ClassificationConfig,
    DFFSConfig,
    DistributionFeatureSelectionPipeline,
    DistributionFitterConfig,
    _load_feature_selector_cls,
)
from tabnetics.pipeline.resampling import (  # noqa: F401 - compatibility re-exports
    FitResamplingContext,
    SplitAssignment,
    ensure_fit_resampling_context,
    resolve_assignment,
    resolve_cv,
)
from tabnetics.datasets.benchmark_catalog import (  # noqa: F401 - compatibility re-exports
    BENCHMARK_DATASETS,
    DATASET_SETS,
    BenchmarkDatasetSpec,
    KNOWN_SOTA_PROTOCOL_RANGES,
    TIER_SOTA_DEFAULTS_INFLATED,
    TIER_SOTA_DEFAULTS_STRICT,
    _build_benchmark_datasets,
    _build_dataset_sets,
    _sota_ranges_for_dataset,
    _synthetic_specs,
    _validation_specs,
)
from tabnetics.benchmarks.profiles import (
    BEYONDARENA_PARITY_BACKENDS,  # noqa: F401 - compatibility re-export
    MODEL_CANDIDATE_PROFILES,  # noqa: F401 - compatibility re-export
    DATASET_SOTA_CLASSIFIERS,  # noqa: F401 - compatibility re-export
    DATASET_SOTA_MATCHED_PROTOCOLS,
    FS_METHOD_SETS,  # noqa: F401 - compatibility re-export
    SOTA_MATCH_STATUS_EXACT,
    SOTA_MATCH_STATUS_UNAVAILABLE,
    SotaMatchedClassifierProtocol,
)
from tabnetics.benchmarks.arguments import build_arg_parser
from tabnetics.benchmarks.dataset_resolution import (  # noqa: F401 - existing runner imports
    _benchmark_dataset_promotion_metadata,
    _synthesize_dataset,
    sps_student_t_sample,
    _extract_source_batch_labels,
    _extract_source_modality_membership,
    _derive_kmeans2_batch_labels,
    _resolve_dataset_list,
    load_dataset,
)
from tabnetics.benchmarks.profile_resolution import (  # noqa: F401 - existing runner imports
    _SPARSE_SCREENING_MODE_ALIASES,
    _SPARSE_SCREENING_MODE_VALID,
    _DEPRECATED_TOGGLE_WARNED,
    _warn_deprecated_toggle_once,
    _canonicalize_sparse_screening_mode,
    _warn_deprecated_df_fastpath_args,
    _parse_csv_or_space_list,
    _resolve_fs_method_stack,
    _resolve_tier_lockout_fallback_methods,
    _resolve_regime_gating_simple_methods,
    _parse_tier_routing_table,
    _apply_integrated_scenario_defaults,
    _resolve_model_candidates_from_args,
    _flatten_cli_values,
    _resolve_maqc_pairing_method_sets_from_args,
    _resolve_inner_n_jobs,
    _build_base_config,
)
from tabnetics.benchmarks.ablations import (  # noqa: F401 - existing runner imports
    _build_ablation_configs,
    apply_config_override,
    clone_config,
)
from tabnetics.benchmarks.task_progress import (  # noqa: F401 - existing runner imports
    _is_timeout_error_message,
    _count_timeout_failures,
    _emit_progress_event,
    _safe_progress_queue_depth,
    _collect_descendant_wait_snapshot,
    monitor_progress,
)
from tabnetics.benchmarks.task_dispatch import (  # noqa: F401 - existing runner imports
    _collect_task_execution_module_closures,
    dispatch_tasks,
)
from tabnetics.benchmarks.run_summary import (  # noqa: F401 - existing runner imports
    _attach_execution_frame_fields,
    _sota_summary_list,
    _sota_summary_protocol,
    _compare_to_sota,
    _protocol_gap_note,
    _build_shadow_evaluator_pilot,
    _build_run_summary,
)
from tabnetics.benchmarks.run_reports import write_benchmark_reports
from tabnetics.benchmarks.matched_protocols import (  # noqa: F401 - existing runner imports
    _sota_protocol_record,
    _sota_row_metadata,
    _validate_sota_matched_execution,
    _apply_matched_model_candidate_set,
)
from tabnetics.benchmarks.pipeline_workers import (  # noqa: F401 - existing runner imports
    _task_timeout,
    _maybe_suppress_worker_logs,
    _EXECUTION_MODULE_CLOSURE_ATTR,
    _EXECUTION_MODULE_CLOSURE_MISSING_ATTR,
    _attach_execution_module_closure,
    _execution_module_closure_from,
    _mark_execution_module_closure_missing,
    _run_pipeline_instance,
    _pipeline_run_worker,
    _run_pipeline_with_hard_timeout,
)
from tabnetics.benchmarks.nested_cv import (  # noqa: F401 - existing runner imports
    _mean_std_ci,
    _pick_safe_nestedcv_splits,
    _protocol_audit_note_nestedcv,
    _run_nestedcv_audit,
)
from tabnetics.benchmarks.dataset_task import execute_dataset_seed
from tabnetics.classification.registry import canonical_classifier_name
from tabnetics.validation.core.provenance import (  # noqa: F401 - compatibility re-exports
    CanonicalExecutionExternalDependencyError,
    CanonicalExecutionInputIdentityError,
    CanonicalExecutionOriginError,
    EXTERNAL_CALLABLE_UNATTESTED_EVIDENCE_STATUS,
    bind_materialized_input_split_fingerprints,
    build_canonical_benchmark_artifact_provenance,
    build_canonical_execution_provenance,
    build_code_provenance,
    build_materialized_dataset_input_identity,
    build_noncanonical_execution_provenance,
    capture_loaded_tabnetics_module_closure,
    execution_row_fields,
    validate_loaded_tabnetics_module_closure,
    write_json,
)


def _build_integrated_parent_map() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ds_id, spec in CATALOG.items():
        if str(getattr(spec, "pipeline", "")).strip().lower() != "integrated":
            continue
        base = None
        try:
            base = spec.params.get("base_dataset")
        except Exception:
            base = None
        if base:
            out[str(ds_id)] = str(base)
    return out


# Map integrated datasets to their parent FS dataset for SOTA-matched evaluation.
_INTEGRATED_PARENT_MAP: Dict[str, str] = _build_integrated_parent_map()

# Keep a small import-time bootstrap boundary for direct runner/pipeline
# symbols. The complete internal execution closure is captured only after task
# materialization by ``build_canonical_execution_provenance``.
_CANONICAL_PIPELINE_IMPORT_TARGET = DistributionFeatureSelectionPipeline
_CANONICAL_DFFS_CONFIG_IMPORT_TARGET = DFFSConfig
_CANONICAL_DIST_CONFIG_IMPORT_TARGET = DistributionFitterConfig
_CANONICAL_CLASSIFICATION_CONFIG_IMPORT_TARGET = ClassificationConfig
_CANONICAL_FEATURE_SELECTOR_IMPORT_TARGET = _load_feature_selector_cls()

_CANONICAL_BOOTSTRAP_IMPORT_TARGETS = MappingProxyType(
    {
        "benchmark_runner": sys.modules[__name__],
        "classification_config": ClassificationConfig,
        "dffs_config": DFFSConfig,
        "distribution_fitter_config": DistributionFitterConfig,
        "pipeline": DistributionFeatureSelectionPipeline,
        "feature_selector": _CANONICAL_FEATURE_SELECTOR_IMPORT_TARGET,
    }
)


def _current_canonical_bootstrap_import_targets() -> Mapping[str, Any]:
    """Resolve direct symbols while retaining sealed import-time references."""

    runner_module = sys.modules.get(__name__)
    if runner_module is None:
        raise RuntimeError("benchmark runner module is unavailable for execution provenance")
    selector_cls = _load_feature_selector_cls()
    if selector_cls is not _CANONICAL_FEATURE_SELECTOR_IMPORT_TARGET:
        raise CanonicalExecutionOriginError(
            "Canonical benchmark selector lookup no longer matches its sealed import-time identity."
        )
    current: dict[str, Any] = {
        "benchmark_runner": runner_module,
        "classification_config": _CANONICAL_CLASSIFICATION_CONFIG_IMPORT_TARGET,
        "dffs_config": _CANONICAL_DFFS_CONFIG_IMPORT_TARGET,
        "distribution_fitter_config": _CANONICAL_DIST_CONFIG_IMPORT_TARGET,
        "pipeline": _CANONICAL_PIPELINE_IMPORT_TARGET,
        "feature_selector": selector_cls,
    }
    return current


def _assert_canonical_execution_bootstrap_seal() -> None:
    """Check direct bootstrap symbols without treating it as a full closure."""

    current = _current_canonical_bootstrap_import_targets()
    for label, expected in _CANONICAL_BOOTSTRAP_IMPORT_TARGETS.items():
        if current.get(label) is not expected:
            raise CanonicalExecutionOriginError(
                "Canonical execution target "
                f"{label!r} does not match the captured import-time identity."
            )


def _build_canonical_execution_contract(
    args: argparse.Namespace,
    selected_dataset_ids: Sequence[str],
    materialized_input_records: Sequence[Mapping[str, Any]],
    worker_module_closures: Sequence[Mapping[str, Any]] = (),
    worker_module_closures_complete: bool = True,
) -> Dict[str, Any]:
    return build_canonical_execution_provenance(
        args=args,
        selected_dataset_ids=selected_dataset_ids,
        command=sys.argv,
        import_targets=_current_canonical_bootstrap_import_targets(),
        expected_import_targets=_CANONICAL_BOOTSTRAP_IMPORT_TARGETS,
        materialized_input_records=materialized_input_records,
        worker_module_closures=worker_module_closures,
        worker_module_closures_complete=worker_module_closures_complete,
    )


def _build_noncanonical_execution_contract(
    args: argparse.Namespace,
    selected_dataset_ids: Sequence[str],
    materialized_input_records: Sequence[Mapping[str, Any]],
    worker_module_closures: Sequence[Mapping[str, Any]] = (),
    worker_module_closures_complete: bool = True,
    *,
    reason: str,
    evidence_status: str = "noncanonical_input_identity",
    preserve_materialized_input_identity: bool = False,
) -> Dict[str, Any]:
    return build_noncanonical_execution_provenance(
        args=args,
        selected_dataset_ids=selected_dataset_ids,
        command=sys.argv,
        import_targets=_current_canonical_bootstrap_import_targets(),
        expected_import_targets=_CANONICAL_BOOTSTRAP_IMPORT_TARGETS,
        materialized_input_records=materialized_input_records,
        worker_module_closures=worker_module_closures,
        worker_module_closures_complete=worker_module_closures_complete,
        noncanonical_reason=reason,
        evidence_status=evidence_status,
        preserve_materialized_input_identity=preserve_materialized_input_identity,
    )


def _attach_execution_row_fields(
    records: Sequence[Dict[str, Any]],
    fields: Mapping[str, Any],
) -> None:
    for record in records:
        record.update(fields)


def _attach_materialized_input_identity_fields(
    records: Sequence[Dict[str, Any]],
    materialized_input_records: Sequence[Mapping[str, Any]],
) -> None:
    """Attach each row's exact X/y/source/split identity before CSV emission."""

    by_task = {
        (str(record["dataset_id"]), int(record["seed"])): str(
            record["materialized_input_sha256"]
        )
        for record in materialized_input_records
    }
    for record in records:
        if "dataset_id" not in record or "seed" not in record:
            continue
        key = (str(record["dataset_id"]), int(record["seed"]))
        digest = by_task.get(key)
        if not digest:
            raise RuntimeError(
                "Result record has no matching materialized input identity: "
                f"dataset={key[0]!r} seed={key[1]}."
            )
        record["materialized_input_identity_sha256"] = digest


__tabnetics_execution_isolated_state__ = {
    "_CANONICAL_BOOTSTRAP_IMPORT_TARGETS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_CANONICAL_CLASSIFICATION_CONFIG_IMPORT_TARGET": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_CANONICAL_DFFS_CONFIG_IMPORT_TARGET": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_CANONICAL_DIST_CONFIG_IMPORT_TARGET": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_CANONICAL_FEATURE_SELECTOR_IMPORT_TARGET": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_CANONICAL_PIPELINE_IMPORT_TARGET": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_INTEGRATED_PARENT_MAP": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}


class SotaMatchedProtocolError(ValueError):
    """Raised when an opt-in published-classifier protocol is not executable."""


def _sota_protocol_dataset_id(dataset_id: str) -> Optional[str]:
    ds = str(dataset_id).strip()
    if ds in DATASET_SOTA_MATCHED_PROTOCOLS:
        return ds
    parent = _INTEGRATED_PARENT_MAP.get(ds)
    if parent and parent in DATASET_SOTA_MATCHED_PROTOCOLS:
        return parent
    return None


def _get_sota_matched_protocol_for_dataset(
    dataset_id: str,
) -> Optional[SotaMatchedClassifierProtocol]:
    """Return the typed published-classifier contract for a dataset or parent."""

    protocol_dataset_id = _sota_protocol_dataset_id(dataset_id)
    if protocol_dataset_id is None:
        return None
    return DATASET_SOTA_MATCHED_PROTOCOLS[protocol_dataset_id]


def _resolve_sota_matched_protocol_for_dataset(
    dataset_id: str,
) -> Optional[Tuple[SotaMatchedClassifierProtocol, Tuple[str, ...]]]:
    """Resolve a protocol to canonical executable classifier identities.

    Unknown, alias-colliding, or structurally incomplete records are a protocol
    error rather than a silent candidate substitution.
    """

    protocol = _get_sota_matched_protocol_for_dataset(dataset_id)
    if protocol is None:
        return None
    if protocol.match_status == SOTA_MATCH_STATUS_UNAVAILABLE:
        if protocol.candidates:
            raise SotaMatchedProtocolError(
                f"Unavailable SOTA protocol for {dataset_id!r} declares candidates."
            )
        return protocol, tuple()
    if protocol.structured_state_required:
        raise SotaMatchedProtocolError(
            f"SOTA protocol for {dataset_id!r} requires structured rule "
            f"{protocol.structured_rule_id!r}, but the generic matched-classifier "
            "lane has no registered structured-rule executor."
        )
    canonical: list[str] = []
    for candidate in protocol.candidates:
        try:
            resolved = canonical_classifier_name(candidate)
        except KeyError as exc:
            raise SotaMatchedProtocolError(
                f"SOTA protocol for {dataset_id!r} references unknown classifier "
                f"{candidate!r}."
            ) from exc
        canonical.append(resolved)
    if not canonical:
        raise SotaMatchedProtocolError(
            f"SOTA protocol for {dataset_id!r} has no executable candidates."
        )
    if len(canonical) != len(set(canonical)):
        raise SotaMatchedProtocolError(
            f"SOTA protocol for {dataset_id!r} collapses to duplicate canonical classifiers."
        )
    return protocol, tuple(canonical)


def _get_sota_classifiers_for_dataset(dataset_id: str) -> Optional[Tuple[str, ...]]:
    """Compatibility helper returning only validated executable candidates."""

    resolved = _resolve_sota_matched_protocol_for_dataset(dataset_id)
    if resolved is None:
        return None
    _protocol, candidates = resolved
    return candidates or None


def _load_dataset(
    spec: BenchmarkDatasetSpec,
    seed: int,
    allow_synthetic_fallback: bool,
    sample_cap: int,
    feature_cap: int,
    source_policy: Optional[str] = None,
    batch_label_policy: str = "none",
    dataset_integrity_policy: str = "error",
    dataset_min_classes: int = 2,
    dataset_min_class_count: int = 1,
) -> Tuple[np.ndarray, np.ndarray, str, str, Optional[np.ndarray], Dict[str, Any]]:
    """Bind the runner's authoritative bundle readers to the benchmark selection."""
    return load_dataset(
        spec, seed, allow_synthetic_fallback, sample_cap, feature_cap,
        source_policy=source_policy,
        batch_label_policy=batch_label_policy,
        dataset_integrity_policy=dataset_integrity_policy,
        dataset_min_classes=dataset_min_classes,
        dataset_min_class_count=dataset_min_class_count,
        load_catalog_dataset=load_feature_selection_dataset,
        require_bundle=_require_hf_bundle_configuration,
    )


def _build_dataset_task_job(
    ds_id: str,
    seed: int,
    args: argparse.Namespace,
    progress_queue: Optional[Any] = None,
) -> Any:
    task_fn = _run_dataset_seed_task
    try:
        params = inspect.signature(task_fn).parameters
    except Exception:
        params = {}
    if progress_queue is not None and "progress_queue" in params:
        return delayed(task_fn)(ds_id, seed, args, progress_queue=progress_queue)
    return delayed(task_fn)(ds_id, seed, args)


def _monitor_parallel_progress(
    progress_queue: Any,
    stop_event: threading.Event,
    total_tasks: int,
    heartbeat_sec: float,
    watchdog_sec: float,
    stall_watchdog_sec: float,
) -> None:
    monitor_progress(
        progress_queue, stop_event, total_tasks, heartbeat_sec, watchdog_sec, stall_watchdog_sec,
        collect_snapshot=_collect_descendant_wait_snapshot,
    )


def _add_matched_configuration(
    ds_id: str,
    seed: int,
    base_cfg: DFFSConfig,
    configs: List[Tuple[str, DFFSConfig]],
    failures: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Apply the runner's current protocol catalog to the dataset's baseline."""
    matched_config_protocols: Dict[str, Dict[str, Any]] = {}
    unresolved_protocol = _get_sota_matched_protocol_for_dataset(ds_id)
    resolved_protocol: Optional[
        Tuple[SotaMatchedClassifierProtocol, Tuple[str, ...]]
    ] = None
    try:
        resolved_protocol = _resolve_sota_matched_protocol_for_dataset(ds_id)
    except SotaMatchedProtocolError as exc:
        invalid_protocol_record = (
            _sota_protocol_record(
                unresolved_protocol,
                unresolved_protocol.candidates,
                rule_dataset_id=_sota_protocol_dataset_id(ds_id) or str(ds_id),
            )
            if unresolved_protocol is not None
            else {}
        )
        failures.append(
            {
                "dataset_id": ds_id,
                "seed": int(seed),
                "config": "sota_matched_invalid_protocol",
                "status": "skipped_sota_matched_invalid_protocol",
                "error": str(exc),
                "sota_matched_protocol": invalid_protocol_record,
            }
        )
    if resolved_protocol is not None:
        sota_protocol, sota_candidates = resolved_protocol
        rule_dataset_id = _sota_protocol_dataset_id(ds_id) or str(ds_id)
        protocol_record = _sota_protocol_record(
            sota_protocol,
            sota_candidates,
            rule_dataset_id=rule_dataset_id,
        )
        if sota_protocol.match_status == SOTA_MATCH_STATUS_UNAVAILABLE:
            failures.append(
                {
                    "dataset_id": ds_id,
                    "seed": int(seed),
                    "config": "sota_matched_unavailable",
                    "status": "skipped_sota_matched_unavailable",
                    "error": "Published classifier protocol is not implemented.",
                    "sota_matched_protocol": protocol_record,
                }
            )
        else:
            config_name = (
                "sota_matched_exact"
                if sota_protocol.match_status == SOTA_MATCH_STATUS_EXACT
                else "sota_matched_family_proxy"
            )
            sota_cfg = clone_config(base_cfg)
            _apply_matched_model_candidate_set(sota_cfg, sota_candidates)
            configs.append((config_name, sota_cfg))
            matched_config_protocols[config_name] = protocol_record
    return matched_config_protocols


def _run_dataset_seed_task(
    ds_id: str,
    seed: int,
    args: argparse.Namespace,
    progress_queue: Optional[Any] = None,
) -> Dict[str, Any]:
    # Joblib workers have their own module table, so validate their already
    # loaded package code before task execution as well as at final merge.
    validate_loaded_tabnetics_module_closure()
    return execute_dataset_seed(
        ds_id, seed, args, progress_queue,
        load_dataset=_load_dataset,
        run_pipeline=_run_pipeline_with_hard_timeout,
        add_matched_configuration=_add_matched_configuration,
        capture_closure=capture_loaded_tabnetics_module_closure,
    )


def run_benchmark(args: argparse.Namespace) -> Any:
    dataset_sets = list(args.dataset_sets)
    if getattr(args, "extended", False) and "extended" not in dataset_sets:
        dataset_sets.append("extended")
    selected = _resolve_dataset_list(dataset_sets, args.datasets, args.exclude_datasets)
    _assert_canonical_execution_bootstrap_seal()
    # This is a fail-fast check only. The closure that attests a run is captured
    # again after all tasks have materialized their inputs.
    validate_loaded_tabnetics_module_closure()
    selected_validation_specs = [
        BENCHMARK_DATASETS[ds_id]
        for ds_id in selected
        if str(getattr(BENCHMARK_DATASETS[ds_id], "source_kind", "")) == "validation_catalog"
    ]
    if selected_validation_specs and bool(args.allow_synthetic_fallback):
        raise ValueError(
            "Synthetic fallback is forbidden for benchmark validation datasets. "
            "Use the HuggingFace bundle via TABNETICS_HF_ORG or TABNETICS_HF_REPO_ID."
        )
    for spec in selected_validation_specs:
        validation_dataset_id = str(spec.validation_dataset_id or "").strip()
        if not validation_dataset_id:
            raise ValueError(f"Missing validation dataset id for benchmark dataset {spec.dataset_id}")
        validation_spec = CATALOG[validation_dataset_id]
        _require_hf_bundle_configuration(
            dataset_id=validation_dataset_id,
            loader_kind=str(validation_spec.loader_kind),
        )
    run_dir = create_timestamped_run_dir(args.output_dir, "df_fs_sota_benchmark")
    execution_provenance_path = run_dir / "df_fs_execution_provenance.json"

    results = dispatch_tasks(
        args, selected, task_fn=_run_dataset_seed_task,
        make_job=_build_dataset_task_job, monitor=_monitor_parallel_progress,
    )

    canonical_execution = False
    external_callable_unattested = False
    worker_module_closures_complete = bool(
        int(getattr(args, "max_workers", 1) or 1) <= 1
        or not results.closure_issues
    )
    try:
        execution_provenance = _build_canonical_execution_contract(
            args,
            selected,
            results.materialized_inputs,
            results.worker_closures,
            worker_module_closures_complete,
        )
        canonical_execution = True
    except (
        CanonicalExecutionInputIdentityError,
        CanonicalExecutionExternalDependencyError,
    ) as exc:
        canonical_execution = False
        external_callable_unattested = isinstance(
            exc,
            CanonicalExecutionExternalDependencyError,
        )
        execution_provenance = _build_noncanonical_execution_contract(
            args,
            selected,
            results.materialized_inputs,
            results.worker_closures,
            worker_module_closures_complete,
            reason=str(exc),
            evidence_status=(
                EXTERNAL_CALLABLE_UNATTESTED_EVIDENCE_STATUS
                if external_callable_unattested
                else "noncanonical_input_identity"
            ),
            preserve_materialized_input_identity=external_callable_unattested,
        )
    execution_fields = execution_row_fields(execution_provenance)
    write_json(execution_provenance_path, execution_provenance)
    for records in (results.rows, results.failures, results.model_bundles, results.run_diagnostics):
        if canonical_execution or external_callable_unattested:
            _attach_materialized_input_identity_fields(records, results.materialized_inputs)
        _attach_execution_row_fields(records, execution_fields)

    return write_benchmark_reports(
        run_dir,
        args=args,
        selected=selected,
        results=results,
        execution_provenance=execution_provenance,
        execution_fields=execution_fields,
        execution_provenance_path=execution_provenance_path,
        canonical_execution=canonical_execution,
        matched_protocols=DATASET_SOTA_MATCHED_PROTOCOLS,
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if bool(args.allow_synthetic_fallback):
        parser.error(
            "--allow-synthetic-fallback is not supported for benchmark validation runs; "
            "use the HuggingFace bundle instead."
        )
    run_benchmark(args)


if __name__ == "__main__":
    # Re-enter through the package module so canonical provenance never records
    # the CLI's transient ``__main__`` module as the benchmark implementation.
    import importlib

    importlib.import_module("tabnetics.benchmarks.runner").main()
