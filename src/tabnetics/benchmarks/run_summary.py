"""Per-run metrics, SOTA comparisons, ablation deltas and compact JSON summaries."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS, BenchmarkDatasetSpec
from tabnetics.validation.core.provenance import execution_row_fields


def _attach_execution_frame_fields(frame: pd.DataFrame, fields: Mapping[str, Any]) -> pd.DataFrame:
    for key, value in fields.items():
        frame[str(key)] = value
    return frame


def _sota_summary_list(value: Any) -> List[str]:
    """Decode the flattened row representation without losing malformed data."""

    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    try:
        decoded = json.loads(str(value or "[]"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return [str(value)] if str(value).strip() else []
    if not isinstance(decoded, list):
        return [str(value)] if str(value).strip() else []
    return [str(item) for item in decoded]


def _sota_summary_protocol(row: Dict[str, Any]) -> Dict[str, Any]:
    """Restore the typed matched-protocol record in compact summaries."""

    return {
        "schema_version": "sota_matched_classifier_protocol_v1",
        "match_status": str(row.get("sota_matched_protocol_status", "not_applicable")),
        "rule_dataset_id": str(row.get("sota_matched_rule_dataset_id", "")),
        "source": str(row.get("sota_matched_protocol_source", "")),
        "selector_classifier_coupling": str(
            row.get("sota_matched_selector_classifier_coupling", "")
        ),
        "structured_state_required": bool(
            row.get("sota_matched_structured_state_required", False)
        ),
        "structured_rule_id": str(row.get("sota_matched_structured_rule_id", "")),
        "unavailable_requirements": _sota_summary_list(
            row.get("sota_matched_unavailable_requirements", "[]")
        ),
        "candidates": _sota_summary_list(row.get("sota_matched_candidates", "[]")),
        "executed_classifier": str(row.get("sota_matched_executed_classifier", "")),
        "executed_canonical_classifier": str(
            row.get("sota_matched_executed_canonical_classifier", "")
        ),
        "notes": str(row.get("sota_matched_protocol_notes", "")),
    }


def _compare_to_sota(metric: float, sota_low: float, sota_high: float, dataset_id: str = "") -> str:
    from tabnetics.sota_protocols import sota_comparison_exclusion

    if sota_comparison_exclusion(dataset_id):
        return "excluded"
    if not np.isfinite(sota_low) or not np.isfinite(sota_high):
        return "insufficient_evidence"
    if not np.isfinite(metric):
        return "nan"
    if metric > sota_high:
        return "above"
    if metric >= sota_low:
        return "within"
    return "below"


def _protocol_gap_note(spec: BenchmarkDatasetSpec) -> str:
    if spec.source_kind == "validation_catalog":
        return (
            "Published SOTA often uses LOOCV / repeated CV / best-of-N protocols. "
            "This benchmark reports both strict-holdout and inflated-reference ranges, "
            "with strict holdout used for promotion decisions."
        )
    return ""


def _build_shadow_evaluator_pilot(
    rows: List[Dict[str, Any]],
    *,
    frozen_dataset_ids: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute a shadow-evaluator concordance table on a frozen subset.

    Primary evaluator uses existing strict-holdout balanced-accuracy status.
    Shadow evaluator re-scores against the same strict ranges using hybrid score.
    """
    frozen = {str(ds).strip() for ds in (frozen_dataset_ids or []) if str(ds).strip()}
    if not frozen:
        return pd.DataFrame(), {
            "enabled": False,
            "frozen_subset_id": "",
            "n_compared": 0,
            "concordance_rate": 0.0,
            "disagreement_count": 0,
        }

    entries: List[Dict[str, Any]] = []
    for row in rows:
        if str(row.get("protocol", "holdout")) != "holdout":
            continue
        dataset_id = str(row.get("dataset_id", ""))
        if dataset_id not in frozen:
            continue
        spec = BENCHMARK_DATASETS.get(dataset_id)
        if spec is None:
            continue
        from tabnetics.sota_protocols import sota_comparison_exclusion
        if sota_comparison_exclusion(dataset_id):
            continue
        primary_status = str(row.get("sota_holdout_status", ""))
        shadow_status = _compare_to_sota(
            float(row.get("hybrid_score", float("nan"))),
            *spec.sota_holdout_bal_acc,
        )
        concordant = int(primary_status == shadow_status)
        entries.append(
            {
                "dataset_id": dataset_id,
                "seed": int(row.get("seed", 0)),
                "config": str(row.get("config", "")),
                "primary_status": primary_status,
                "shadow_status": str(shadow_status),
                "concordant": concordant,
            }
        )

    if not entries:
        return pd.DataFrame(), {
            "enabled": True,
            "frozen_subset_id": "shadow_frozen_empty",
            "n_compared": 0,
            "concordance_rate": 0.0,
            "disagreement_count": 0,
        }

    shadow_df = pd.DataFrame(entries)
    n_compared = int(len(shadow_df))
    n_concordant = int(shadow_df["concordant"].sum())
    return shadow_df, {
        "enabled": True,
        "frozen_subset_id": "shadow_frozen_" + "_".join(sorted(frozen)),
        "n_compared": n_compared,
        "concordance_rate": float(n_concordant / max(1, n_compared)),
        "disagreement_count": int(n_compared - n_concordant),
    }


def summary_tables(
    all_rows: List[Dict[str, Any]],
    execution_fields: Mapping[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the four CSV tables and apply the same execution identity to each."""
    runs_df = pd.DataFrame(all_rows)
    if "protocol" not in runs_df.columns:
        runs_df["protocol"] = "holdout"
    if "domain" not in runs_df.columns:
        runs_df["domain"] = runs_df["dataset_id"].map(
            lambda ds: str(getattr(BENCHMARK_DATASETS.get(str(ds), None), "domain", "unknown") or "unknown")
        )
    if "platform" not in runs_df.columns:
        runs_df["platform"] = runs_df["dataset_id"].map(
            lambda ds: str(getattr(BENCHMARK_DATASETS.get(str(ds), None), "platform", "unknown") or "unknown")
        )

    holdout_df = runs_df[runs_df["protocol"] == "holdout"].copy()

    summary_df = (
        runs_df.groupby(
            ["dataset_id", "dataset_name", "tier", "domain", "platform", "config", "protocol"]
        )[
            [
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "hybrid_score",
                "selected_features",
                "fs_time_sec",
                "dist_time_sec",
                "transform_time_sec",
                "n_dist_features_transformed",
                "n_dist_rejected",
                "n_dist_skipped_unreliable",
                "n_dist_skipped_block_cv",
                "n_low_gof_downweighted",
                "cdf_block_gating_time_sec",
                "cdf_block_gating_budget_hit",
                "cdf_block_gating_blocks_evaluated",
                "cdf_block_gating_blocks_applied",
            ]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_df.columns = [
        "_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col)
        for col in summary_df.columns
    ]

    sota_summary_rows: List[Dict[str, Any]] = []
    for ds_id, ds_rows in holdout_df.groupby("dataset_id"):
        spec = BENCHMARK_DATASETS[ds_id]
        baseline_rows = ds_rows[ds_rows["config"] == "baseline"]
        if baseline_rows.empty:
            baseline_rows = ds_rows
        bal = float(baseline_rows["balanced_accuracy"].mean())
        holdout_status = _compare_to_sota(bal, *spec.sota_holdout_bal_acc)
        inflated_status = _compare_to_sota(bal, *spec.sota_inflated_bal_acc)
        sota_summary_rows.append(
            {
                "dataset_id": ds_id,
                "dataset_name": spec.display_name,
                "tier": spec.tier,
                "domain": str(getattr(spec, "domain", "genomics") or "genomics"),
                "platform": str(getattr(spec, "platform", "cDNA") or "cDNA"),
                "sota_holdout_bal_acc_low": spec.sota_holdout_bal_acc[0],
                "sota_holdout_bal_acc_high": spec.sota_holdout_bal_acc[1],
                "sota_inflated_bal_acc_low": spec.sota_inflated_bal_acc[0],
                "sota_inflated_bal_acc_high": spec.sota_inflated_bal_acc[1],
                "sota_source_confidence": str(getattr(spec, "sota_source_confidence", "proxy") or "proxy"),
                "sota_claim_scope": str(getattr(spec, "sota_claim_scope", "positioning_only") or "positioning_only"),
                # Backward-compatible aliases.
                "sota_bal_acc_low": spec.sota_holdout_bal_acc[0],
                "sota_bal_acc_high": spec.sota_holdout_bal_acc[1],
                "observed_bal_acc_mean": bal,
                "holdout_status": holdout_status,
                "inflated_status": inflated_status,
                "status": holdout_status,
                "protocol_gap_note": _protocol_gap_note(spec),
            }
        )
    sota_df = pd.DataFrame(sota_summary_rows)

    # Delta vs baseline per dataset.
    holdout_summary_df = summary_df[summary_df["protocol"] == "holdout"].copy()
    baseline = holdout_summary_df[holdout_summary_df["config"] == "baseline"][
        ["dataset_id", "balanced_accuracy_mean", "macro_f1_mean", "hybrid_score_mean"]
    ].rename(
        columns={
            "balanced_accuracy_mean": "baseline_balanced_accuracy",
            "macro_f1_mean": "baseline_macro_f1",
            "hybrid_score_mean": "baseline_hybrid",
        }
    )
    ablation_df = holdout_summary_df.merge(baseline, on="dataset_id", how="left")
    ablation_df["delta_balanced_accuracy"] = ablation_df["balanced_accuracy_mean"] - ablation_df["baseline_balanced_accuracy"]
    ablation_df["delta_macro_f1"] = ablation_df["macro_f1_mean"] - ablation_df["baseline_macro_f1"]
    ablation_df["delta_hybrid"] = ablation_df["hybrid_score_mean"] - ablation_df["baseline_hybrid"]

    _attach_execution_frame_fields(runs_df, execution_fields)
    _attach_execution_frame_fields(summary_df, execution_fields)
    _attach_execution_frame_fields(sota_df, execution_fields)
    _attach_execution_frame_fields(ablation_df, execution_fields)
    return runs_df, summary_df, sota_df, ablation_df


def _build_run_summary(
    rows: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    metadata: Dict[str, Any],
    run_dir: Any,
) -> Dict[str, Any]:
    """Build a compact, deterministic per-run JSON summary.

    Contains FS method preset, portfolio candidates, oracle weights,
    DF selected families, key diagnostics and runtime breakdowns.
    Includes ``schema_version`` per ArchitectureRefactor.md §14.3 OBS-1.
    """
    import datetime as _dt

    raw_execution_provenance = metadata.get("execution_provenance", {})
    execution_provenance = (
        dict(raw_execution_provenance)
        if isinstance(raw_execution_provenance, Mapping)
        else {}
    )
    summary_execution_fields = (
        execution_row_fields(execution_provenance) if execution_provenance else {}
    )

    # Collect per-config/dataset/seed results
    per_run_results: List[Dict[str, Any]] = []
    for row in rows:
        entry: Dict[str, Any] = {
            "dataset_id": row.get("dataset_id", ""),
            "seed": row.get("seed", 0),
            "config": row.get("config", ""),
            "protocol": row.get("protocol", "holdout"),
            "domain": row.get("domain", ""),
            "platform": row.get("platform", ""),
            "balanced_accuracy": row.get("balanced_accuracy", float("nan")),
            "macro_f1": row.get("macro_f1", float("nan")),
            "hybrid_score": row.get("hybrid_score", float("nan")),
            "roc_auc": row.get("roc_auc", float("nan")),
            "roc_curve_type": row.get("roc_curve_type", "unavailable"),
            "roc_auc_source": row.get("roc_auc_source", "unavailable"),
            "roc_curve_points": row.get("roc_curve_points", []),
            "roc_curves_by_method": row.get("roc_curves_by_method", {}),
            "classifier_conformal_applied": int(row.get("classifier_conformal_applied", 0) or 0),
            "classifier_conformal_coverage": row.get("classifier_conformal_coverage", float("nan")),
            "classifier_conformal_set_size_mean": row.get("classifier_conformal_set_size_mean", float("nan")),
            "classifier_conformal_singleton_rate": row.get("classifier_conformal_singleton_rate", float("nan")),
            "classifier_conformal_skip_reason": row.get("classifier_conformal_skip_reason", ""),
            "selected_features": row.get("selected_features", 0),
            "model": row.get("model", ""),
            "tier": row.get("tier", ""),
        }
        # Runtime breakdowns
        entry["runtime"] = {
            "fs_time_sec": row.get("fs_time_sec", 0.0),
            "dist_time_sec": row.get("dist_time_sec", 0.0),
            "transform_time_sec": row.get("transform_time_sec", 0.0),
        }
        # DF diagnostics
        entry["df_diagnostics"] = {
            "n_dist_features_fitted": row.get("n_dist_features_fitted", 0),
            "n_dist_features_transformed": row.get("n_dist_features_transformed", 0),
            "n_dist_rejected": row.get("n_dist_rejected", 0),
            "n_dist_skipped_unreliable": row.get("n_dist_skipped_unreliable", 0),
            "n_dist_skipped_block_cv": row.get("n_dist_skipped_block_cv", 0),
            "n_low_gof_downweighted": row.get("n_low_gof_downweighted", 0),
        }
        # FS method source
        entry["enabled_methods_source"] = row.get("enabled_methods_source", "")
        entry["sota_matched_protocol"] = _sota_summary_protocol(row)
        entry["oracle_diagnostics"] = {
            "oracle_stability_mean_rank_correlation": row.get("oracle_stability_mean_rank_correlation", None),
            "evaluation_failures_total": row.get("evaluation_failures_total", 0),
            "copula_low_information_reason": row.get("copula_low_information_reason", ""),
        }
        entry.update(summary_execution_fields)
        per_run_results.append(entry)

    # Config snapshot from metadata
    config_flags = metadata.get("config_flags", {})

    # Anti-gaming telemetry (measurement-only, no promotion logic changes).
    hard_rows = [r for r in rows if str(r.get("tier", "")) == "hard"]
    hard_by_dataset: Dict[str, float] = {}
    for r in hard_rows:
        ds = str(r.get("dataset_id", ""))
        if not ds:
            continue
        hard_by_dataset[ds] = hard_by_dataset.get(ds, 0.0) + float(r.get("balanced_accuracy", 0.0))
    hard_vals = np.asarray(list(hard_by_dataset.values()), dtype=float)
    t1_top_share = 0.0
    if hard_vals.size > 0 and np.sum(np.abs(hard_vals)) > 1e-12:
        k = max(1, int(np.ceil(0.2 * hard_vals.size)))
        top = np.sort(np.abs(hard_vals))[::-1][:k]
        t1_top_share = float(np.sum(top) / np.sum(np.abs(hard_vals)))

    rerun_counts = metadata.get("candidate_rerun_counts", {})
    t3_asymmetry_ratio = 0.0
    if isinstance(rerun_counts, dict) and rerun_counts:
        vals = np.asarray([float(v) for v in rerun_counts.values()], dtype=float)
        med = float(np.median(vals)) if vals.size else 0.0
        mx = float(np.max(vals)) if vals.size else 0.0
        t3_asymmetry_ratio = float(mx / med) if med > 1e-12 else 0.0

    shadow_meta = metadata.get("shadow_evaluator", {})
    if not isinstance(shadow_meta, dict):
        shadow_meta = {}

    # T-R-274: seed variance guard — flag datasets with BA std > 0.10 across seeds.
    seed_variance_guard: Dict[str, Any] = {}
    _ds_ba_map: Dict[str, List[float]] = {}
    for r in rows:
        ds = str(r.get("dataset_id", ""))
        ba = r.get("balanced_accuracy")
        if ds and ba is not None:
            _ds_ba_map.setdefault(ds, []).append(float(ba))
    flagged_datasets = []
    for ds, ba_vals in _ds_ba_map.items():
        if len(ba_vals) >= 2:
            std_val = float(np.std(ba_vals, ddof=1))
            if std_val > 0.10:
                flagged_datasets.append({
                    "dataset_id": ds,
                    "ba_std": round(std_val, 5),
                    "n_seeds": len(ba_vals),
                    "ba_values": [round(v, 5) for v in ba_vals],
                })
    seed_variance_guard = {
        "seed_variance_flag": len(flagged_datasets) > 0,
        "threshold": 0.10,
        "n_flagged": len(flagged_datasets),
        "flagged_datasets": flagged_datasets,
    }

    telemetry_missing_methods = int(
        np.sum([int(r.get("telemetry_effective_methods_missing", 0) or 0) for r in rows])
    )
    telemetry_mapie_requested = int(
        np.sum([int(r.get("telemetry_mapie_requested", 0) or 0) for r in rows])
    )
    telemetry_mapie_mismatch = int(
        np.sum([int(r.get("telemetry_mapie_activation_mismatch", 0) or 0) for r in rows])
    )
    matched_protocol_failures: List[Dict[str, Any]] = []
    for failure in failures:
        protocol = failure.get("sota_matched_protocol")
        if not isinstance(protocol, dict) or not protocol:
            continue
        matched_protocol_failures.append(
            {
                "dataset_id": str(failure.get("dataset_id", "")),
                "seed": failure.get("seed"),
                "config": str(failure.get("config", "")),
                "status": str(failure.get("status", "")),
                "error": str(failure.get("error", "")),
                "sota_matched_protocol": dict(protocol),
                "executed_classifier": str(
                    failure.get("sota_matched_executed_classifier", "")
                ),
                "executed_canonical_classifier": str(
                    failure.get("sota_matched_executed_canonical_classifier", "")
                ),
            }
        )

    summary: Dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "fs_method_preset": metadata.get("fs_method_set", "unknown"),
        "datasets": metadata.get("datasets", []),
        "seeds": metadata.get("seeds", []),
        "compute_budget": metadata.get("compute_budget", "standard"),
        "dist_criterion": metadata.get("dist_criterion", "simple"),
        "execution_provenance": execution_provenance,
        "n_total_runs": len(rows),
        "n_failures": len(failures),
        "results": per_run_results,
        "sota_matched_protocol_failures": matched_protocol_failures,
        "config_snapshot": config_flags,
        "anti_gaming_telemetry": {
            "t1_selection_concentration_share": float(t1_top_share),
            "t2_negative_drift_count_easy_medium": int(
                np.sum([
                    1
                    for r in rows
                    if str(r.get("tier", "")) in {"easy", "medium"}
                    and float(r.get("balanced_accuracy", 0.0)) < 0.0
                ])
            ),
            "t3_rerun_asymmetry_ratio": float(t3_asymmetry_ratio),
        },
        "shadow_evaluator": {
            "enabled": bool(shadow_meta.get("enabled", False)),
            "frozen_subset_id": str(shadow_meta.get("frozen_subset_id", "")),
            "concordance_rate": float(shadow_meta.get("concordance_rate", 0.0)),
            "n_compared": int(shadow_meta.get("n_compared", 0)),
            "disagreement_count": int(shadow_meta.get("disagreement_count", 0)),
        },
        # T-R-274: seed variance guard.
        "seed_variance_guard": seed_variance_guard,
        "telemetry_hardening": {
            "effective_methods_missing_rows": telemetry_missing_methods,
            "effective_methods_missing_rate": (
                float(telemetry_missing_methods / max(1, len(rows)))
            ),
            "mapie_requested_rows": telemetry_mapie_requested,
            "mapie_activation_mismatch_rows": telemetry_mapie_mismatch,
            "mapie_activation_mismatch_rate": (
                float(telemetry_mapie_mismatch / max(1, telemetry_mapie_requested))
                if telemetry_mapie_requested > 0
                else float("nan")
            ),
        },
    }
    return summary
