"""CSV and JSON output handling for the benchmark runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

from tabnetics.datasets.benchmark_catalog import DATASET_SETS
from tabnetics.validation.core.provenance import (
    build_canonical_benchmark_artifact_provenance,
    build_code_provenance,
    write_json,
)

from .profiles import SotaMatchedClassifierProtocol
from .run_metadata import configuration_flags
from .run_summary import (
    _attach_execution_frame_fields,
    _build_run_summary,
    _build_shadow_evaluator_pilot,
    summary_tables,
)
from .task_dispatch import TaskResults


def write_benchmark_reports(
    run_dir: Path,
    *,
    args: argparse.Namespace,
    selected: List[str],
    results: TaskResults,
    execution_provenance: Mapping[str, Any],
    execution_fields: Mapping[str, Any],
    execution_provenance_path: Path,
    canonical_execution: bool,
    matched_protocols: Mapping[str, SotaMatchedClassifierProtocol],
) -> Path:
    """Persist task outputs, keeping failed runs and canonical artifact identities distinct."""
    all_rows = results.rows
    failures = results.failures
    all_model_bundles = results.model_bundles
    all_run_diagnostics = results.run_diagnostics
    if not all_rows:
        failures_path = run_dir / "df_fs_failures.json"
        model_bundles_path = run_dir / "df_fs_model_bundles.json"
        run_diagnostics_path = run_dir / "df_fs_run_diagnostics.json"
        with failures_path.open("w", encoding="utf-8") as handle:
            json.dump(failures, handle, indent=2, default=str)
        with model_bundles_path.open("w", encoding="utf-8") as handle:
            json.dump(all_model_bundles, handle, indent=2, default=str)
        with run_diagnostics_path.open("w", encoding="utf-8") as handle:
            json.dump(all_run_diagnostics, handle, indent=2, default=str)
        raise RuntimeError(
            "No successful runs were produced; wrote failure diagnostics to "
            f"{failures_path}."
        )

    runs_df, summary_df, sota_df, ablation_df = summary_tables(all_rows, execution_fields)

    runs_path = run_dir / "df_fs_runs.csv"
    summary_path = run_dir / "df_fs_summary.csv"
    sota_path = run_dir / "df_fs_sota_comparison.csv"
    ablation_path = run_dir / "df_fs_ablation_deltas.csv"
    failures_path = run_dir / "df_fs_failures.json"
    metadata_path = run_dir / "df_fs_metadata.json"
    artifact_provenance_path = run_dir / "df_fs_artifact_provenance.json"
    model_bundles_path = run_dir / "df_fs_model_bundles.json"
    run_diagnostics_path = run_dir / "df_fs_run_diagnostics.json"

    runs_df.to_csv(runs_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    sota_df.to_csv(sota_path, index=False)
    ablation_df.to_csv(ablation_path, index=False)


    shadow_path = run_dir / "shadow_evaluator_pilot.csv"
    shadow_meta: Dict[str, Any] = {
        "enabled": False,
        "frozen_subset_id": "",
        "n_compared": 0,
        "concordance_rate": 0.0,
        "disagreement_count": 0,
    }
    if bool(getattr(args, "enable_shadow_evaluator", False)):
        frozen_subset = tuple(getattr(args, "shadow_frozen_datasets", []) or ())
        shadow_df, shadow_meta = _build_shadow_evaluator_pilot(
            all_rows,
            frozen_dataset_ids=frozen_subset,
        )
        if not shadow_df.empty:
            _attach_execution_frame_fields(shadow_df, execution_fields)
            shadow_df.to_csv(shadow_path, index=False)

    with model_bundles_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": "1.0",
                "artifact_type": "df_fs_model_bundle_collection",
                "execution_provenance": execution_provenance,
                "n_items": int(len(all_model_bundles)),
                "items": all_model_bundles,
            },
            f,
            indent=2,
        )
    with run_diagnostics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": "1.0",
                "artifact_type": "df_fs_run_diagnostics_collection",
                "execution_provenance": execution_provenance,
                "n_items": int(len(all_run_diagnostics)),
                "items": all_run_diagnostics,
            },
            f,
            indent=2,
        )

    metadata = {
        "datasets": selected,
        "seeds": args.seeds,
        "execution_provenance": execution_provenance,
        "ablation_profile": args.ablation_profile,
        "fs_method_set": args.fs_method_set,
        "sota_matched_protocol_catalog": {
            dataset_id: protocol.to_record()
            for dataset_id, protocol in matched_protocols.items()
        },
        "max_workers": args.max_workers,
        "dataset_set_sizes": {k: len(v) for k, v in DATASET_SETS.items()},
        "compute_budget": args.compute_budget,
        "dist_criterion": args.dist_criterion,
        "config_flags": configuration_flags(args),
        "shadow_evaluator": dict(shadow_meta),
        "artifact_counts": {
            "model_bundles": int(len(all_model_bundles)),
            "run_diagnostics": int(len(all_run_diagnostics)),
        },
        "notes": (
            "SOTA comparisons are reported as protocol families "
            "(strict_holdout vs inflated literature references) with protocol-gap disclaimers."
        ),
        "outputs": {
            "runs": str(runs_path),
            "summary": str(summary_path),
            "sota_comparison": str(sota_path),
            "ablation_deltas": str(ablation_path),
            "failures": str(failures_path),
            "model_bundles": str(model_bundles_path),
            "run_diagnostics": str(run_diagnostics_path),
            "execution_provenance": str(execution_provenance_path),
            "artifact_provenance": (
                str(artifact_provenance_path) if canonical_execution else ""
            ),
            "shadow_evaluator": str(shadow_path) if bool(shadow_meta.get("enabled", False)) else "",
        },
        "code_provenance": build_code_provenance(
            dataset_ids=selected,
            command=sys.argv,
            extra_paths={
                "metadata": metadata_path,
                "runs": runs_path,
                "execution_provenance": execution_provenance_path,
            },
        ),
    }

    with failures_path.open("w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if canonical_execution:
        artifact_provenance = build_canonical_benchmark_artifact_provenance(
            execution_provenance=execution_provenance,
            artifact_paths={
                "df_fs_runs.csv": runs_path,
                "df_fs_summary.csv": summary_path,
                "df_fs_sota_comparison.csv": sota_path,
                "df_fs_ablation_deltas.csv": ablation_path,
                "df_fs_metadata.json": metadata_path,
                "df_fs_execution_provenance.json": execution_provenance_path,
            },
        )
        write_json(artifact_provenance_path, artifact_provenance)

    print(f"Run output directory: {run_dir}")
    print(f"Saved run-level results to: {runs_path}")
    print(f"Saved summary to: {summary_path}")
    print(f"Saved SOTA comparison to: {sota_path}")
    print(f"Saved ablation deltas to: {ablation_path}")
    print(f"Saved model bundles to: {model_bundles_path}")
    print(f"Saved run diagnostics to: {run_diagnostics_path}")
    print(f"Saved execution provenance to: {execution_provenance_path}")
    print(f"Saved metadata to: {metadata_path}")
    if canonical_execution:
        print(f"Saved artifact provenance to: {artifact_provenance_path}")
    else:
        print("Execution marked noncanonical: materialized input identity incomplete")

    # Emit compact per-run summary (opt-in via --emit-summary).
    if getattr(args, "emit_summary", False):
        summary_obj = _build_run_summary(
            rows=all_rows,
            failures=failures,
            metadata=metadata,
            run_dir=run_dir,
        )
        summary_dir_str = str(getattr(args, "summary_dir", "") or "").strip()
        if summary_dir_str:
            summary_out_dir = Path(summary_dir_str)
            summary_out_dir.mkdir(parents=True, exist_ok=True)
        else:
            summary_out_dir = run_dir
        run_summary_path = summary_out_dir / "run_summary_v1.json"
        with run_summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_obj, f, indent=2, default=str)
        print(f"Saved per-run summary to: {run_summary_path}")

    return run_dir
