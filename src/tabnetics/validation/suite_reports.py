"""Validation-suite CSVs, dataset manifest, failures and metadata."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Tuple

import pandas as pd

from tabnetics.datasets.validation_catalog import ValidationDatasetSpec

from .suite_summary import summarize_domains


def _dataset_to_json(spec: ValidationDatasetSpec) -> Dict[str, Any]:
    data = asdict(spec)
    data["params"] = dict(spec.params)
    return data


def write_suite_report(
    run_output_dir: Path,
    *,
    args: argparse.Namespace,
    runs_df: pd.DataFrame,
    summaries: Tuple[pd.DataFrame, pd.DataFrame],
    failures: List[Dict[str, Any]],
    selected_ids: List[str],
    catalog: Dict[str, ValidationDatasetSpec],
    base_components: Dict[str, bool],
    noop_components: Iterable[str],
    pipeline_config_counts: Dict[str, int],
    repo_root: Path | None,
    build_code_provenance: Callable[..., Dict[str, Any]],
) -> Path:
    """Write all CSV and JSON files for a completed run."""
    summary_df, by_config_df = summaries
    domain_summary_df = summarize_domains(runs_df)
    runs_path = run_output_dir / "validation_runs.csv"
    summary_path = run_output_dir / "validation_summary_by_dataset.csv"
    by_config_path = run_output_dir / "validation_summary_by_config.csv"
    domain_summary_path = run_output_dir / "validation_summary_by_domain.csv"
    failures_path = run_output_dir / "validation_failures.json"
    metadata_path = run_output_dir / "validation_metadata.json"
    datasets_path = run_output_dir / "validation_dataset_manifest.json"

    runs_df.to_csv(runs_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    by_config_df.to_csv(by_config_path, index=False)
    if not domain_summary_df.empty:
        domain_summary_df.to_csv(domain_summary_path, index=False)

    metadata = {
        "selected_datasets": selected_ids,
        "pipelines": args.pipelines,
        "dataset_sets": args.dataset_sets,
        "seeds": args.seeds,
        "ablation_profile": args.ablation_profile,
        "ablation_component_overrides": {
            "enable": args.enable_components,
            "disable": args.disable_components,
            "subset": args.ablation_components,
        },
        "component_defaults": base_components,
        "dataset_integrity": {
            "policy": str(args.dataset_integrity_policy),
            "min_classes": int(args.dataset_min_classes),
            "min_class_count": int(args.dataset_min_class_count),
            "allow_synthetic_fallback": bool(args.allow_synthetic_fallback),
        },
        "noop_components": sorted(noop_components),
        "pipeline_config_counts": pipeline_config_counts,
        "output_files": {
            "runs": str(runs_path),
            "summary_by_dataset": str(summary_path),
            "summary_by_config": str(by_config_path),
            "summary_by_domain": str(domain_summary_path) if not domain_summary_df.empty else "",
            "failures": str(failures_path),
        },
        "code_provenance": build_code_provenance(
            repo_root=repo_root,
            dataset_ids=selected_ids,
            command=sys.argv,
            extra_paths={"metadata": metadata_path, "dataset_manifest": datasets_path},
        ),
    }

    with failures_path.open("w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    dataset_manifest = {ds_id: _dataset_to_json(catalog[ds_id]) for ds_id in selected_ids}
    with datasets_path.open("w", encoding="utf-8") as f:
        json.dump(dataset_manifest, f, indent=2)

    print(f"Run output directory: {run_output_dir}")
    print(f"Saved run-level results to: {runs_path}")
    print(f"Saved dataset summary to: {summary_path}")
    print(f"Saved config summary to: {by_config_path}")
    print(f"Saved metadata to: {metadata_path}")
    print(f"Saved failures to: {failures_path}")

    return run_output_dir
