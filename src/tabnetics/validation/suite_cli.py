"""Argument definitions and dataset listing for tabnetics-validation-suite."""

from __future__ import annotations

import argparse
from typing import Dict

import pandas as pd

from tabnetics.datasets.validation_catalog import DATASET_SETS, ValidationDatasetSpec


def _print_dataset_listing(catalog: Dict[str, ValidationDatasetSpec]) -> None:
    rows = []
    for ds_id, spec in catalog.items():
        rows.append(
            {
                "dataset_id": ds_id,
                "pipeline": spec.pipeline,
                "tier": spec.tier,
                "loader_kind": spec.loader_kind,
                "display_name": spec.display_name,
            }
        )
    df = pd.DataFrame(rows).sort_values(["pipeline", "tier", "dataset_id"])  # type: ignore[arg-type]
    print(df.to_string(index=False))
    print("\nAvailable dataset sets:")
    for set_name in sorted(DATASET_SETS.keys()):
        print(f"- {set_name}: {len(DATASET_SETS[set_name])} datasets")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified validation suite for distribution fitting, feature selection, and integrated pipeline tests"
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=["fs", "df", "integrated"],
        choices=["fs", "df", "integrated"],
        help="Pipelines to run",
    )
    parser.add_argument(
        "--dataset-sets",
        nargs="+",
        default=[],
        help="Named dataset sets (e.g., all, fs_all, df_hard, integrated_all)",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help="Explicit dataset ids to include",
    )
    parser.add_argument(
        "--exclude-datasets",
        nargs="*",
        default=[],
        help="Dataset ids to exclude",
    )
    parser.add_argument(
        "--max-datasets",
        type=int,
        default=None,
        help="Optional cap after selection",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print available dataset ids and exit",
    )

    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--fs-fraction", type=float, default=0.4)
    parser.add_argument("--n-final-features", type=int, default=50)

    parser.add_argument(
        "--df-criterion",
        type=str,
        default="simple",
        choices=["simple", "cvm_p", "ks_p", "bic", "aic", "aicc", "cv", "cv_loglik", "crps", "mnpo_oracle"],
    )
    parser.add_argument("--df-rejection-threshold", type=float, default=0.01)

    parser.add_argument(
        "--integrated-dist-criterion",
        type=str,
        default="simple",
        choices=["simple", "cvm_p", "ks_p", "bic", "aic", "aicc", "cv", "cv_loglik", "crps", "mnpo_oracle"],
    )
    parser.add_argument("--integrated-max-dist-features", type=int, default=128)

    parser.add_argument(
        "--ablation-profile",
        type=str,
        default="single_off",
        choices=["none", "single_off", "single_toggle"],
    )
    parser.add_argument(
        "--ablation-components",
        nargs="*",
        default=None,
        help="Optional subset of component keys to ablate",
    )
    parser.add_argument("--enable-components", nargs="*", default=[])
    parser.add_argument("--disable-components", nargs="*", default=[])

    parser.add_argument(
        "--allow-synthetic-fallback",
        dest="allow_synthetic_fallback",
        action="store_true",
        help="Enable synthetic fallback when real dataset loading fails",
    )
    parser.add_argument(
        "--no-synthetic-fallback",
        dest="allow_synthetic_fallback",
        action="store_false",
        help="Fail when synthetic fallback is disabled",
    )
    parser.set_defaults(allow_synthetic_fallback=False)
    parser.add_argument(
        "--dataset-integrity-policy",
        type=str,
        default="error",
        choices=["fallback", "skip", "error"],
        help=(
            "Policy when loaded dataset fails class-diversity sanity checks "
            "(n_classes/min class count)."
        ),
    )
    parser.add_argument(
        "--dataset-min-classes",
        type=int,
        default=2,
        help="Minimum required number of classes after loading.",
    )
    parser.add_argument(
        "--dataset-min-class-count",
        type=int,
        default=1,
        help="Minimum required samples per class after loading.",
    )

    parser.add_argument("--synthetic-sample-cap", type=int, default=2500)
    parser.add_argument("--synthetic-feature-cap", type=int, default=10000)

    parser.add_argument(
        "--output-dir",
        type=str,
        default="run_artifacts/validation/unified_suite",
    )
    return parser
