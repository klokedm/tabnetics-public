"""Synthetic feature-selection datasets exclusive to the benchmark."""

from __future__ import annotations

from . import DatasetSpec


def datasets() -> dict[str, DatasetSpec]:
    return {
        "synthetic_easy_dfshift": DatasetSpec(
            dataset_id="synthetic_easy_dfshift",
            display_name="Synthetic Easy DF-Shift",
            pipeline="fs",
            tier="easy",
            loader_kind="synthetic_benchmark",
            params={
                "fs_fraction": 0.40,
                "n_final_features": 40,
                "notes": "High-separation synthetic with class-conditional marginal shifts.",
            },
            source_kind="synthetic",
        ),
        "synthetic_medium_mixed": DatasetSpec(
            dataset_id="synthetic_medium_mixed",
            display_name="Synthetic Medium Mixed",
            pipeline="fs",
            tier="medium",
            loader_kind="synthetic_benchmark",
            params={
                "fs_fraction": 0.40,
                "n_final_features": 50,
                "notes": "Moderate overlap with skew/heavy-tail perturbations.",
            },
            source_kind="synthetic",
        ),
        "synthetic_very_hard_sparse": DatasetSpec(
            dataset_id="synthetic_very_hard_sparse",
            display_name="Synthetic Very Hard Sparse",
            pipeline="fs",
            tier="very_hard",
            loader_kind="synthetic_benchmark",
            params={
                "fs_fraction": 0.40,
                "n_final_features": 60,
                "notes": "Multiclass sparse-signal problem with contamination/heaping.",
            },
            source_kind="synthetic",
        ),
    }
