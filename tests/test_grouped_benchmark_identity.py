"""Manifest binding with actual ordinary and supplied runner execution."""

import copy

import numpy as np
import pytest
from tabnetics.benchmarks.grouped_feature_schema import (
    SCHEMA_VERSION,
    bind_grouped_feature_schema,
    matrix_sha256,
)
from tabnetics.benchmarks.runner import (
    _run_pipeline_instance,
    _run_pipeline_with_hard_timeout,
    build_arg_parser,
    clone_config,
)
from tabnetics.pipeline.pipeline import DistributionFeatureSelectionPipeline
from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ResamplingPolicy,
    SplitAssignment,
)

from .test_grouped_pipeline_wiring import grouped_config, grouped_data


def manifest_for(X):
    return {
        "schema_version": SCHEMA_VERSION,
        "datasets": [
            {
                "dataset_id": "tiny_grouped",
                "seed": 17,
                "width": X.shape[1],
                "declared_origin": "synthetic fixture author supplied measurement identifiers",
                "matrix_sha256": matrix_sha256(X),
                "feature_ids": list(X.columns),
            }
        ],
    }


@pytest.mark.parametrize("supplied", [False, True])
def test_real_runner_ordinary_and_supplied_split(supplied):
    X, y = grouped_data()
    manifest = manifest_for(X)
    bound = bind_grouped_feature_schema(
        X.to_numpy(), dataset_id="tiny_grouped", seed=17, manifest=manifest
    )
    context = None
    split_id = None
    if supplied:
        split_id = "fixture-holdout"
        context = FitResamplingContext(
            n_rows=len(y),
            policy=ResamplingPolicy(kind="supplied"),
            supplied_splits=(
                SplitAssignment(
                    scope="outer",
                    split_id=split_id,
                    train_indices=tuple(range(60)),
                    test_indices=tuple(range(60, 80)),
                    source="fixture",
                ),
                SplitAssignment(
                    scope="classifier_conformal_split",
                    split_id="conformal",
                    train_indices=tuple(range(40)),
                    test_indices=tuple(range(40, 60)),
                    source="fixture",
                    allow_unassigned=True,
                ),
            )
            + tuple(
                SplitAssignment(
                    scope="classifier_selection_cv",
                    split_id=f"inner-{fold}",
                    train_indices=tuple(i for i in range(60) if i // 20 != fold),
                    test_indices=tuple(range(fold * 20, (fold + 1) * 20)),
                    source="fixture",
                    allow_unassigned=True,
                )
                for fold in range(3)
            ),
        )
    result = _run_pipeline_instance(
        DistributionFeatureSelectionPipeline(grouped_config()),
        X=bound,
        y=y,
        batch_labels=None,
        dataset_name="tiny_grouped",
        seed=17,
        resampling_context=context,
        supplied_split_id=split_id,
        capture_artifacts=True,
        capture_diagnostics=True,
    )
    assert result.config_snapshot["grouped_execution"]["named_inference_required"]
    assert "artifact_error" not in result.model_bundle, result.model_bundle
    assert result.model_bundle["grouped_identity"]["input_feature_ids"] == list(
        X.columns
    )
    if supplied:
        assert result.n_train == 60


@pytest.mark.parametrize(
    "mutation", ["missing", "values", "width", "dataset", "ids", "origin"]
)
def test_manifest_missing_or_mismatch_rejects_before_execution(mutation):
    X, _y = grouped_data()
    manifest = manifest_for(X)
    if mutation == "missing":
        manifest = None
    elif mutation == "values":
        X.iloc[0, 1] += 1
    elif mutation == "width":
        manifest["datasets"][0]["width"] += 1
    elif mutation == "dataset":
        manifest["datasets"][0]["dataset_id"] = "other"
    elif mutation == "ids":
        manifest["datasets"][0]["feature_ids"] = ["duplicate"] * X.shape[1]
    else:
        manifest["datasets"][0]["declared_origin"] = ""
    with pytest.raises(ValueError):
        bind_grouped_feature_schema(
            X.to_numpy(), dataset_id="tiny_grouped", seed=17, manifest=manifest
        )


def test_bound_frame_mutation_and_regenerated_ids_reject():
    X, y = grouped_data()
    bound = bind_grouped_feature_schema(
        X.to_numpy(), dataset_id="tiny_grouped", seed=17, manifest=manifest_for(X)
    )
    bound.iloc[0, 1] += 1
    with pytest.raises(ValueError, match="matrix_mismatch"):
        _run_pipeline_instance(
            DistributionFeatureSelectionPipeline(grouped_config()),
            X=bound,
            y=y,
            batch_labels=None,
            dataset_name="tiny_grouped",
            seed=17,
            resampling_context=None,
            supplied_split_id=None,
            capture_artifacts=False,
            capture_diagnostics=False,
        )


def test_cli_and_config_clone_preserve_grouped_policy():
    args = build_arg_parser().parse_args(
        [
            "--fs-correlation-mode",
            "grouped",
            "--fs-correlation-threshold",
            "0.85",
            "--fs-correlation-block-size",
            "7",
            "--fs-correlation-protected-feature-ids",
            "signal",
            "--grouped-feature-schema-manifest",
            "fixture.json",
        ]
    )
    assert args.fs_correlation_mode == "grouped"
    assert args.fs_correlation_threshold == 0.85
    assert args.grouped_feature_schema_manifest == "fixture.json"
    config = grouped_config(
        fs_correlation_threshold=0.85,
        fs_correlation_block_size=7,
        fs_correlation_protected_feature_ids=("signal",),
    )
    cloned = clone_config(config)
    assert cloned.fs_correlation_mode == "grouped"
    assert cloned.fs_correlation_threshold == 0.85
    assert cloned.fs_correlation_protected_feature_ids == ("signal",)
    assert copy.deepcopy(config).fs_correlation_block_size == 7
    assert matrix_sha256(np.asarray([[1.0, 2.0]])) != matrix_sha256(
        np.asarray([[2.0, 1.0]])
    )


def test_real_hard_timeout_worker_preserves_manifest_and_names():
    X, y = grouped_data()
    bound = bind_grouped_feature_schema(
        X.to_numpy(), dataset_id="tiny_grouped", seed=17, manifest=manifest_for(X)
    )
    result = _run_pipeline_with_hard_timeout(
        cfg=grouped_config(),
        X=bound,
        y=y,
        dataset_name="tiny_grouped",
        seed=17,
        # A real worker also attests every loaded module before returning its bundle.
        timeout_sec=90,
        use_hard_kill=True,
        capture_artifacts=True,
        capture_diagnostics=True,
    )
    assert result.model_bundle["grouped_identity"]["input_feature_ids"] == list(
        X.columns
    )
    assert result.config_snapshot["grouped_execution"]["n_input_features"] == X.shape[1]
