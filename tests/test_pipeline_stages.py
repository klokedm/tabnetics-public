"""Public call and artifact contracts across the DF+FS stage boundaries."""

from inspect import signature
from pathlib import Path

import numpy as np
import pytest
from tabnetics.feature_selection import FeatureSelector
from tabnetics.pipeline import (
    DFFSClassifier,
    DFFSConfig,
    DistributionFeatureSelectionPipeline,
    FittedPipelineComponents,
    IncompleteFeatureSelectionError,
    pipeline,
    stacking,
    stacking_evaluation,
    stacking_sources,
)
from tabnetics.pipeline.results import DFFSResult, PipelineRunResult
from tabnetics.pipeline.stages import audit, evaluation, fitting, selection, training


def test_legacy_imports_still_resolve_to_the_active_implementations():
    assert DFFSConfig is pipeline.DFFSConfig
    assert (
        DistributionFeatureSelectionPipeline
        is pipeline.DistributionFeatureSelectionPipeline
    )
    assert DFFSResult is PipelineRunResult is pipeline.PipelineRunResult
    assert FittedPipelineComponents is pipeline.FittedPipelineComponents
    assert pipeline._load_feature_selector_cls() is FeatureSelector
    assert pipeline.SupportProfile is audit.SupportProfile
    assert pipeline.DataAuditReport is audit.DataAuditReport
    assert pipeline.DistributionFitSummary is fitting.DistributionFitSummary
    assert IncompleteFeatureSelectionError is selection.IncompleteFeatureSelectionError
    for cls in (
        DFFSConfig,
        pipeline.DFFSReproducibleModel,
        DistributionFeatureSelectionPipeline,
        FittedPipelineComponents,
        PipelineRunResult,
    ):
        assert cls.__module__ == "tabnetics.pipeline.pipeline"


@pytest.mark.parametrize(
    ("facade", "stage", "result"),
    [
        ("_fit_components", training.fit_training_rows, FittedPipelineComponents),
        ("run_pre_split", evaluation.evaluate_partition, PipelineRunResult),
    ],
)
def test_stage_argument_defaults_and_factories_are_forwarded(
    monkeypatch, facade, stage, result
):
    instance = DistributionFeatureSelectionPipeline()
    entry = getattr(instance, facade)
    parameters = signature(entry).parameters
    inputs = {key: object() for key in parameters}
    marker = object()

    def record(owner, **forwarded):
        assert owner is instance
        assert forwarded.pop("runtime_model_type") is pipeline.DFFSReproducibleModel
        assert forwarded.pop("result_type") is result
        assert forwarded == inputs
        return marker

    assert getattr(pipeline, stage.__name__) is stage
    for name, parameter in parameters.items():
        assert signature(stage).parameters[name] == parameter
    monkeypatch.setattr(pipeline, stage.__name__, record)
    assert entry(**inputs) is marker


def test_train_and_evaluation_paths_do_not_exchange_outcomes(monkeypatch):
    y = np.tile([0, 1], 40)
    rng = np.random.default_rng(337)
    X = rng.normal(size=(len(y), 9))
    X[:, 0] += 3 * y
    config = DFFSConfig(
        random_seed=17,
        n_final_features=3,
        selection_strategy="legacy_voting",
        enabled_methods=("anova_f",),
        model_candidates=("lr",),
        apply_cdf_transform=False,
        stage2_ratio_augmentation_enabled=False,
        include_elastic_net_model=False,
        include_rf_model=False,
        include_svm_linear_model=False,
        include_knn_model=False,
        include_dlda_model=False,
        include_nb_model=False,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("a training-only refit invoked the held-out evaluation stage")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "evaluate_partition", forbidden)
        trained = DFFSClassifier(config=config, random_state=17).fit(X[:60], y[:60])
    assert type(trained.components_) is FittedPipelineComponents
    predictions = []
    for labels in (y[60:], 1 - y[60:]):
        report = DistributionFeatureSelectionPipeline(config).run_pre_split(
            X[:60], y[:60], X[60:], labels, seed=17, capture_artifacts=True
        )
        assert type(report) is PipelineRunResult
        fitted = pipeline.DFFSReproducibleModel.from_json_dict(
            report.model_bundle, trusted_legacy_pickle=True
        )
        predictions.append(fitted.predict(X[60:]))
    np.testing.assert_array_equal(predictions[0], predictions[1])
    np.testing.assert_array_equal(predictions[0], trained.predict(X[60:]))


def test_stacking_receipts_bind_the_stage_and_selector_implementations(monkeypatch):
    root = Path(pipeline.__file__).resolve().parents[1]
    stages = {
        path.relative_to(root).as_posix()
        for path in (root / "pipeline/stages").glob("*.py")
    }
    assert set(stacking_sources.STAGE_PATHS) == stages
    paths = stages | {
        "core/runtime.py",
        "feature_selection/base.py",
        "feature_selection/cv.py",
        "feature_selection/dispatch.py",
        "feature_selection/selector.py",
        "feature_selection/selector_diagnostics.py",
        "feature_selection/stability_base.py",
    }
    config = DFFSConfig(enabled_methods=("anova_f",))

    def observe():
        return stacking._observe_method_execution(None, config)[
            "observer_dependencies_sha256"
        ]

    original = observe()
    outer = stacking_evaluation._source_identity()
    assert paths <= set(original) <= set(stacking_sources.FIT_PATHS)
    assert set(original) == set(stacking_evaluation._OBSERVER_PATHS)
    assert all(original[path] == outer[path] for path in paths)
    read_bytes = Path.read_bytes
    targets = {root / path for path in paths}

    def changed(path):
        content = read_bytes(path)
        return content + b"\n" if path in targets else content

    monkeypatch.setattr(Path, "read_bytes", changed)
    revised = observe()
    updated = stacking_evaluation._source_identity()
    assert {path for path in original if original[path] != revised[path]} == paths
    assert {path for path in outer if outer[path] != updated[path]} == paths


def test_stage_type_hints_resolve_from_the_public_entry_point():
    from typing import get_type_hints

    cls = DistributionFeatureSelectionPipeline
    assert (
        get_type_hints(cls._capture_nested_pairing_fold)["result"] is PipelineRunResult
    )
    assert get_type_hints(cls._resolve_meta_learning_runtime_config)["return"]


def test_audit_and_distribution_hooks_remain_live_after_construction():
    from contextlib import ExitStack
    from unittest.mock import patch

    fitter = pipeline.DistributionFitter()
    with ExitStack() as context:
        hooks = {
            name: context.enter_context(
                patch.object(pipeline, name, wraps=getattr(pipeline, name))
            )
            for name in (
                "UnifiedDistributionSelectorV6",
                "DistributionFitSummary",
                "SupportProfile",
                "DataAuditReport",
                "_dist_summary_to_dict",
                "_gaussian_expected_abs",
            )
        }
        fitter._build_selector(fitter._base_distributions, random_state=72)
        summary = fitter.select_best_distribution(np.ones(6))
        pipeline._serialize_distribution_summary(summary)
        pipeline._crps_uq_decompose_gaussian_ensemble([0.0, 1.0], [1.0, 2.0])
    for hook in hooks.values():
        hook.assert_called_once()


def test_iid_controls_exercise_both_original_splitter_bindings():
    from unittest.mock import patch

    engine = DistributionFeatureSelectionPipeline()
    y = np.tile([0, 1], 40)
    X = np.random.default_rng(411).normal(size=(len(y), 4))
    with (
        patch.object(
            pipeline, "StratifiedKFold", wraps=pipeline.StratifiedKFold
        ) as folds,
        patch.object(
            pipeline, "StratifiedShuffleSplit", wraps=pipeline.StratifiedShuffleSplit
        ) as shuffle,
    ):
        assert np.isfinite(engine._block_cv_score(X, y, seed=3))
        selected = engine._sample_fs_indices(
            y, fs_fraction=0.5, seed=3, use_balanced=False
        )
        assert selected.size == 40
    folds.assert_called_once()
    shuffle.assert_called_once()
