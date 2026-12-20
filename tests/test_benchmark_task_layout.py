"""Contracts for benchmark task records, profile ownership and failed-run artifacts."""

from __future__ import annotations

import json

import pytest

from tabnetics.benchmarks import profiles, runner
from tabnetics.benchmarks.run_reports import write_benchmark_reports
from tabnetics.benchmarks.task_dispatch import TaskResults, dispatch_tasks
from tabnetics.core.compat import delayed


def _fixture_task(dataset_id, seed, args, progress_queue=None):
    key = f"{dataset_id}:{seed}"
    return {
        "rows": [{"key": key}],
        "failures": [],
        "model_bundles": [{"model": key}],
        "run_diagnostics": [{"diagnostic": key}],
        "materialized_input_identity": {"input": key},
        "execution_module_closure": {"worker": key},
        "nested_execution_module_closures": [{"child": key}],
        "execution_module_closure_complete": True,
    }


def test_serial_and_parallel_dispatch_collect_the_same_ordered_evidence():
    args = runner.build_arg_parser().parse_args(["--seeds", "23", "11"])
    datasets = ["synthetic_medium_mixed", "synthetic_easy_dfshift"]

    def dispatch(workers):
        args.max_workers = workers
        return dispatch_tasks(
            args, datasets, task_fn=_fixture_task, make_job=delayed(_fixture_task),
            monitor=runner._monitor_parallel_progress,
        )

    serial = dispatch(1)
    assert serial == dispatch(2)
    keys = [f"{dataset}:{seed}" for dataset in datasets for seed in args.seeds]
    assert serial.rows == [{"key": key} for key in keys]
    assert serial.materialized_inputs == [{"input": key} for key in keys]
    assert serial.worker_closures == [
        item for key in keys for item in ({"worker": key}, {"child": key})
    ]
    assert serial.closure_issues == []


def test_failed_run_keeps_diagnostics_and_missing_worker_evidence(tmp_path):
    results = TaskResults()
    results.collect("fixture", 7, {
        "rows": [],
        "failures": [{"reason": "timeout"}],
        "model_bundles": [{"partial": True}],
        "run_diagnostics": [{"dataset": "fixture"}],
    })
    assert results.closure_issues == ["fixture:7:task_closure_missing", "fixture:7:worker_closure_incomplete"]
    with pytest.raises(RuntimeError, match="No successful runs"):
        write_benchmark_reports(
            tmp_path, args=runner.build_arg_parser().parse_args([]), selected=["fixture"],
            results=results, execution_provenance={}, execution_fields={},
            execution_provenance_path=tmp_path / "df_fs_execution_provenance.json",
            canonical_execution=False, matched_protocols={},
        )
    for name in ("failures", "model_bundles", "run_diagnostics"):
        assert json.loads((tmp_path / f"df_fs_{name}.json").read_text()) == getattr(results, name)
    assert not (tmp_path / "df_fs_artifact_provenance.json").exists()


def test_runner_and_parser_use_the_shared_model_candidate_profiles():
    assert runner.MODEL_CANDIDATE_PROFILES is profiles.MODEL_CANDIDATE_PROFILES
    parser = runner.build_arg_parser()
    for profile, expected in profiles.MODEL_CANDIDATE_PROFILES.items():
        args = parser.parse_args(["--model-candidate-profile", profile])
        # The default profile delegates to the individual model switches.
        resolved = ("lr", "svm_rbf") if profile == "default" else expected
        assert runner._resolve_model_candidates_from_args(args) == resolved
