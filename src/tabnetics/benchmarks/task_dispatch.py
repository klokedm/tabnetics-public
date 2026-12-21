"""Serial and parallel dataset/seed scheduling for benchmark runs."""

from __future__ import annotations

import argparse
import inspect
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from tabnetics.core.compat import Parallel
from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS

from .task_progress import _count_timeout_failures


def _collect_task_execution_module_closures(
    task_result: Mapping[str, Any],
    *,
    dataset_id: str,
    seed: int,
    closures: List[Mapping[str, Any]],
    issues: List[str],
) -> None:
    """Collect worker-local closure snapshots returned with one task result."""

    task_key = f"{dataset_id}:{int(seed)}"
    primary = task_result.get("execution_module_closure")
    if isinstance(primary, Mapping):
        closures.append(primary)
    else:
        issues.append(f"{task_key}:task_closure_missing")

    nested = task_result.get("nested_execution_module_closures", ())
    if not isinstance(nested, (list, tuple)):
        issues.append(f"{task_key}:nested_closures_malformed")
    else:
        for index, closure in enumerate(nested):
            if isinstance(closure, Mapping):
                closures.append(closure)
            else:
                issues.append(f"{task_key}:nested_closure_{index}_malformed")
    if task_result.get("execution_module_closure_complete") is not True:
        issues.append(f"{task_key}:worker_closure_incomplete")


@dataclass
class TaskResults:
    """Ordered task outputs and the evidence required for final execution checks."""

    rows: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)
    model_bundles: List[Dict[str, Any]] = field(default_factory=list)
    run_diagnostics: List[Dict[str, Any]] = field(default_factory=list)
    materialized_inputs: List[Mapping[str, Any]] = field(default_factory=list)
    worker_closures: List[Mapping[str, Any]] = field(default_factory=list)
    closure_issues: List[str] = field(default_factory=list)

    def collect(self, dataset_id: str, seed: int, result: Dict[str, Any]) -> None:
        self.rows.extend(result["rows"])
        self.failures.extend(result["failures"])
        self.model_bundles.extend(result.get("model_bundles", []))
        self.run_diagnostics.extend(result.get("run_diagnostics", []))
        identity = result.get("materialized_input_identity")
        if isinstance(identity, Mapping):
            self.materialized_inputs.append(identity)
        _collect_task_execution_module_closures(
            result,
            dataset_id=dataset_id,
            seed=seed,
            closures=self.worker_closures,
            issues=self.closure_issues,
        )


def dispatch_tasks(
    args: argparse.Namespace,
    selected: Sequence[str],
    *,
    task_fn: Callable[..., Dict[str, Any]],
    make_job: Callable[..., Any],
    monitor: Callable[..., None],
) -> TaskResults:
    """Run dataset and seed pairs in selection order, collecting identical records in both modes."""
    results = TaskResults()
    tasks: List[Tuple[str, int]] = [(ds_id, seed) for ds_id in selected for seed in args.seeds]
    heartbeat_sec = float(getattr(args, "progress_heartbeat_sec", 60.0) or 60.0)
    if not np.isfinite(heartbeat_sec) or heartbeat_sec <= 0.0:
        heartbeat_sec = 60.0
    watchdog_sec = float(getattr(args, "progress_watchdog_sec", 900.0) or 0.0)
    if not np.isfinite(watchdog_sec) or watchdog_sec < 0.0:
        watchdog_sec = 0.0
    stall_watchdog_sec = float(getattr(args, "progress_stall_watchdog_sec", 1800.0) or 0.0)
    if not np.isfinite(stall_watchdog_sec) or stall_watchdog_sec < 0.0:
        stall_watchdog_sec = 0.0

    print(
        f"[run] tasks={len(tasks)} datasets={len(selected)} seeds={len(args.seeds)} "
        f"workers={args.max_workers} heartbeat_sec={heartbeat_sec:.1f} "
        f"watchdog_sec={watchdog_sec:.1f} stall_watchdog_sec={stall_watchdog_sec:.1f}",
        flush=True,
    )
    if args.max_workers <= 1:
        for idx, (ds_id, seed) in enumerate(tasks, start=1):
            spec = BENCHMARK_DATASETS[ds_id]
            started = time.time()
            print(
                f"[task-start] index={idx}/{len(tasks)} dataset={ds_id} tier={spec.tier} seed={seed}",
                flush=True,
            )
            try:
                params = inspect.signature(task_fn).parameters
            except Exception:
                params = {}
            if "progress_queue" in params:
                task_result = task_fn(ds_id, seed, args, progress_queue=None)
            else:
                task_result = task_fn(ds_id, seed, args)
            results.collect(ds_id, seed, task_result)
            timeout_failures = _count_timeout_failures(task_result.get("failures", []))
            print(
                f"[task-done] index={idx}/{len(tasks)} dataset={ds_id} tier={spec.tier} seed={seed} "
                f"elapsed={max(0.0, time.time() - started):.1f}s rows={len(task_result.get('rows', []))} "
                f"failures={len(task_result.get('failures', []))} timeout_failures={timeout_failures}",
                flush=True,
            )
    else:
        manager = mp.Manager()
        progress_queue = manager.Queue(maxsize=max(128, int(len(tasks) * 4)))
        monitor_stop = threading.Event()
        monitor_thread = threading.Thread(
            target=monitor,
            args=(progress_queue, monitor_stop, len(tasks), heartbeat_sec, watchdog_sec, stall_watchdog_sec),
            daemon=True,
        )
        monitor_thread.start()
        task_results: List[Dict[str, Any]] = []
        parallel_error: Optional[Exception] = None
        try:
            jobs = [make_job(ds_id, seed, args, progress_queue=progress_queue) for ds_id, seed in tasks]
            task_results = Parallel(n_jobs=args.max_workers, prefer="processes", verbose=10)(jobs)
        except Exception as exc:
            parallel_error = exc
        finally:
            monitor_stop.set()
            monitor_thread.join(timeout=max(6.0, heartbeat_sec + 1.0))
            try:
                manager.shutdown()
            except Exception:
                pass
        if parallel_error is not None:
            raise parallel_error
        if len(task_results) != len(tasks):
            results.closure_issues.append(
                "parallel_task_result_count_mismatch:"
                f"expected={len(tasks)} observed={len(task_results)}"
            )
        for (ds_id, seed), task_result in zip(tasks, task_results):
            results.collect(ds_id, seed, task_result)
    return results
