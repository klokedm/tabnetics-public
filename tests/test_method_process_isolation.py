"""Fault-injection coverage for process-isolated feature-selection dispatch."""

from __future__ import annotations

import multiprocessing as mp
import os
import time
import types
from pathlib import Path

import numpy as np
import pytest
import tabnetics.feature_selection.method_execution as execution_module
from tabnetics.feature_selection.base import FeatureSelector
from tabnetics.feature_selection.method_execution import (
    MethodExecutionTask,
    execute_isolated_method_tasks,
    process_isolation_available,
)
from tabnetics.feature_selection.mnpo.portfolio import selector_result_eligibility

pytestmark = pytest.mark.skipif(
    not process_isolation_available(),
    reason="feature-selection process isolation requires a POSIX fork context",
)


def _xy(*, n_samples: int = 32, n_features: int = 12, seed: int = 7):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n_samples, n_features))
    y = np.asarray([0] * (n_samples // 2) + [1] * (n_samples - n_samples // 2))
    return X, y


def _bind_method(selector: FeatureSelector, method_name: str, handler) -> None:
    attr_by_method = {
        "mutual_information": "_mutual_information_selection",
        "anova_f": "_anova_f_selection",
    }
    setattr(selector, attr_by_method[method_name], types.MethodType(handler, selector))


def _seed_echo_handler(self, X, y, n_target_features):
    del y
    index = int(self.random_state) % int(X.shape[1])
    return (
        {
            "selected_indices": np.asarray([index], dtype=int),
            "scores": {index: float(self.random_state)},
            "observed_seed": int(self.random_state),
            "observed_parallel_n_jobs": int(self.parallel_n_jobs),
        },
        {index: float(self.random_state)},
    )


def _sleep_handler(self, X, y, n_target_features):
    del self, X, y, n_target_features
    time.sleep(1.0)
    return {"selected_indices": np.asarray([0], dtype=int), "scores": {0: 1.0}}, {0: 1.0}


def _infinite_handler(self, X, y, n_target_features):
    del self, X, y, n_target_features
    while True:
        time.sleep(0.01)


def _crash_handler(self, X, y, n_target_features):
    del self, X, y, n_target_features
    os._exit(73)


def _read_only_handler(self, X, y, n_target_features):
    del self, n_target_features
    assert not bool(X.flags.writeable)
    assert not bool(y.flags.writeable)
    index = int(X.shape[1] // 2)
    return (
        {
            "selected_indices": np.asarray([index], dtype=int),
            "scores": {index: float(X.shape[0])},
            "worker_pid": int(os.getpid()),
        },
        {index: float(X.shape[0])},
    )


def _scheduler_infinite_worker(task):
    del task
    while True:
        time.sleep(0.01)


def _spawn_probe_worker(task):
    return {
        "method_name": str(task.method_name),
        "start_method": mp.get_start_method(),
        "worker_pid": int(os.getpid()),
    }


def _orphaning_worker(task):
    del task
    child_pid = os.fork()
    if child_pid == 0:
        try:
            while True:
                time.sleep(0.01)
        finally:
            os._exit(0)
    return {"child_pid": int(child_pid)}


def _cleanup_assertion() -> None:
    time.sleep(0.03)
    remaining = [
        process
        for process in mp.active_children()
        if str(process.name).startswith("tabnetics-fs-")
    ]
    assert not remaining


def _assert_fail_closed_exclusion(payload) -> None:
    eligibility = selector_result_eligibility(payload)
    assert eligibility["status"] == "incomplete_excluded"
    assert bool(eligibility["legacy_vote_eligible"]) is False
    assert bool(eligibility["mnpo_candidate_eligible"]) is False
    assert bool(eligibility["mnpo_consensus_eligible"]) is False


def test_multithreaded_interactive_parent_fails_closed_before_spawn(monkeypatch):
    monkeypatch.setattr(execution_module, "_parent_has_multiple_threads", lambda: True)
    monkeypatch.setattr(execution_module, "_spawn_bootstrap_available", lambda: False)
    assert execution_module._select_start_method() is None


def test_multithreaded_parent_uses_spawn_and_reaps_serializable_worker(monkeypatch):
    if "spawn" not in mp.get_all_start_methods():
        pytest.skip("multiprocessing spawn context is unavailable")
    monkeypatch.setattr(execution_module, "_parent_has_multiple_threads", lambda: True)
    assert execution_module._select_start_method() == "spawn"

    task = MethodExecutionTask(
        ordinal=0,
        method_name="spawn_fixture",
        method_seed=1,
        timeout_seconds=2.0,
        max_rss_bytes=0,
    )
    outcomes = execute_isolated_method_tasks(
        (task,),
        worker=_spawn_probe_worker,
        max_workers=1,
    )

    outcome = outcomes[0]
    assert outcome.status == "completed"
    assert outcome.payload["method_name"] == "spawn_fixture"
    assert outcome.payload["start_method"] == "spawn"
    assert outcome.payload["worker_pid"] != os.getpid()
    _cleanup_assertion()


def test_parallel_workers_use_independent_seeds_and_preserve_parent_state():
    X, y = _xy()
    methods = ("mutual_information", "anova_f")
    sequential = FeatureSelector(
        random_state=41,
        enabled_methods=methods,
        parallel_n_jobs=1,
    )
    parallel = FeatureSelector(
        random_state=41,
        enabled_methods=methods,
        parallel_n_jobs=2,
    )
    for selector in (sequential, parallel):
        for method_name in methods:
            _bind_method(selector, method_name, _seed_echo_handler)

    sequential_results, _ = sequential._run_selection_methods(X, y, n_target=3)
    parallel_results, _ = parallel._run_selection_methods(X, y, n_target=3)

    assert sequential.random_state == 41
    assert parallel.random_state == 41
    assert list(parallel_results) == list(methods)
    for method_name in methods:
        sequential_payload = sequential_results[method_name][0]
        parallel_payload = parallel_results[method_name][0]
        expected_seed = parallel._derive_method_seed(method_name)
        assert sequential_payload["observed_seed"] == expected_seed
        assert parallel_payload["observed_seed"] == expected_seed
        assert sequential_payload["observed_parallel_n_jobs"] == 1
        assert parallel_payload["observed_parallel_n_jobs"] == 1
        np.testing.assert_array_equal(
            sequential_payload["selected_indices"], parallel_payload["selected_indices"]
        )
        assert sequential_payload["scores"] == parallel_payload["scores"]
        assert parallel_payload["execution_status"] == "completed"
        assert parallel_payload["execution_provenance"]["backend"] == "process"

    _cleanup_assertion()


@pytest.mark.parametrize("handler", (_sleep_handler, _infinite_handler))
def test_hard_timeout_terminates_sleep_and_infinite_workers(handler):
    X, y = _xy()
    selector = FeatureSelector(
        random_state=17,
        enabled_methods={"mutual_information"},
        method_timeout_seconds=0.10,
    )
    _bind_method(selector, "mutual_information", handler)

    started_at = time.monotonic()
    results, runtimes = selector._run_selection_methods(X, y, n_target=3)
    elapsed = time.monotonic() - started_at

    payload = results["mutual_information"][0]
    # Spawning can import the scientific stack before the timed work begins.
    # Check the whole call against both budgets and measure the work separately.
    assert elapsed < execution_module._STARTUP_TIMEOUT_SECONDS + 0.75
    assert runtimes["mutual_information"] < 0.75
    assert payload["execution_status"] == "timed_out"
    assert payload["stop_reason"] == "method_timeout"
    assert bool(payload["timed_out"]) is True
    assert bool(payload["incomplete"]) is True
    assert payload["execution_provenance"]["worker_exit_code"] is not None
    _assert_fail_closed_exclusion(payload)
    _cleanup_assertion()


def test_crashed_worker_is_fail_closed_and_reaped():
    X, y = _xy()
    selector = FeatureSelector(
        random_state=19,
        enabled_methods={"mutual_information"},
        method_timeout_seconds=1.0,
    )
    _bind_method(selector, "mutual_information", _crash_handler)

    results, _ = selector._run_selection_methods(X, y, n_target=3)
    payload = results["mutual_information"][0]

    assert payload["execution_status"] == "crashed"
    assert payload["stop_reason"] == "worker_crash"
    assert bool(payload["incomplete"]) is True
    assert payload["execution_provenance"]["worker_exit_code"] == 73
    _assert_fail_closed_exclusion(payload)
    _cleanup_assertion()


def test_rss_cap_is_fail_closed_and_reaped():
    X, y = _xy()
    selector = FeatureSelector(
        random_state=23,
        enabled_methods={"mutual_information"},
        method_max_rss_mb=1.0,
    )
    _bind_method(selector, "mutual_information", _sleep_handler)

    results, _ = selector._run_selection_methods(X, y, n_target=3)
    payload = results["mutual_information"][0]

    assert payload["execution_status"] == "rss_limit_exceeded"
    assert payload["stop_reason"] == "method_rss_limit_exceeded"
    assert bool(payload["resource_exhausted"]) is True
    assert int(payload["execution_provenance"]["peak_rss_bytes"]) > 0
    _assert_fail_closed_exclusion(payload)
    _cleanup_assertion()


def test_cancellation_reaps_active_worker(monkeypatch):
    task = MethodExecutionTask(
        ordinal=0,
        method_name="cancellation_fixture",
        method_seed=1,
        timeout_seconds=0.0,
        max_rss_bytes=0,
    )

    def _interrupt_scheduler(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(execution_module, "sleep", _interrupt_scheduler)
    with pytest.raises(KeyboardInterrupt):
        execute_isolated_method_tasks(
            (task,),
            worker=_scheduler_infinite_worker,
            max_workers=1,
        )
    _cleanup_assertion()


def test_normal_worker_exit_cleans_orphaned_descendant():
    task = MethodExecutionTask(
        ordinal=0,
        method_name="orphan_fixture",
        method_seed=1,
        timeout_seconds=2.0,
        max_rss_bytes=0,
    )
    outcomes = execute_isolated_method_tasks(
        (task,),
        worker=_orphaning_worker,
        max_workers=1,
    )

    outcome = outcomes[0]
    child_pid = int(outcome.payload["child_pid"])
    assert outcome.status == "orphaned_descendant"
    assert outcome.exception_type == "OrphanedWorkerDescendant"
    assert not Path(f"/proc/{child_pid}").exists()
    _cleanup_assertion()


def test_large_read_only_inputs_are_inherited_without_residual_workers():
    X, y = _xy(n_samples=512, n_features=2048, seed=29)
    X.setflags(write=False)
    y.setflags(write=False)
    selector = FeatureSelector(
        random_state=29,
        enabled_methods={"mutual_information", "anova_f"},
        parallel_n_jobs=2,
    )
    for method_name in ("mutual_information", "anova_f"):
        _bind_method(selector, method_name, _read_only_handler)

    results, _ = selector._run_selection_methods(X, y, n_target=3)

    for method_name, (payload, _) in results.items():
        assert payload["execution_status"] == "completed"
        worker_pid = int(payload["worker_pid"])
        assert not Path(f"/proc/{worker_pid}").exists(), method_name
    _cleanup_assertion()


def test_default_single_worker_path_remains_in_process():
    X, y = _xy()
    observed_pids = []

    def _in_process_handler(self, X_data, y_data, n_target_features):
        del self, X_data, y_data, n_target_features
        observed_pids.append(int(os.getpid()))
        return {"selected_indices": np.asarray([0], dtype=int), "scores": {0: 1.0}}, {0: 1.0}

    selector = FeatureSelector(random_state=31, enabled_methods={"mutual_information"})
    _bind_method(selector, "mutual_information", _in_process_handler)
    results, _ = selector._run_selection_methods(X, y, n_target=3)

    assert observed_pids == [os.getpid()]
    assert "execution_provenance" not in results["mutual_information"][0]
    _cleanup_assertion()


def _running_group_members(pgid):
    running = []
    for pid in execution_module._process_group_members(pgid):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            continue
        if state not in {"Z", "X"}:
            running.append(pid)
    return running


@pytest.mark.parametrize("stop", ["timeout", "rss", "cancel"])
def test_forced_stop_kills_term_ignoring_descendant_after_leader_exit(tmp_path, monkeypatch, stop):
    import json
    import signal
    ready = tmp_path / "descendant-ready.json"

    def worker(task):
        del task
        leader = os.getpid()
        child = os.fork()
        if child == 0:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            ready.write_text(json.dumps({"leader": leader, "child": os.getpid(), "pgid": os.getpgrp()}))
            child_deadline = time.monotonic() + 10.0
            while time.monotonic() < child_deadline:
                time.sleep(.01)
            os._exit(0)
        # Default TERM disposition exits the direct worker promptly.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        while True:
            time.sleep(.01)

    original_runtime = execution_module._active_runtime_seconds
    def handshake_runtime(active):
        elapsed = original_runtime(active)
        if not ready.exists() and elapsed >= 5.0:
            raise TimeoutError("Descendant handshake deadline exceeded")
        return elapsed if ready.exists() else 0.
    monkeypatch.setattr(execution_module, "_active_runtime_seconds", handshake_runtime)
    if stop == "rss":
        monkeypatch.setattr(execution_module, "_read_process_group_rss_bytes", lambda pid: 2 if ready.exists() else 0)
    if stop == "cancel":
        handshake_deadline = time.monotonic() + 5.0
        def interrupt_when_ready(seconds):
            if time.monotonic() >= handshake_deadline:
                raise TimeoutError("Descendant handshake deadline exceeded")
            if ready.exists():
                raise KeyboardInterrupt("fixture cancellation")
            time.sleep(seconds)
        monkeypatch.setattr(execution_module, "sleep", interrupt_when_ready)
    task = MethodExecutionTask(0, "stubborn_descendant", 1, .2 if stop == "timeout" else 0., 1 if stop == "rss" else 0)
    identity = None
    try:
        if stop == "cancel":
            with pytest.raises(KeyboardInterrupt, match="fixture cancellation"):
                execute_isolated_method_tasks((task,), worker=worker, max_workers=1)
        else:
            outcome = execute_isolated_method_tasks((task,), worker=worker, max_workers=1)[0]
            assert outcome.status == ("timed_out" if stop == "timeout" else "rss_limit_exceeded")
            assert outcome.worker_exit_code == -signal.SIGTERM
        assert ready.exists(), "Descendant handshake did not complete"
        identity = json.loads(ready.read_text())
        assert identity["leader"] == identity["pgid"] != os.getpgrp()
        assert not _running_group_members(identity["pgid"])
        _cleanup_assertion()
    finally:
        # Even the intentionally failing pre-fix regression must leave no work.
        if identity is None and ready.exists():
            identity = json.loads(ready.read_text())
        if identity and identity["pgid"] == identity["leader"] and identity["pgid"] != os.getpgrp():
            try:
                os.killpg(identity["pgid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 2
            while _running_group_members(identity["pgid"]) and time.monotonic() < deadline:
                time.sleep(.01)
            assert not _running_group_members(identity["pgid"])


@pytest.mark.parametrize("group_case", ["parent", "unverified", "lookup_failed", "exited"])
def test_forced_cleanup_never_signals_parent_or_unverified_group(monkeypatch, group_case):
    from types import SimpleNamespace
    parent = os.getpgrp()
    pid = parent if group_case == "parent" else parent + 1000000
    calls = []
    class Process:
        def __init__(self): self.pid, self.alive = pid, group_case != "exited"
        def is_alive(self): return self.alive
        def terminate(self): calls.append("terminate"); self.alive = False
        def kill(self): calls.append("kill"); self.alive = False
        def join(self, timeout): calls.append("join")
    def lookup(value):
        if group_case == "lookup_failed": raise ProcessLookupError
        return parent
    monkeypatch.setattr(execution_module.os, "getpgid", lookup)
    monkeypatch.setattr(execution_module.os, "killpg", lambda *a: pytest.fail("Unverified group signal"))
    monkeypatch.setattr(execution_module, "_process_group_members", lambda *a: pytest.fail("Unverified group scan"))
    execution_module._terminate_process_tree(SimpleNamespace(process=Process()))
    assert "terminate" in calls and "join" in calls


def test_failed_setsid_uses_direct_process_cleanup(monkeypatch):
    def denied(): raise PermissionError("fixture setsid failure")
    monkeypatch.setattr(execution_module.os, "setsid", denied)
    execution_module._become_process_group_leader()
    # The ownership checks above cover the resulting inherited parent group.
