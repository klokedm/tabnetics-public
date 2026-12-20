"""Pipeline execution, hard-timeout child processes and closure transport."""

from __future__ import annotations

import inspect
import multiprocessing as mp
import os
import pickle
import queue
import signal
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline
from tabnetics.pipeline.resampling import FitResamplingContext
from tabnetics.validation.core.provenance import (
    CanonicalExecutionOriginError,
    capture_loaded_tabnetics_module_closure,
    validate_loaded_tabnetics_module_closure,
)


@contextmanager
def _task_timeout(seconds: float) -> Any:
    if seconds <= 0:
        yield
        return
    # SIGALRM is POSIX-only; on unsupported platforms we run without timeout.
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    # FIX T-A3-FIX-005: SIGALRM only works in the main thread.
    import threading
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _raise_timeout(signum: int, frame: Any) -> None:
        raise TimeoutError(f"Timed out after {seconds:.1f}s")

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


@contextmanager
def _maybe_suppress_worker_logs(enabled: bool) -> Any:
    if not enabled:
        yield
        return
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr


_EXECUTION_MODULE_CLOSURE_ATTR = "_tabnetics_execution_module_closure"
_EXECUTION_MODULE_CLOSURE_MISSING_ATTR = "_tabnetics_execution_module_closure_missing"


def _attach_execution_module_closure(
    value: Any,
    closure: Mapping[str, Any],
) -> Any:
    """Carry a child process's validated closure with its pipeline result."""

    recorded = dict(closure)
    if isinstance(value, dict):
        value[_EXECUTION_MODULE_CLOSURE_ATTR] = recorded
        return value
    try:
        setattr(value, _EXECUTION_MODULE_CLOSURE_ATTR, recorded)
    except Exception as exc:
        raise CanonicalExecutionOriginError(
            "Pipeline result cannot carry its execution-module closure."
        ) from exc
    return value


def _execution_module_closure_from(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        closure = value.get(_EXECUTION_MODULE_CLOSURE_ATTR)
    else:
        closure = getattr(value, _EXECUTION_MODULE_CLOSURE_ATTR, None)
    return dict(closure) if isinstance(closure, Mapping) else None


def _mark_execution_module_closure_missing(value: Any) -> None:
    try:
        setattr(value, _EXECUTION_MODULE_CLOSURE_MISSING_ATTR, True)
    except Exception:
        pass


def _run_pipeline_instance(
    pipeline: DistributionFeatureSelectionPipeline,
    *,
    X: np.ndarray,
    y: np.ndarray,
    batch_labels: Optional[np.ndarray],
    dataset_name: str,
    seed: int,
    resampling_context: Optional[FitResamplingContext],
    supplied_split_id: Optional[str],
    capture_artifacts: bool,
    capture_diagnostics: bool,
) -> Any:
    """Run the configured pipeline on the supplied data and resampling plan."""

    if pipeline.config.fs_correlation_mode == "grouped":
        from .grouped_feature_schema import validate_bound_grouped_frame

        X = validate_bound_grouped_frame(X, dataset_id=dataset_name, seed=seed)

    return pipeline.run(
        X,
        y,
        dataset_name=dataset_name,
        seed=seed,
        batch_labels=batch_labels,
        resampling_context=resampling_context,
        supplied_split_id=supplied_split_id,
        capture_artifacts=bool(capture_artifacts),
        capture_diagnostics=bool(capture_diagnostics),
    )


def _pipeline_run_worker(
    result_queue: Any,
    cfg: DFFSConfig,
    X: np.ndarray,
    y: np.ndarray,
    batch_labels: Optional[np.ndarray],
    dataset_name: str,
    seed: int,
    quiet_worker_logs: bool,
    capture_artifacts: bool,
    capture_diagnostics: bool,
    resampling_context: Optional[FitResamplingContext] = None,
    supplied_split_id: Optional[str] = None,
) -> None:
    # Defence-in-depth: re-apply threading limits inside spawned worker.
    # The runner configures the parent process, while spawn
    # children re-import the module and threadpoolctl ensures runtime
    # enforcement even if the env vars were not inherited.
    for _k, _v in {
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }.items():
        os.environ[_k] = _v
    # Block CUDA on CPU-only hosts to avoid cuBLAS deadlock.
    if not (os.path.isdir("/proc/driver/nvidia") or any(
        os.path.exists(f"/dev/nvidia{i}") for i in range(4)
    )):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        from threadpoolctl import threadpool_limits as _tpl
        _tpl_ctx = _tpl(limits=1)
        _tpl_ctx.__enter__()
    except Exception:
        _tpl_ctx = None
    # Constrain torch internal threads to prevent cuBLAS contention.
    try:
        import torch as _torch_worker
        _torch_worker.set_num_threads(1)
        _torch_worker.set_num_interop_threads(1)
        del _torch_worker
    except Exception:
        pass
    validate_loaded_tabnetics_module_closure()

    result_path: Optional[str] = None
    try:
        with _maybe_suppress_worker_logs(bool(quiet_worker_logs)):
            pipeline = DistributionFeatureSelectionPipeline(cfg)
            result = _run_pipeline_instance(
                pipeline,
                X=X,
                y=y,
                batch_labels=batch_labels,
                dataset_name=dataset_name,
                seed=seed,
                resampling_context=resampling_context,
                supplied_split_id=supplied_split_id,
                capture_artifacts=bool(capture_artifacts),
                capture_diagnostics=bool(capture_diagnostics),
            )
        result = _attach_execution_module_closure(
            result,
            capture_loaded_tabnetics_module_closure(),
        )
        fd, tmp_path = tempfile.mkstemp(prefix="tabnetics_hard_timeout_result_", suffix=".pkl")
        result_path = str(tmp_path)
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
        result_queue.put({"ok": True, "result_path": result_path})
        result_path = None
    except Exception as exc:
        if result_path:
            try:
                os.remove(result_path)
            except Exception:
                pass
        try:
            error_payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
            try:
                error_payload[_EXECUTION_MODULE_CLOSURE_ATTR] = (
                    capture_loaded_tabnetics_module_closure()
                )
            except Exception:
                error_payload[_EXECUTION_MODULE_CLOSURE_MISSING_ATTR] = True
            result_queue.put(error_payload)
        except Exception:
            pass


def _run_pipeline_with_hard_timeout(
    cfg: DFFSConfig,
    X: np.ndarray,
    y: np.ndarray,
    batch_labels: Optional[np.ndarray] = None,
    resampling_context: Optional[FitResamplingContext] = None,
    supplied_split_id: Optional[str] = None,
    dataset_name: str = "",
    seed: int = 0,
    timeout_sec: float = 0.0,
    quiet_worker_logs: bool = False,
    use_hard_kill: bool = True,
    capture_artifacts: bool = False,
    capture_diagnostics: bool = False,
):
    # The controller can call this helper directly in tests and integration
    # code, bypassing the task-level preflight. Seal live imported execution
    # bindings before either an in-process pipeline or a timeout child starts.
    validate_loaded_tabnetics_module_closure()
    timeout = float(timeout_sec)
    if timeout <= 0.0:
        with _maybe_suppress_worker_logs(bool(quiet_worker_logs)):
            pipeline = DistributionFeatureSelectionPipeline(cfg)
            result = _run_pipeline_instance(
                pipeline,
                X=X,
                y=y,
                batch_labels=batch_labels,
                dataset_name=dataset_name,
                seed=seed,
                resampling_context=resampling_context,
                supplied_split_id=supplied_split_id,
                capture_artifacts=bool(capture_artifacts),
                capture_diagnostics=bool(capture_diagnostics),
            )
        return _attach_execution_module_closure(
            result,
            capture_loaded_tabnetics_module_closure(),
        )

    if not bool(use_hard_kill):
        with _task_timeout(timeout):
            with _maybe_suppress_worker_logs(bool(quiet_worker_logs)):
                pipeline = DistributionFeatureSelectionPipeline(cfg)
                result = _run_pipeline_instance(
                    pipeline,
                    X=X,
                    y=y,
                    batch_labels=batch_labels,
                    dataset_name=dataset_name,
                    seed=seed,
                    resampling_context=resampling_context,
                    supplied_split_id=supplied_split_id,
                    capture_artifacts=bool(capture_artifacts),
                    capture_diagnostics=bool(capture_diagnostics),
                )
        return _attach_execution_module_closure(
            result,
            capture_loaded_tabnetics_module_closure(),
        )

    def _is_running_in_loky_worker() -> bool:
        # Heuristic: when this process itself is a joblib loky worker,
        # prefer spawn to avoid fork-from-worker lock inheritance.
        try:
            pname = str(mp.current_process().name or "").strip().lower()
        except Exception:
            pname = ""
        if "loky" in pname:
            return True
        try:
            with open("/proc/self/cmdline", "rb") as fh:
                cmdline = fh.read().decode("utf-8", errors="ignore").replace("\x00", " ").lower()
            if "joblib.externals.loky.backend.popen_loky_posix" in cmdline:
                return True
        except Exception:
            pass
        return False

    def _resolve_hard_timeout_start_method() -> Optional[str]:
        methods = set(mp.get_all_start_methods())
        override = str(os.environ.get("TABNETICS_HARD_TIMEOUT_START_METHOD", "auto") or "auto").strip().lower()
        if override in {"none", "signal"}:
            return None
        if override in {"fork", "spawn", "forkserver"}:
            if override in methods:
                return override
            warnings.warn(
                f"TABNETICS_HARD_TIMEOUT_START_METHOD={override!r} unavailable; falling back to auto.",
                RuntimeWarning,
            )
        # Auto policy:
        # 1) inside loky worker -> spawn (safer than fork in nested process pools)
        # 2) otherwise prefer fork for lower serialization overhead
        # 3) fallback to other available methods
        if _is_running_in_loky_worker() and "spawn" in methods:
            return "spawn"
        if "fork" in methods:
            return "fork"
        if "spawn" in methods:
            return "spawn"
        if "forkserver" in methods:
            return "forkserver"
        return None

    start_method = _resolve_hard_timeout_start_method()
    if start_method is None:
        with _task_timeout(timeout):
            with _maybe_suppress_worker_logs(bool(quiet_worker_logs)):
                pipeline = DistributionFeatureSelectionPipeline(cfg)
                result = _run_pipeline_instance(
                    pipeline,
                    X=X,
                    y=y,
                    batch_labels=batch_labels,
                    dataset_name=dataset_name,
                    seed=seed,
                    resampling_context=resampling_context,
                    supplied_split_id=supplied_split_id,
                    capture_artifacts=bool(capture_artifacts),
                    capture_diagnostics=bool(capture_diagnostics),
                )
        return _attach_execution_module_closure(
            result,
            capture_loaded_tabnetics_module_closure(),
        )

    ctx = mp.get_context(start_method)
    worker_fn = _pipeline_run_worker
    try:
        worker_params = inspect.signature(worker_fn).parameters
    except Exception:
        worker_params = {}
    worker_args: List[Any] = [None, cfg, X, y]
    # Keep the worker-launch path backward compatible with older test helpers
    # and monkeypatched workers that predate batch-label propagation.
    if "batch_labels" in worker_params:
        worker_args.append(batch_labels)
    worker_args.extend(
        [
            dataset_name,
            int(seed),
            bool(quiet_worker_logs),
        ]
    )
    if "capture_artifacts" in worker_params:
        worker_args.append(bool(capture_artifacts))
    if "capture_diagnostics" in worker_params:
        worker_args.append(bool(capture_diagnostics))
    if "resampling_context" in worker_params:
        worker_args.append(resampling_context)
    if "supplied_split_id" in worker_params:
        worker_args.append(supplied_split_id)

    def _launch_with_context(context: mp.context.BaseContext) -> Tuple[Any, Any]:
        q = context.Queue(maxsize=1)
        args_local = list(worker_args)
        args_local[0] = q
        p = context.Process(
            target=worker_fn,
            args=tuple(args_local),
        )
        p.daemon = True
        p.start()
        return p, q

    try:
        proc, result_queue = _launch_with_context(ctx)
    except Exception as exc:
        start_methods = set(mp.get_all_start_methods())
        # Fallback: keep legacy fork path if spawn/forkserver launch fails
        # (e.g., test monkeypatches with local callables).
        if start_method != "fork" and "fork" in start_methods:
            warnings.warn(
                f"hard-timeout worker start_method={start_method!r} failed ({exc}); falling back to 'fork'.",
                RuntimeWarning,
            )
            ctx = mp.get_context("fork")
            proc, result_queue = _launch_with_context(ctx)
        else:
            raise

    payload: Optional[Dict[str, Any]] = None
    deadline = float(time.monotonic() + timeout)
    poll_sec = float(min(0.25, max(0.05, timeout * 0.01)))

    # Read from the queue while the worker is still running. Waiting on join()
    # first can deadlock when the worker is blocked flushing a large payload.
    while payload is None:
        remaining = float(deadline - time.monotonic())
        if remaining <= 0.0:
            break
        try:
            payload = result_queue.get(timeout=min(poll_sec, remaining))
            break
        except queue.Empty:
            if not proc.is_alive():
                break

    if payload is None:
        if proc.is_alive():
            proc.kill()
            proc.join()
            try:
                result_queue.close()
                result_queue.join_thread()
            except Exception:
                pass
            timeout_error = TimeoutError(
                f"Timed out after {timeout:.1f}s (hard-killed worker process)"
            )
            _mark_execution_module_closure_missing(timeout_error)
            raise timeout_error

        result_wait_sec = float(min(1.0, max(0.05, timeout * 0.1)))
        try:
            payload = result_queue.get(timeout=result_wait_sec)
        except queue.Empty:
            payload = {
                "ok": False,
                "error": f"Worker exited without result payload (exit_code={proc.exitcode})",
            }

    if proc.is_alive():
        proc.join(timeout=0.2)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
    if proc.is_alive():
        proc.kill()
        proc.join()

    try:
        result_queue.close()
        result_queue.join_thread()
    except Exception:
        pass

    payload_ok = bool(payload.get("ok", False))
    payload_result_path = str(payload.get("result_path", "") or "").strip()
    try:
        if payload_ok:
            if payload_result_path:
                with open(payload_result_path, "rb") as fh:
                    result = pickle.load(fh)
            else:
                result = payload.get("result")
            if _execution_module_closure_from(result) is None:
                closure = payload.get(_EXECUTION_MODULE_CLOSURE_ATTR)
                if isinstance(closure, Mapping):
                    result = _attach_execution_module_closure(result, closure)
            return result
        worker_error = RuntimeError(str(payload.get("error", "Unknown worker failure")))
        closure = payload.get(_EXECUTION_MODULE_CLOSURE_ATTR)
        if isinstance(closure, Mapping):
            _attach_execution_module_closure(worker_error, closure)
        else:
            _mark_execution_module_closure_missing(worker_error)
        raise worker_error
    finally:
        if payload_result_path:
            try:
                os.remove(payload_result_path)
            except Exception:
                pass
