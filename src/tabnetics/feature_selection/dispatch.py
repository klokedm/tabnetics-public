"""Method contracts, deterministic seeding and isolated selector execution."""

# Preserve the original annotation spellings on overridable selector hooks.
# ruff: noqa: UP045, UP006, UP035
import logging
import signal
import warnings
import zlib
from contextlib import contextmanager
from typing import Optional, Tuple

import numpy as np

from .method_execution import MethodExecutionTask

logger = logging.getLogger(f"{__package__}.base")


class MethodDispatch:
    """Bind each candidate to its selector instance and dispatch in registry order."""

    @contextmanager
    def _method_timeout(self, method_name: str):
        seconds = float(max(0.0, self.method_timeout_seconds))
        if seconds <= 0.0:
            yield
            return
        if not hasattr(signal, "SIGALRM"):
            yield
            return

        def _raise_timeout(signum, frame):
            raise TimeoutError(f"{method_name} timed out after {seconds:.1f}s")

        old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, float(seconds))
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)

    def _dispatch_method(
        self,
        method_name,
        method_fn,
        contract,
        X_uncorr,
        y,
        n_target,
        class_pareto_min_classes,
    ):
        """Dispatch a single FS method, handling contracts and special args."""
        n_samples = int(X_uncorr.shape[0])
        n_features = int(X_uncorr.shape[1])
        from .scoring_plans import SUBSAMPLE_METHODS

        if method_name in SUBSAMPLE_METHODS and getattr(
            self, "_subsample_scoring_required", False
        ):
            from .scoring_plans import (
                subsample_selector_options,
                validate_subsample_inputs,
                validate_subsample_options,
            )

            validate_subsample_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            validate_subsample_options(
                subsample_selector_options(self), self.random_state, self.problem_type
            )
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == method_name
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name == "stability_lasso" and getattr(
            self, "_bootstrap_lasso_scoring_required", False
        ):
            from .scoring_plans import (
                bootstrap_lasso_selector_options,
                validate_bootstrap_lasso_inputs,
                validate_bootstrap_lasso_options,
            )

            validate_bootstrap_lasso_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            validate_bootstrap_lasso_options(
                bootstrap_lasso_selector_options(self), self.random_state
            )
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == method_name
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name == "ova_ensemble" and getattr(
            self, "_ova_scoring_required", False
        ):
            from .scoring_plans import (
                ova_selector_options,
                validate_ova_inputs,
                validate_ova_options,
            )

            validate_ova_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            validate_ova_options(ova_selector_options(self), self.random_state)
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == method_name
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name in {
            "iterative_redundancy_pruning",
            "iterative_redundancy_pruning_bounded",
        } and getattr(self, "_iterative_scoring_required", False):
            from .scoring_plans import (
                ITERATIVE_METHOD_PURPOSES,
                iterative_integer,
                iterative_selector_options,
                validate_iterative_inputs,
                validate_iterative_options,
            )

            purpose = ITERATIVE_METHOD_PURPOSES[method_name]
            validate_iterative_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
                purpose,
            )
            validate_iterative_options(
                iterative_selector_options(self), self.problem_type, purpose
            )
            iterative_integer(self.random_state, "seed", 0, purpose, 2**32 - 1)
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == method_name
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name == "joint_auc_l1" and getattr(
            self, "_joint_auc_scoring_required", False
        ):
            from .scoring_plans import (
                validate_joint_auc_inputs,
                validate_joint_auc_seed,
            )

            validate_joint_auc_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            validate_joint_auc_seed(self.random_state)
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == "joint_auc_l1"
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name == "oaenet" and getattr(self, "_oaenet_scoring_required", False):
            from .scoring_plans import (
                validate_oaenet_inputs,
                validate_oaenet_seed,
                validate_oaenet_selector_options,
            )

            validate_oaenet_selector_options(self)
            validate_oaenet_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            validate_oaenet_seed(self.random_state)
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == "oaenet"
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name == "rfecv" and getattr(self, "_rfecv_scoring_required", False):
            from .scoring_plans import validate_rfecv_config, validate_rfecv_inputs

            validate_rfecv_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            validate_rfecv_config(self.n_bootstrap_iterations, self.random_state)
            # The built-in RFECV adapter owns applicability, including constant regression.
            from .contracts import FeatureSelectorMethodContract

            if (
                type(contract) is FeatureSelectorMethodContract
                and contract.method_key == "rfecv"
            ):
                return contract.compute(X_uncorr, y, n_target)
        if method_name == "nearest_shrunken_centroid" and getattr(
            self, "_nsc_scoring_required", False
        ):
            from .scoring_plans import (
                nsc_applicability,
                nsc_not_applicable,
                validate_nsc_inputs,
            )

            validate_nsc_inputs(
                X_uncorr,
                y,
                getattr(self, "_resampling_context", None),
                getattr(self, "_resampling_plan_provider", None),
                self.problem_type,
            )
            reason = nsc_applicability(
                y,
                problem_type=self.problem_type,
                min_classes=self.nsc_min_classes,
                n_features=n_features,
                production=True,
            )
            if reason is not None:
                return nsc_not_applicable(reason)
        classes = np.unique(y)
        n_classes = int(classes.size)
        if contract is not None:
            if contract.supports_dataset(
                n_samples=n_samples,
                n_features=n_features,
                n_classes=n_classes,
            ):
                return contract.compute(X_uncorr, y, n_target)
            else:
                return (
                    {
                        "selected_indices": np.array([], dtype=int),
                        "scores": {},
                        "skipped_by_contract": True,
                        "contract_runtime_class": str(contract.estimated_runtime_class),
                    },
                    {},
                )
        elif (
            method_name == "class_pareto_front" and class_pareto_min_classes is not None
        ):
            return method_fn(
                X_uncorr,
                y,
                n_target,
                class_pareto_min_classes=class_pareto_min_classes,
            )
        else:
            return method_fn(X_uncorr, y, n_target)

    def _run_single_method(
        self,
        method_name: str,
        method_fn,
        contract,
        X_uncorr: np.ndarray,
        y: np.ndarray,
        n_target: int,
        class_pareto_min_classes,
        use_timeout: bool = True,
        method_seed: int | None = None,
    ) -> Tuple[str, tuple, float]:
        """Run a single FS method.  Returns ``(method_name, result_tuple, runtime_seconds)``.

        Args:
            method_seed: Optional per-method seed override. When running methods
                in parallel, each method receives a unique seed derived from
                ``self.random_state + method_index`` (VAL12_Suggestions §1.2).
        """
        # Bind the method-local estimator cap without leaking it to later work.
        from tabnetics.core.runtime import get_sklearn_n_jobs, set_sklearn_n_jobs

        previous_sklearn_n_jobs = get_sklearn_n_jobs()
        set_sklearn_n_jobs(int(getattr(self, "parallel_n_jobs", 1) or 1))
        # Per-method seed override for statistical independence in parallel dispatch.
        _orig_rs = self.random_state
        if method_seed is not None:
            self.random_state = int(method_seed)

        t0 = self._method_clock()
        try:
            if use_timeout:
                with self._method_timeout(method_name):
                    result = self._dispatch_method(
                        method_name,
                        method_fn,
                        contract,
                        X_uncorr,
                        y,
                        n_target,
                        class_pareto_min_classes,
                    )
            else:
                result = self._dispatch_method(
                    method_name,
                    method_fn,
                    contract,
                    X_uncorr,
                    y,
                    n_target,
                    class_pareto_min_classes,
                )
            runtime = self._method_clock() - t0
            return method_name, result, runtime
        except TimeoutError:
            runtime = self._method_clock() - t0
            result = self._method_execution_failure_result(
                method_name=method_name,
                method_seed=method_seed,
                status="timed_out",
                stop_reason="method_timeout",
                runtime_seconds=runtime,
                backend="sequential_signal",
            )
            logger.warning(
                "%s timed out after %.1fs",
                method_name,
                float(self.method_timeout_seconds),
            )
            return method_name, result, runtime
        except Exception as exc:  # noqa: BLE001 - record arbitrary method failures
            runtime = self._method_clock() - t0
            logger.error("%s failed: %s", method_name, exc)
            result = self._method_execution_failure_result(
                method_name=method_name,
                method_seed=method_seed,
                status="failed",
                stop_reason="method_exception",
                runtime_seconds=runtime,
                backend="sequential",
                exception_type=type(exc).__name__,
                exception_message=str(exc),
            )
            scoring_required = (
                (
                    method_name == "copula_knockoff"
                    and getattr(self, "_copula_scoring_required", False)
                )
                or (
                    method_name == "nearest_shrunken_centroid"
                    and getattr(self, "_nsc_scoring_required", False)
                )
                or (
                    method_name == "rfecv"
                    and getattr(self, "_rfecv_scoring_required", False)
                )
                or (
                    method_name == "oaenet"
                    and getattr(self, "_oaenet_scoring_required", False)
                )
                or (
                    method_name == "joint_auc_l1"
                    and getattr(self, "_joint_auc_scoring_required", False)
                )
                or (
                    method_name
                    in {
                        "iterative_redundancy_pruning",
                        "iterative_redundancy_pruning_bounded",
                    }
                    and getattr(self, "_iterative_scoring_required", False)
                )
                or (
                    method_name == "ova_ensemble"
                    and getattr(self, "_ova_scoring_required", False)
                )
                or (
                    method_name == "stability_lasso"
                    and getattr(self, "_bootstrap_lasso_scoring_required", False)
                )
                or (
                    method_name
                    in {
                        "stability_subsample",
                        "subspace_stability",
                        "tigress_stability",
                        "decorrelated_stability",
                        "cluster_stability",
                    }
                    and getattr(self, "_subsample_scoring_required", False)
                )
            )
            if scoring_required:
                from tabnetics.pipeline.resampling import ResamplingContractError

                if isinstance(exc, ResamplingContractError):
                    from .scoring_plans import (
                        scoring_contract_error,
                        scoring_method_purpose,
                    )

                    result[0]["resampling_contract_error"] = scoring_contract_error(
                        exc,
                        scoring_method_purpose(method_name),
                    ).to_dict()
            return method_name, result, runtime
        finally:
            self.random_state = _orig_rs
            set_sklearn_n_jobs(previous_sklearn_n_jobs)

    def _derive_method_seed(self, method_name: str) -> Optional[int]:
        """Derive a stable per-method seed from the selector root seed.

        The mapping is independent of execution mode and task ordering, so the
        same method receives the same RNG stream in sequential and parallel
        execution, and also when unrelated methods are added or removed.
        """
        if self.random_state is None:
            return None
        base_seed = int(self.random_state)
        method_key = int(zlib.crc32(str(method_name).encode("utf-8")) & 0xFFFFFFFF)
        seed_seq = np.random.SeedSequence(
            [
                np.uint32(base_seed & 0xFFFFFFFF),
                np.uint32(method_key),
            ]
        )
        return int(
            seed_seq.generate_state(1, dtype=np.uint32)[0] % np.uint32(2**31 - 1)
        )

    def _registered_selector_tasks(self, registry, enabled_methods, exclude_method):
        """Bind eligible methods and optional contracts in canonical registry order."""
        try:
            from .contracts import build_default_method_contracts

            method_contracts = build_default_method_contracts(self)
        except Exception:  # noqa: BLE001 - legacy direct-method fallback
            method_contracts = {}

        # Build method_registry from the canonical METHOD_REGISTRY.
        method_registry = []
        for _key, _spec in registry.items():
            if _spec.maturity == "deprecated":
                continue
            # Hard opt-in gate: default_enabled=False methods are
            # skipped unless EXPLICITLY listed in enabled_methods, independent of
            # profile membership.  enabled_methods=None ("run-all") still excludes
            # them -> registering such a method never changes production defaults.
            if exclude_method(_spec, enabled_methods):
                continue
            if _spec.requires_gpu and not self._gpu_available:
                logger.info("Skipping %s: requires GPU", _key)
                continue
            _fn = getattr(self, _spec.fn_name, None)
            if _fn is None:
                continue
            method_registry.append((_key, f"- {_spec.label}...", _fn))

        # Build tasks list (filtered by enabled_methods).
        tasks = []
        for method_name, message, method_fn in method_registry:
            if enabled_methods is not None and method_name not in enabled_methods:
                continue
            contract = method_contracts.get(method_name)
            tasks.append((method_name, message, method_fn, contract))
        return tasks

    def _execute_selection_methods(
        self,
        X_uncorr,
        y,
        n_target,
        class_pareto_min_classes,
        *,
        registry,
        exclude_method,
        task_factory,
        isolation_error,
        isolation_available,
        execute_tasks,
    ):
        """Run candidate selector methods and capture per-method runtime."""
        method_results = {}
        method_runtimes = {}
        enabled_methods = getattr(self, "_fit_enabled_methods", self.enabled_methods)
        # Preserve early rejection of labels that cannot be compared.
        np.unique(np.asarray(y))
        n_samples = int(np.asarray(X_uncorr).shape[0])
        n_features = int(np.asarray(X_uncorr).shape[1])
        if (
            n_samples > 0
            and n_features > 0
            and (float(n_features) / float(max(1, n_samples))) >= 20.0
        ):
            msg = (
                f"HDLSS regime detected (p={n_features}, n={n_samples}, p/n={n_features / max(1, n_samples):.1f}); "
                "runtime/variance may increase in this regime."
            )
            warnings.warn(msg, RuntimeWarning)
            logger.warning(msg)

        tasks = self._registered_selector_tasks(
            registry, enabled_methods, exclude_method
        )
        logger.info(
            "Applying %d selection methods to %d features",
            len(tasks),
            X_uncorr.shape[1],
        )

        _fs_n_jobs = int(getattr(self, "parallel_n_jobs", 1) or 1)
        if _fs_n_jobs == -1:
            import os as _os

            _fs_n_jobs = _os.cpu_count() or 1

        parallel_dispatch = bool(_fs_n_jobs > 1 and len(tasks) > 1)
        hard_bounds_requested = bool(
            float(self.method_timeout_seconds) > 0.0
            or float(self.method_max_rss_mb) > 0.0
        )
        use_process_isolation = bool(parallel_dispatch or hard_bounds_requested)

        if use_process_isolation:
            # A method must never share selector state with a concurrent method.
            # The frozen task is the sole parent-to-worker execution contract;
            # the POSIX child inherits the configured selector via copy-on-write.
            isolated_tasks = []
            worker_arguments = {}
            max_rss_bytes = round(float(self.method_max_rss_mb) * 1024.0 * 1024.0)
            for ordinal, (method_name, message, method_fn, contract) in enumerate(
                tasks
            ):
                logger.info("%s", message)
                execution_task = task_factory(
                    ordinal=int(ordinal),
                    method_name=str(method_name),
                    method_seed=self._derive_method_seed(method_name),
                    timeout_seconds=float(self.method_timeout_seconds),
                    max_rss_bytes=max(0, max_rss_bytes),
                    # Outer process concurrency is the public dispatch cap;
                    # nested sklearn/joblib work must not multiply it.
                    inner_n_jobs=1,
                )
                isolated_tasks.append(execution_task)
                worker_arguments[int(ordinal)] = (method_fn, contract)

            if not isolation_available():
                if hard_bounds_requested:
                    # Do not pretend a signal/thread timeout is hard when the
                    # platform cannot create an independently killable worker.
                    logger.error(
                        "Skipping bounded FS methods: POSIX process isolation "
                        "is unavailable"
                    )
                    for execution_task in isolated_tasks:
                        method_results[execution_task.method_name] = (
                            self._method_execution_failure_result(
                                method_name=execution_task.method_name,
                                method_seed=execution_task.method_seed,
                                status="isolation_unavailable",
                                stop_reason="process_isolation_unavailable",
                                runtime_seconds=0.0,
                                backend="unavailable",
                            )
                        )
                        method_runtimes[execution_task.method_name] = 0.0
                else:
                    # Multi-worker dispatch without a hard bound remains
                    # deterministic and state-safe when serialized.  This is
                    # intentionally not a fallback to the prior thread pool.
                    logger.warning(
                        "POSIX process isolation is unavailable; serializing %d "
                        "FS methods",
                        len(isolated_tasks),
                    )
                    for execution_task in isolated_tasks:
                        method_fn, contract = worker_arguments[execution_task.ordinal]
                        mname, result, runtime = self._run_single_method(
                            execution_task.method_name,
                            method_fn,
                            contract,
                            X_uncorr,
                            y,
                            n_target,
                            class_pareto_min_classes,
                            False,
                            execution_task.method_seed,
                        )
                        method_results[mname] = (
                            self._attach_method_execution_provenance(
                                result,
                                method_name=mname,
                                method_seed=execution_task.method_seed,
                                status="completed",
                                runtime_seconds=runtime,
                                backend="sequential_process_unavailable",
                                peak_rss_bytes=0,
                                worker_exit_code=None,
                            )
                        )
                        method_runtimes[mname] = runtime
            else:

                def _run_isolated_task(execution_task: MethodExecutionTask):
                    method_fn, contract = worker_arguments[execution_task.ordinal]
                    parent_parallel_n_jobs = self.parallel_n_jobs
                    self.parallel_n_jobs = int(execution_task.inner_n_jobs)
                    try:
                        return self._run_single_method(
                            execution_task.method_name,
                            method_fn,
                            contract,
                            X_uncorr,
                            y,
                            n_target,
                            class_pareto_min_classes,
                            False,
                            execution_task.method_seed,
                        )
                    finally:
                        self.parallel_n_jobs = parent_parallel_n_jobs

                worker_cap = min(
                    len(isolated_tasks),
                    max(1, _fs_n_jobs if parallel_dispatch else 1),
                )
                logger.info(
                    "Running %d FS methods with %d process-isolated workers",
                    len(isolated_tasks),
                    worker_cap,
                )
                try:
                    outcomes = execute_tasks(
                        isolated_tasks,
                        worker=_run_isolated_task,
                        max_workers=worker_cap,
                    )
                except isolation_error:
                    # A runtime capability change after the initial probe has
                    # the same fail-closed semantics as an unavailable platform.
                    outcomes = ()
                    for execution_task in isolated_tasks:
                        method_results[execution_task.method_name] = (
                            self._method_execution_failure_result(
                                method_name=execution_task.method_name,
                                method_seed=execution_task.method_seed,
                                status="isolation_unavailable",
                                stop_reason="process_isolation_unavailable",
                                runtime_seconds=0.0,
                                backend="unavailable",
                            )
                        )
                        method_runtimes[execution_task.method_name] = 0.0

                for outcome in outcomes:
                    execution_task = outcome.task
                    method_name = execution_task.method_name
                    if outcome.status == "completed":
                        payload = outcome.payload
                        if (
                            isinstance(payload, tuple)
                            and len(payload) == 3
                            and str(payload[0]) == method_name
                        ):
                            result = payload[1]
                            raw_runtime = payload[2]
                            runtime = (
                                float(raw_runtime)
                                if isinstance(raw_runtime, (int, float, np.floating))
                                and np.isfinite(float(raw_runtime))
                                and float(raw_runtime) >= 0.0
                                else float(outcome.runtime_seconds)
                            )
                            method_results[method_name] = (
                                self._attach_method_execution_provenance(
                                    result,
                                    method_name=method_name,
                                    method_seed=execution_task.method_seed,
                                    status="completed",
                                    runtime_seconds=float(outcome.runtime_seconds),
                                    backend="process",
                                    peak_rss_bytes=int(outcome.peak_rss_bytes),
                                    worker_exit_code=outcome.worker_exit_code,
                                )
                            )
                            method_runtimes[method_name] = runtime
                            continue

                        method_results[method_name] = (
                            self._method_execution_failure_result(
                                method_name=method_name,
                                method_seed=execution_task.method_seed,
                                status="failed",
                                stop_reason="malformed_worker_result",
                                runtime_seconds=float(outcome.runtime_seconds),
                                backend="process",
                                peak_rss_bytes=int(outcome.peak_rss_bytes),
                                worker_exit_code=outcome.worker_exit_code,
                                exception_type="MalformedWorkerResult",
                                exception_message=(
                                    "worker payload did not match the method result "
                                    "contract"
                                ),
                            )
                        )
                        method_runtimes[method_name] = float(outcome.runtime_seconds)
                        continue

                    stop_reason_by_status = {
                        "timed_out": "method_timeout",
                        "rss_limit_exceeded": "method_rss_limit_exceeded",
                        "crashed": "worker_crash",
                        "failed": "worker_exception",
                        "launch_failed": "worker_launch_failed",
                        "orphaned_descendant": "orphaned_worker_descendant",
                    }
                    method_results[method_name] = self._method_execution_failure_result(
                        method_name=method_name,
                        method_seed=execution_task.method_seed,
                        status=outcome.status,
                        stop_reason=stop_reason_by_status.get(
                            outcome.status, "worker_execution_failed"
                        ),
                        runtime_seconds=float(outcome.runtime_seconds),
                        backend="process",
                        peak_rss_bytes=int(outcome.peak_rss_bytes),
                        worker_exit_code=outcome.worker_exit_code,
                        exception_type=outcome.exception_type,
                        exception_message=outcome.exception_message,
                    )
                    method_runtimes[method_name] = float(outcome.runtime_seconds)
        else:
            # Default single-worker, unbounded execution remains the original
            # in-process path for compatibility and zero process overhead.
            for method_name, message, method_fn, contract in tasks:
                logger.info("%s", message)
                logger.debug("Running %s", method_name)
                _method_seed = self._derive_method_seed(method_name)
                mname, result, runtime = self._run_single_method(
                    method_name,
                    method_fn,
                    contract,
                    X_uncorr,
                    y,
                    n_target,
                    class_pareto_min_classes,
                    True,
                    _method_seed,
                )
                method_results[mname] = result
                method_runtimes[mname] = runtime

        for scoring_method in (
            "copula_knockoff",
            "nearest_shrunken_centroid",
            "rfecv",
            "oaenet",
            "joint_auc_l1",
            "iterative_redundancy_pruning",
            "iterative_redundancy_pruning_bounded",
            "ova_ensemble",
            "stability_lasso",
            "stability_subsample",
            "subspace_stability",
            "tigress_stability",
            "decorrelated_stability",
            "cluster_stability",
        ):
            scoring_result = method_results.get(scoring_method)
            contract_error = (
                scoring_result[0].get("resampling_contract_error")
                if scoring_result and isinstance(scoring_result[0], dict)
                else None
            )
            if contract_error is not None:
                from tabnetics.pipeline.resampling import ResamplingContractError

                raise ResamplingContractError(
                    contract_error["message"],
                    code=contract_error["code"],
                    diagnostics=contract_error["diagnostics"],
                )

        return method_results, method_runtimes
