"""Selector method provenance, uncertainty reports and result presentation.

This mixin reads the prepared training state. Publication remains in the fit
orchestrator so failed plots cannot expose partially fitted grouped selectors.
"""

# Keep the original inspect.signature output for the execution hooks.
# ruff: noqa: UP045
import logging
from typing import Any, Optional

import numpy as np

from .candidate_preparation import PreparedCandidateMethods
from .result import FeatureSelectionResult

logger = logging.getLogger(f"{__package__}.base")


class SelectorDiagnostics:
    """Build the public result and the per-method execution records."""

    def _build_feature_importance_figure(self, feature_votes, selected_indices):
        from .visualization import build_feature_importance_figure

        return build_feature_importance_figure(feature_votes, selected_indices)

    def _close_feature_importance_figure(self, fig) -> None:
        from .visualization import close_feature_importance_figure

        close_feature_importance_figure(fig)

    def _plot_feature_importance(self, feature_votes, selected_indices):
        """Plot feature importance based on votes."""
        payload_votes = np.asarray(feature_votes, dtype=float).ravel()
        payload_selected = np.asarray(selected_indices, dtype=int).ravel()
        self._feature_importance_plot_payload = (
            payload_votes.copy(),
            payload_selected.copy(),
        )

        # Close previous handle if still open to avoid figure accumulation across tests/runs.
        prev_fig = self.feature_importance_plot_
        if prev_fig is not None:
            self._close_feature_importance_figure(prev_fig)

        fig = self._build_feature_importance_figure(payload_votes, payload_selected)
        self.feature_importance_plot_ = fig
        if fig is None:
            return None
        # Keep only one live handle and release it from pyplot state immediately.
        self._close_feature_importance_figure(fig)
        return fig

    def _method_execution_failure_result(
        self,
        *,
        method_name: str,
        method_seed: Optional[int],
        status: str,
        stop_reason: str,
        runtime_seconds: float,
        backend: str,
        peak_rss_bytes: int = 0,
        worker_exit_code: Optional[int] = None,
        exception_type: str = "",
        exception_message: str = "",
    ) -> tuple[dict[str, Any], dict[Any, Any]]:
        """Return a fail-closed, serializable terminal method-execution payload."""

        normalized_status = str(status or "failed")
        provenance: dict[str, Any] = {
            "schema_version": 1,
            "backend": str(backend),
            "status": normalized_status,
            "method_name": str(method_name),
            "method_seed": None if method_seed is None else int(method_seed),
            "timeout_seconds": float(self.method_timeout_seconds),
            "max_rss_mb": float(self.method_max_rss_mb),
            "runtime_seconds": float(max(0.0, runtime_seconds)),
            "peak_rss_bytes": int(max(0, peak_rss_bytes)),
            "worker_exit_code": (
                None if worker_exit_code is None else int(worker_exit_code)
            ),
        }
        if exception_type:
            provenance["exception_type"] = str(exception_type)
        if exception_message:
            provenance["exception_message"] = str(exception_message)[:512]

        return (
            {
                "selected_indices": np.array([], dtype=int),
                "scores": {},
                "complete": False,
                "incomplete": True,
                "execution_status": normalized_status,
                "stop_reason": str(stop_reason),
                "timed_out": bool(normalized_status == "timed_out"),
                "timeout_seconds": float(self.method_timeout_seconds),
                "resource_exhausted": bool(normalized_status == "rss_limit_exceeded"),
                "execution_provenance": provenance,
            },
            {},
        )

    def _attach_method_execution_provenance(
        self,
        result: Any,
        *,
        method_name: str,
        method_seed: Optional[int],
        status: str,
        runtime_seconds: float,
        backend: str,
        peak_rss_bytes: int,
        worker_exit_code: Optional[int],
    ) -> tuple[dict[str, Any], Any]:
        """Attach parent-observed process metadata without changing method scores."""

        if not isinstance(result, tuple) or len(result) != 2:
            return self._method_execution_failure_result(
                method_name=method_name,
                method_seed=method_seed,
                status="failed",
                stop_reason="malformed_worker_result",
                runtime_seconds=runtime_seconds,
                backend=backend,
                peak_rss_bytes=peak_rss_bytes,
                worker_exit_code=worker_exit_code,
                exception_type="MalformedWorkerResult",
                exception_message=(
                    "method worker did not return a two-part result tuple"
                ),
            )

        method_result, all_scores = result
        if not isinstance(method_result, dict):
            return self._method_execution_failure_result(
                method_name=method_name,
                method_seed=method_seed,
                status="failed",
                stop_reason="malformed_worker_result",
                runtime_seconds=runtime_seconds,
                backend=backend,
                peak_rss_bytes=peak_rss_bytes,
                worker_exit_code=worker_exit_code,
                exception_type="MalformedWorkerResult",
                exception_message="method worker result payload must be a dictionary",
            )

        enriched = dict(method_result)
        prior_status = str(enriched.get("execution_status", "")).strip().lower()
        terminal_failure_statuses = {
            "failed",
            "timed_out",
            "crashed",
            "rss_limit_exceeded",
            "launch_failed",
            "isolation_unavailable",
            "orphaned_descendant",
        }
        effective_status = (
            prior_status if prior_status in terminal_failure_statuses else str(status)
        )
        prior_provenance = enriched.get("execution_provenance", {})
        provenance = (
            dict(prior_provenance) if isinstance(prior_provenance, dict) else {}
        )
        provenance.update(
            {
                "schema_version": 1,
                "backend": str(backend),
                "status": effective_status,
                "method_name": str(method_name),
                "method_seed": None if method_seed is None else int(method_seed),
                "timeout_seconds": float(self.method_timeout_seconds),
                "max_rss_mb": float(self.method_max_rss_mb),
                "runtime_seconds": float(max(0.0, runtime_seconds)),
                "peak_rss_bytes": int(max(0, peak_rss_bytes)),
                "worker_exit_code": (
                    None if worker_exit_code is None else int(worker_exit_code)
                ),
            }
        )
        enriched["execution_status"] = effective_status
        enriched["execution_provenance"] = provenance
        return enriched, all_scores

    def _importance_diagnostics(self, X_uncorr, y, feature_mapping):
        """Map uncertainty and instability on prepared columns to source indices."""
        # Optional reporting-only uncertainty diagnostics for feature importances.
        importance_uq_meta: dict[str, Any] = {
            "importance_uq_enabled": bool(self.importance_uq_enabled),
            "importance_uq_computed": False,
            "importance_uq_reason": "disabled",
            "importance_uq_n_folds": 0,
            "unstable_threshold": 0.0,
        }
        feature_importance_mean: dict[int, float] = {}
        feature_importance_variance: dict[int, float] = {}
        unstable_feature_indices: list[int] = []
        if self.importance_uq_enabled:
            try:
                from .cv import compute_feature_importance_uq

                uq = compute_feature_importance_uq(
                    X_uncorr,
                    y,
                    problem_type=self.problem_type,
                    random_state=self.random_state,
                    inner_cv_splits=self.inner_cv_splits,
                    inner_cv_repeats=self.inner_cv_repeats,
                    min_cv_folds=self.importance_uq_min_cv_folds,
                    model_cv_lr_max_iter=self.linear_svm_max_iter,
                    split_plan_provider=getattr(
                        self, "_resampling_plan_provider", None
                    ),
                )
                importance_uq_meta.update(
                    {
                        "importance_uq_enabled": bool(
                            uq.get("importance_uq_enabled", True)
                        ),
                        "importance_uq_computed": bool(
                            uq.get("importance_uq_computed", False)
                        ),
                        "importance_uq_reason": str(
                            uq.get("importance_uq_reason", "unknown")
                        ),
                        "importance_uq_n_folds": int(
                            uq.get("importance_uq_n_folds", 0) or 0
                        ),
                        "unstable_threshold": float(
                            uq.get("unstable_threshold", 0.0) or 0.0
                        ),
                    }
                )
                imp_mean_local = np.asarray(
                    uq.get("importance_mean", np.zeros(X_uncorr.shape[1], dtype=float)),
                    dtype=float,
                ).ravel()
                imp_var_local = np.asarray(
                    uq.get(
                        "importance_variance", np.zeros(X_uncorr.shape[1], dtype=float)
                    ),
                    dtype=float,
                ).ravel()
                imp_mean_local = np.nan_to_num(
                    imp_mean_local, nan=0.0, posinf=0.0, neginf=0.0
                )
                imp_var_local = np.nan_to_num(
                    imp_var_local, nan=0.0, posinf=0.0, neginf=0.0
                )
                for local_idx, orig_idx in enumerate(feature_mapping.tolist()):
                    if (
                        local_idx >= imp_mean_local.size
                        or local_idx >= imp_var_local.size
                    ):
                        continue
                    feature_importance_mean[int(orig_idx)] = float(
                        imp_mean_local[local_idx]
                    )
                    feature_importance_variance[int(orig_idx)] = float(
                        imp_var_local[local_idx]
                    )

                unstable_local = np.asarray(
                    uq.get("unstable_feature_indices", np.array([], dtype=int)),
                    dtype=int,
                ).ravel()
                for idx in unstable_local.tolist():
                    idx_i = int(idx)
                    if 0 <= idx_i < feature_mapping.size:
                        unstable_feature_indices.append(int(feature_mapping[idx_i]))
                unstable_feature_indices = sorted(set(unstable_feature_indices))
            except Exception:
                logger.exception(
                    "Importance UQ computation failed; continuing without UQ diagnostics"
                )
                importance_uq_meta.update(
                    {
                        "importance_uq_computed": False,
                        "importance_uq_reason": "uq_exception",
                        "importance_uq_n_folds": 0,
                        "unstable_threshold": 0.0,
                    }
                )
        return (
            importance_uq_meta,
            feature_importance_mean,
            feature_importance_variance,
            unstable_feature_indices,
        )

    def _build_selection_result(
        self,
        prepared: PreparedCandidateMethods,
        *,
        n_final_features,
        selected_indices_original,
        feature_votes,
        feature_details,
        mnpo_summary,
        aggregation_status,
        fail_closed_no_eligible_evidence,
        has_eligible_selector_evidence,
        legacy_vote_method_results,
        degraded_methods,
        selector_candidate_statuses,
        discoveries,
        identity_kwargs,
    ) -> FeatureSelectionResult:
        """Attach decisions to the original columns without changing the selection."""
        feature_mapping = prepared.feature_mapping
        n_features = prepared.X.shape[1]
        eliminated_features = prepared.eliminated_features
        method_results = prepared.method_results
        (
            importance_uq_meta,
            feature_importance_mean,
            feature_importance_variance,
            unstable_feature_indices,
        ) = self._importance_diagnostics(prepared.X_uncorr, prepared.y, feature_mapping)

        # Create comprehensive result object
        all_features_info = {}
        for orig_idx in range(n_features):
            if orig_idx in eliminated_features.get("low_variance", []):
                reason = "low_variance"
            elif orig_idx in eliminated_features.get("high_correlation", []):
                reason = "high_correlation"
            else:
                reason = None

            all_features_info[orig_idx] = {
                "eliminated": reason is not None,
                "elimination_reason": reason,
                "votes": 0,
                "method_details": {},
            }

        # Add voting details for non-eliminated features
        for local_idx, orig_idx in enumerate(feature_mapping):
            all_features_info[orig_idx]["votes"] = feature_votes[local_idx]
            all_features_info[orig_idx]["method_details"] = feature_details[local_idx]

        result_method_results = {
            method: results for method, (results, _) in method_results.items()
        }
        if mnpo_summary is not None:
            result_method_results["mnpo_portfolio"] = mnpo_summary

        # Create result object
        result = self._new_selection_result(
            selected_feature_indices=selected_indices_original,
            selected_feature_votes={
                idx: feature_votes[np.where(feature_mapping == idx)[0][0]]
                for idx in selected_indices_original
            },
            all_features_info=all_features_info,
            method_results=result_method_results,
            eliminated_features=eliminated_features,
            feature_importance_mean=feature_importance_mean,
            feature_importance_variance=feature_importance_variance,
            unstable_feature_indices=unstable_feature_indices,
            importance_uq=importance_uq_meta,
            config={
                "n_final_features": n_final_features,
                "n_target_features": prepared.n_target,
                "n_bootstrap_iterations": self.n_bootstrap_iterations,
                "n_classes": int(prepared.n_classes),
                "variance_threshold": self.variance_threshold,
                "correlation_threshold": self.correlation_threshold,
                # 'use_ga_svm_rfe': REMOVED 2026-02-15 (global state mutation bugs)
                "selection_strategy": self.selection_strategy,
                "oracle_fit_mode": self.oracle_fit_mode,
                "selection_aggregation_status": aggregation_status,
                "selection_aggregation_fail_closed": bool(
                    fail_closed_no_eligible_evidence
                ),
                "selection_aggregation_has_eligible_evidence": bool(
                    has_eligible_selector_evidence
                ),
                "selection_aggregation_eligible_methods": sorted(
                    legacy_vote_method_results.keys()
                ),
                "selection_aggregation_degraded_methods": sorted(degraded_methods),
                "selector_candidate_statuses": {
                    name: dict(status)
                    for name, status in selector_candidate_statuses.items()
                },
                "inner_cv_splits": self.inner_cv_splits,
                "inner_cv_repeats": self.inner_cv_repeats,
                "pairwise_delta": self.pairwise_delta,
                "portfolio_size": self.portfolio_size,
                "adaptive_portfolio_sizing_enabled": self.adaptive_portfolio_sizing_enabled,
                "adaptive_size_min": self.adaptive_size_min,
                "adaptive_size_max": self.adaptive_size_max,
                "adaptive_sizing_variance_penalty": bool(
                    self.adaptive_sizing_variance_penalty
                ),
                "adaptive_sizing_variance_penalty_strength": float(
                    self.adaptive_sizing_variance_penalty_strength
                ),
                "rashomon_enabled": self.rashomon_enabled,
                "rashomon_max_models": self.rashomon_max_models,
                "rashomon_score_tolerance": self.rashomon_score_tolerance,
                "mnpo_consensus_exclude_methods": list(
                    self.mnpo_consensus_exclude_methods
                ),
                "mnpo_consensus_exclude_protect_top_k": int(
                    self.mnpo_consensus_exclude_protect_top_k
                ),
                "mnpo_paradigm_aware_prior_enabled": bool(
                    self.mnpo_paradigm_aware_prior_enabled
                ),
                "mnpo_interaction_floor": float(self.mnpo_interaction_floor),
                "runtime_racing_enabled": self.runtime_racing_enabled,
                "runtime_racing_proxy_splits": self.runtime_racing_proxy_splits,
                "runtime_racing_keep_fraction": self.runtime_racing_keep_fraction,
                "runtime_racing_min_candidates": self.runtime_racing_min_candidates,
                "runtime_racing_runtime_weight": self.runtime_racing_runtime_weight,
                "runtime_racing_mode": self.runtime_racing_mode,
                "runtime_racing_stages": self.runtime_racing_stages,
                "runtime_racing_confidence_bound": self.runtime_racing_confidence_bound,
                "runtime_racing_delta": self.runtime_racing_delta,
                "use_tritrust": self.use_tritrust,
                "use_stability_oracle": self.use_stability_oracle,
                "use_complexity_oracle": self.use_complexity_oracle,
                "complexity_use_runtime_penalty": self.complexity_use_runtime_penalty,
                "method_timeout_seconds": self.method_timeout_seconds,
                "method_max_rss_mb": self.method_max_rss_mb,
                "parallel_n_jobs": self.parallel_n_jobs,
                "linear_svm_max_iter": self.linear_svm_max_iter,
                "use_robust_oracle": self.use_robust_oracle,
                "use_diversity_oracle": self.use_diversity_oracle,
                "pathway_group_sparse_lasso_n_groups": int(
                    self.pathway_group_sparse_lasso_n_groups
                ),
                "pathway_group_sparse_lasso_max_group_size": int(
                    self.pathway_group_sparse_lasso_max_group_size
                ),
                "use_cvar": bool(self.use_cvar),
                "cvar_alpha": float(self.cvar_alpha),
                "use_tail_risk_oracle": self.use_tail_risk_oracle,
                "tail_risk_alpha": self.tail_risk_alpha,
                "use_regret_oracle": self.use_regret_oracle,
                "use_qre_smoothing": self.use_qre_smoothing,
                "qre_temperature_gamma": self.qre_temperature_gamma,
                "use_oracle_redundancy_penalty": self.use_oracle_redundancy_penalty,
                "use_oracle_redundancy_penalty_effective": bool(
                    prepared.use_oracle_redundancy_penalty_effective
                ),
                "disable_redundancy_penalty_binary": bool(
                    self.disable_redundancy_penalty_binary
                ),
                "binary_redundancy_penalty_disabled": int(
                    bool(prepared.binary_redundancy_penalty_disabled)
                ),
                "compute_tremble_sensitivity": self.compute_tremble_sensitivity,
                "oracle_weighting_mode": str(self.oracle_weighting_mode),
                "shapley_n_coalitions_max": int(self.shapley_n_coalitions_max),
                "shapley_bayesian_shrinkage": bool(self.shapley_bayesian_shrinkage),
                "shapley_bayesian_prior_strength": float(
                    self.shapley_bayesian_prior_strength
                ),
                "use_interaction_oracle": bool(self.use_interaction_oracle),
                "interaction_oracle_min_n_train": int(
                    self.interaction_oracle_min_n_train
                ),
                "interaction_oracle_pool_size_cap": int(
                    self.interaction_oracle_pool_size_cap
                ),
                "interaction_oracle_pair_cap": int(self.interaction_oracle_pair_cap),
                "use_ubayfs": bool(self.use_ubayfs),
                "ubayfs_n_bootstrap": int(self.ubayfs_n_bootstrap),
                "ubayfs_min_n": int(self.ubayfs_min_n),
                "ubayfs_prior_weight": float(self.ubayfs_prior_weight),
                "use_conformal_uq": bool(self.use_conformal_uq),
                "conformal_uq_alpha": float(self.conformal_uq_alpha),
                "conformal_uq_min_folds": int(self.conformal_uq_min_folds),
                "diversity_oracle_mode": self.diversity_oracle_mode,
                "diversity_redundancy_weight": self.diversity_redundancy_weight,
                "diversity_complementarity_weight": self.diversity_complementarity_weight,
                "performance_balanced_weight": self.performance_balanced_weight,
                "performance_macro_f1_weight": self.performance_macro_f1_weight,
                "performance_use_adaptive_imbalance": self.performance_use_adaptive_imbalance,
                "performance_imbalance_ratio_trigger": self.performance_imbalance_ratio_trigger,
                "performance_min_classes_for_adaptive": self.performance_min_classes_for_adaptive,
                "rank_aggregation_mode": self.rank_aggregation_mode,
                "wrapper_refine_enabled": self.wrapper_refine_enabled,
                "wrapper_refine_top_k": self.wrapper_refine_top_k,
                "wrapper_refine_max_add": self.wrapper_refine_max_add,
                "wrapper_refine_min_gain": self.wrapper_refine_min_gain,
                "ova_negative_ratio": self.ova_negative_ratio,
                "ova_min_classes": self.ova_min_classes,
                "ova_min_pos_samples": self.ova_min_pos_samples,
                "ova_class_weight_mode": self.ova_class_weight_mode,
                "ova_aggregation_mode": self.ova_aggregation_mode,
                "ova_aggregation_p": self.ova_aggregation_p,
                "ova_linear_backend": self.ova_linear_backend,
                "ova_enable_calibration": self.ova_enable_calibration,
                "ova_calibration_cv": self.ova_calibration_cv,
                "ecoc_min_classes": self.ecoc_min_classes,
                "ecoc_max_ovo_pairs": self.ecoc_max_ovo_pairs,
                "ecoc_random_code_bits": self.ecoc_random_code_bits,
                "ecoc_class_complexity_weight": self.ecoc_class_complexity_weight,
                "ecoc_include_ova_tasks": self.ecoc_include_ova_tasks,
                "ecoc_negative_ratio": self.ecoc_negative_ratio,
                "joint_multiclass_min_classes": self.joint_multiclass_min_classes,
                "joint_multiclass_max_features": self.joint_multiclass_max_features,
                "joint_multiclass_path_grid_size": self.joint_multiclass_path_grid_size,
                "joint_multiclass_min_c": self.joint_multiclass_min_c,
                "joint_multiclass_max_c": self.joint_multiclass_max_c,
                "joint_multiclass_l1_ratio": self.joint_multiclass_l1_ratio,
                "joint_multiclass_univariate_blend": self.joint_multiclass_univariate_blend,
                "dove_min_classes": self.dove_min_classes,
                "dove_max_pairs_per_class": self.dove_max_pairs_per_class,
                "dove_path_grid_size": self.dove_path_grid_size,
                "dove_specificity_weight": self.dove_specificity_weight,
                "dove_minority_boost": self.dove_minority_boost,
                "sparse_multinomial_min_classes": self.sparse_multinomial_min_classes,
                "sparse_multinomial_max_features": self.sparse_multinomial_max_features,
                "sparse_multinomial_path_grid_size": self.sparse_multinomial_path_grid_size,
                "sparse_multinomial_min_c": self.sparse_multinomial_min_c,
                "sparse_multinomial_max_c": self.sparse_multinomial_max_c,
                "sparse_multinomial_backend": self.sparse_multinomial_backend,
                "sparse_multinomial_l1_ratio": self.sparse_multinomial_l1_ratio,
                "sparse_multinomial_univariate_blend": self.sparse_multinomial_univariate_blend,
                "sparse_multinomial_max_iter": self.sparse_multinomial_max_iter,
                "sparse_multinomial_screening_mode": self.sparse_multinomial_screening_mode,
                "sparse_multinomial_screening_keep_fraction": self.sparse_multinomial_screening_keep_fraction,
                "sparse_multinomial_screening_min_features": self.sparse_multinomial_screening_min_features,
                "sparse_multinomial_screening_fallback_on_failure": self.sparse_multinomial_screening_fallback_on_failure,
                "nsc_shrinkage_grid_size": self.nsc_shrinkage_grid_size,
                "nsc_min_classes": self.nsc_min_classes,
                "nsc_thresholding_mode": self.nsc_thresholding_mode,
                "nsc_order_quantile": self.nsc_order_quantile,
                "nsc_deep_shrinkage_search": self.nsc_deep_shrinkage_search,
                "class_pareto_min_classes": self.class_pareto_min_classes,
                "class_pareto_min_classes_effective": int(
                    prepared.class_pareto_min_classes_effective
                ),
                "class_pareto_top_per_class": self.class_pareto_top_per_class,
                "disable_class_pareto_binary": bool(self.disable_class_pareto_binary),
                "binary_class_pareto_override": int(
                    bool(prepared.binary_class_pareto_override)
                ),
                "class_pareto_global_fraction": self.class_pareto_global_fraction,
                "class_pareto_minority_boost": self.class_pareto_minority_boost,
                "class_pareto_kw_weight": self.class_pareto_kw_weight,
                "sdr_min_classes": int(self.sdr_min_classes),
                "sdr_prefilter_max_features": int(self.sdr_prefilter_max_features),
                "sdr_n_components": int(self.sdr_n_components),
                "sdr_covariance_ridge": float(self.sdr_covariance_ridge),
                "per_class_quota_enabled": self.per_class_quota_enabled,
                "per_class_quota_min_per_class": self.per_class_quota_min_per_class,
                "per_class_quota_max_fraction": self.per_class_quota_max_fraction,
                "hsic_lasso_alpha": self.hsic_lasso_alpha,
                "hsic_lasso_prefilter_max_features": self.hsic_lasso_prefilter_max_features,
                "hsic_lasso_feature_sigma": self.hsic_lasso_feature_sigma,
                "hsic_lasso_target_sigma": self.hsic_lasso_target_sigma,
                "hsic_lasso_relevance_blend": self.hsic_lasso_relevance_blend,
                "hsic_lasso_max_iter": self.hsic_lasso_max_iter,
                "hsic_lasso_preallocate_design": getattr(
                    self, "hsic_lasso_preallocate_design", False
                ),
                "hsic_lasso_binary_delta_enabled": bool(
                    self.hsic_lasso_binary_delta_enabled
                ),
                "hsic_lasso_binary_delta_min_samples": int(
                    self.hsic_lasso_binary_delta_min_samples
                ),
                "slce_prefilter_max_features": int(self.slce_prefilter_max_features),
                "slce_min_samples": int(self.slce_min_samples),
                "slce_ridge": float(self.slce_ridge),
                "treeshap_min_samples": int(self.treeshap_min_samples),
                "treeshap_n_estimators": int(self.treeshap_n_estimators),
                "treeshap_multi_seed_runs": int(self.treeshap_multi_seed_runs),
                "oaenet_min_samples": int(self.oaenet_min_samples),
                "oaenet_prescreen_max_features": int(
                    self.oaenet_prescreen_max_features
                ),
                "oaenet_l1_ratio": float(self.oaenet_l1_ratio),
                "oaenet_c_grid_size": int(self.oaenet_c_grid_size),
                "ktsp_max_features": self.ktsp_max_features,
                "ktsp_k_pairs": self.ktsp_k_pairs,
                "ktsp_max_pairs": self.ktsp_max_pairs,
                "mrmr_max_features": self.mrmr_max_features,
                "mrmr_redundancy_weight": self.mrmr_redundancy_weight,
                "mrmr_mi_redundancy_enabled": bool(self.mrmr_mi_redundancy_enabled),
                "mrmr_mi_n_bins": int(self.mrmr_mi_n_bins),
                "mrmr_max_unique_pair_evaluations": int(
                    self.mrmr_max_unique_pair_evaluations
                ),
                "mrmr_max_runtime_seconds": float(self.mrmr_max_runtime_seconds),
                "mrmr_budget_fallback_mode": str(self.mrmr_budget_fallback_mode),
                "cmim_min_samples": int(self.cmim_min_samples),
                "cmim_n_bins": int(self.cmim_n_bins),
                "fcbf_n_bins": int(self.fcbf_n_bins),
                "iterative_pruning_pool_factor": self.iterative_pruning_pool_factor,
                "iterative_pruning_max_rounds": self.iterative_pruning_max_rounds,
                "iterative_pruning_min_improvement": self.iterative_pruning_min_improvement,
                "iterative_pruning_max_cumulative_loss": self.iterative_pruning_max_cumulative_loss,
                "iterative_pruning_redundancy_weight": self.iterative_pruning_redundancy_weight,
                "iterative_pruning_bounded_prefilter_cap": self.iterative_pruning_bounded_prefilter_cap,
                "iterative_pruning_bounded_candidate_fraction": self.iterative_pruning_bounded_candidate_fraction,
                "iterative_pruning_bounded_min_candidates": self.iterative_pruning_bounded_min_candidates,
                "iterative_pruning_bounded_max_evaluations": self.iterative_pruning_bounded_max_evaluations,
                "iterative_pruning_bounded_max_runtime_seconds": self.iterative_pruning_bounded_max_runtime_seconds,
                "iterative_pruning_bounded_enable_class_gating": self.iterative_pruning_bounded_enable_class_gating,
                "iterative_pruning_bounded_multiclass_scale": self.iterative_pruning_bounded_multiclass_scale,
                "iterative_pruning_bounded_imbalance_trigger": self.iterative_pruning_bounded_imbalance_trigger,
                "iterative_pruning_bounded_imbalance_scale": self.iterative_pruning_bounded_imbalance_scale,
                "iterative_pruning_bounded_use_cpss_overlay": self.iterative_pruning_bounded_use_cpss_overlay,
                "iterative_pruning_bounded_cpss_pairs": self.iterative_pruning_bounded_cpss_pairs,
                "iterative_pruning_bounded_cpss_stability_threshold": self.iterative_pruning_bounded_cpss_stability_threshold,
                "iterative_pruning_bounded_cpss_min_stable_features": self.iterative_pruning_bounded_cpss_min_stable_features,
                "iterative_pruning_bounded_cpss_min_jaccard": self.iterative_pruning_bounded_cpss_min_jaccard,
                "iterative_pruning_bounded_cpss_max_score_drop": self.iterative_pruning_bounded_cpss_max_score_drop,
                "iterative_pruning_class_pareto_prefilter_enabled": self.iterative_pruning_class_pareto_prefilter_enabled,
                "iterative_pruning_class_pareto_min_classes": self.iterative_pruning_class_pareto_min_classes,
                "iterative_pruning_class_pareto_top_per_class": self.iterative_pruning_class_pareto_top_per_class,
                "iterative_pruning_class_pareto_global_fraction": self.iterative_pruning_class_pareto_global_fraction,
                "iterative_pruning_class_pareto_minority_boost": self.iterative_pruning_class_pareto_minority_boost,
                "iterative_pruning_class_pareto_stability_gate_enabled": self.iterative_pruning_class_pareto_stability_gate_enabled,
                "iterative_pruning_class_pareto_stability_subsamples": self.iterative_pruning_class_pareto_stability_subsamples,
                "iterative_pruning_class_pareto_stability_fraction": self.iterative_pruning_class_pareto_stability_fraction,
                "iterative_pruning_class_pareto_stability_threshold": self.iterative_pruning_class_pareto_stability_threshold,
                "iterative_pruning_class_pareto_stability_min_overlap": self.iterative_pruning_class_pareto_stability_min_overlap,
                "iterative_pruning_class_pareto_stability_min_stable_features": self.iterative_pruning_class_pareto_stability_min_stable_features,
                "iterative_pruning_class_pareto_stability_fallback_on_failure": self.iterative_pruning_class_pareto_stability_fallback_on_failure,
                "stability_subsample_fraction": self.stability_subsample_fraction,
                "stability_selection_threshold": self.stability_selection_threshold,
                "stability_threshold_method": self.stability_threshold_method,
                "stability_target_pfer": self.stability_target_pfer,
                "stability_use_loss_guided_validation": self.stability_use_loss_guided_validation,
                "stability_validation_fraction": self.stability_validation_fraction,
                "stability_validation_quantile": self.stability_validation_quantile,
                "stability_validation_min_samples": self.stability_validation_min_samples,
                "ipss_path_grid_size": self.ipss_path_grid_size,
                "ipss_min_c": self.ipss_min_c,
                "ipss_max_c": self.ipss_max_c,
                "ipss_target_fdr": self.ipss_target_fdr,
                "ipss_null_shuffle_rounds": self.ipss_null_shuffle_rounds,
                "ipss_use_eats_threshold": self.ipss_use_eats_threshold,
                "ipss_eats_exclusion_quantile": self.ipss_eats_exclusion_quantile,
                "ipss_eats_min_threshold": self.ipss_eats_min_threshold,
                "ipss_importance_model": self.ipss_importance_model,
                "cluster_stability_corr_threshold": self.cluster_stability_corr_threshold,
                "cluster_stability_max_per_cluster": self.cluster_stability_max_per_cluster,
                "cluster_stability_min_cluster_freq": self.cluster_stability_min_cluster_freq,
                "copula_knockoff_draws": self.copula_knockoff_draws,
                "copula_alpha_kn": self.copula_alpha_kn,
                "copula_alpha_ebh": self.copula_alpha_ebh,
                "copula_truncation_level": self.copula_truncation_level,
                "copula_generator": self.copula_generator,
                "copula_deepdrk_latent_fraction": self.copula_deepdrk_latent_fraction,
                "copula_deepdrk_noise_scale": self.copula_deepdrk_noise_scale,
                "copula_derandomize_runs": int(self.copula_derandomize_runs),
                "copula_stabilizer_runs": self.copula_stabilizer_runs,
                "copula_stabilizer_use_ebh": self.copula_stabilizer_use_ebh,
                "copula_stabilizer_seed_stride": self.copula_stabilizer_seed_stride,
                "copula_reuse_fitted_vine": getattr(
                    self, "copula_reuse_fitted_vine", False
                ),
                "copula_time_budget_seconds": self.copula_time_budget_seconds,
                "copula_vine_num_threads": self.copula_vine_num_threads,
                "copula_lasso_max_iter": int(self.copula_lasso_max_iter),
                "copula_lasso_n_jobs": int(self.copula_lasso_n_jobs),
                "prefilter_mi_weight": float(self.prefilter_mi_weight),
                "prefilter_f_weight": float(self.prefilter_f_weight),
                "prefilter_union_enabled": bool(self.prefilter_union_enabled),
                "prefilter_strategies": list(self.prefilter_strategies),
                "prefilter_nondefault_budget_fraction": float(
                    self.prefilter_nondefault_budget_fraction
                ),
                "prefilter_wsnr_enabled": bool(
                    getattr(self, "prefilter_wsnr_enabled", False)
                ),
                "prefilter_wsnr_stabilize_counts": bool(
                    getattr(self, "prefilter_wsnr_stabilize_counts", True)
                ),
                "prefilter_data_domain": str(
                    getattr(self, "prefilter_data_domain", "auto")
                ),
                "prefilter_rnaseq_transform_enabled": bool(
                    getattr(self, "prefilter_rnaseq_transform_enabled", True)
                ),
                "prefilter_rnaseq_transform_force": bool(
                    getattr(self, "prefilter_rnaseq_transform_force", False)
                ),
                "prefilter_rnaseq_nb_lrt_enabled": bool(
                    getattr(self, "prefilter_rnaseq_nb_lrt_enabled", False)
                ),
                "prefilter_rnaseq_nb_lrt_alpha": float(
                    getattr(self, "prefilter_rnaseq_nb_lrt_alpha", 0.10)
                ),
                "screening_enabled": bool(self.screening_enabled),
                "screening_method": str(self.screening_method),
                "screening_pool_cap": int(self.screening_pool_cap),
                "screening_stir_n_neighbors": int(self.screening_stir_n_neighbors),
                "screening_stir_n_iter": int(self.screening_stir_n_iter),
                "screening_stir_keep_fraction": float(
                    self.screening_stir_keep_fraction
                ),
                "screening_stir_min_features": int(self.screening_stir_min_features),
                "screening_evalue_alpha": float(self.screening_evalue_alpha),
                "screening_evalue_min_features": int(
                    self.screening_evalue_min_features
                ),
                "importance_uq_enabled": bool(self.importance_uq_enabled),
                "importance_uq_min_cv_folds": int(self.importance_uq_min_cv_folds),
                "importance_uq_computed": bool(
                    importance_uq_meta.get("importance_uq_computed", False)
                ),
                "importance_uq_reason": str(
                    importance_uq_meta.get("importance_uq_reason", "disabled")
                ),
                "importance_uq_n_folds": int(
                    importance_uq_meta.get("importance_uq_n_folds", 0) or 0
                ),
                "decorrelated_stability_eps": self.decorrelated_stability_eps,
                "enabled_methods": sorted(
                    getattr(self, "_fit_enabled_methods", self.enabled_methods)
                )
                if getattr(self, "_fit_enabled_methods", self.enabled_methods)
                is not None
                else None,
                "resampling": dict(getattr(self, "resampling_diagnostics_", {}) or {}),
            },
        )

        if self.screening_enabled and self.screening_method == "evalue":
            result.config["screening_role"] = "legacy_reciprocal_p_predictive_ranking"
        if discoveries is not None:
            result.config["full_family_ebh"] = discoveries.to_record(
                selected_indices_original
            )
        if self.correlation_mode == "grouped":
            result.config["correlation_prefilter"] = (
                self.correlation_prefilter_fit_.diagnostics()
            )
            result.config["correlation_prefilter"][
                "protected_removed_by_variance_count"
            ] = sum(
                identity_kwargs["feature_ids"][i]
                in self.correlation_protected_feature_ids
                for i in eliminated_features.get("low_variance", [])
            )
            result.config["correlation_prefilter"]["scope"] = (
                "train_fitted_selector_preparation"
            )
            result.config["correlation_prefilter"][
                "later_selectors_can_remove_retained_features"
            ] = True
        return result

    def get_selected_features_indices(self):
        """Get indices of selected features."""
        return self.selected_features_indices_

    def get_feature_scores(self):
        """Get feature scores (votes)."""
        return self.feature_scores_

    def get_feature_importance_plot(self):
        """Get feature importance plot."""
        if self._feature_importance_plot_payload is None:
            return None
        votes, selected = self._feature_importance_plot_payload
        fig = self._build_feature_importance_figure(votes, selected)
        self.feature_importance_plot_ = fig
        return fig

    def get_selection_result(self):
        """Get comprehensive selection result object."""
        return self.selection_result_
