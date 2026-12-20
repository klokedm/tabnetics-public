"""Build reproducible configuration snapshots and JSON-safe run artifacts."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Dict

import numpy as np

from tabnetics.core.runtime import resolve_sklearn_n_jobs

from ..grouped_identity import grouped_options
from ..resampling import FitResamplingContext
from .fitting import DistributionFitSummary


def _batch_resampling_metadata(context: FitResamplingContext, labels_present: bool) -> dict:
    """Record the declared split keys separately from the assay correction labels."""
    boundaries = list(context.policy.enforced_boundaries)
    return {
        "batch_labels_present": labels_present,
        "split_policy": context.policy.kind,
        "enforced_boundaries": boundaries,
        "batch_is_split_boundary": "batch_ids" in boundaries,
    }


def _json_safe(value: Any) -> Any:
    """Convert nested values into deterministic JSON-safe structures."""
    if value is None:
        return None
    if isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if np.isfinite(value):
            return float(value)
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.floating,)):
        val = float(value)
        if np.isfinite(val):
            return val
        return None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def _dist_summary_to_dict(summary: DistributionFitSummary) -> Dict[str, Any]:
    return _json_safe({
        "feature_index": int(summary.feature_index),
        "family": None if summary.family is None else str(summary.family),
        "params": None if summary.params is None else [float(p) for p in summary.params],
        "cvm_p": float(summary.cvm_p) if np.isfinite(summary.cvm_p) else None,
        "ks_p": float(summary.ks_p) if np.isfinite(summary.ks_p) else None,
        "simple_score": float(summary.simple_score) if np.isfinite(summary.simple_score) else None,
        "confidence_set": [str(v) for v in tuple(summary.confidence_set or tuple())],
        "rejected": bool(summary.rejected),
        "audit": {
            "n_raw": int(summary.audit.n_raw),
            "n_clean": int(summary.audit.n_clean),
            "n_missing": int(summary.audit.n_missing),
            "n_unique": int(summary.audit.n_unique),
            "support": {
                "inferred_support": str(summary.audit.support.inferred_support),
                "frac_zero": float(summary.audit.support.frac_zero),
                "min_value": float(summary.audit.support.min_value),
                "max_value": float(summary.audit.support.max_value),
                "unique_ratio": float(summary.audit.support.unique_ratio),
                "is_near_constant": bool(summary.audit.support.is_near_constant),
            },
            "has_heaping": bool(summary.audit.has_heaping),
            "heaping_delta": (
                float(summary.audit.heaping_delta)
                if isinstance(summary.audit.heaping_delta, (int, float, np.floating))
                and np.isfinite(float(summary.audit.heaping_delta))
                else None
            ),
            "outlier_fraction": float(summary.audit.outlier_fraction),
            "frac_negative": float(summary.audit.frac_negative),
            "is_integer_like": bool(summary.audit.is_integer_like),
            "zero_inflated": bool(summary.audit.zero_inflated),
            "dip_stat": (
                float(summary.audit.dip_stat)
                if isinstance(summary.audit.dip_stat, (int, float, np.floating))
                and np.isfinite(float(summary.audit.dip_stat))
                else None
            ),
            "mode_count": (
                int(summary.audit.mode_count)
                if isinstance(summary.audit.mode_count, (int, np.integer))
                else None
            ),
            "is_multimodal": (
                bool(summary.audit.is_multimodal)
                if isinstance(summary.audit.is_multimodal, (bool, np.bool_))
                else None
            ),
            "too_few_unique": bool(summary.audit.too_few_unique),
        },
        "ad_stat": summary.ad_stat,
        "ad_p": summary.ad_p,
        "qq_r2": summary.qq_r2,
        "pp_r2": summary.pp_r2,
        "pp_mae": summary.pp_mae,
        "aic": summary.aic,
        "aicc": summary.aicc,
        "bic": summary.bic,
        "loglik": summary.loglik,
        "crps": summary.crps,
        "crps_uq_total": summary.crps_uq_total,
        "crps_uq_aleatoric": summary.crps_uq_aleatoric,
        "crps_uq_epistemic": summary.crps_uq_epistemic,
        "preq_loglik_mean": summary.preq_loglik_mean,
        "cv_loglik_mean": summary.cv_loglik_mean,
        "cv_loglik_std": summary.cv_loglik_std,
        "cv_score": summary.cv_score,
        "fit_method": summary.fit_method,
        "mnpo_weight": summary.mnpo_weight,
        "rejection_reason": (
            None if summary.rejection_reason is None else str(summary.rejection_reason)
        ),
        "selected_family_support": (
            None if summary.selected_family_support is None else str(summary.selected_family_support)
        ),
        "candidates_pre_filter": (
            None if summary.candidates_pre_filter is None else int(summary.candidates_pre_filter)
        ),
        "candidates_post_filter": (
            None if summary.candidates_post_filter is None else int(summary.candidates_post_filter)
        ),
    })


class ArtifactReporting:
    """Build reproducible configuration snapshots and JSON-safe run artifacts."""

    def _config_snapshot(self) -> Dict[str, Any]:
        return {
            "random_seed": self.config.random_seed,
            "training_balance": self._training_balance_cfg().to_dict(),
            "training_balance_provenance": _json_safe(
                dict(getattr(self, "_training_balance_final_provenance", {}) or {})
            ),
            "test_size": self.config.test_size,
            "max_train_samples": self.config.max_train_samples,
            "fs_fraction": self.config.fs_fraction,
            "n_final_features": self.config.n_final_features,
            "n_jobs": resolve_sklearn_n_jobs(getattr(self.config, "n_jobs", 1)),
            "classification_n_jobs": int(self._classification_cfg().n_jobs),
            "enable_ratio_features": bool(getattr(self.config, "enable_ratio_features", False)),
            "ratio_pool_size": int(getattr(self.config, "ratio_pool_size", 0) or 0),
            "ratio_selection_method": str(getattr(self.config, "ratio_selection_method", "ktsp") or "ktsp"),
            "ratio_max_pairs": int(getattr(self.config, "ratio_max_pairs", 0) or 0),
            "max_ratio_features": int(getattr(self.config, "max_ratio_features", 0) or 0),
            "ratio_epsilon": float(getattr(self.config, "ratio_epsilon", 1e-6) or 1e-6),
            "ratio_include_originals": bool(getattr(self.config, "ratio_include_originals", True)),
            "ratio_abs_value": bool(getattr(self.config, "ratio_abs_value", False)),
            "ratio_require_positive": bool(getattr(self.config, "ratio_require_positive", True)),
            "selection_strategy": str(
                getattr(self.config, "selection_strategy", "mnpo_portfolio") or "mnpo_portfolio"
            ),
            "multiomics_adapter": str(getattr(self.config, "multiomics_adapter", "none") or "none"),
            "multiomics_integrator": str(getattr(self.config, "multiomics_integrator", "mb_plsda") or "mb_plsda"),
            "multiomics_study_key": self.config.multiomics_study_key,
            "multiomics_n_components": int(getattr(self.config, "multiomics_n_components", 2) or 2),
            "multiomics_feature_blocks": {
                str(name): list(indices)
                for name, indices in (
                    getattr(self.config, "multiomics_feature_blocks", {}) or {}
                ).items()
            },
            "auto_router_enabled": bool(
                getattr(self.config, "auto_router_enabled", False)
            ),
            "auto_router_artifact_path": str(
                getattr(self.config, "auto_router_artifact_path", "") or ""
            ),
            "auto_router_fail_open": bool(
                getattr(self.config, "auto_router_fail_open", True)
            ),
            "auto_router_descriptor_ood_gate_enabled": bool(
                getattr(self.config, "auto_router_descriptor_ood_gate_enabled", False)
            ),
            "auto_router_crossfit_uncertainty_enabled": bool(
                getattr(self.config, "auto_router_crossfit_uncertainty_enabled", False)
            ),
            "auto_router_last_decision": dict(
                getattr(self.config, "auto_router_last_decision", {}) or {}
            ),
            "meta_learning_selector_mode": str(
                getattr(self.config, "meta_learning_selector_mode", "none") or "none"
            ),
            "meta_learning_confidence_threshold": float(
                getattr(self.config, "meta_learning_confidence_threshold", 0.55) or 0.55
            ),
            "meta_learning_records_path": str(
                getattr(self.config, "meta_learning_records_path", "") or ""
            ),
            "dist_criterion": self.config.dist_criterion,
            "dist_config__family_set": str(getattr(self.config.dist_config, "family_set", "v6") or "v6"),
            "dist_config__robust_mode": bool(getattr(self.config.dist_config, "robust_mode", True)),
            "dist_config__use_adaptive_strategy": bool(getattr(self.config.dist_config, "use_adaptive_strategy", True)),
            "dist_config__use_lrt": bool(getattr(self.config.dist_config, "use_lrt", True)),
            "dist_config__use_cv": bool(getattr(self.config.dist_config, "use_cv", False)),
            "dist_config__compute_budget": str(getattr(self.config.dist_config, "compute_budget", "standard") or "standard"),
            "dist_config__use_support_filtering": bool(getattr(self.config.dist_config, "use_support_filtering", True)),
            "dist_config__rejection_gate": bool(getattr(self.config.dist_config, "rejection_gate", True)),
            "dist_config__rejection_p_threshold": float(getattr(self.config.dist_config, "rejection_p_threshold", 0.01) or 0.01),
            "dist_config__confidence_margin": float(getattr(self.config.dist_config, "confidence_margin", 0.05) or 0.05),
            "dist_config__compute_ad": bool(getattr(self.config.dist_config, "compute_ad", False)),
            "dist_config__ad_bootstrap_samples": int(getattr(self.config.dist_config, "ad_bootstrap_samples", 0) or 0),
            "dist_config__compute_qq_pp": bool(getattr(self.config.dist_config, "compute_qq_pp", False)),
            "dist_config__compute_dip": bool(getattr(self.config.dist_config, "compute_dip", False)),
            "dist_config__dip_hist_bins": int(getattr(self.config.dist_config, "dip_hist_bins", 40) or 40),
            "dist_config__interval_likelihood": bool(getattr(self.config.dist_config, "interval_likelihood", False)),
            "dist_config__interval_delta_override": float(getattr(self.config.dist_config, "interval_delta_override", 0.0) or 0.0),
            "dist_config__use_lmoment_prescreen": bool(getattr(self.config.dist_config, "use_lmoment_prescreen", False)),
            "dist_config__lmoment_prescreen_max_candidates": int(
                getattr(self.config.dist_config, "lmoment_prescreen_max_candidates", 0) or 0
            ),
            "dist_config__flex_family_distinct_gate_enabled": bool(
                getattr(self.config.dist_config, "flex_family_distinct_gate_enabled", False)
            ),
            "dist_config__flex_family_min_distinct": int(
                getattr(self.config.dist_config, "flex_family_min_distinct", 15) or 15
            ),
            "dist_config__flex_family_retention_margin": float(
                getattr(self.config.dist_config, "flex_family_retention_margin", 0.0) or 0.0
            ),
            "dist_config__estimator": str(getattr(self.config.dist_config, "estimator", "mle") or "mle"),
            "dist_config__mps_maxiter": int(getattr(self.config.dist_config, "mps_maxiter", 250) or 250),
            "dist_config__mps_tol": float(getattr(self.config.dist_config, "mps_tol", 1e-6) or 1e-6),
            "dist_config__compute_crps": bool(getattr(self.config.dist_config, "compute_crps", False)),
            "dist_config__crps_mc_samples": int(getattr(self.config.dist_config, "crps_mc_samples", 96) or 96),
            "dist_config__crps_data_subsample": int(getattr(self.config.dist_config, "crps_data_subsample", 256) or 256),
            "dist_config__compute_crps_uq_decomposition": bool(
                getattr(self.config.dist_config, "compute_crps_uq_decomposition", False)
            ),
            "dist_config__mnpo_use_tritrust": bool(getattr(self.config.dist_config, "mnpo_use_tritrust", True)),
            "dist_config__mnpo_include_crps": bool(getattr(self.config.dist_config, "mnpo_include_crps", False)),
            "dist_config__mnpo_include_preq": bool(getattr(self.config.dist_config, "mnpo_include_preq", False)),
            "dist_config__mnpo_use_tail_risk_oracle": False,
            "dist_config__mnpo_tail_risk_alpha": float(getattr(self.config.dist_config, "mnpo_tail_risk_alpha", 0.33) or 0.33),
            "dist_config__mnpo_use_qre_smoothing": bool(
                getattr(self.config.dist_config, "mnpo_use_qre_smoothing", False)
            ),
            "dist_config__mnpo_qre_temperature_gamma": float(
                getattr(self.config.dist_config, "mnpo_qre_temperature_gamma", 1.0) or 1.0
            ),
            "dist_config__mnpo_use_oracle_redundancy_penalty": bool(
                getattr(self.config.dist_config, "mnpo_use_oracle_redundancy_penalty", False)
            ),
            "dist_config__mnpo_compute_tremble_sensitivity": bool(
                getattr(self.config.dist_config, "mnpo_compute_tremble_sensitivity", False)
            ),
            "dist_config__preq_holdout_fraction": float(getattr(self.config.dist_config, "preq_holdout_fraction", 0.20) or 0.20),
            "dist_config__preq_min_train": int(getattr(self.config.dist_config, "preq_min_train", 20) or 20),
            "dist_config__preq_max_test_points": int(getattr(self.config.dist_config, "preq_max_test_points", 128) or 128),
            "dist_config__random_state": getattr(self.config.dist_config, "random_state", None),
            "multimodal_fallback": str(getattr(self.config, "multimodal_fallback", "none") or "none"),
            "apply_cdf_transform": self.config.apply_cdf_transform,
            "df_stage_position": str(getattr(self.config, "df_stage_position", "after_fs") or "after_fs"),
            "df_fastpath_enabled": self.config.df_fastpath_enabled,
            "df_fastpath_trigger": self.config.df_fastpath_trigger,
            "df_fastpath_small_n_threshold": self.config.df_fastpath_small_n_threshold,
            "df_fastpath_unique_ratio_threshold": self.config.df_fastpath_unique_ratio_threshold,
            "df_fastpath_n_unique_threshold": self.config.df_fastpath_n_unique_threshold,
            "cdf_reliability_gate": self.config.cdf_reliability_gate,
            "cdf_min_gof_p": self.config.cdf_min_gof_p,
            "cdf_max_confidence_set": self.config.cdf_max_confidence_set,
            "cdf_skip_heaped_features": self.config.cdf_skip_heaped_features,
            "cdf_block_gating_cv": self.config.cdf_block_gating_cv,
            "cdf_block_gating_n_blocks": self.config.cdf_block_gating_n_blocks,
            "cdf_block_gating_min_block_size": self.config.cdf_block_gating_min_block_size,
            "cdf_block_gating_cv_splits": self.config.cdf_block_gating_cv_splits,
            "cdf_block_gating_max_blocks": self.config.cdf_block_gating_max_blocks,
            "cdf_block_gating_time_budget_sec": self.config.cdf_block_gating_time_budget_sec,
            "cdf_block_gating_min_improvement": self.config.cdf_block_gating_min_improvement,
            "max_dist_features": self.config.max_dist_features,
            "low_gof_downweighting": self.config.low_gof_downweighting,
            "low_gof_threshold": self.config.low_gof_threshold,
            "low_gof_weight": self.config.low_gof_weight,
            "use_distribution_stability_weight": self.config.use_distribution_stability_weight,
            "stability_bootstrap": self.config.stability_bootstrap,
            "use_rank_prefilter": self.config.use_rank_prefilter,
            **({"rank_prefilter_method": self.config.rank_prefilter_method}
               if self.config.rank_prefilter_method != "mi_f_svm" else {}),
            "prefilter_top_k": self.config.prefilter_top_k,
            "prefilter_adaptive_top_k": bool(
                getattr(self.config, "prefilter_adaptive_top_k", False)
            ),
            "prefilter_adaptive_top_k_scaling": float(
                getattr(self.config, "prefilter_adaptive_top_k_scaling", 0.5) or 0.5
            ),
            "prefilter_mi_weight": float(getattr(self.config, "prefilter_mi_weight", 0.60) or 0.60),
            "prefilter_f_weight": float(getattr(self.config, "prefilter_f_weight", 0.40) or 0.40),
            "prefilter_union_enabled": bool(getattr(self.config, "prefilter_union_enabled", False)),
            "prefilter_strategies": list(
                getattr(self.config, "prefilter_strategies", ("mi_ftest_blend",)) or ("mi_ftest_blend",)
            ),
            "prefilter_nondefault_budget_fraction": float(
                getattr(self.config, "prefilter_nondefault_budget_fraction", 0.10) or 0.10
            ),
            "prefilter_bh_ttest_enabled": bool(getattr(self.config, "prefilter_bh_ttest_enabled", False)),
            "prefilter_bh_ttest_alpha": float(
                getattr(self.config, "prefilter_bh_ttest_alpha", 0.05) or 0.05
            ),
            "prefilter_wsnr_enabled": bool(getattr(self.config, "prefilter_wsnr_enabled", False)),
            "prefilter_data_domain": str(getattr(self.config, "prefilter_data_domain", "auto") or "auto"),
            "prefilter_rnaseq_transform_enabled": bool(
                getattr(self.config, "prefilter_rnaseq_transform_enabled", True)
            ),
            "prefilter_rnaseq_transform_force": bool(
                getattr(self.config, "prefilter_rnaseq_transform_force", False)
            ),
            "prefilter_rnaseq_nb_lrt_enabled": bool(
                getattr(self.config, "prefilter_rnaseq_nb_lrt_enabled", False)
            ),
            "prefilter_rnaseq_nb_lrt_alpha": float(
                getattr(self.config, "prefilter_rnaseq_nb_lrt_alpha", 0.10) or 0.10
            ),
            "batch_correction": str(getattr(self.config, "batch_correction", "none") or "none"),
            "batch_correction_combat_prior_strength": float(
                getattr(self.config, "batch_correction_combat_prior_strength", 8.0) or 8.0
            ),
            "batch_correction_cdf_n_quantiles": int(
                getattr(self.config, "batch_correction_cdf_n_quantiles", 33) or 33
            ),
            "batch_correction_cdf_clip_low": float(
                getattr(self.config, "batch_correction_cdf_clip_low", 0.01) or 0.01
            ),
            "batch_correction_cdf_clip_high": float(
                getattr(self.config, "batch_correction_cdf_clip_high", 0.99) or 0.99
            ),
            "screening_enabled": bool(getattr(self.config, "screening_enabled", False)),
            "screening_method": str(getattr(self.config, "screening_method", "none") or "none"),
            **({"screening_ebh_alpha": self.config.screening_ebh_alpha}
               if getattr(self.config, "screening_ebh_alpha", None) is not None else {}),
            "screening_evalue_alpha": float(getattr(self.config, "screening_evalue_alpha", 0.20) or 0.20),
            "screening_evalue_min_features": int(
                getattr(self.config, "screening_evalue_min_features", 20) or 20
            ),
            "screening_pool_cap": int(getattr(self.config, "screening_pool_cap", 2000) or 2000),
            "screening_stir_n_neighbors": int(getattr(self.config, "screening_stir_n_neighbors", 10) or 10),
            "screening_stir_n_iter": int(getattr(self.config, "screening_stir_n_iter", 50) or 50),
            "screening_stir_keep_fraction": float(
                getattr(self.config, "screening_stir_keep_fraction", 0.5) or 0.5
            ),
            "screening_stir_min_features": int(getattr(self.config, "screening_stir_min_features", 20) or 20),
            "folding_method": str(getattr(self.config, "folding_method", "pls_da") or "pls_da"),
            "folding_n_components": int(getattr(self.config, "folding_n_components", 512) or 512),
            "folding_rff_gamma": (
                None
                if getattr(self.config, "folding_rff_gamma", None) is None
                else float(getattr(self.config, "folding_rff_gamma"))
            ),
            "folding_pls_components": int(getattr(self.config, "folding_pls_components", 32) or 32),
            "folding_pls_scale": bool(getattr(self.config, "folding_pls_scale", True)),
            "folding_pls_min_classes": int(getattr(self.config, "folding_pls_min_classes", 5) or 5),
            "folding_pls_min_n_per_class": int(
                getattr(self.config, "folding_pls_min_n_per_class", 3) or 3
            ),
            "folding_pls_max_imbalance_ratio": float(
                getattr(self.config, "folding_pls_max_imbalance_ratio", 6.0) or 6.0
            ),
            "folding_prefilter_k": getattr(self.config, "folding_prefilter_k", None),
            "enable_face_domain_projection": bool(
                getattr(self.config, "enable_face_domain_projection", False)
            ),
            "use_balanced_fs_subsample": self.config.use_balanced_fs_subsample,
            "fs_min_per_class": self.config.fs_min_per_class,
            "fs_method_timeout_seconds": float(getattr(self.config, "fs_method_timeout_seconds", 0.0) or 0.0),
            "fs_method_max_rss_mb": float(
                getattr(self.config, "fs_method_max_rss_mb", 0.0) or 0.0
            ),
            "fs_linear_svm_max_iter": int(getattr(self.config, "fs_linear_svm_max_iter", 10000) or 10000),
            "fs_runtime_racing_enabled": bool(getattr(self.config, "fs_runtime_racing_enabled", False)),
            "fs_runtime_racing_proxy_splits": int(getattr(self.config, "fs_runtime_racing_proxy_splits", 1) or 1),
            "fs_runtime_racing_keep_fraction": float(
                getattr(self.config, "fs_runtime_racing_keep_fraction", 0.60) or 0.60
            ),
            "fs_runtime_racing_min_candidates": int(
                getattr(self.config, "fs_runtime_racing_min_candidates", 4) or 4
            ),
            "fs_runtime_racing_runtime_weight": float(
                getattr(self.config, "fs_runtime_racing_runtime_weight", 0.15) or 0.15
            ),
            "fs_runtime_racing_mode": str(
                getattr(self.config, "fs_runtime_racing_mode", "single_stage") or "single_stage"
            ),
            "fs_runtime_racing_stages": int(getattr(self.config, "fs_runtime_racing_stages", 2) or 2),
            "fs_runtime_racing_confidence_bound": str(
                getattr(self.config, "fs_runtime_racing_confidence_bound", "none") or "none"
            ),
            "fs_runtime_racing_delta": float(getattr(self.config, "fs_runtime_racing_delta", 0.10) or 0.10),
            "enabled_methods": list(self.config.enabled_methods),
            "tier_lockout_enabled": bool(getattr(self.config, "tier_lockout_enabled", False)),
            "tier_classifier_mode": str(
                getattr(self.config, "tier_classifier_mode", "heuristic") or "heuristic"
            ),
            "tier_classifier_model_path": str(
                getattr(self.config, "tier_classifier_model_path", "") or ""
            ),
            "tier_lockout_tier": str(getattr(self.config, "tier_lockout_tier", "easy") or "easy"),
            "tier_lockout_difficulty_source": str(
                getattr(self.config, "tier_lockout_difficulty_source", "historical") or "historical"
            ),
            "tier_lockout_fallback_methods": list(
                getattr(self.config, "tier_lockout_fallback_methods", tuple()) or tuple()
            ),
            "tier_routing_enabled": bool(getattr(self.config, "tier_routing_enabled", False)),
            "tier_routing_difficulty_classifier": str(
                getattr(self.config, "tier_routing_difficulty_classifier", "meta_features") or "meta_features"
            ),
            "tier_routing_table": {
                str(k): list(v) if isinstance(v, (list, tuple, set)) else [str(v)]
                for k, v in (getattr(self.config, "tier_routing_table", {}) or {}).items()
            },
            "regime_gating_enabled": bool(getattr(self.config, "regime_gating_enabled", False)),
            "regime_gating_difficulty_source": str(
                getattr(self.config, "regime_gating_difficulty_source", "historical") or "historical"
            ),
            "regime_gating_target_tier": str(
                getattr(self.config, "regime_gating_target_tier", "very_hard") or "very_hard"
            ),
            "regime_gating_min_samples_per_class": float(
                getattr(self.config, "regime_gating_min_samples_per_class", 7.0) or 7.0
            ),
            "regime_gating_use_expanded_features": bool(
                getattr(self.config, "regime_gating_use_expanded_features", False)
            ),
            "regime_gating_min_fisher_f1": float(
                getattr(self.config, "regime_gating_min_fisher_f1", 0.10) or 0.10
            ),
            "regime_gating_max_n1_borderline": float(
                getattr(self.config, "regime_gating_max_n1_borderline", 0.40) or 0.40
            ),
            "regime_gating_low_p_over_n_threshold": float(
                getattr(self.config, "regime_gating_low_p_over_n_threshold", 0.0) or 0.0
            ),
            "regime_gating_simple_methods": list(
                getattr(self.config, "regime_gating_simple_methods", tuple()) or tuple()
            ),
            "regime_gating_very_hard_portfolio_max_methods": int(
                getattr(self.config, "regime_gating_very_hard_portfolio_max_methods", 4) or 4
            ),
            "regime_gating_very_hard_copula_derandomize_runs": int(
                getattr(self.config, "regime_gating_very_hard_copula_derandomize_runs", 5) or 5
            ),
            "regime_gating_low_p_over_n_mode": str(
                getattr(self.config, "regime_gating_low_p_over_n_mode", "fast_univariate_filter")
                or "fast_univariate_filter"
            ),
            "fs_portfolio_size": int(getattr(self.config, "fs_portfolio_size", 5)),
            "fs_portfolio_size_guard": str(getattr(self.config, "fs_portfolio_size_guard", "none") or "none"),
            "fs_adaptive_portfolio_sizing_enabled": bool(
                getattr(self.config, "fs_adaptive_portfolio_sizing_enabled", False)
            ),
            "fs_adaptive_size_min": (
                None
                if getattr(self.config, "fs_adaptive_size_min", None) is None
                else int(getattr(self.config, "fs_adaptive_size_min"))
            ),
            "fs_adaptive_size_max": (
                None
                if getattr(self.config, "fs_adaptive_size_max", None) is None
                else int(getattr(self.config, "fs_adaptive_size_max"))
            ),
            "fs_adaptive_sizing_variance_penalty": bool(
                getattr(self.config, "fs_adaptive_sizing_variance_penalty", False)
            ),
            "fs_adaptive_sizing_variance_penalty_strength": float(
                getattr(self.config, "fs_adaptive_sizing_variance_penalty_strength", 0.5) or 0.5
            ),
            "fs_mnpo_paradigm_aware_prior_enabled": bool(
                getattr(self.config, "fs_mnpo_paradigm_aware_prior_enabled", False)
            ),
            "fs_mnpo_interaction_floor": float(
                getattr(self.config, "fs_mnpo_interaction_floor", 0.12) or 0.12
            ),
            "fs_rashomon_enabled": bool(getattr(self.config, "fs_rashomon_enabled", False)),
            "fs_rashomon_max_models": int(getattr(self.config, "fs_rashomon_max_models", 12) or 12),
            "fs_rashomon_score_tolerance": float(
                getattr(self.config, "fs_rashomon_score_tolerance", 0.01) or 0.01
            ),
            "eval_models_enabled": bool(getattr(self.config, "eval_models_enabled", False)),
            "eval_models": list(getattr(self.config, "eval_models", ("lr_l2", "linear_svc", "rf_small")) or ()),
            "eval_aggregate": str(getattr(self.config, "eval_aggregate", "mean") or "mean"),
            "eval_cvar_alpha": float(getattr(self.config, "eval_cvar_alpha", 0.33) or 0.33),
            "mnpo_performance_oracle_mode": str(
                getattr(self.config, "mnpo_performance_oracle_mode", "single") or "single"
            ).strip().lower(),
            "fs_mnpo_consensus_exclude_methods": list(getattr(self.config, "fs_mnpo_consensus_exclude_methods", ()) or ()),
            "fs_mnpo_consensus_exclude_protect_top_k": int(
                getattr(self.config, "fs_mnpo_consensus_exclude_protect_top_k", 0) or 0
            ),
            "fs_mnpo_include_legacy_consensus": bool(getattr(self.config, "fs_mnpo_include_legacy_consensus", True)),
            "fs_mnpo_include_majority_consensus": bool(getattr(self.config, "fs_mnpo_include_majority_consensus", True)),
            "fs_inner_cv_splits": int(getattr(self.config, "fs_inner_cv_splits", 3) or 3),
            "fs_inner_cv_repeats": int(getattr(self.config, "fs_inner_cv_repeats", 1) or 1),
            "use_tritrust": self.config.use_tritrust,
            "use_stability_oracle": self.config.use_stability_oracle,
            "fs_oracle_enable_stability": bool(
                getattr(self.config, "fs_oracle_enable_stability", self.config.use_stability_oracle)
            ),
            "use_complexity_oracle": self.config.use_complexity_oracle,
            "use_robust_oracle": self.config.use_robust_oracle,
            "use_diversity_oracle": self.config.use_diversity_oracle,
            "fs_use_cvar_oracle": bool(getattr(self.config, "fs_use_cvar_oracle", False)),
            "fs_cvar_alpha": float(getattr(self.config, "fs_cvar_alpha", 0.33) or 0.33),
            "fs_oracle_weighting_mode": str(
                getattr(self.config, "fs_oracle_weighting_mode", "tritrust") or "tritrust"
            ),
            "fs_shapley_n_coalitions_max": int(
                getattr(self.config, "fs_shapley_n_coalitions_max", 4096) or 4096
            ),
            "fs_shapley_bayesian_shrinkage": bool(
                getattr(self.config, "fs_shapley_bayesian_shrinkage", False)
            ),
            "fs_shapley_bayesian_prior_strength": float(
                getattr(self.config, "fs_shapley_bayesian_prior_strength", 8.0) or 8.0
            ),
            "fs_use_interaction_oracle": bool(
                getattr(self.config, "fs_use_interaction_oracle", False)
            ),
            "fs_interaction_oracle_min_n_train": int(
                getattr(self.config, "fs_interaction_oracle_min_n_train", 150) or 150
            ),
            "fs_interaction_oracle_pool_size_cap": int(
                getattr(self.config, "fs_interaction_oracle_pool_size_cap", 64) or 64
            ),
            "fs_interaction_oracle_pair_cap": int(
                getattr(self.config, "fs_interaction_oracle_pair_cap", 20000) or 20000
            ),
            "fs_use_ubayfs_oracle": bool(getattr(self.config, "fs_use_ubayfs_oracle", False)),
            "fs_ubayfs_n_bootstrap": int(
                getattr(self.config, "fs_ubayfs_n_bootstrap", 32) or 32
            ),
            "fs_ubayfs_min_n": int(getattr(self.config, "fs_ubayfs_min_n", 100) or 100),
            "fs_ubayfs_prior_weight": float(
                getattr(self.config, "fs_ubayfs_prior_weight", 0.0) or 0.0
            ),
            "fs_use_conformal_uq": bool(getattr(self.config, "fs_use_conformal_uq", False)),
            "fs_conformal_uq_alpha": float(
                getattr(self.config, "fs_conformal_uq_alpha", 0.10) or 0.10
            ),
            "fs_conformal_uq_min_folds": int(
                getattr(self.config, "fs_conformal_uq_min_folds", 5) or 5
            ),
            "fs_fold_preference_mode": str(
                getattr(self.config, "fs_fold_preference_mode", "vote") or "vote"
            ),
            "fs_use_conformal_efficiency": bool(
                getattr(self.config, "fs_use_conformal_efficiency", False)
            ),
            "fs_conformal_efficiency_method": str(
                getattr(self.config, "fs_conformal_efficiency_method", "split") or "split"
            ),
            "fs_oracle_weight_js_shrinkage": bool(
                getattr(self.config, "fs_oracle_weight_js_shrinkage", False)
            ),
            "fs_oracle_complexity_conditioning": bool(
                getattr(self.config, "fs_oracle_complexity_conditioning", False)
            ),
            "fs_payoff_shrinkage_kappa": float(
                getattr(self.config, "fs_payoff_shrinkage_kappa", 0.0) or 0.0
            ),
            "use_tail_risk_oracle": False,
            "tail_risk_alpha": float(getattr(self.config, "tail_risk_alpha", 0.33) or 0.33),
            "use_regret_oracle": False,
            "use_qre_smoothing": bool(getattr(self.config, "use_qre_smoothing", False)),
            "qre_temperature_gamma": float(getattr(self.config, "qre_temperature_gamma", 1.0) or 1.0),
            "use_oracle_redundancy_penalty": bool(getattr(self.config, "use_oracle_redundancy_penalty", False)),
            "compute_tremble_sensitivity": bool(getattr(self.config, "compute_tremble_sensitivity", False)),
            "fs_diversity_oracle_mode": self.config.fs_diversity_oracle_mode,
            "fs_oracle_fit_mode": self.config.fs_oracle_fit_mode,
            "fs_grouped_lasso_policy": self.config.fs_grouped_lasso_policy,
            **({"fs_cap_ranking": self.config.fs_cap_ranking} if self.config.fs_cap_ranking != "importance" else {}),
            "fs_skip_infeasible_grouped_copula": self.config.fs_skip_infeasible_grouped_copula,
            **{"fs_" + key: value for key, value in grouped_options(self.config).items()},
            "fs_diversity_redundancy_weight": self.config.fs_diversity_redundancy_weight,
            "fs_diversity_complementarity_weight": self.config.fs_diversity_complementarity_weight,
            "fs_performance_balanced_weight": self.config.fs_performance_balanced_weight,
            "fs_performance_macro_f1_weight": self.config.fs_performance_macro_f1_weight,
            "fs_performance_use_adaptive_imbalance": self.config.fs_performance_use_adaptive_imbalance,
            "fs_performance_imbalance_ratio_trigger": self.config.fs_performance_imbalance_ratio_trigger,
            "fs_performance_min_classes_for_adaptive": self.config.fs_performance_min_classes_for_adaptive,
            "fs_rank_aggregation_mode": self.config.fs_rank_aggregation_mode,
            "fs_wrapper_refine_enabled": self.config.fs_wrapper_refine_enabled,
            "fs_wrapper_refine_top_k": self.config.fs_wrapper_refine_top_k,
            "fs_wrapper_refine_max_add": self.config.fs_wrapper_refine_max_add,
            "fs_wrapper_refine_min_gain": self.config.fs_wrapper_refine_min_gain,
            "fs_ova_negative_ratio": self.config.fs_ova_negative_ratio,
            "fs_ova_min_classes": self.config.fs_ova_min_classes,
            "fs_ova_min_pos_samples": self.config.fs_ova_min_pos_samples,
            "fs_ova_class_weight_mode": self.config.fs_ova_class_weight_mode,
            "fs_ova_aggregation_mode": self.config.fs_ova_aggregation_mode,
            "fs_ova_aggregation_p": self.config.fs_ova_aggregation_p,
            "fs_ova_linear_backend": self.config.fs_ova_linear_backend,
            "fs_ova_enable_calibration": bool(getattr(self.config, "fs_ova_enable_calibration", False)),
            "fs_ova_calibration_cv": int(getattr(self.config, "fs_ova_calibration_cv", 3) or 3),
            "fs_ecoc_min_classes": self.config.fs_ecoc_min_classes,
            "fs_ecoc_max_ovo_pairs": self.config.fs_ecoc_max_ovo_pairs,
            "fs_ecoc_random_code_bits": self.config.fs_ecoc_random_code_bits,
            "fs_ecoc_class_complexity_weight": self.config.fs_ecoc_class_complexity_weight,
            "fs_ecoc_include_ova_tasks": self.config.fs_ecoc_include_ova_tasks,
            "fs_ecoc_negative_ratio": self.config.fs_ecoc_negative_ratio,
            "fs_joint_multiclass_min_classes": self.config.fs_joint_multiclass_min_classes,
            "fs_joint_multiclass_max_features": self.config.fs_joint_multiclass_max_features,
            "fs_joint_multiclass_path_grid_size": self.config.fs_joint_multiclass_path_grid_size,
            "fs_joint_multiclass_min_c": self.config.fs_joint_multiclass_min_c,
            "fs_joint_multiclass_max_c": self.config.fs_joint_multiclass_max_c,
            "fs_joint_multiclass_l1_ratio": self.config.fs_joint_multiclass_l1_ratio,
            "fs_joint_multiclass_univariate_blend": self.config.fs_joint_multiclass_univariate_blend,
            "fs_dove_min_classes": int(getattr(self.config, "fs_dove_min_classes", 3) or 3),
            "fs_dove_max_pairs_per_class": int(getattr(self.config, "fs_dove_max_pairs_per_class", 4) or 4),
            "fs_dove_path_grid_size": int(getattr(self.config, "fs_dove_path_grid_size", 5) or 5),
            "fs_dove_specificity_weight": float(getattr(self.config, "fs_dove_specificity_weight", 0.35) or 0.35),
            "fs_dove_minority_boost": float(getattr(self.config, "fs_dove_minority_boost", 0.50) or 0.50),
            "fs_sparse_multinomial_min_classes": int(
                getattr(self.config, "fs_sparse_multinomial_min_classes", 3) or 3
            ),
            "fs_sparse_multinomial_max_features": int(
                getattr(self.config, "fs_sparse_multinomial_max_features", 320) or 320
            ),
            "fs_sparse_multinomial_path_grid_size": int(
                getattr(self.config, "fs_sparse_multinomial_path_grid_size", 6) or 6
            ),
            "fs_sparse_multinomial_min_c": float(getattr(self.config, "fs_sparse_multinomial_min_c", 0.05) or 0.05),
            "fs_sparse_multinomial_max_c": float(getattr(self.config, "fs_sparse_multinomial_max_c", 1.6) or 1.6),
            "fs_sparse_multinomial_backend": str(getattr(self.config, "fs_sparse_multinomial_backend", "mixed") or "mixed"),
            "fs_sparse_multinomial_l1_ratio": float(
                getattr(self.config, "fs_sparse_multinomial_l1_ratio", 0.70) or 0.70
            ),
            "fs_sparse_multinomial_univariate_blend": float(
                getattr(self.config, "fs_sparse_multinomial_univariate_blend", 0.20) or 0.20
            ),
            "fs_sparse_multinomial_max_iter": int(
                getattr(self.config, "fs_sparse_multinomial_max_iter", 5000) or 5000
            ),
            "fs_sparse_multinomial_screening_mode": self._screening_mode(
                getattr(self.config, "fs_sparse_multinomial_screening_mode", "none"),
                warn_deprecated=False,
            ),
            "fs_sparse_multinomial_screening_keep_fraction": float(
                getattr(self.config, "fs_sparse_multinomial_screening_keep_fraction", 1.0) or 1.0
            ),
            "fs_sparse_multinomial_screening_min_features": int(
                getattr(self.config, "fs_sparse_multinomial_screening_min_features", 64) or 64
            ),
            "fs_sparse_multinomial_screening_fallback_on_failure": bool(
                getattr(self.config, "fs_sparse_multinomial_screening_fallback_on_failure", True)
            ),
            "fs_nsc_shrinkage_grid_size": int(
                getattr(self.config, "fs_nsc_shrinkage_grid_size", 6) or 6
            ),
            "fs_nsc_min_classes": int(
                getattr(self.config, "fs_nsc_min_classes", 3) or 3
            ),
            "fs_nsc_thresholding_mode": str(
                getattr(self.config, "fs_nsc_thresholding_mode", "soft") or "soft"
            ),
            "fs_nsc_order_quantile": float(
                getattr(self.config, "fs_nsc_order_quantile", 0.75) or 0.75
            ),
            "fs_nsc_deep_shrinkage_search": bool(
                getattr(self.config, "fs_nsc_deep_shrinkage_search", False)
            ),
            "fs_class_pareto_min_classes": int(
                getattr(self.config, "fs_class_pareto_min_classes", 3) or 3
            ),
            "fs_class_pareto_top_per_class": int(
                getattr(self.config, "fs_class_pareto_top_per_class", 64) or 64
            ),
            "fs_class_pareto_global_fraction": float(
                getattr(self.config, "fs_class_pareto_global_fraction", 0.40) or 0.40
            ),
            "fs_class_pareto_minority_boost": float(
                getattr(self.config, "fs_class_pareto_minority_boost", 0.50) or 0.50
            ),
            "fs_class_pareto_kw_weight": float(
                getattr(self.config, "fs_class_pareto_kw_weight", 0.25) or 0.25
            ),
            "fs_sdr_min_classes": int(
                getattr(self.config, "fs_sdr_min_classes", 3) or 3
            ),
            "fs_sdr_prefilter_max_features": int(
                getattr(self.config, "fs_sdr_prefilter_max_features", 512) or 512
            ),
            "fs_sdr_n_components": int(
                getattr(self.config, "fs_sdr_n_components", 3) or 3
            ),
            "fs_sdr_covariance_ridge": float(
                getattr(self.config, "fs_sdr_covariance_ridge", 1e-3) or 1e-3
            ),
            "fs_per_class_quota_enabled": bool(getattr(self.config, "fs_per_class_quota_enabled", False)),
            "fs_per_class_quota_min_per_class": int(
                getattr(self.config, "fs_per_class_quota_min_per_class", 1) or 1
            ),
            "fs_per_class_quota_max_fraction": float(
                getattr(self.config, "fs_per_class_quota_max_fraction", 0.60) or 0.60
            ),
            "fs_hsic_lasso_alpha": float(
                getattr(self.config, "fs_hsic_lasso_alpha", 0.01) or 0.01
            ),
            "fs_hsic_lasso_prefilter_max_features": int(
                getattr(self.config, "fs_hsic_lasso_prefilter_max_features", 128) or 128
            ),
            "fs_hsic_lasso_feature_sigma": float(
                getattr(self.config, "fs_hsic_lasso_feature_sigma", 0.0) or 0.0
            ),
            "fs_hsic_lasso_target_sigma": float(
                getattr(self.config, "fs_hsic_lasso_target_sigma", 0.0) or 0.0
            ),
            "fs_hsic_lasso_relevance_blend": float(
                getattr(self.config, "fs_hsic_lasso_relevance_blend", 0.20) or 0.20
            ),
            "fs_hsic_lasso_max_iter": int(
                getattr(self.config, "fs_hsic_lasso_max_iter", 4000) or 4000
            ),
            "fs_hsic_lasso_preallocate_design": getattr(self.config, "fs_hsic_lasso_preallocate_design", False),
            "fs_mrmr_mi_redundancy_enabled": bool(
                getattr(self.config, "fs_mrmr_mi_redundancy_enabled", False)
            ),
            "fs_mrmr_mi_n_bins": int(getattr(self.config, "fs_mrmr_mi_n_bins", 8) or 8),
            "fs_mrmr_max_unique_pair_evaluations": int(
                getattr(self.config, "fs_mrmr_max_unique_pair_evaluations", 0) or 0
            ),
            "fs_mrmr_max_runtime_seconds": float(
                getattr(self.config, "fs_mrmr_max_runtime_seconds", 0.0) or 0.0
            ),
            "fs_mrmr_budget_fallback_mode": str(
                getattr(self.config, "fs_mrmr_budget_fallback_mode", "empty")
                or "empty"
            ),
            "fs_cmim_min_samples": int(getattr(self.config, "fs_cmim_min_samples", 60) or 60),
            "fs_cmim_n_bins": int(getattr(self.config, "fs_cmim_n_bins", 8) or 8),
            "fs_fcbf_n_bins": int(getattr(self.config, "fs_fcbf_n_bins", 8) or 8),
            "fs_ipss_path_grid_size": self.config.fs_ipss_path_grid_size,
            "fs_ipss_min_c": self.config.fs_ipss_min_c,
            "fs_ipss_max_c": self.config.fs_ipss_max_c,
            "fs_ipss_target_fdr": self.config.fs_ipss_target_fdr,
            "fs_ipss_null_shuffle_rounds": self.config.fs_ipss_null_shuffle_rounds,
            "fs_ipss_use_eats_threshold": self.config.fs_ipss_use_eats_threshold,
            "fs_ipss_eats_exclusion_quantile": self.config.fs_ipss_eats_exclusion_quantile,
            "fs_ipss_eats_min_threshold": self.config.fs_ipss_eats_min_threshold,
            "fs_ipss_importance_model": self.config.fs_ipss_importance_model,
            "fs_ipss_gate_min_classes": int(getattr(self.config, "fs_ipss_gate_min_classes", 0) or 0),
            "fs_ipss_gate_min_p_over_n": float(getattr(self.config, "fs_ipss_gate_min_p_over_n", 0.0) or 0.0),
            "fs_cluster_stability_corr_threshold": self.config.fs_cluster_stability_corr_threshold,
            "fs_cluster_stability_max_per_cluster": self.config.fs_cluster_stability_max_per_cluster,
            "fs_cluster_stability_min_cluster_freq": self.config.fs_cluster_stability_min_cluster_freq,
            "fs_stability_threshold_method": str(
                getattr(self.config, "fs_stability_threshold_method", "fixed") or "fixed"
            ),
            "fs_stability_target_pfer": float(
                getattr(self.config, "fs_stability_target_pfer", 1.0) or 1.0
            ),
            "fs_stability_use_loss_guided_validation": self.config.fs_stability_use_loss_guided_validation,
            "fs_stability_validation_fraction": self.config.fs_stability_validation_fraction,
            "fs_stability_validation_quantile": self.config.fs_stability_validation_quantile,
            "fs_stability_validation_min_samples": self.config.fs_stability_validation_min_samples,
            "fs_copula_knockoff_draws": self.config.fs_copula_knockoff_draws,
            "fs_copula_vine_num_threads": self.config.fs_copula_vine_num_threads,
            "fs_copula_alpha_kn": self.config.fs_copula_alpha_kn,
            "fs_copula_alpha_ebh": self.config.fs_copula_alpha_ebh,
            "fs_copula_truncation_level": self.config.fs_copula_truncation_level,
            "fs_copula_generator": str(getattr(self.config, "fs_copula_generator", "copula") or "copula"),
            "fs_copula_deepdrk_latent_fraction": float(
                getattr(self.config, "fs_copula_deepdrk_latent_fraction", 0.35) or 0.35
            ),
            "fs_copula_deepdrk_noise_scale": float(
                getattr(self.config, "fs_copula_deepdrk_noise_scale", 1.0) or 1.0
            ),
            "fs_copula_derandomize_runs": int(
                getattr(self.config, "fs_copula_derandomize_runs", 1) or 1
            ),
            "fs_copula_stabilizer_runs": self.config.fs_copula_stabilizer_runs,
            "fs_copula_stabilizer_use_ebh": self.config.fs_copula_stabilizer_use_ebh,
            "fs_copula_stabilizer_seed_stride": self.config.fs_copula_stabilizer_seed_stride,
            "fs_copula_reuse_fitted_vine": getattr(self.config, "fs_copula_reuse_fitted_vine", False),
            "fs_importance_uq_enabled": bool(getattr(self.config, "fs_importance_uq_enabled", False)),
            "fs_importance_uq_min_cv_folds": int(getattr(self.config, "fs_importance_uq_min_cv_folds", 3) or 3),
            "fs_pathway_group_sparse_lasso_n_groups": int(
                getattr(self.config, "fs_pathway_group_sparse_lasso_n_groups", 50) or 50
            ),
            "fs_pathway_group_sparse_lasso_max_group_size": int(
                getattr(self.config, "fs_pathway_group_sparse_lasso_max_group_size", 50) or 50
            ),
            "fs_decorrelated_stability_eps": self.config.fs_decorrelated_stability_eps,
            "fs_iterative_pruning_pool_factor": self.config.fs_iterative_pruning_pool_factor,
            "fs_iterative_pruning_max_rounds": self.config.fs_iterative_pruning_max_rounds,
            "fs_iterative_pruning_min_improvement": self.config.fs_iterative_pruning_min_improvement,
            "fs_iterative_pruning_max_cumulative_loss": float(
                getattr(self.config, "fs_iterative_pruning_max_cumulative_loss", 0.02) or 0.02
            ),
            "fs_iterative_pruning_redundancy_weight": self.config.fs_iterative_pruning_redundancy_weight,
            "fs_iterative_pruning_bounded_prefilter_cap": self.config.fs_iterative_pruning_bounded_prefilter_cap,
            "fs_iterative_pruning_bounded_candidate_fraction": self.config.fs_iterative_pruning_bounded_candidate_fraction,
            "fs_iterative_pruning_bounded_min_candidates": self.config.fs_iterative_pruning_bounded_min_candidates,
            "fs_iterative_pruning_bounded_max_evaluations": self.config.fs_iterative_pruning_bounded_max_evaluations,
            "fs_iterative_pruning_bounded_max_runtime_seconds": self.config.fs_iterative_pruning_bounded_max_runtime_seconds,
            "fs_iterative_pruning_bounded_enable_class_gating": self.config.fs_iterative_pruning_bounded_enable_class_gating,
            "fs_iterative_pruning_bounded_multiclass_scale": self.config.fs_iterative_pruning_bounded_multiclass_scale,
            "fs_iterative_pruning_bounded_imbalance_trigger": self.config.fs_iterative_pruning_bounded_imbalance_trigger,
            "fs_iterative_pruning_bounded_imbalance_scale": self.config.fs_iterative_pruning_bounded_imbalance_scale,
            "fs_iterative_pruning_bounded_use_cpss_overlay": bool(
                getattr(self.config, "fs_iterative_pruning_bounded_use_cpss_overlay", False)
            ),
            "fs_iterative_pruning_bounded_cpss_pairs": int(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_pairs", 4) or 4
            ),
            "fs_iterative_pruning_bounded_cpss_stability_threshold": float(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_stability_threshold", 0.60) or 0.60
            ),
            "fs_iterative_pruning_bounded_cpss_min_stable_features": int(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_min_stable_features", 2) or 2
            ),
            "fs_iterative_pruning_bounded_cpss_min_jaccard": float(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_min_jaccard", 0.35) or 0.35
            ),
            "fs_iterative_pruning_bounded_cpss_max_score_drop": float(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_max_score_drop", 0.005) or 0.005
            ),
            "fs_iterative_pruning_class_pareto_prefilter_enabled": bool(
                getattr(self.config, "fs_iterative_pruning_class_pareto_prefilter_enabled", False)
            ),
            "fs_iterative_pruning_class_pareto_min_classes": int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_min_classes", 3) or 3
            ),
            "fs_iterative_pruning_class_pareto_top_per_class": int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_top_per_class", 64) or 64
            ),
            "fs_iterative_pruning_class_pareto_global_fraction": float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_global_fraction", 0.40) or 0.40
            ),
            "fs_iterative_pruning_class_pareto_minority_boost": float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_minority_boost", 0.50) or 0.50
            ),
            "fs_iterative_pruning_class_pareto_stability_gate_enabled": bool(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_gate_enabled", False)
            ),
            "fs_iterative_pruning_class_pareto_stability_subsamples": int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_subsamples", 6) or 6
            ),
            "fs_iterative_pruning_class_pareto_stability_fraction": float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_fraction", 0.70) or 0.70
            ),
            "fs_iterative_pruning_class_pareto_stability_threshold": float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_threshold", 0.55) or 0.55
            ),
            "fs_iterative_pruning_class_pareto_stability_min_overlap": float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_min_overlap", 0.50) or 0.50
            ),
            "fs_iterative_pruning_class_pareto_stability_min_stable_features": int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_min_stable_features", 4) or 4
            ),
            "fs_iterative_pruning_class_pareto_stability_fallback_on_failure": bool(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_fallback_on_failure", True)
            ),
            "fs_decorrelated_stability_min_max_abs_corr": float(
                getattr(self.config, "fs_decorrelated_stability_min_max_abs_corr", 0.0) or 0.0
            ),
            "classification_backend": self._classification_cfg().backend,
            "classification_selection_mode": str(self._classification_cfg().selection_mode),
            "flaml_time_budget": int(self._classification_cfg().flaml_time_budget),
            "optuna_time_budget": int(self._classification_cfg().optuna_time_budget),
            "optuna_n_trials": int(self._classification_cfg().optuna_n_trials),
            "flaml_estimator_list": list(self._classification_cfg().flaml_estimator_list),
            "flaml_metric": str(self._classification_cfg().flaml_metric),
            "model_candidates": list(self._classification_cfg().model_candidates),
            "exclude_model_candidates": list(
                getattr(self._classification_cfg(), "exclude_model_candidates", tuple()) or tuple()
            ),
            "classifier_regime_candidate_exclusions": list(
                getattr(self._classification_cfg(), "regime_candidate_exclusions", tuple()) or tuple()
            ),
            "classifier_oracle_complexity_prior_overrides": list(
                getattr(self._classification_cfg(), "oracle_complexity_prior_overrides", tuple()) or tuple()
            ),
            "include_elastic_net_model": bool(self._classification_cfg().include_elastic_net_model),
            "include_rf_model": bool(self._classification_cfg().include_rf_model),
            "include_knn_model": bool(self._classification_cfg().include_knn_model),
            "include_svm_linear_model": bool(self._classification_cfg().include_svm_linear_model),
            "include_dlda_model": bool(self._classification_cfg().include_dlda_model),
            "include_nsc_model": bool(self._classification_cfg().include_nsc_model),
            "include_pls_da_model": bool(self._classification_cfg().include_pls_da_model),
            "include_gpc_model": bool(self._classification_cfg().include_gpc_model),
            "include_nb_model": bool(self._classification_cfg().include_nb_model),
            "include_vote_ensemble_model": bool(self._classification_cfg().include_vote_ensemble_model),
            "include_rp_ensemble_model": bool(
                getattr(self._classification_cfg(), "include_rp_ensemble_model", False)
            ),
            "include_xgb_model": bool(self._classification_cfg().include_xgb_model),
            "include_lgbm_model": bool(self._classification_cfg().include_lgbm_model),
            "include_extra_tree_model": bool(self._classification_cfg().include_extra_tree_model),
            "include_catboost_model": bool(self._classification_cfg().include_catboost_model),
            "include_tabpfn_model": bool(self._classification_cfg().include_tabpfn_model),
            "native_categorical_stage2_enabled": bool(
                getattr(
                    self._classification_cfg(),
                    "native_categorical_stage2_enabled",
                    False,
                )
            ),
            "native_categorical_stage2_estimator": str(
                getattr(
                    self._classification_cfg(),
                    "native_categorical_stage2_estimator",
                    "",
                )
                or ""
            ),
            "model_cv_lr_max_iter": int(self._classification_cfg().lr_max_iter),
            "model_cv_scoring": self._classification_cfg().stage2_scoring,
            "model_cv_requested_representation_scope": self._classification_cfg().stage2_representation_scope,
            "model_cv_allocation": self._classification_cfg().stage2_allocation,
            "model_cv_selection_rule": self._classification_cfg().stage2_selection_rule,
            "model_cv_paired_margin": float(self._classification_cfg().stage2_paired_margin),
            "model_cv_use_hybrid_score": bool(self._classification_cfg().use_hybrid_score),
            "model_cv_balanced_weight": float(self._classification_cfg().hybrid_balanced_weight),
            "model_cv_macro_f1_weight": float(self._classification_cfg().hybrid_macro_f1_weight),
            "model_cv_runtime_containment_enabled": bool(self._classification_cfg().runtime_containment_enabled),
            "model_cv_runtime_max_candidates": int(self._classification_cfg().runtime_max_candidates),
            "model_cv_runtime_high_p_over_n_threshold": float(self._classification_cfg().runtime_high_p_over_n_threshold),
            "model_cv_runtime_high_class_threshold": int(self._classification_cfg().runtime_high_class_threshold),
            "model_cv_runtime_min_class_count_threshold": int(
                self._classification_cfg().runtime_min_class_count_threshold
            ),
            "model_cv_enable_svc_probability": bool(
                getattr(self._classification_cfg(), "enable_svc_probability", False)
            ),
            "classification_min_n_for_automl": int(self._classification_cfg().min_n_for_automl),
            "classification_min_n_per_class_for_cv": int(self._classification_cfg().min_n_per_class_for_cv),
            "classification_min_n_per_class_for_automl": int(
                self._classification_cfg().min_n_per_class_for_automl
            ),
            "classification_max_p_over_n_for_automl": int(self._classification_cfg().max_p_over_n_for_automl),
            "classifier_oracle_k": int(self._classification_cfg().oracle_k),
            "classifier_oracle_weighting_mode": str(self._classification_cfg().oracle_weighting_mode),
            "classifier_oracle_include_robustness": bool(
                self._classification_cfg().oracle_include_robustness
            ),
            "classifier_oracle_include_complexity": bool(
                self._classification_cfg().oracle_include_complexity
            ),
            "classifier_oracle_include_calibration": bool(
                self._classification_cfg().oracle_include_calibration
            ),
            "classifier_oracle_enable_worst_class": bool(
                getattr(self._classification_cfg(), "oracle_include_worst_class_recall", True)
            ),
            "classifier_oracle_include_james_stein": bool(
                self._classification_cfg().oracle_include_james_stein
            ),
            "classifier_oracle_complexity_shrinkage": bool(
                getattr(self._classification_cfg(), "oracle_complexity_shrinkage", False)
            ),
            "classifier_oracle_include_cvar": bool(
                self._classification_cfg().oracle_include_cvar
            ),
            "classifier_oracle_cvar_alpha": float(self._classification_cfg().oracle_cvar_alpha),
            "classifier_oracle_use_dynamic_complexity": bool(
                self._classification_cfg().oracle_use_dynamic_complexity
            ),
            "classifier_oracle_portfolio_diversity": bool(
                self._classification_cfg().oracle_portfolio_diversity
            ),
            "classifier_oracle_portfolio_overlap_threshold": float(
                self._classification_cfg().oracle_portfolio_overlap_threshold
            ),
            "classifier_oracle_portfolio_corr_threshold": float(
                self._classification_cfg().oracle_portfolio_corr_threshold
            ),
            "classifier_oracle_enable_hoeffding_racing": bool(
                self._classification_cfg().oracle_enable_hoeffding_racing
            ),
            "classifier_oracle_hoeffding_delta": float(self._classification_cfg().oracle_hoeffding_delta),
            "classifier_oracle_enable_bbc": bool(self._classification_cfg().oracle_enable_bbc),
            "classifier_oracle_bbc_bootstrap_rounds": int(
                self._classification_cfg().oracle_bbc_bootstrap_rounds
            ),
            "classifier_oracle_bbc_ci_level": float(self._classification_cfg().oracle_bbc_ci_level),
            "classifier_oracle_enable_ensemble": bool(self._classification_cfg().oracle_enable_ensemble),
            "classifier_oracle_behavior_profile": str(
                self._classification_cfg().oracle_behavior_profile
            ),
            "classifier_oracle_use_per_family_flaml": bool(
                self._classification_cfg().oracle_use_per_family_flaml
            ),
            "classifier_posthoc_calibration_enabled": bool(
                getattr(self._classification_cfg(), "posthoc_calibration_enabled", False)
            ),
            "classifier_posthoc_calibration_method": str(
                getattr(self._classification_cfg(), "posthoc_calibration_method", "sigmoid")
            ),
            "classifier_posthoc_calibration_fraction": float(
                getattr(self._classification_cfg(), "posthoc_calibration_fraction", 0.20)
            ),
            "classifier_posthoc_calibration_min_calibration": int(
                getattr(self._classification_cfg(), "posthoc_calibration_min_calibration", 20)
            ),
            "classifier_posthoc_calibration_refinement_stopping": bool(
                getattr(self._classification_cfg(), "posthoc_calibration_refinement_stopping", True)
            ),
            "calibration_reporting_enabled": bool(
                getattr(self.config, "calibration_reporting_enabled", False)
            ),
            "stage2_ratio_augmentation_enabled": bool(
                self._classification_cfg().stage2_ratio_augmentation_enabled
            ),
            "stage2_ratio_max_features": int(self._classification_cfg().stage2_ratio_max_features),
            "stage2_ratio_selection_method": str(
                self._classification_cfg().stage2_ratio_selection_method
            ),
            "stage2_ratio_epsilon": float(self._classification_cfg().stage2_ratio_epsilon),
            "classifier_conformal_enabled": bool(self._classification_cfg().conformal_enabled),
            "classifier_conformal_alpha": float(self._classification_cfg().conformal_alpha),
            "classifier_conformal_calibration_fraction": float(
                self._classification_cfg().conformal_calibration_fraction
            ),
            "classifier_conformal_min_calibration": int(
                self._classification_cfg().conformal_min_calibration
            ),
            "classifier_conformal_output_sets": bool(
                self._classification_cfg().conformal_output_sets
            ),
            "classifier_conformal_method": str(
                getattr(self._classification_cfg(), "conformal_method", "split") or "split"
            ).strip().lower(),
            "enable_maqc_pairing": self.config.enable_maqc_pairing,
            "maqc_pairing_method_set_names": list(self.config.maqc_pairing_method_set_names or ()),
            "maqc_pairing_method_sets": [list(methods) for methods in (self.config.maqc_pairing_method_sets or ())],
            "maqc_pairing_min_improvement": self.config.maqc_pairing_min_improvement,
            "maqc_pairing_min_improvement_se_mult": self.config.maqc_pairing_min_improvement_se_mult,
            **(
                {
                    "maqc_pairing_score_mode": str(
                        self.config.maqc_pairing_score_mode
                    ),
                    "maqc_pairing_outer_splits": int(
                        self.config.maqc_pairing_outer_splits
                    ),
                    "maqc_pairing_outer_repeats": int(
                        self.config.maqc_pairing_outer_repeats
                    ),
                    "maqc_pairing_min_train_per_class": int(
                        self.config.maqc_pairing_min_train_per_class
                    ),
                    "maqc_pairing_seed_stride": int(
                        self.config.maqc_pairing_seed_stride
                    ),
                    "maqc_pairing_bbc_bootstrap_rounds": int(
                        self.config.maqc_pairing_bbc_bootstrap_rounds
                    ),
                    "maqc_pairing_bbc_ci_level": float(
                        self.config.maqc_pairing_bbc_ci_level
                    ),
                    "maqc_pairing_max_outer_evaluations": int(
                        self.config.maqc_pairing_max_outer_evaluations
                    ),
                    "maqc_pairing_max_runtime_seconds": float(
                        self.config.maqc_pairing_max_runtime_seconds
                    ),
                }
                if self._nested_pairing_mode() != "raw_cv"
                else {}
            ),
            "dist_config": {
                "family_set": str(getattr(self.config.dist_config, "family_set", "v6") or "v6"),
                "robust_mode": self.config.dist_config.robust_mode,
                "use_adaptive_strategy": self.config.dist_config.use_adaptive_strategy,
                "use_lrt": self.config.dist_config.use_lrt,
                "use_cv": self.config.dist_config.use_cv,
                "compute_budget": self.config.dist_config.compute_budget,
                "use_support_filtering": self.config.dist_config.use_support_filtering,
                "rejection_gate": self.config.dist_config.rejection_gate,
                "rejection_p_threshold": self.config.dist_config.rejection_p_threshold,
                "confidence_margin": self.config.dist_config.confidence_margin,
                "compute_ad": bool(getattr(self.config.dist_config, "compute_ad", False)),
                "ad_bootstrap_samples": int(getattr(self.config.dist_config, "ad_bootstrap_samples", 0) or 0),
                "compute_qq_pp": bool(getattr(self.config.dist_config, "compute_qq_pp", False)),
                "compute_dip": bool(getattr(self.config.dist_config, "compute_dip", False)),
                "dip_hist_bins": int(getattr(self.config.dist_config, "dip_hist_bins", 40) or 40),
                "use_lmoment_prescreen": bool(getattr(self.config.dist_config, "use_lmoment_prescreen", False)),
                "lmoment_prescreen_max_candidates": int(
                    getattr(self.config.dist_config, "lmoment_prescreen_max_candidates", 0) or 0
                ),
                "flex_family_distinct_gate_enabled": bool(
                    getattr(self.config.dist_config, "flex_family_distinct_gate_enabled", False)
                ),
                "flex_family_min_distinct": int(
                    getattr(self.config.dist_config, "flex_family_min_distinct", 15) or 15
                ),
                "flex_family_retention_margin": float(
                    getattr(self.config.dist_config, "flex_family_retention_margin", 0.0) or 0.0
                ),
                "estimator": str(getattr(self.config.dist_config, "estimator", "mle") or "mle"),
                "mps_maxiter": int(getattr(self.config.dist_config, "mps_maxiter", 250) or 250),
                "mps_tol": float(getattr(self.config.dist_config, "mps_tol", 1e-6) or 1e-6),
                "compute_crps": bool(getattr(self.config.dist_config, "compute_crps", False)),
                "crps_mc_samples": int(getattr(self.config.dist_config, "crps_mc_samples", 96) or 96),
                "crps_data_subsample": int(getattr(self.config.dist_config, "crps_data_subsample", 256) or 256),
                "compute_crps_uq_decomposition": bool(
                    getattr(self.config.dist_config, "compute_crps_uq_decomposition", False)
                ),
                "mnpo_include_crps": bool(getattr(self.config.dist_config, "mnpo_include_crps", False)),
                "random_state": getattr(self.config.dist_config, "random_state", None),
            },
        }

    def _record_selection_metadata(self, snapshot, fs_result):
        """Copy the documented subset of selector and classifier diagnostics."""
        effective = fs_result.get("effective_enabled_methods")
        if effective is not None:
            snapshot["enabled_methods"] = [str(m) for m in effective]
            snapshot["effective_enabled_methods"] = [str(m) for m in effective]
        requested = fs_result.get("requested_enabled_methods")
        if requested is not None:
            snapshot["requested_enabled_methods"] = [str(m) for m in requested]
        if "enabled_methods_source" in fs_result:
            snapshot["enabled_methods_source"] = str(fs_result["enabled_methods_source"])
        if self._nested_pairing_mode() != "raw_cv":
            for key, value in fs_result.items():
                if str(key).startswith("maqc_pairing_"):
                    snapshot[str(key)] = _json_safe(value)
        else:
            # Keep the established raw-CV snapshot surface byte-compatible.
            for key in (
                "maqc_pairing_enabled",
                "maqc_pairing_score_space",
                "maqc_pairing_selected_fs_name",
                "maqc_pairing_selected_cv_score",
                "maqc_pairing_augmented_cv_score",
                "maqc_pairing_augmented_selected_feature_count",
                "maqc_pairing_candidate_count",
                "maqc_pairing_evaluated_count",
                "maqc_pairing_failed_count",
            ):
                if key in fs_result:
                    snapshot[key] = fs_result[key]
        for key in (
            "tier_policy_applied",
            "tier_policy_mode",
            "tier_policy_target_tier",
            "tier_policy_resolved_tier",
            "tier_policy_source",
            "tier_policy_enabled_methods_before",
            "tier_policy_enabled_methods_after",
            "tier_policy_meta_features",
        ):
            if key in fs_result:
                snapshot[key] = fs_result[key]
        for key in (
            "regime_policy_applied",
            "regime_policy_mode",
            "regime_policy_reason",
            "regime_policy_enabled",
            "regime_policy_target_tier",
            "regime_policy_tier",
            "regime_policy_tier_source",
            "regime_policy_tier_meta_features",
            "regime_policy_n_samples",
            "regime_policy_n_features",
            "regime_policy_n_classes",
            "regime_policy_samples_per_class",
            "regime_policy_p_over_n",
            "regime_policy_min_samples_per_class_threshold",
            "regime_policy_low_p_over_n_threshold",
            "regime_policy_trigger_very_hard",
            "regime_policy_trigger_low_p_over_n",
            "regime_policy_enabled_methods_before",
            "regime_policy_enabled_methods_after",
            "regime_policy_enabled_methods_source",
            "regime_policy_bypass_fs",
            "regime_policy_bypass_mode",
            "regime_policy_selector_overrides",
            "selector_overrides_applied",
            "feature_selection_resampling",
        ):
            if key in fs_result:
                snapshot[key] = fs_result[key]
        for key in (
            "importance_uq_enabled",
            "importance_uq_computed",
            "importance_uq_reason",
            "importance_uq_n_folds",
            "importance_uq_unstable_threshold",
            "importance_uq_unstable_feature_count",
            "importance_uq_unstable_feature_indices",
        ):
            if key in fs_result:
                snapshot[key] = fs_result[key]
        for key in (
            "model_cv_runtime_containment_enabled",
            "model_cv_runtime_containment_applied",
            "model_cv_runtime_containment_reason",
            "model_cv_requested_candidates",
            "model_cv_effective_candidates",
            "model_cv_dropped_candidates",
            "model_cv_runtime_cap",
            "model_cv_runtime_max_candidates_cfg",
            "model_cv_runtime_p_over_n",
            "model_cv_runtime_n_classes",
            "model_cv_runtime_min_class_count",
            "model_cv_runtime_regime_high_p_over_n",
            "model_cv_runtime_regime_high_class",
            "model_cv_runtime_regime_sparse_class",
            "model_cv_constructed_candidates",
            "model_cv_candidate_build_failures",
            "model_cv_failed_candidates",
            "model_cv_candidate_failure_reasons",
            "model_cv_evaluated_candidates",
            "model_cv_scoring",
            "model_cv_candidate_scores",
            "model_cv_candidate_raw_scores",
            "model_cv_allocation",
            "model_cv_selection_rule",
            "model_cv_eligible_candidates",
            "model_cv_budget_excluded",
            "model_cv_fold_scores",
            "model_cv_rejected_fold_scores",
            "model_cv_paired_choice",
            "model_cv_representation_scope",
            "model_cv_fold_representations",
            "model_cv_frozen_eligibility",
            "model_cv_train_test_gaps",
            "model_cv_gap_rejected",
            "model_cv_svc_probability_enabled",
            "model_cv_svc_probability_candidates",
            "model_cv_candidate_wall_seconds",
            "model_cv_svc_probability_runtime_note",
            "model_cv_structured_resampling_policy",
            "model_cv_structured_resampling_excluded",
            "model_cv_resampling_plan",
            "model_cv_resampling_source",
            "model_cv_sample_weight_requested",
            "model_cv_sample_weight_cv_routed",
            "model_cv_sample_weight_routes",
            "model_cv_sample_weight_excluded_candidates",
            "model_cv_sample_weight_admitted_candidates",
            "classification_backend_requested",
            "classification_backend_used",
            "classification_backend_fallback_reason",
            "classification_stage2_wall_seconds",
            "classification_selected_identity",
            "classification_selected_requested_name",
            "classification_selected_outward_name",
            "classification_selected_canonical_name",
            "classification_selected_effective_model_name",
            "classification_selected_composite_identity",
            "classification_selected_fallback_reason",
            "classification_base_fitted_descriptor",
            "classification_final_fitted_descriptor",
            "classification_fitted_probability_kind",
            "classification_fitted_probability_source",
            "classification_fitted_class_order",
            "classification_fitted_matrix_observation",
            "classification_fitted_matrix_reason",
            "classification_fitted_argmax_observation",
            "classification_fitted_serialization_observation",
            "calibration_sample_weight_consumed",
            "log_loss_available",
            "log_loss_skip_reason",
            "log_loss_reason",
            "log_loss_requirement",
            "log_loss_probability_kind",
            "log_loss_probability_source",
            "log_loss_class_order",
            "log_loss_class_alignment",
            "roc_auc",
            "roc_curve_type",
            "roc_auc_source",
            "roc_curve_points",
            "roc_curves_by_method",
            "classifier_conformal_enabled",
            "classifier_conformal_applied",
            "classifier_conformal_skip_reason",
            "classifier_conformal_alpha",
            "classifier_conformal_calibration_fraction",
            "classifier_conformal_min_calibration",
            "classifier_conformal_calibration_size",
            "classifier_conformal_fit_size",
            "classifier_conformal_qhat",
            "classifier_conformal_threshold",
            "classifier_conformal_set_size_mean",
            "classifier_conformal_set_size_median",
            "classifier_conformal_singleton_rate",
            "classifier_conformal_empty_set_rate",
            "classifier_conformal_coverage",
            "classifier_conformal_classes",
            "classifier_conformal_prediction_sets",
            "classifier_conformal_score_source",
            "classifier_conformal_used_predict_proba",
            "classifier_conformal_model_supports_predict_proba",
            "classifier_conformal_model_probability_kind",
            "classifier_conformal_conformity_kind",
            "classifier_conformal_calibration_score_source",
            "classifier_conformal_evaluation_score_source",
            "classifier_conformal_class_order",
            "classifier_conformal_source_consistent",
            "classifier_conformal_probability_required",
            "classifier_conformal_probability_claim",
            "classifier_conformal_source_errors",
            "classifier_conformal_method",
            "classifier_conformal_mapie_enabled",
            "classifier_conformal_mapie_applied",
            "classifier_conformal_mapie_skip_reason",
            "classifier_conformal_mapie_method",
            "classifier_conformal_mapie_alpha",
            "classifier_conformal_mapie_set_size_mean",
            "classifier_conformal_mapie_set_size_median",
            "classifier_conformal_mapie_singleton_rate",
            "classifier_conformal_mapie_empty_set_rate",
            "classifier_conformal_mapie_coverage",
            "classifier_conformal_mapie_classes",
            "classifier_conformal_mapie_prediction_sets",
            "classifier_conformal_mapie_probability_requirement",
            "classifier_conformal_mapie_probability_kind",
            "classifier_conformal_mapie_probability_source",
            "classifier_conformal_mapie_probability_admitted",
            "classifier_conformal_mapie_probability_reason",
            "classifier_conformal_mapie_class_order",
            "calibration_reporting_enabled",
            "calibration_metrics_available",
            "calibration_brier",
            "calibration_ece",
            "calibration_n_eval",
            "calibration_n_classes",
            "calibration_skip_reason",
            "calibration_probability_kind",
            "calibration_probability_source",
            "calibration_class_order",
            "calibration_class_alignment",
            "classifier_posthoc_calibration_enabled",
            "classifier_posthoc_calibration_applied",
            "classifier_posthoc_calibration_method",
            "classifier_posthoc_calibration_fraction",
            "classifier_posthoc_calibration_min_calibration",
            "classifier_posthoc_calibration_refinement_stopping",
            "classifier_posthoc_calibration_skip_reason",
            "classifier_posthoc_calibration_size",
            "classifier_posthoc_calibration_fit_size",
            "classifier_posthoc_calibration_base_brier",
            "classifier_posthoc_calibration_base_ece",
            "classifier_posthoc_calibration_calibrated_brier",
            "classifier_posthoc_calibration_calibrated_ece",
            "classifier_posthoc_calibration_probability_kind",
            "classifier_posthoc_calibration_probability_source",
            "classifier_posthoc_calibration_sample_weight_requested",
            "classifier_posthoc_calibration_sample_weight_consumed",
            "classifier_posthoc_calibration_sample_weight_route",
            "classification_flaml_time_budget_raw",
            "classification_flaml_budget_divisor",
            "classification_flaml_time_budget_divided",
            "classification_flaml_time_budget_effective",
            "classification_optuna_time_budget_raw",
            "classification_optuna_budget_divisor",
            "classification_optuna_time_budget_divided",
            "classification_optuna_time_budget_effective",
            "classification_optuna_n_trials",
            "classification_selection_mode",
            "classification_mnpo_use_per_family_flaml",
            "classification_mnpo_oracle_k",
            "optuna_time_budget",
            "optuna_n_trials_requested",
            "optuna_n_trials_completed",
            "optuna_best_family",
            "optuna_best_params",
            "optuna_best_value",
            "optuna_used_tuned_params",
            "optuna_failure_reason",
            "classification_regime",
            "classification_regime_pool",
            "classification_regime_dropped_candidates",
            "mnpo_selected_classifier",
            "mnpo_selected_candidates",
            "mnpo_candidate_weights",
            "mnpo_oracle_weights",
            "mnpo_candidate_stats",
            "mnpo_race_meta",
            "mnpo_hpo_mode",
            "mnpo_hpo_budget",
            "mnpo_hpo_meta",
            "mnpo_hpo_by_family",
            "stage2_ratio_augmentation_enabled",
            "stage2_ratio_features_applied",
            "stage2_ratio_features_reason",
            "stage2_ratio_selection_method",
            "stage2_ratio_max_features",
            "stage2_ratio_epsilon",
            "stage2_ratio_pool_size_effective",
            "stage2_ratio_pairs_considered",
            "stage2_ratio_features_added",
            "stage2_ratio_feature_start_index",
            "stage2_ratio_pairs",
        ):
            if key in fs_result:
                snapshot[key] = fs_result[key]
