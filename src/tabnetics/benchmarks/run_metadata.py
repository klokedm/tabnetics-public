"""The benchmark configuration recorded in df_fs_metadata.json."""

from __future__ import annotations

import argparse
from typing import Any

from .profile_resolution import (
    _canonicalize_sparse_screening_mode,
    _flatten_cli_values,
    _parse_csv_or_space_list,
    _parse_tier_routing_table,
    _resolve_regime_gating_simple_methods,
    _resolve_tier_lockout_fallback_methods,
)
from .profiles import FS_METHOD_SETS


def configuration_flags(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the stable metadata fields independently of the output locations."""
    return {
        "allow_synthetic_fallback": args.allow_synthetic_fallback,
        "use_sota_matched_classifiers": bool(
            getattr(args, "use_sota_matched_classifiers", False)
        ),
        "dataset_integrity_policy": str(getattr(args, "dataset_integrity_policy", "error")),
        "dataset_min_classes": int(getattr(args, "dataset_min_classes", 2) or 2),
        "dataset_min_class_count": int(getattr(args, "dataset_min_class_count", 1) or 1),
        "synthetic_sample_cap": args.synthetic_sample_cap,
        "synthetic_feature_cap": args.synthetic_feature_cap,
        "progress_heartbeat_sec": float(getattr(args, "progress_heartbeat_sec", 60.0) or 60.0),
        "progress_watchdog_sec": float(getattr(args, "progress_watchdog_sec", 900.0) or 0.0),
        "test_size": args.test_size,
        "max_train_samples": int(getattr(args, "max_train_samples", 0) or 0),
        "disable_df_robust": args.disable_df_robust,
        "disable_df_lrt": args.disable_df_lrt,
        "disable_support_filter": args.disable_support_filter,
        "df_stage_position": str(getattr(args, "df_stage_position", "after_fs") or "after_fs"),
        "df_family_set": str(getattr(args, "df_family_set", "v6") or "v6"),
        "df_compute_ad": bool(getattr(args, "df_compute_ad", False)),
        "df_ad_bootstrap_samples": int(getattr(args, "df_ad_bootstrap_samples", 0) or 0),
        "df_compute_qq_pp": bool(getattr(args, "df_compute_qq_pp", False)),
        "df_compute_dip": bool(getattr(args, "df_compute_dip", True)),
        "df_dip_hist_bins": int(getattr(args, "df_dip_hist_bins", 40) or 40),
        "df_multimodal_fallback": str(getattr(args, "df_multimodal_fallback", "gmm") or "gmm"),
        "disable_cdf_transform": args.disable_cdf_transform,
        "disable_cdf_reliability_gate": args.disable_cdf_reliability_gate,
        "disable_low_gof_downweight": args.disable_low_gof_downweight,
        "enable_df_fastpath": False,
        "df_fastpath_scope": "none",
        "df_fastpath_trigger": str(getattr(args, "df_fastpath_trigger", "small_n_or_low_unique") or "small_n_or_low_unique"),
        "df_fastpath_small_n_threshold": int(getattr(args, "df_fastpath_small_n_threshold", 250) or 250),
        "df_fastpath_unique_ratio_threshold": float(getattr(args, "df_fastpath_unique_ratio_threshold", 0.05) or 0.05),
        "df_fastpath_n_unique_threshold": int(getattr(args, "df_fastpath_n_unique_threshold", 12) or 12),
        "enable_cdf_block_gating_cv": args.enable_cdf_block_gating_cv,
        "cdf_block_gating_n_blocks": args.cdf_block_gating_n_blocks,
        "cdf_block_gating_min_block_size": args.cdf_block_gating_min_block_size,
        "cdf_block_gating_cv_splits": args.cdf_block_gating_cv_splits,
        "cdf_block_gating_max_blocks": args.cdf_block_gating_max_blocks,
        "cdf_block_gating_time_budget_sec": args.cdf_block_gating_time_budget_sec,
        "cdf_block_gating_min_improvement": args.cdf_block_gating_min_improvement,
        "max_dist_features": args.max_dist_features,
        "disable_rank_prefilter": args.disable_rank_prefilter,
        "prefilter_top_k": args.prefilter_top_k,
        "rank_prefilter_method": getattr(args, "rank_prefilter_method", "mi_f_svm"),
        "prefilter_mi_weight": float(getattr(args, "prefilter_mi_weight", 0.60) or 0.60),
        "prefilter_f_weight": float(getattr(args, "prefilter_f_weight", 0.40) or 0.40),
        "prefilter_union_enabled": bool(getattr(args, "prefilter_union_enabled", False)),
        "prefilter_strategies": list(_parse_csv_or_space_list(getattr(args, "prefilter_strategies", ""))),
        "prefilter_nondefault_budget_fraction": float(
            getattr(args, "prefilter_nondefault_budget_fraction", 0.10) or 0.10
        ),
        "prefilter_wsnr_enabled": bool(getattr(args, "prefilter_wsnr_enabled", False)),
        "prefilter_bh_ttest_enabled": bool(getattr(args, "prefilter_bh_ttest_enabled", True)),
        "prefilter_bh_ttest_alpha": float(getattr(args, "prefilter_bh_ttest_alpha", 0.05) or 0.05),
        # T-R-272: variance floor snapshot.
        "prefilter_variance_floor_enabled": bool(getattr(args, "prefilter_variance_floor_enabled", True)),
        "prefilter_variance_floor_threshold": float(getattr(args, "prefilter_variance_floor_threshold", 1e-6) or 1e-6),
        "prefilter_variance_floor_mode_freq": float(getattr(args, "prefilter_variance_floor_mode_freq", 0.99) or 0.99),
        "disable_prefilter_rnaseq_transform": bool(
            getattr(args, "disable_prefilter_rnaseq_transform", False)
        ),
        "force_prefilter_rnaseq_transform": bool(
            getattr(args, "force_prefilter_rnaseq_transform", False)
        ),
        "enable_prefilter_rnaseq_nb_lrt": bool(
            getattr(args, "enable_prefilter_rnaseq_nb_lrt", False)
        ),
        "prefilter_rnaseq_nb_lrt_alpha": float(
            getattr(args, "prefilter_rnaseq_nb_lrt_alpha", 0.10) or 0.10
        ),
        "batch_correction": str(getattr(args, "batch_correction", "none") or "none"),
        "batch_correction_combat_prior_strength": float(
            getattr(args, "batch_correction_combat_prior_strength", 8.0) or 8.0
        ),
        "batch_correction_cdf_n_quantiles": int(
            getattr(args, "batch_correction_cdf_n_quantiles", 33) or 33
        ),
        "batch_correction_cdf_clip_low": float(
            getattr(args, "batch_correction_cdf_clip_low", 0.01) or 0.01
        ),
        "batch_correction_cdf_clip_high": float(
            getattr(args, "batch_correction_cdf_clip_high", 0.99) or 0.99
        ),
        "batch_label_policy": str(getattr(args, "batch_label_policy", "none") or "none"),
        "multiomics_adapter": str(getattr(args, "multiomics_adapter", "none") or "none"),
        "multiomics_integrator": str(getattr(args, "multiomics_integrator", "mb_plsda") or "mb_plsda"),
        "multiomics_n_components": int(getattr(args, "multiomics_n_components", 2) or 2),
        "selection_strategy": str(
            getattr(args, "selection_strategy", "mnpo_portfolio") or "mnpo_portfolio"
        ),
        "meta_learning_selector": str(
            getattr(args, "meta_learning_selector", "none") or "none"
        ),
        "meta_learning_confidence_threshold": float(
            getattr(args, "meta_learning_confidence_threshold", 0.55) or 0.55
        ),
        "meta_learning_records_path": str(
            getattr(args, "meta_learning_records_path", "") or ""
        ),
        "screening_enabled": bool(getattr(args, "screening_enabled", False)),
        "screening_method": str(getattr(args, "screening_method", "none") or "none"),
        "screening_pool_cap": int(getattr(args, "screening_pool_cap", 2000) or 2000),
        "screening_stir_n_neighbors": int(getattr(args, "screening_stir_n_neighbors", 10) or 10),
        "screening_stir_n_iter": int(getattr(args, "screening_stir_n_iter", 50) or 50),
        "screening_stir_keep_fraction": float(
            getattr(args, "screening_stir_keep_fraction", 0.5) or 0.5
        ),
        "screening_stir_min_features": int(getattr(args, "screening_stir_min_features", 20) or 20),
        "eval_models_enabled": bool(getattr(args, "eval_models_enabled", False)),
        "eval_models": list(_parse_csv_or_space_list(getattr(args, "eval_models", ""))),
        "eval_aggregate": str(getattr(args, "eval_aggregate", "mean") or "mean"),
        "eval_cvar_alpha": float(getattr(args, "eval_cvar_alpha", 0.33) or 0.33),
        "tier_lockout_enabled": bool(getattr(args, "tier_lockout_enabled", False)),
        "tier_classifier_mode": str(
            getattr(args, "tier_classifier_mode", "heuristic") or "heuristic"
        ).strip().lower(),
        "tier_classifier_model_path": str(
            getattr(args, "tier_classifier_model_path", "") or ""
        ).strip(),
        "tier_lockout_tier": str(getattr(args, "tier_lockout_tier", "easy") or "easy").strip().lower(),
        "tier_lockout_difficulty_source": str(
            getattr(args, "tier_lockout_difficulty_source", "historical") or "historical"
        ).strip().lower(),
        "tier_lockout_fallback_methods": list(
            _resolve_tier_lockout_fallback_methods(
                args,
                tuple(FS_METHOD_SETS.get(str(getattr(args, "fs_method_set", "")), tuple())),
            )
        ),
        "tier_routing_enabled": bool(getattr(args, "tier_routing_enabled", False)),
        "tier_routing_difficulty_classifier": str(
            getattr(args, "tier_routing_difficulty_classifier", "meta_features") or "meta_features"
        ).strip().lower(),
        "tier_routing_table": {
            str(k): list(v) for k, v in _parse_tier_routing_table(getattr(args, "tier_routing_table", "")).items()
        },
        "regime_gating_enabled": bool(getattr(args, "regime_gating_enabled", False)),
        "regime_gating_difficulty_source": str(
            getattr(args, "regime_gating_difficulty_source", "historical") or "historical"
        ).strip().lower(),
        "regime_gating_target_tier": str(
            getattr(args, "regime_gating_target_tier", "very_hard") or "very_hard"
        ).strip().lower(),
        "regime_gating_min_samples_per_class": float(
            getattr(args, "regime_gating_min_samples_per_class", 7.0) or 7.0
        ),
        "regime_gating_use_expanded_features": bool(
            getattr(args, "regime_gating_use_expanded_features", False)
        ),
        "regime_gating_min_fisher_f1": float(
            getattr(args, "regime_gating_min_fisher_f1", 0.10) or 0.10
        ),
        "regime_gating_max_n1_borderline": float(
            getattr(args, "regime_gating_max_n1_borderline", 0.40) or 0.40
        ),
        "regime_gating_low_p_over_n_threshold": float(
            getattr(args, "regime_gating_low_p_over_n_threshold", 0.0) or 0.0
        ),
        "regime_gating_simple_methods": list(
            _resolve_regime_gating_simple_methods(
                args,
                tuple(FS_METHOD_SETS.get("strict_plus_mrmr", tuple())),
            )
        ),
        "regime_gating_very_hard_portfolio_max_methods": int(
            getattr(args, "regime_gating_very_hard_portfolio_max_methods", 4) or 4
        ),
        "regime_gating_very_hard_copula_derandomize_runs": int(
            getattr(args, "regime_gating_very_hard_copula_derandomize_runs", 5) or 5
        ),
        "regime_gating_low_p_over_n_mode": str(
            getattr(args, "regime_gating_low_p_over_n_mode", "fast_univariate_filter") or "fast_univariate_filter"
        ).strip().lower(),
        "regime_gating_low_p_over_n_filter_max_k": int(
            getattr(args, "regime_gating_low_p_over_n_filter_max_k", 200) or 200
        ),
        "regime_gating_very_hard_min_classes": int(
            getattr(args, "regime_gating_very_hard_min_classes", 5) or 5
        ),
        # T-R-268: extreme multiclass gate snapshot.
        "regime_gating_extreme_multiclass_enabled": bool(
            getattr(args, "regime_gating_extreme_multiclass_enabled", True)
        ),
        "regime_gating_extreme_multiclass_threshold": int(
            getattr(args, "regime_gating_extreme_multiclass_threshold", 8) or 8
        ),
        "regime_gating_extreme_multiclass_min_samples_per_class": float(
            getattr(args, "regime_gating_extreme_multiclass_min_samples_per_class", 11.0) or 11.0
        ),
        "mnpo_performance_oracle_mode": str(
            getattr(args, "mnpo_performance_oracle_mode", "single") or "single"
        ).strip().lower(),
        "folding_method": str(getattr(args, "folding_method", "pls_da") or "pls_da"),
        "folding_n_components": int(getattr(args, "folding_n_components", 512) or 512),
        "folding_rff_gamma": (
            None
            if getattr(args, "folding_rff_gamma", None) is None
            else float(getattr(args, "folding_rff_gamma"))
        ),
        "folding_pls_components": int(getattr(args, "folding_pls_components", 32) or 32),
        "folding_pls_scale": not bool(getattr(args, "disable_folding_pls_scale", False)),
        "folding_pls_min_classes": int(getattr(args, "folding_pls_min_classes", 5) or 5),
        "folding_pls_min_n_per_class": int(
            getattr(args, "folding_pls_min_n_per_class", 3) or 3
        ),
        "folding_pls_max_imbalance_ratio": float(
            getattr(args, "folding_pls_max_imbalance_ratio", 6.0) or 6.0
        ),
        "folding_prefilter_k": int(getattr(args, "folding_prefilter_k", 0) or 0),
        "enable_face_domain_projection": bool(
            getattr(args, "enable_face_domain_projection", False)
        ),
        "enable_dist_stability_weight": args.enable_dist_stability_weight,
        "enable_balanced_fs_subsample": args.enable_balanced_fs_subsample,
        "fs_min_per_class": args.fs_min_per_class,
        "fs_method_timeout_sec": float(getattr(args, "fs_method_timeout_sec", 0.0) or 0.0),
        "fs_method_max_rss_mb": float(
            getattr(args, "fs_method_max_rss_mb", 0.0) or 0.0
        ),
        "fs_linear_svm_max_iter": int(getattr(args, "fs_linear_svm_max_iter", 10000) or 10000),
        "enable_fs_runtime_racing": bool(getattr(args, "enable_fs_runtime_racing", False)),
        "fs_runtime_racing_proxy_splits": int(
            getattr(args, "fs_runtime_racing_proxy_splits", 1) or 1
        ),
        "fs_runtime_racing_keep_fraction": float(
            getattr(args, "fs_runtime_racing_keep_fraction", 0.60) or 0.60
        ),
        "fs_runtime_racing_min_candidates": int(
            getattr(args, "fs_runtime_racing_min_candidates", 4) or 4
        ),
        "fs_runtime_racing_runtime_weight": float(
            getattr(args, "fs_runtime_racing_runtime_weight", 0.15) or 0.15
        ),
        "fs_runtime_racing_mode": str(
            getattr(args, "fs_runtime_racing_mode", "single_stage") or "single_stage"
        ),
        "fs_runtime_racing_stages": int(getattr(args, "fs_runtime_racing_stages", 2) or 2),
        "fs_runtime_racing_confidence_bound": str(
            getattr(args, "fs_runtime_racing_confidence_bound", "none") or "none"
        ),
        "fs_runtime_racing_delta": float(getattr(args, "fs_runtime_racing_delta", 0.10) or 0.10),
        "fs_portfolio_size": int(getattr(args, "fs_portfolio_size", 6) or 6),
        "fs_portfolio_size_guard": str(getattr(args, "fs_portfolio_size_guard", "none") or "none"),
        "enable_fs_adaptive_portfolio_sizing": bool(
            getattr(args, "enable_fs_adaptive_portfolio_sizing", False)
        ),
        "fs_adaptive_size_min": getattr(args, "fs_adaptive_size_min", None),
        "fs_adaptive_size_max": getattr(args, "fs_adaptive_size_max", None),
        "fs_adaptive_sizing_variance_penalty": bool(
            getattr(args, "fs_adaptive_sizing_variance_penalty", False)
        ),
        "fs_adaptive_sizing_variance_penalty_strength": float(
            getattr(args, "fs_adaptive_sizing_variance_penalty_strength", 0.5) or 0.5
        ),
        # T-R-266: Pareto portfolio sizing snapshot.
        "fs_pareto_portfolio_sizing_enabled": bool(
            getattr(args, "fs_pareto_portfolio_sizing_enabled", False)
        ),
        # T-R-271: stability-weighted portfolio aggregation snapshot.
        "fs_stability_weighted_aggregation_enabled": bool(
            getattr(args, "fs_stability_weighted_aggregation_enabled", False)
        ),
        "enable_fs_rashomon": bool(getattr(args, "enable_fs_rashomon", False)),
        "fs_rashomon_max_models": int(getattr(args, "fs_rashomon_max_models", 12) or 12),
        "fs_rashomon_score_tolerance": float(
            getattr(args, "fs_rashomon_score_tolerance", 0.01) or 0.01
        ),
        "fs_mnpo_consensus_exclude_methods": list(getattr(args, "fs_mnpo_consensus_exclude_methods", ()) or ()),
        "fs_mnpo_consensus_exclude_protect_top_k": int(
            getattr(args, "fs_mnpo_consensus_exclude_protect_top_k", 0) or 0
        ),
        "fs_mnpo_include_legacy_consensus": not bool(getattr(args, "disable_fs_mnpo_legacy_consensus", False)),
        "fs_mnpo_include_majority_consensus": not bool(getattr(args, "disable_fs_mnpo_majority_consensus", False)),
        "fs_inner_cv_splits": int(getattr(args, "fs_inner_cv_splits", 3) or 3),
        "fs_inner_cv_repeats": int(getattr(args, "fs_inner_cv_repeats", 1) or 1),
        "use_stability_oracle": not bool(getattr(args, "disable_fs_stability_oracle", False)),
        "use_complexity_oracle": not bool(getattr(args, "disable_fs_complexity_oracle", False)),
        "use_robust_oracle": not bool(getattr(args, "disable_fs_robust_oracle", False)),
        "fs_diversity_oracle_mode": args.fs_diversity_oracle_mode,
        "fs_oracle_fit_mode": args.fs_oracle_fit_mode,
        "fs_grouped_lasso_policy": getattr(args, "fs_grouped_lasso_policy", "strict"),
        "fs_cap_ranking": getattr(args, "fs_cap_ranking", "importance"),
        "fs_correlation_mode": getattr(args, "fs_correlation_mode", "legacy"),
        "fs_correlation_threshold": getattr(args, "fs_correlation_threshold", 0.9),
        "fs_correlation_block_size": getattr(args, "fs_correlation_block_size", 256),
        "fs_correlation_min_representatives": getattr(args, "fs_correlation_min_representatives", 2),
        "fs_correlation_min_class_count": getattr(args, "fs_correlation_min_class_count", 2),
        "fs_correlation_protected_feature_ids": list(getattr(args, "fs_correlation_protected_feature_ids", ())),
        "grouped_feature_schema_manifest": str(getattr(args, "grouped_feature_schema_manifest", "")),
        "fs_diversity_redundancy_weight": args.fs_diversity_redundancy_weight,
        "fs_diversity_complementarity_weight": args.fs_diversity_complementarity_weight,
        "fs_use_cvar_oracle": bool(getattr(args, "fs_use_cvar_oracle", False)),
        "fs_cvar_alpha": float(getattr(args, "fs_cvar_alpha", 0.33) or 0.33),
        "fs_oracle_weighting_mode": str(
            getattr(args, "fs_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        "fs_shapley_n_coalitions_max": int(
            getattr(args, "fs_shapley_n_coalitions_max", 4096) or 4096
        ),
        "fs_shapley_bayesian_shrinkage": bool(
            getattr(args, "fs_shapley_bayesian_shrinkage", False)
        ),
        "fs_shapley_bayesian_prior_strength": float(
            getattr(args, "fs_shapley_bayesian_prior_strength", 8.0) or 8.0
        ),
        "fs_use_interaction_oracle": bool(getattr(args, "fs_use_interaction_oracle", False)),
        "fs_interaction_oracle_min_n_train": int(
            getattr(args, "fs_interaction_oracle_min_n_train", 150) or 150
        ),
        "fs_interaction_oracle_pool_size_cap": int(
            getattr(args, "fs_interaction_oracle_pool_size_cap", 64) or 64
        ),
        "fs_interaction_oracle_pair_cap": int(
            getattr(args, "fs_interaction_oracle_pair_cap", 20000) or 20000
        ),
        "fs_use_ubayfs_oracle": bool(getattr(args, "fs_use_ubayfs_oracle", False)),
        "fs_ubayfs_n_bootstrap": int(getattr(args, "fs_ubayfs_n_bootstrap", 32) or 32),
        "fs_ubayfs_min_n": int(getattr(args, "fs_ubayfs_min_n", 100) or 100),
        "fs_ubayfs_prior_weight": float(getattr(args, "fs_ubayfs_prior_weight", 0.0) or 0.0),
        "fs_use_conformal_uq": bool(getattr(args, "fs_use_conformal_uq", False)),
        "fs_conformal_uq_alpha": float(getattr(args, "fs_conformal_uq_alpha", 0.10) or 0.10),
        "fs_conformal_uq_min_folds": int(getattr(args, "fs_conformal_uq_min_folds", 5) or 5),
        "fs_fold_preference_mode": str(
            getattr(args, "fs_fold_preference_mode", "vote") or "vote"
        ),
        "fs_use_conformal_efficiency": bool(
            getattr(args, "fs_use_conformal_efficiency", False)
        ),
        "fs_conformal_efficiency_method": str(
            getattr(args, "fs_conformal_efficiency_method", "split") or "split"
        ),
        "fs_oracle_weight_js_shrinkage": bool(
            getattr(args, "fs_oracle_weight_js_shrinkage", False)
        ),
        "fs_payoff_shrinkage_kappa": float(
            getattr(args, "fs_payoff_shrinkage_kappa", 0.0) or 0.0
        ),
        "fs_performance_balanced_weight": args.fs_performance_balanced_weight,
        "fs_performance_macro_f1_weight": args.fs_performance_macro_f1_weight,
        "enable_fs_adaptive_imbalance_score": args.enable_fs_adaptive_imbalance_score,
        "fs_imbalance_ratio_trigger": args.fs_imbalance_ratio_trigger,
        "fs_imbalance_min_classes": args.fs_imbalance_min_classes,
        "fs_rank_aggregation_mode": args.fs_rank_aggregation_mode,
        "enable_fs_wrapper_refine": args.enable_fs_wrapper_refine,
        "fs_wrapper_refine_top_k": args.fs_wrapper_refine_top_k,
        "fs_wrapper_refine_max_add": args.fs_wrapper_refine_max_add,
        "fs_wrapper_refine_min_gain": args.fs_wrapper_refine_min_gain,
        "fs_ova_negative_ratio": args.fs_ova_negative_ratio,
        "fs_ova_min_classes": args.fs_ova_min_classes,
        "fs_ova_min_pos_samples": args.fs_ova_min_pos_samples,
        "fs_ova_class_weight_mode": args.fs_ova_class_weight_mode,
        "fs_ova_aggregation_mode": args.fs_ova_aggregation_mode,
        "fs_ova_aggregation_p": args.fs_ova_aggregation_p,
        "fs_ova_linear_backend": args.fs_ova_linear_backend,
        "enable_fs_ova_calibration": bool(getattr(args, "enable_fs_ova_calibration", False)),
        "fs_ova_calibration_cv": int(getattr(args, "fs_ova_calibration_cv", 3) or 3),
        "fs_ecoc_min_classes": int(getattr(args, "fs_ecoc_min_classes", 4) or 4),
        "fs_ecoc_max_ovo_pairs": int(getattr(args, "fs_ecoc_max_ovo_pairs", 8) or 8),
        "fs_ecoc_random_code_bits": int(getattr(args, "fs_ecoc_random_code_bits", 4) or 4),
        "fs_ecoc_class_complexity_weight": float(
            getattr(args, "fs_ecoc_class_complexity_weight", 1.0) or 1.0
        ),
        "fs_ecoc_include_ova_tasks": not bool(getattr(args, "disable_fs_ecoc_include_ova_tasks", False)),
        "fs_ecoc_negative_ratio": float(getattr(args, "fs_ecoc_negative_ratio", 2.0) or 2.0),
        "fs_joint_multiclass_min_classes": int(getattr(args, "fs_joint_multiclass_min_classes", 3) or 3),
        "fs_joint_multiclass_max_features": int(getattr(args, "fs_joint_multiclass_max_features", 256) or 256),
        "fs_joint_multiclass_path_grid_size": int(
            getattr(args, "fs_joint_multiclass_path_grid_size", 6) or 6
        ),
        "fs_joint_multiclass_min_c": float(getattr(args, "fs_joint_multiclass_min_c", 0.05) or 0.05),
        "fs_joint_multiclass_max_c": float(getattr(args, "fs_joint_multiclass_max_c", 1.6) or 1.6),
        "fs_joint_multiclass_l1_ratio": float(getattr(args, "fs_joint_multiclass_l1_ratio", 0.55) or 0.55),
        "fs_joint_multiclass_univariate_blend": float(
            getattr(args, "fs_joint_multiclass_univariate_blend", 0.20) or 0.20
        ),
        "fs_dove_min_classes": int(getattr(args, "fs_dove_min_classes", 3) or 3),
        "fs_dove_max_pairs_per_class": int(getattr(args, "fs_dove_max_pairs_per_class", 4) or 4),
        "fs_dove_path_grid_size": int(getattr(args, "fs_dove_path_grid_size", 5) or 5),
        "fs_dove_specificity_weight": float(getattr(args, "fs_dove_specificity_weight", 0.35) or 0.35),
        "fs_dove_minority_boost": float(getattr(args, "fs_dove_minority_boost", 0.50) or 0.50),
        "fs_sparse_multinomial_min_classes": int(
            getattr(args, "fs_sparse_multinomial_min_classes", 3) or 3
        ),
        "fs_sparse_multinomial_max_features": int(
            getattr(args, "fs_sparse_multinomial_max_features", 320) or 320
        ),
        "fs_sparse_multinomial_path_grid_size": int(
            getattr(args, "fs_sparse_multinomial_path_grid_size", 6) or 6
        ),
        "fs_sparse_multinomial_min_c": float(
            getattr(args, "fs_sparse_multinomial_min_c", 0.05) or 0.05
        ),
        "fs_sparse_multinomial_max_c": float(
            getattr(args, "fs_sparse_multinomial_max_c", 1.6) or 1.6
        ),
        "fs_sparse_multinomial_backend": str(
            getattr(args, "fs_sparse_multinomial_backend", "mixed") or "mixed"
        ),
        "fs_sparse_multinomial_l1_ratio": float(
            getattr(args, "fs_sparse_multinomial_l1_ratio", 0.70) or 0.70
        ),
        "fs_sparse_multinomial_univariate_blend": float(
            getattr(args, "fs_sparse_multinomial_univariate_blend", 0.20) or 0.20
        ),
        "fs_sparse_multinomial_max_iter": int(
            getattr(args, "fs_sparse_multinomial_max_iter", 5000) or 5000
        ),
        "fs_sparse_multinomial_screening_mode": _canonicalize_sparse_screening_mode(
            getattr(args, "fs_sparse_multinomial_screening_mode", "none"),
            warn_deprecated=False,
        ),
        "fs_sparse_multinomial_screening_keep_fraction": float(
            getattr(args, "fs_sparse_multinomial_screening_keep_fraction", 1.0) or 1.0
        ),
        "fs_sparse_multinomial_screening_min_features": int(
            getattr(args, "fs_sparse_multinomial_screening_min_features", 64) or 64
        ),
        "fs_sparse_multinomial_screening_fallback_on_failure": not bool(
            getattr(args, "disable_fs_sparse_multinomial_screening_fallback_on_failure", False)
        ),
        "fs_nsc_shrinkage_grid_size": int(
            getattr(args, "fs_nsc_shrinkage_grid_size", 6) or 6
        ),
        "fs_nsc_min_classes": int(
            getattr(args, "fs_nsc_min_classes", 3) or 3
        ),
        "fs_nsc_thresholding_mode": str(
            getattr(args, "fs_nsc_thresholding_mode", "soft") or "soft"
        ),
        "fs_nsc_order_quantile": float(
            getattr(args, "fs_nsc_order_quantile", 0.75) or 0.75
        ),
        "enable_fs_nsc_deep_shrinkage_search": bool(
            getattr(args, "enable_fs_nsc_deep_shrinkage_search", False)
        ),
        "fs_class_pareto_min_classes": int(
            getattr(args, "fs_class_pareto_min_classes", 3) or 3
        ),
        "fs_class_pareto_top_per_class": int(
            getattr(args, "fs_class_pareto_top_per_class", 64) or 64
        ),
        "fs_class_pareto_global_fraction": float(
            getattr(args, "fs_class_pareto_global_fraction", 0.40) or 0.40
        ),
        "fs_class_pareto_minority_boost": float(
            getattr(args, "fs_class_pareto_minority_boost", 0.50) or 0.50
        ),
        "fs_class_pareto_kw_weight": float(
            getattr(args, "fs_class_pareto_kw_weight", 0.25) or 0.25
        ),
        "fs_sdr_min_classes": int(getattr(args, "fs_sdr_min_classes", 3) or 3),
        "fs_sdr_prefilter_max_features": int(
            getattr(args, "fs_sdr_prefilter_max_features", 512) or 512
        ),
        "fs_sdr_n_components": int(getattr(args, "fs_sdr_n_components", 3) or 3),
        "fs_sdr_covariance_ridge": float(
            getattr(args, "fs_sdr_covariance_ridge", 1e-3) or 1e-3
        ),
        "enable_fs_per_class_quota": bool(getattr(args, "enable_fs_per_class_quota", False)),
        "fs_per_class_quota_min_per_class": int(
            getattr(args, "fs_per_class_quota_min_per_class", 1) or 1
        ),
        "fs_per_class_quota_max_fraction": float(
            getattr(args, "fs_per_class_quota_max_fraction", 0.60) or 0.60
        ),
        "fs_hsic_lasso_alpha": float(
            getattr(args, "fs_hsic_lasso_alpha", 0.01) or 0.01
        ),
        "fs_hsic_lasso_prefilter_max_features": int(
            getattr(args, "fs_hsic_lasso_prefilter_max_features", 128) or 128
        ),
        "fs_hsic_lasso_feature_sigma": float(
            getattr(args, "fs_hsic_lasso_feature_sigma", 0.0) or 0.0
        ),
        "fs_hsic_lasso_target_sigma": float(
            getattr(args, "fs_hsic_lasso_target_sigma", 0.0) or 0.0
        ),
        "fs_hsic_lasso_relevance_blend": float(
            getattr(args, "fs_hsic_lasso_relevance_blend", 0.20) or 0.20
        ),
        "fs_hsic_lasso_max_iter": int(
            getattr(args, "fs_hsic_lasso_max_iter", 4000) or 4000
        ),
        "fs_hsic_lasso_preallocate_design": getattr(args, "fs_hsic_lasso_preallocate_design", False),
        "fs_ipss_path_grid_size": args.fs_ipss_path_grid_size,
        "fs_ipss_min_c": args.fs_ipss_min_c,
        "fs_ipss_max_c": args.fs_ipss_max_c,
        "fs_ipss_target_fdr": args.fs_ipss_target_fdr,
        "fs_ipss_null_shuffle_rounds": args.fs_ipss_null_shuffle_rounds,
        "enable_fs_ipss_eats_threshold": args.enable_fs_ipss_eats_threshold,
        "fs_ipss_eats_exclusion_quantile": args.fs_ipss_eats_exclusion_quantile,
        "fs_ipss_eats_min_threshold": args.fs_ipss_eats_min_threshold,
        "fs_ipss_importance_model": args.fs_ipss_importance_model,
        "fs_ipss_gate_min_classes": int(getattr(args, "fs_ipss_gate_min_classes", 0) or 0),
        "fs_ipss_gate_min_p_over_n": float(getattr(args, "fs_ipss_gate_min_p_over_n", 0.0) or 0.0),
        "fs_cluster_corr_threshold": args.fs_cluster_corr_threshold,
        "fs_cluster_max_per_cluster": args.fs_cluster_max_per_cluster,
        "fs_cluster_min_freq": args.fs_cluster_min_freq,
        "enable_fs_stability_loss_guided_validation": args.enable_fs_stability_loss_guided_validation,
        "fs_stability_validation_fraction": args.fs_stability_validation_fraction,
        "fs_stability_validation_quantile": args.fs_stability_validation_quantile,
        "fs_stability_validation_min_samples": args.fs_stability_validation_min_samples,
        "fs_copula_knockoff_draws": args.fs_copula_knockoff_draws,
        "fs_copula_alpha_kn": args.fs_copula_alpha_kn,
        "fs_copula_alpha_ebh": args.fs_copula_alpha_ebh,
        "fs_copula_truncation_level": args.fs_copula_truncation_level,
        "fs_copula_generator": str(getattr(args, "fs_copula_generator", "copula") or "copula"),
        "fs_copula_deepdrk_latent_fraction": float(
            getattr(args, "fs_copula_deepdrk_latent_fraction", 0.35) or 0.35
        ),
        "fs_copula_deepdrk_noise_scale": float(
            getattr(args, "fs_copula_deepdrk_noise_scale", 1.0) or 1.0
        ),
        "fs_copula_stabilizer_runs": args.fs_copula_stabilizer_runs,
        "enable_fs_copula_stabilizer_ebh": args.enable_fs_copula_stabilizer_ebh,
        "fs_copula_stabilizer_seed_stride": args.fs_copula_stabilizer_seed_stride,
        "fs_copula_reuse_fitted_vine": getattr(args, "fs_copula_reuse_fitted_vine", False),
        "fs_importance_uq_enabled": bool(getattr(args, "fs_importance_uq_enabled", False)),
        "fs_importance_uq_min_cv_folds": int(getattr(args, "fs_importance_uq_min_cv_folds", 3) or 3),
        "fs_decorrelated_stability_eps": args.fs_decorrelated_stability_eps,
        "fs_decorrelated_stability_min_max_abs_corr": float(
            getattr(args, "fs_decorrelated_stability_min_max_abs_corr", 0.0) or 0.0
        ),
        "fs_iterative_pruning_pool_factor": float(
            getattr(args, "fs_iterative_pruning_pool_factor", 2.5) or 2.5
        ),
        "fs_iterative_pruning_max_rounds": int(
            getattr(args, "fs_iterative_pruning_max_rounds", 32) or 32
        ),
        "fs_iterative_pruning_min_improvement": float(
            getattr(args, "fs_iterative_pruning_min_improvement", -0.002) or -0.002
        ),
        "fs_iterative_pruning_max_cumulative_loss": float(
            getattr(args, "fs_iterative_pruning_max_cumulative_loss", 0.02) or 0.02
        ),
        "fs_iterative_pruning_redundancy_weight": float(
            getattr(args, "fs_iterative_pruning_redundancy_weight", 0.65) or 0.65
        ),
        "fs_iterative_pruning_bounded_prefilter_cap": int(
            getattr(args, "fs_iterative_pruning_bounded_prefilter_cap", 220) or 220
        ),
        "fs_iterative_pruning_bounded_candidate_fraction": float(
            getattr(args, "fs_iterative_pruning_bounded_candidate_fraction", 0.35) or 0.35
        ),
        "fs_iterative_pruning_bounded_min_candidates": int(
            getattr(args, "fs_iterative_pruning_bounded_min_candidates", 4) or 4
        ),
        "fs_iterative_pruning_bounded_max_evaluations": int(
            getattr(args, "fs_iterative_pruning_bounded_max_evaluations", 48) or 48
        ),
        "fs_iterative_pruning_bounded_max_runtime_seconds": float(
            getattr(args, "fs_iterative_pruning_bounded_max_runtime_seconds", 30.0) or 30.0
        ),
        "fs_iterative_pruning_bounded_enable_class_gating": not bool(
            getattr(args, "disable_fs_iterative_pruning_bounded_class_gating", False)
        ),
        "fs_iterative_pruning_bounded_multiclass_scale": float(
            getattr(args, "fs_iterative_pruning_bounded_multiclass_scale", 0.70) or 0.70
        ),
        "fs_iterative_pruning_bounded_imbalance_trigger": float(
            getattr(args, "fs_iterative_pruning_bounded_imbalance_trigger", 2.5) or 2.5
        ),
        "fs_iterative_pruning_bounded_imbalance_scale": float(
            getattr(args, "fs_iterative_pruning_bounded_imbalance_scale", 0.75) or 0.75
        ),
        "enable_fs_iterative_pruning_bounded_cpss_overlay": bool(
            getattr(args, "enable_fs_iterative_pruning_bounded_cpss_overlay", False)
        ),
        "fs_iterative_pruning_bounded_cpss_pairs": int(
            getattr(args, "fs_iterative_pruning_bounded_cpss_pairs", 4) or 4
        ),
        "fs_iterative_pruning_bounded_cpss_stability_threshold": float(
            getattr(args, "fs_iterative_pruning_bounded_cpss_stability_threshold", 0.60) or 0.60
        ),
        "fs_iterative_pruning_bounded_cpss_min_stable_features": int(
            getattr(args, "fs_iterative_pruning_bounded_cpss_min_stable_features", 2) or 2
        ),
        "fs_iterative_pruning_bounded_cpss_min_jaccard": float(
            getattr(args, "fs_iterative_pruning_bounded_cpss_min_jaccard", 0.35) or 0.35
        ),
        "fs_iterative_pruning_bounded_cpss_max_score_drop": float(
            getattr(args, "fs_iterative_pruning_bounded_cpss_max_score_drop", 0.005) or 0.005
        ),
        "enable_fs_iterative_pruning_class_pareto_prefilter": bool(
            getattr(args, "enable_fs_iterative_pruning_class_pareto_prefilter", False)
        ),
        "fs_iterative_pruning_class_pareto_min_classes": int(
            getattr(args, "fs_iterative_pruning_class_pareto_min_classes", 3) or 3
        ),
        "fs_iterative_pruning_class_pareto_top_per_class": int(
            getattr(args, "fs_iterative_pruning_class_pareto_top_per_class", 64) or 64
        ),
        "fs_iterative_pruning_class_pareto_global_fraction": float(
            getattr(args, "fs_iterative_pruning_class_pareto_global_fraction", 0.40) or 0.40
        ),
        "fs_iterative_pruning_class_pareto_minority_boost": float(
            getattr(args, "fs_iterative_pruning_class_pareto_minority_boost", 0.50) or 0.50
        ),
        "enable_fs_iterative_pruning_class_pareto_stability_gate": bool(
            getattr(args, "enable_fs_iterative_pruning_class_pareto_stability_gate", False)
        ),
        "fs_iterative_pruning_class_pareto_stability_subsamples": int(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_subsamples", 6) or 6
        ),
        "fs_iterative_pruning_class_pareto_stability_fraction": float(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_fraction", 0.70) or 0.70
        ),
        "fs_iterative_pruning_class_pareto_stability_threshold": float(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_threshold", 0.55) or 0.55
        ),
        "fs_iterative_pruning_class_pareto_stability_min_overlap": float(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_min_overlap", 0.50) or 0.50
        ),
        "fs_iterative_pruning_class_pareto_stability_min_stable_features": int(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_min_stable_features", 4) or 4
        ),
        "fs_iterative_pruning_class_pareto_stability_fallback_on_failure": not bool(
            getattr(args, "disable_fs_iterative_pruning_class_pareto_stability_fallback_on_failure", False)
        ),
        "enable_diversity_oracle": args.enable_diversity_oracle,
        "enable_hybrid_model_cv": args.enable_hybrid_model_cv,
        "model_cv_lr_max_iter": int(getattr(args, "model_cv_lr_max_iter", 10000) or 10000),
        "model_cv_balanced_weight": args.model_cv_balanced_weight,
        "model_cv_macro_f1_weight": args.model_cv_macro_f1_weight,
        "enable_model_cv_runtime_containment": bool(
            getattr(args, "enable_model_cv_runtime_containment", False)
        ),
        "model_cv_runtime_max_candidates": int(
            getattr(args, "model_cv_runtime_max_candidates", 0) or 0
        ),
        "model_cv_runtime_high_p_over_n_threshold": float(
            getattr(args, "model_cv_runtime_high_p_over_n_threshold", 40.0) or 40.0
        ),
        "model_cv_runtime_high_class_threshold": int(
            getattr(args, "model_cv_runtime_high_class_threshold", 6) or 6
        ),
        "model_cv_runtime_min_class_count_threshold": int(
            getattr(args, "model_cv_runtime_min_class_count_threshold", 12) or 12
        ),
        "classifier_selection_mode": str(
            getattr(args, "classifier_selection_mode", "legacy") or "legacy"
        ),
        "classification_backend": str(
            getattr(args, "classification_backend", "sklearn") or "sklearn"
        ),
        "flaml_time_budget": int(getattr(args, "flaml_time_budget", 60) or 60),
        "optuna_time_budget": int(getattr(args, "optuna_time_budget", 120) or 120),
        "optuna_n_trials": int(getattr(args, "optuna_n_trials", 25) or 25),
        "classifier_oracle_k": int(getattr(args, "classifier_oracle_k", 1) or 1),
        "classifier_oracle_weighting_mode": str(
            getattr(args, "classifier_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        "disable_classifier_oracle_calibration": bool(
            getattr(args, "disable_classifier_oracle_calibration", False)
        ),
        "disable_classifier_oracle_worst_class": bool(
            getattr(args, "disable_classifier_oracle_worst_class", False)
        ),
        "disable_classifier_oracle_james_stein": bool(
            getattr(args, "disable_classifier_oracle_james_stein", False)
        ),
        "enable_classifier_oracle_cvar": bool(
            getattr(args, "enable_classifier_oracle_cvar", False)
        ),
        "classifier_oracle_cvar_alpha": float(
            getattr(args, "classifier_oracle_cvar_alpha", 0.33) or 0.33
        ),
        "enable_classifier_oracle_dynamic_complexity": bool(
            getattr(args, "enable_classifier_oracle_dynamic_complexity", False)
        ),
        "enable_calibration_reporting": bool(
            getattr(args, "enable_calibration_reporting", False)
        ),
        "enable_classifier_posthoc_calibration": bool(
            getattr(args, "enable_classifier_posthoc_calibration", False)
        ),
        "classifier_posthoc_calibration_method": str(
            getattr(args, "classifier_posthoc_calibration_method", "sigmoid") or "sigmoid"
        ),
        "classifier_posthoc_calibration_fraction": float(
            getattr(args, "classifier_posthoc_calibration_fraction", 0.20) or 0.20
        ),
        "classifier_posthoc_calibration_min_calibration": int(
            getattr(args, "classifier_posthoc_calibration_min_calibration", 20) or 20
        ),
        "disable_classifier_posthoc_calibration_refinement_stopping": bool(
            getattr(args, "disable_classifier_posthoc_calibration_refinement_stopping", False)
        ),
        "enable_classifier_oracle_portfolio_diversity": bool(
            getattr(args, "enable_classifier_oracle_portfolio_diversity", False)
        ),
        "classifier_oracle_portfolio_overlap_threshold": float(
            getattr(args, "classifier_oracle_portfolio_overlap_threshold", 0.75) or 0.75
        ),
        "classifier_oracle_portfolio_corr_threshold": float(
            getattr(args, "classifier_oracle_portfolio_corr_threshold", 0.85) or 0.85
        ),
        "disable_classifier_oracle_hoeffding_racing": bool(
            getattr(args, "disable_classifier_oracle_hoeffding_racing", False)
        ),
        "classifier_oracle_hoeffding_delta": float(
            getattr(args, "classifier_oracle_hoeffding_delta", 0.10) or 0.10
        ),
        "disable_classifier_oracle_bbc": bool(
            getattr(args, "disable_classifier_oracle_bbc", False)
        ),
        "classifier_oracle_bbc_bootstrap_rounds": int(
            getattr(args, "classifier_oracle_bbc_bootstrap_rounds", 200) or 200
        ),
        "classifier_oracle_bbc_ci_level": float(
            getattr(args, "classifier_oracle_bbc_ci_level", 0.90) or 0.90
        ),
        "enable_classifier_oracle_ensemble": bool(
            getattr(args, "enable_classifier_oracle_ensemble", False)
        ),
        "classifier_oracle_ensemble_voting_mode": str(
            getattr(args, "classifier_oracle_ensemble_voting_mode", "hard") or "hard"
        ),
        "enable_classifier_oracle_greedy_ensemble": bool(
            getattr(args, "enable_classifier_oracle_greedy_ensemble", False)
        ),
        "classifier_oracle_greedy_ensemble_rounds": int(
            getattr(args, "classifier_oracle_greedy_ensemble_rounds", 10) or 10
        ),
        "enable_classifier_oracle_candidate_pruning": bool(
            getattr(args, "enable_classifier_oracle_candidate_pruning", False)
        ),
        "classifier_oracle_candidate_pruning_threshold": float(
            getattr(args, "classifier_oracle_candidate_pruning_threshold", 0.0) or 0.0
        ),
        "enable_classifier_oracle_incumbent_early_stopping": bool(
            getattr(args, "enable_classifier_oracle_incumbent_early_stopping", False)
        ),
        "classifier_oracle_behavior_profile": str(
            getattr(args, "classifier_oracle_behavior_profile", "current") or "current"
        ).strip().lower(),
        "exclude_classifiers": list(_flatten_cli_values(getattr(args, "exclude_classifiers", []))),
        "classifier_regime_candidate_exclusions": list(
            _flatten_cli_values(getattr(args, "classifier_regime_candidate_exclusions", []))
        ),
        "classifier_complexity_prior_override": list(
            _flatten_cli_values(getattr(args, "classifier_complexity_prior_override", []))
        ),
        "disable_classifier_oracle_per_family_flaml": bool(
            getattr(args, "disable_classifier_oracle_per_family_flaml", False)
        ),
        "enable_classifier_conformal": bool(
            getattr(args, "enable_classifier_conformal", False)
        ),
        "classifier_conformal_alpha": float(
            getattr(args, "classifier_conformal_alpha", 0.10) or 0.10
        ),
        "classifier_conformal_calibration_fraction": float(
            getattr(args, "classifier_conformal_calibration_fraction", 0.25) or 0.25
        ),
        "classifier_conformal_min_calibration": int(
            getattr(args, "classifier_conformal_min_calibration", 20) or 20
        ),
        "classifier_conformal_output_sets": bool(
            getattr(args, "classifier_conformal_output_sets", False)
        ),
        "classifier_conformal_method": str(
            getattr(args, "classifier_conformal_method", "split") or "split"
        ).strip().lower(),
        "model_candidate_profile": str(getattr(args, "model_candidate_profile", "default") or "default"),
        "include_elastic_net_model": args.include_elastic_net_model,
        "include_rf_model": args.include_rf_model,
        "include_knn_model": args.include_knn_model,
        "include_svm_linear_model": getattr(args, "include_svm_linear_model", False),
        "include_dlda_model": getattr(args, "include_dlda_model", False),
        "include_nsc_model": bool(getattr(args, "include_nsc_model", False)),
        "include_pls_da_model": bool(getattr(args, "include_pls_da_model", False)),
        "include_gpc_model": bool(getattr(args, "include_gpc_model", False)),
        "include_nb_model": getattr(args, "include_nb_model", False),
        "include_vote_ensemble_model": getattr(args, "include_vote_ensemble_model", False),
        "include_rp_ensemble_model": bool(getattr(args, "include_rp_ensemble_model", False)),
        "include_dbda_model": bool(getattr(args, "include_dbda_model", False)),
        "include_gqda_model": bool(getattr(args, "include_gqda_model", False)),
        "include_bc_svm_linear_model": bool(getattr(args, "include_bc_svm_linear_model", False)),
        "include_sglnn_model": bool(getattr(args, "include_sglnn_model", False)),
        "include_xgb_model": args.include_xgb_model,
        "include_lgbm_model": bool(getattr(args, "include_lgbm_model", False)),
        "include_extra_tree_model": bool(getattr(args, "include_extra_tree_model", False)),
        "include_catboost_model": bool(getattr(args, "include_catboost_model", False)),
        "include_tabpfn_model": args.include_tabpfn_model,
        "enable_stage2_ratio_augmentation": bool(
            getattr(args, "enable_stage2_ratio_augmentation", False)
        ),
        "stage2_ratio_max_features": int(
            getattr(args, "stage2_ratio_max_features", 16) or 16
        ),
        "stage2_ratio_selection_method": str(
            getattr(args, "stage2_ratio_selection_method", "correlation") or "correlation"
        ),
        "stage2_ratio_epsilon": float(
            getattr(args, "stage2_ratio_epsilon", 1e-6) or 1e-6
        ),
        "enable_maqc_pairing": getattr(args, "enable_maqc_pairing", False),
        "maqc_fs_method_sets": list(getattr(args, "maqc_fs_method_sets", []) or ()),
        "maqc_pairing_all_configs": getattr(args, "maqc_pairing_all_configs", False),
        "maqc_pairing_min_improvement": getattr(args, "maqc_pairing_min_improvement", 0.0),
        "maqc_pairing_min_improvement_se_mult": getattr(args, "maqc_pairing_min_improvement_se_mult", 0.0),
        "enable_nestedcv_audit": getattr(args, "enable_nestedcv_audit", False),
        "nestedcv_audit_all_configs": getattr(args, "nestedcv_audit_all_configs", False),
        "nestedcv_min_n_train": getattr(args, "nestedcv_min_n_train", 80),
        "nestedcv_outer_splits": getattr(args, "nestedcv_outer_splits", 3),
        "nestedcv_outer_repeats": getattr(args, "nestedcv_outer_repeats", 2),
        "nestedcv_min_train_per_class": getattr(args, "nestedcv_min_train_per_class", 2),
        "nestedcv_seed_stride": getattr(args, "nestedcv_seed_stride", 997),
        "nestedcv_ci_level": getattr(args, "nestedcv_ci_level", 0.95),
        "task_timeout_sec": args.task_timeout_sec,
        "progress_stall_watchdog_sec": float(
            getattr(args, "progress_stall_watchdog_sec", 1800.0) or 0.0
        ),
        "quiet_worker_logs": args.quiet_worker_logs,
        "enable_shadow_evaluator": bool(getattr(args, "enable_shadow_evaluator", False)),
        "shadow_frozen_datasets": list(getattr(args, "shadow_frozen_datasets", []) or ()),
    }
