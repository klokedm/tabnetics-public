"""Translate pipeline options into a configured feature selector."""

from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, Optional, Sequence

from tabnetics.feature_selection.config import FeatureSelectorConfig

from ..grouped_identity import grouped_options


class SelectorFactory:
    """Translate pipeline options into a configured feature selector."""

    def _build_feature_selector(
        self,
        seed: int,
        enabled_methods: Sequence[str],
        dataset_name: str = "",
        selector_overrides: Optional[Dict[str, Any]] = None,
    ):
        FeatureSelector = self._selector_class()
        overrides = dict(selector_overrides or {})
        portfolio_size = int(
            max(
                1,
                overrides.get("fs_portfolio_size", getattr(self.config, "fs_portfolio_size", 5)),
            )
        )
        adaptive_enabled = bool(
            overrides.get(
                "fs_adaptive_portfolio_sizing_enabled",
                getattr(self.config, "fs_adaptive_portfolio_sizing_enabled", False),
            )
        )
        adaptive_min = overrides.get("fs_adaptive_size_min", getattr(self.config, "fs_adaptive_size_min", None))
        adaptive_max = overrides.get("fs_adaptive_size_max", getattr(self.config, "fs_adaptive_size_max", None))
        selection_strategy = str(
            overrides.get(
                "selection_strategy",
                getattr(self.config, "selection_strategy", "mnpo_portfolio"),
            )
            or "mnpo_portfolio"
        ).strip().lower()
        if selection_strategy not in {"mnpo_portfolio", "legacy_voting"}:
            selection_strategy = "mnpo_portfolio"
        copula_derandomize_runs = int(
            max(
                1,
                overrides.get(
                    "fs_copula_derandomize_runs",
                    getattr(self.config, "fs_copula_derandomize_runs", 1),
                )
                or 1,
            )
        )
        if adaptive_enabled and (adaptive_min is None or adaptive_max is None):
            # Val-7 compatibility: preserve adaptive sizing when bounds are omitted.
            default_min = int(max(1, portfolio_size - 2))
            default_max = int(max(portfolio_size, portfolio_size + 2))
            if adaptive_min is None:
                adaptive_min = int(default_min)
            if adaptive_max is None:
                adaptive_max = int(default_max)

        correlation_options = grouped_options(self.config)
        fs_cfg = getattr(self.config, "fs_config", None)
        if fs_cfg is not None and FeatureSelectorConfig is None and self.config.fs_correlation_mode == "grouped":
            raise ValueError("grouped_fs_config_unavailable")
        if fs_cfg is not None and FeatureSelectorConfig is not None:
            cfg_obj = copy.deepcopy(fs_cfg)
            try:
                # Run-level overrides remain owned by DFFSConfig / benchmark args.
                if self.config.fs_copula_vine_num_threads is not None:
                    cfg_obj.copula.copula_vine_num_threads = self.config.fs_copula_vine_num_threads
                setattr(cfg_obj, "random_state", int(seed))
                setattr(cfg_obj, "problem_type", "classification")
                for key, value in correlation_options.items():
                    setattr(cfg_obj, key, value)
                setattr(cfg_obj, "selection_strategy", str(selection_strategy))
                setattr(cfg_obj, "enabled_methods", set(enabled_methods))
                setattr(cfg_obj, "method_timeout_seconds", float(getattr(self.config, "fs_method_timeout_seconds", 0.0) or 0.0))
                setattr(
                    cfg_obj,
                    "method_max_rss_mb",
                    float(getattr(self.config, "fs_method_max_rss_mb", 0.0) or 0.0),
                )
                setattr(cfg_obj, "linear_svm_max_iter", int(getattr(self.config, "fs_linear_svm_max_iter", 10000) or 10000))
                setattr(cfg_obj, "parallel_n_jobs", int(getattr(self.config, "n_jobs", 1) or 1))
                methods_cfg = getattr(cfg_obj, "methods", None)
                if methods_cfg is not None:
                    setattr(
                        methods_cfg,
                        "mrmr_max_unique_pair_evaluations",
                        int(
                            getattr(
                                self.config,
                                "fs_mrmr_max_unique_pair_evaluations",
                                0,
                            )
                            or 0
                        ),
                    )
                    setattr(
                        methods_cfg,
                        "mrmr_max_runtime_seconds",
                        float(
                            getattr(self.config, "fs_mrmr_max_runtime_seconds", 0.0)
                            or 0.0
                        ),
                    )
                    setattr(
                        methods_cfg,
                        "mrmr_budget_fallback_mode",
                        str(
                            getattr(
                                self.config,
                                "fs_mrmr_budget_fallback_mode",
                                "empty",
                            )
                            or "empty"
                        ),
                    )
                stability_cfg = getattr(cfg_obj, "stability", None)
                if stability_cfg is not None:
                    setattr(
                        stability_cfg,
                        "stability_target_pfer",
                        float(getattr(self.config, "fs_stability_target_pfer", 1.0) or 1.0),
                    )
                mnpo_cfg = getattr(cfg_obj, "mnpo", None)
                if mnpo_cfg is not None:
                    setattr(mnpo_cfg, "oracle_fit_mode", self.config.fs_oracle_fit_mode)
                    setattr(mnpo_cfg, "grouped_lasso_policy", self.config.fs_grouped_lasso_policy)
                    setattr(mnpo_cfg, "skip_infeasible_grouped_copula", self.config.fs_skip_infeasible_grouped_copula)
                    setattr(
                        mnpo_cfg,
                        "inner_cv_splits",
                        int(getattr(self.config, "fs_inner_cv_splits", 3) or 3),
                    )
                    setattr(
                        mnpo_cfg,
                        "inner_cv_repeats",
                        int(getattr(self.config, "fs_inner_cv_repeats", 1) or 1),
                    )
                    setattr(mnpo_cfg, "mirror_descent_steps", 100)
                    setattr(mnpo_cfg, "portfolio_size", int(portfolio_size))
                    setattr(
                        mnpo_cfg,
                        "payoff_shrinkage_kappa",
                        float(getattr(self.config, "fs_payoff_shrinkage_kappa", 0.0) or 0.0),
                    )
                    oracle_cfg = getattr(mnpo_cfg, "oracle", None)
                    if oracle_cfg is not None:
                        setattr(
                            oracle_cfg,
                            "fold_preference_mode",
                            str(getattr(self.config, "fs_fold_preference_mode", "vote") or "vote"),
                        )
                        setattr(
                            oracle_cfg,
                            "use_conformal_efficiency",
                            bool(getattr(self.config, "fs_use_conformal_efficiency", False)),
                        )
                        setattr(
                            oracle_cfg,
                            "conformal_efficiency_method",
                            str(
                                getattr(self.config, "fs_conformal_efficiency_method", "split")
                                or "split"
                            ),
                        )
                        setattr(
                            oracle_cfg,
                            "oracle_weight_js_shrinkage",
                            bool(getattr(self.config, "fs_oracle_weight_js_shrinkage", False)),
                        )
                        setattr(
                            oracle_cfg,
                            "complexity_conditioning",
                            bool(getattr(self.config, "fs_oracle_complexity_conditioning", False)),
                        )
                return FeatureSelector.from_config(cfg_obj)
            except Exception as exc:
                if self.config.fs_correlation_mode == "grouped":
                    raise ValueError("grouped_fs_config_conversion_failed") from exc
                warnings.warn(
                    f"fs_config path failed ({exc}); falling back to legacy DFFSConfig->FeatureSelector mapping.",
                    RuntimeWarning,
                )

        return FeatureSelector(
            **correlation_options,
            n_bootstrap_iterations=3,
            random_state=seed,
            problem_type="classification",
            selection_strategy=str(selection_strategy),
            inner_cv_splits=int(getattr(self.config, "fs_inner_cv_splits", 3) or 3),
            inner_cv_repeats=int(getattr(self.config, "fs_inner_cv_repeats", 1) or 1),
            mirror_descent_steps=100,
            portfolio_size=int(portfolio_size),
            enabled_methods=list(enabled_methods),
            prefilter_mi_weight=float(getattr(self.config, "prefilter_mi_weight", 0.60) or 0.60),
            prefilter_f_weight=float(getattr(self.config, "prefilter_f_weight", 0.40) or 0.40),
            prefilter_union_enabled=bool(getattr(self.config, "prefilter_union_enabled", False)),
            prefilter_strategies=tuple(
                getattr(self.config, "prefilter_strategies", ("mi_ftest_blend",)) or ("mi_ftest_blend",)
            ),
            prefilter_nondefault_budget_fraction=float(
                getattr(self.config, "prefilter_nondefault_budget_fraction", 0.10) or 0.10
            ),
            prefilter_wsnr_enabled=bool(getattr(self.config, "prefilter_wsnr_enabled", False)),
            prefilter_data_domain=str(getattr(self.config, "prefilter_data_domain", "auto") or "auto"),
            prefilter_rnaseq_transform_enabled=bool(
                getattr(self.config, "prefilter_rnaseq_transform_enabled", True)
            ),
            prefilter_rnaseq_transform_force=bool(
                getattr(self.config, "prefilter_rnaseq_transform_force", False)
            ),
            prefilter_rnaseq_nb_lrt_enabled=bool(
                getattr(self.config, "prefilter_rnaseq_nb_lrt_enabled", False)
            ),
            prefilter_rnaseq_nb_lrt_alpha=float(
                getattr(self.config, "prefilter_rnaseq_nb_lrt_alpha", 0.10) or 0.10
            ),
            screening_enabled=bool(getattr(self.config, "screening_enabled", False)),
            screening_method=str(getattr(self.config, "screening_method", "none") or "none"),
            screening_pool_cap=int(getattr(self.config, "screening_pool_cap", 2000) or 2000),
            screening_stir_n_neighbors=int(getattr(self.config, "screening_stir_n_neighbors", 10) or 10),
            screening_stir_n_iter=int(getattr(self.config, "screening_stir_n_iter", 50) or 50),
            screening_stir_keep_fraction=float(
                getattr(self.config, "screening_stir_keep_fraction", 0.5) or 0.5
            ),
            screening_stir_min_features=int(getattr(self.config, "screening_stir_min_features", 20) or 20),
            screening_evalue_alpha=float(getattr(self.config, "screening_evalue_alpha", 0.20) or 0.20),
            screening_evalue_min_features=int(
                getattr(self.config, "screening_evalue_min_features", 20) or 20
            ),
            eval_models_enabled=bool(getattr(self.config, "eval_models_enabled", False)),
            eval_models=tuple(getattr(self.config, "eval_models", ("lr_l2", "linear_svc", "rf_small")) or ()),
            eval_aggregate=str(getattr(self.config, "eval_aggregate", "mean") or "mean"),
            eval_cvar_alpha=float(getattr(self.config, "eval_cvar_alpha", 0.33) or 0.33),
            performance_oracle_mode=str(getattr(self.config, "mnpo_performance_oracle_mode", "single") or "single"),
            portfolio_size_guard=str(getattr(self.config, "fs_portfolio_size_guard", "none") or "none"),
            mnpo_consensus_exclude_methods=list(getattr(self.config, "fs_mnpo_consensus_exclude_methods", ()) or ()),
            mnpo_consensus_exclude_protect_top_k=int(
                getattr(self.config, "fs_mnpo_consensus_exclude_protect_top_k", 0) or 0
            ),
            mnpo_include_legacy_consensus=bool(getattr(self.config, "fs_mnpo_include_legacy_consensus", True)),
            mnpo_include_majority_consensus=bool(getattr(self.config, "fs_mnpo_include_majority_consensus", True)),
            runtime_racing_enabled=bool(getattr(self.config, "fs_runtime_racing_enabled", False)),
            runtime_racing_proxy_splits=int(getattr(self.config, "fs_runtime_racing_proxy_splits", 1) or 1),
            runtime_racing_keep_fraction=float(getattr(self.config, "fs_runtime_racing_keep_fraction", 0.60) or 0.60),
            runtime_racing_min_candidates=int(getattr(self.config, "fs_runtime_racing_min_candidates", 4) or 4),
            runtime_racing_runtime_weight=float(
                getattr(self.config, "fs_runtime_racing_runtime_weight", 0.15) or 0.15
            ),
            runtime_racing_mode=str(getattr(self.config, "fs_runtime_racing_mode", "single_stage") or "single_stage"),
            runtime_racing_stages=int(getattr(self.config, "fs_runtime_racing_stages", 2) or 2),
            runtime_racing_confidence_bound=str(
                getattr(self.config, "fs_runtime_racing_confidence_bound", "none") or "none"
            ),
            runtime_racing_delta=float(getattr(self.config, "fs_runtime_racing_delta", 0.10) or 0.10),
            use_tritrust=self.config.use_tritrust,
            use_stability_oracle=self.config.use_stability_oracle,
            use_complexity_oracle=self.config.use_complexity_oracle,
            use_robust_oracle=self.config.use_robust_oracle,
            use_diversity_oracle=self.config.use_diversity_oracle,
            use_cvar=bool(getattr(self.config, "fs_use_cvar_oracle", False)),
            cvar_alpha=float(getattr(self.config, "fs_cvar_alpha", 0.33) or 0.33),
            oracle_weighting_mode=str(
                getattr(self.config, "fs_oracle_weighting_mode", "tritrust") or "tritrust"
            ),
            shapley_n_coalitions_max=int(
                getattr(self.config, "fs_shapley_n_coalitions_max", 4096) or 4096
            ),
            shapley_bayesian_shrinkage=bool(
                getattr(self.config, "fs_shapley_bayesian_shrinkage", False)
            ),
            shapley_bayesian_prior_strength=float(
                getattr(self.config, "fs_shapley_bayesian_prior_strength", 8.0) or 8.0
            ),
            use_interaction_oracle=bool(getattr(self.config, "fs_use_interaction_oracle", False)),
            interaction_oracle_min_n_train=int(
                getattr(self.config, "fs_interaction_oracle_min_n_train", 150) or 150
            ),
            interaction_oracle_pool_size_cap=int(
                getattr(self.config, "fs_interaction_oracle_pool_size_cap", 64) or 64
            ),
            interaction_oracle_pair_cap=int(
                getattr(self.config, "fs_interaction_oracle_pair_cap", 20000) or 20000
            ),
            use_ubayfs=bool(getattr(self.config, "fs_use_ubayfs_oracle", False)),
            ubayfs_n_bootstrap=int(getattr(self.config, "fs_ubayfs_n_bootstrap", 32) or 32),
            ubayfs_min_n=int(getattr(self.config, "fs_ubayfs_min_n", 100) or 100),
            ubayfs_prior_weight=float(getattr(self.config, "fs_ubayfs_prior_weight", 0.0) or 0.0),
            use_conformal_uq=bool(getattr(self.config, "fs_use_conformal_uq", False)),
            conformal_uq_alpha=float(getattr(self.config, "fs_conformal_uq_alpha", 0.10) or 0.10),
            conformal_uq_min_folds=int(getattr(self.config, "fs_conformal_uq_min_folds", 5) or 5),
            fold_preference_mode=str(
                getattr(self.config, "fs_fold_preference_mode", "vote") or "vote"
            ),
            use_conformal_efficiency=bool(
                getattr(self.config, "fs_use_conformal_efficiency", False)
            ),
            conformal_efficiency_method=str(
                getattr(self.config, "fs_conformal_efficiency_method", "split") or "split"
            ),
            oracle_weight_js_shrinkage=bool(
                getattr(self.config, "fs_oracle_weight_js_shrinkage", False)
            ),
            complexity_conditioning=bool(
                getattr(self.config, "fs_oracle_complexity_conditioning", False)
            ),
            payoff_shrinkage_kappa=float(
                getattr(self.config, "fs_payoff_shrinkage_kappa", 0.0) or 0.0
            ),
            use_tail_risk_oracle=False,
            tail_risk_alpha=float(getattr(self.config, "tail_risk_alpha", 0.33) or 0.33),
            use_regret_oracle=False,
            use_qre_smoothing=bool(getattr(self.config, "use_qre_smoothing", False)),
            qre_temperature_gamma=float(getattr(self.config, "qre_temperature_gamma", 1.0) or 1.0),
            use_oracle_redundancy_penalty=bool(getattr(self.config, "use_oracle_redundancy_penalty", False)),
            compute_tremble_sensitivity=bool(getattr(self.config, "compute_tremble_sensitivity", False)),
            diversity_oracle_mode=self.config.fs_diversity_oracle_mode,
            oracle_fit_mode=self.config.fs_oracle_fit_mode,
            grouped_lasso_policy=self.config.fs_grouped_lasso_policy,
            skip_infeasible_grouped_copula=self.config.fs_skip_infeasible_grouped_copula,
            diversity_redundancy_weight=self.config.fs_diversity_redundancy_weight,
            diversity_complementarity_weight=self.config.fs_diversity_complementarity_weight,
            performance_balanced_weight=self.config.fs_performance_balanced_weight,
            performance_macro_f1_weight=self.config.fs_performance_macro_f1_weight,
            performance_use_adaptive_imbalance=self.config.fs_performance_use_adaptive_imbalance,
            performance_imbalance_ratio_trigger=self.config.fs_performance_imbalance_ratio_trigger,
            performance_min_classes_for_adaptive=self.config.fs_performance_min_classes_for_adaptive,
            rank_aggregation_mode=self.config.fs_rank_aggregation_mode,
            wrapper_refine_enabled=self.config.fs_wrapper_refine_enabled,
            wrapper_refine_top_k=self.config.fs_wrapper_refine_top_k,
            wrapper_refine_max_add=self.config.fs_wrapper_refine_max_add,
            wrapper_refine_min_gain=self.config.fs_wrapper_refine_min_gain,
            adaptive_portfolio_sizing_enabled=bool(adaptive_enabled),
            adaptive_size_min=adaptive_min,
            adaptive_size_max=adaptive_max,
            adaptive_sizing_variance_penalty=bool(
                getattr(self.config, "fs_adaptive_sizing_variance_penalty", False)
            ),
            adaptive_sizing_variance_penalty_strength=float(
                getattr(self.config, "fs_adaptive_sizing_variance_penalty_strength", 0.5) or 0.5
            ),
            # T-R-266: Pareto-front portfolio sizing.
            pareto_portfolio_sizing_enabled=bool(
                getattr(self.config, "fs_pareto_portfolio_sizing_enabled", False)
            ),
            # T-R-271: stability-weighted portfolio aggregation.
            stability_weighted_aggregation_enabled=bool(
                getattr(self.config, "fs_stability_weighted_aggregation_enabled", False)
            ),
            mnpo_paradigm_aware_prior_enabled=bool(
                getattr(self.config, "fs_mnpo_paradigm_aware_prior_enabled", False)
            ),
            mnpo_interaction_floor=float(
                getattr(self.config, "fs_mnpo_interaction_floor", 0.12) or 0.12
            ),
            rashomon_enabled=bool(getattr(self.config, "fs_rashomon_enabled", False)),
            rashomon_max_models=int(getattr(self.config, "fs_rashomon_max_models", 12) or 12),
            rashomon_score_tolerance=float(
                getattr(self.config, "fs_rashomon_score_tolerance", 0.01) or 0.01
            ),
            ova_negative_ratio=self.config.fs_ova_negative_ratio,
            ova_min_classes=self.config.fs_ova_min_classes,
            ova_min_pos_samples=self.config.fs_ova_min_pos_samples,
            ova_class_weight_mode=self.config.fs_ova_class_weight_mode,
            ova_aggregation_mode=self.config.fs_ova_aggregation_mode,
            ova_aggregation_p=self.config.fs_ova_aggregation_p,
            ova_linear_backend=self.config.fs_ova_linear_backend,
            ova_enable_calibration=bool(getattr(self.config, "fs_ova_enable_calibration", False)),
            ova_calibration_cv=int(getattr(self.config, "fs_ova_calibration_cv", 3) or 3),
            ecoc_min_classes=self.config.fs_ecoc_min_classes,
            ecoc_max_ovo_pairs=self.config.fs_ecoc_max_ovo_pairs,
            ecoc_random_code_bits=self.config.fs_ecoc_random_code_bits,
            ecoc_class_complexity_weight=self.config.fs_ecoc_class_complexity_weight,
            ecoc_include_ova_tasks=self.config.fs_ecoc_include_ova_tasks,
            ecoc_negative_ratio=self.config.fs_ecoc_negative_ratio,
            joint_multiclass_min_classes=self.config.fs_joint_multiclass_min_classes,
            joint_multiclass_max_features=self.config.fs_joint_multiclass_max_features,
            joint_multiclass_path_grid_size=self.config.fs_joint_multiclass_path_grid_size,
            joint_multiclass_min_c=self.config.fs_joint_multiclass_min_c,
            joint_multiclass_max_c=self.config.fs_joint_multiclass_max_c,
            joint_multiclass_l1_ratio=self.config.fs_joint_multiclass_l1_ratio,
            joint_multiclass_univariate_blend=self.config.fs_joint_multiclass_univariate_blend,
            dove_min_classes=int(getattr(self.config, "fs_dove_min_classes", 3) or 3),
            dove_max_pairs_per_class=int(getattr(self.config, "fs_dove_max_pairs_per_class", 4) or 4),
            dove_path_grid_size=int(getattr(self.config, "fs_dove_path_grid_size", 5) or 5),
            dove_specificity_weight=float(getattr(self.config, "fs_dove_specificity_weight", 0.35) or 0.35),
            dove_minority_boost=float(getattr(self.config, "fs_dove_minority_boost", 0.50) or 0.50),
            sparse_multinomial_min_classes=int(
                getattr(self.config, "fs_sparse_multinomial_min_classes", 3) or 3
            ),
            sparse_multinomial_max_features=int(
                getattr(self.config, "fs_sparse_multinomial_max_features", 320) or 320
            ),
            sparse_multinomial_path_grid_size=int(
                getattr(self.config, "fs_sparse_multinomial_path_grid_size", 6) or 6
            ),
            sparse_multinomial_min_c=float(getattr(self.config, "fs_sparse_multinomial_min_c", 0.05) or 0.05),
            sparse_multinomial_max_c=float(getattr(self.config, "fs_sparse_multinomial_max_c", 1.6) or 1.6),
            sparse_multinomial_backend=str(
                getattr(self.config, "fs_sparse_multinomial_backend", "mixed") or "mixed"
            ),
            sparse_multinomial_l1_ratio=float(
                getattr(self.config, "fs_sparse_multinomial_l1_ratio", 0.70) or 0.70
            ),
            sparse_multinomial_univariate_blend=float(
                getattr(self.config, "fs_sparse_multinomial_univariate_blend", 0.20) or 0.20
            ),
            sparse_multinomial_max_iter=int(
                getattr(self.config, "fs_sparse_multinomial_max_iter", 5000) or 5000
            ),
            sparse_multinomial_screening_mode=self._screening_mode(
                getattr(self.config, "fs_sparse_multinomial_screening_mode", "none"),
                warn_deprecated=True,
            ),
            sparse_multinomial_screening_keep_fraction=float(
                getattr(self.config, "fs_sparse_multinomial_screening_keep_fraction", 1.0) or 1.0
            ),
            sparse_multinomial_screening_min_features=int(
                getattr(self.config, "fs_sparse_multinomial_screening_min_features", 64) or 64
            ),
            sparse_multinomial_screening_fallback_on_failure=bool(
                getattr(self.config, "fs_sparse_multinomial_screening_fallback_on_failure", True)
            ),
            nsc_shrinkage_grid_size=int(
                getattr(self.config, "fs_nsc_shrinkage_grid_size", 6) or 6
            ),
            nsc_min_classes=int(
                getattr(self.config, "fs_nsc_min_classes", 3) or 3
            ),
            nsc_thresholding_mode=str(
                getattr(self.config, "fs_nsc_thresholding_mode", "soft") or "soft"
            ),
            nsc_order_quantile=float(
                getattr(self.config, "fs_nsc_order_quantile", 0.75) or 0.75
            ),
            nsc_deep_shrinkage_search=bool(
                getattr(self.config, "fs_nsc_deep_shrinkage_search", False)
            ),
            class_pareto_min_classes=int(
                getattr(self.config, "fs_class_pareto_min_classes", 3) or 3
            ),
            class_pareto_top_per_class=int(
                getattr(self.config, "fs_class_pareto_top_per_class", 64) or 64
            ),
            class_pareto_global_fraction=float(
                getattr(self.config, "fs_class_pareto_global_fraction", 0.40) or 0.40
            ),
            class_pareto_minority_boost=float(
                getattr(self.config, "fs_class_pareto_minority_boost", 0.50) or 0.50
            ),
            class_pareto_kw_weight=float(
                getattr(self.config, "fs_class_pareto_kw_weight", 0.25) or 0.25
            ),
            sdr_min_classes=int(
                getattr(self.config, "fs_sdr_min_classes", 3) or 3
            ),
            sdr_prefilter_max_features=int(
                getattr(self.config, "fs_sdr_prefilter_max_features", 512) or 512
            ),
            sdr_n_components=int(
                getattr(self.config, "fs_sdr_n_components", 3) or 3
            ),
            sdr_covariance_ridge=float(
                getattr(self.config, "fs_sdr_covariance_ridge", 1e-3) or 1e-3
            ),
            per_class_quota_enabled=bool(
                getattr(self.config, "fs_per_class_quota_enabled", False)
            ),
            per_class_quota_min_per_class=int(
                getattr(self.config, "fs_per_class_quota_min_per_class", 1) or 1
            ),
            per_class_quota_max_fraction=float(
                getattr(self.config, "fs_per_class_quota_max_fraction", 0.60) or 0.60
            ),
            hsic_lasso_alpha=float(
                getattr(self.config, "fs_hsic_lasso_alpha", 0.01) or 0.01
            ),
            hsic_lasso_prefilter_max_features=int(
                getattr(self.config, "fs_hsic_lasso_prefilter_max_features", 128) or 128
            ),
            hsic_lasso_feature_sigma=float(
                getattr(self.config, "fs_hsic_lasso_feature_sigma", 0.0) or 0.0
            ),
            hsic_lasso_target_sigma=float(
                getattr(self.config, "fs_hsic_lasso_target_sigma", 0.0) or 0.0
            ),
            hsic_lasso_relevance_blend=float(
                getattr(self.config, "fs_hsic_lasso_relevance_blend", 0.20) or 0.20
            ),
            hsic_lasso_max_iter=int(
                getattr(self.config, "fs_hsic_lasso_max_iter", 4000) or 4000
            ),
            hsic_lasso_preallocate_design=getattr(self.config, "fs_hsic_lasso_preallocate_design", False),
            mrmr_mi_redundancy_enabled=bool(
                getattr(self.config, "fs_mrmr_mi_redundancy_enabled", False)
            ),
            mrmr_mi_n_bins=int(getattr(self.config, "fs_mrmr_mi_n_bins", 8) or 8),
            mrmr_max_unique_pair_evaluations=int(
                getattr(self.config, "fs_mrmr_max_unique_pair_evaluations", 0) or 0
            ),
            mrmr_max_runtime_seconds=float(
                getattr(self.config, "fs_mrmr_max_runtime_seconds", 0.0) or 0.0
            ),
            mrmr_budget_fallback_mode=str(
                getattr(self.config, "fs_mrmr_budget_fallback_mode", "empty")
                or "empty"
            ),
            cmim_min_samples=int(getattr(self.config, "fs_cmim_min_samples", 60) or 60),
            cmim_n_bins=int(getattr(self.config, "fs_cmim_n_bins", 8) or 8),
            fcbf_n_bins=int(getattr(self.config, "fs_fcbf_n_bins", 8) or 8),
            ipss_path_grid_size=self.config.fs_ipss_path_grid_size,
            ipss_min_c=self.config.fs_ipss_min_c,
            ipss_max_c=self.config.fs_ipss_max_c,
            ipss_target_fdr=self.config.fs_ipss_target_fdr,
            ipss_null_shuffle_rounds=self.config.fs_ipss_null_shuffle_rounds,
            ipss_use_eats_threshold=self.config.fs_ipss_use_eats_threshold,
            ipss_eats_exclusion_quantile=self.config.fs_ipss_eats_exclusion_quantile,
            ipss_eats_min_threshold=self.config.fs_ipss_eats_min_threshold,
            ipss_importance_model=self.config.fs_ipss_importance_model,
            ipss_gate_min_classes=int(getattr(self.config, "fs_ipss_gate_min_classes", 0) or 0),
            ipss_gate_min_p_over_n=float(getattr(self.config, "fs_ipss_gate_min_p_over_n", 0.0) or 0.0),
            ktsp_k_pairs=16,
            mrmr_redundancy_weight=0.55,
            stability_selection_threshold=0.6,
            stability_threshold_method=str(
                getattr(self.config, "fs_stability_threshold_method", "fixed") or "fixed"
            ),
            stability_target_pfer=float(
                getattr(self.config, "fs_stability_target_pfer", 1.0) or 1.0
            ),
            stability_subsample_fraction=0.5,
            stability_use_loss_guided_validation=self.config.fs_stability_use_loss_guided_validation,
            stability_validation_fraction=self.config.fs_stability_validation_fraction,
            stability_validation_quantile=self.config.fs_stability_validation_quantile,
            stability_validation_min_samples=self.config.fs_stability_validation_min_samples,
            method_timeout_seconds=float(getattr(self.config, "fs_method_timeout_seconds", 0.0) or 0.0),
            method_max_rss_mb=float(
                getattr(self.config, "fs_method_max_rss_mb", 0.0) or 0.0
            ),
            linear_svm_max_iter=int(getattr(self.config, "fs_linear_svm_max_iter", 10000) or 10000),
            cluster_stability_corr_threshold=self.config.fs_cluster_stability_corr_threshold,
            cluster_stability_max_per_cluster=self.config.fs_cluster_stability_max_per_cluster,
            cluster_stability_min_cluster_freq=self.config.fs_cluster_stability_min_cluster_freq,
            copula_knockoff_draws=self.config.fs_copula_knockoff_draws,
            copula_vine_num_threads=self.config.fs_copula_vine_num_threads,
            copula_alpha_kn=self.config.fs_copula_alpha_kn,
            copula_alpha_ebh=self.config.fs_copula_alpha_ebh,
            copula_truncation_level=self.config.fs_copula_truncation_level,
            copula_generator=str(getattr(self.config, "fs_copula_generator", "copula") or "copula"),
            copula_deepdrk_latent_fraction=float(
                getattr(self.config, "fs_copula_deepdrk_latent_fraction", 0.35) or 0.35
            ),
            copula_deepdrk_noise_scale=float(
                getattr(self.config, "fs_copula_deepdrk_noise_scale", 1.0) or 1.0
            ),
            copula_derandomize_runs=int(copula_derandomize_runs),
            copula_stabilizer_runs=self.config.fs_copula_stabilizer_runs,
            copula_stabilizer_use_ebh=self.config.fs_copula_stabilizer_use_ebh,
            copula_stabilizer_seed_stride=self.config.fs_copula_stabilizer_seed_stride,
            copula_reuse_fitted_vine=getattr(self.config, "fs_copula_reuse_fitted_vine", False),
            importance_uq_enabled=bool(getattr(self.config, "fs_importance_uq_enabled", False)),
            importance_uq_min_cv_folds=int(getattr(self.config, "fs_importance_uq_min_cv_folds", 3) or 3),
            group_sparse_lasso_alpha=float(
                getattr(self.config, "fs_group_sparse_lasso_alpha", 0.1) or 0.1
            ),
            group_sparse_lasso_distance_threshold=float(
                getattr(self.config, "fs_group_sparse_lasso_distance_threshold", 0.7) or 0.7
            ),
            pathway_group_sparse_lasso_n_groups=int(
                getattr(self.config, "fs_pathway_group_sparse_lasso_n_groups", 50) or 50
            ),
            pathway_group_sparse_lasso_max_group_size=int(
                getattr(self.config, "fs_pathway_group_sparse_lasso_max_group_size", 50) or 50
            ),
            decorrelated_stability_eps=self.config.fs_decorrelated_stability_eps,
            iterative_pruning_pool_factor=self.config.fs_iterative_pruning_pool_factor,
            iterative_pruning_max_rounds=self.config.fs_iterative_pruning_max_rounds,
            iterative_pruning_min_improvement=self.config.fs_iterative_pruning_min_improvement,
            iterative_pruning_max_cumulative_loss=float(
                getattr(self.config, "fs_iterative_pruning_max_cumulative_loss", 0.02) or 0.02
            ),
            iterative_pruning_redundancy_weight=self.config.fs_iterative_pruning_redundancy_weight,
            iterative_pruning_bounded_prefilter_cap=self.config.fs_iterative_pruning_bounded_prefilter_cap,
            iterative_pruning_bounded_candidate_fraction=self.config.fs_iterative_pruning_bounded_candidate_fraction,
            iterative_pruning_bounded_min_candidates=self.config.fs_iterative_pruning_bounded_min_candidates,
            iterative_pruning_bounded_max_evaluations=self.config.fs_iterative_pruning_bounded_max_evaluations,
            iterative_pruning_bounded_max_runtime_seconds=self.config.fs_iterative_pruning_bounded_max_runtime_seconds,
            iterative_pruning_bounded_enable_class_gating=self.config.fs_iterative_pruning_bounded_enable_class_gating,
            iterative_pruning_bounded_multiclass_scale=self.config.fs_iterative_pruning_bounded_multiclass_scale,
            iterative_pruning_bounded_imbalance_trigger=self.config.fs_iterative_pruning_bounded_imbalance_trigger,
            iterative_pruning_bounded_imbalance_scale=self.config.fs_iterative_pruning_bounded_imbalance_scale,
            iterative_pruning_bounded_use_cpss_overlay=bool(
                getattr(self.config, "fs_iterative_pruning_bounded_use_cpss_overlay", False)
            ),
            iterative_pruning_bounded_cpss_pairs=int(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_pairs", 4) or 4
            ),
            iterative_pruning_bounded_cpss_stability_threshold=float(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_stability_threshold", 0.60) or 0.60
            ),
            iterative_pruning_bounded_cpss_min_stable_features=int(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_min_stable_features", 2) or 2
            ),
            iterative_pruning_bounded_cpss_min_jaccard=float(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_min_jaccard", 0.35) or 0.35
            ),
            iterative_pruning_bounded_cpss_max_score_drop=float(
                getattr(self.config, "fs_iterative_pruning_bounded_cpss_max_score_drop", 0.005) or 0.005
            ),
            iterative_pruning_class_pareto_prefilter_enabled=bool(
                getattr(self.config, "fs_iterative_pruning_class_pareto_prefilter_enabled", False)
            ),
            iterative_pruning_class_pareto_min_classes=int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_min_classes", 3) or 3
            ),
            iterative_pruning_class_pareto_top_per_class=int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_top_per_class", 64) or 64
            ),
            iterative_pruning_class_pareto_global_fraction=float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_global_fraction", 0.40) or 0.40
            ),
            iterative_pruning_class_pareto_minority_boost=float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_minority_boost", 0.50) or 0.50
            ),
            iterative_pruning_class_pareto_stability_gate_enabled=bool(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_gate_enabled", False)
            ),
            iterative_pruning_class_pareto_stability_subsamples=int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_subsamples", 6) or 6
            ),
            iterative_pruning_class_pareto_stability_fraction=float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_fraction", 0.70) or 0.70
            ),
            iterative_pruning_class_pareto_stability_threshold=float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_threshold", 0.55) or 0.55
            ),
            iterative_pruning_class_pareto_stability_min_overlap=float(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_min_overlap", 0.50) or 0.50
            ),
            iterative_pruning_class_pareto_stability_min_stable_features=int(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_min_stable_features", 4) or 4
            ),
            iterative_pruning_class_pareto_stability_fallback_on_failure=bool(
                getattr(self.config, "fs_iterative_pruning_class_pareto_stability_fallback_on_failure", True)
            ),
            decorrelated_stability_min_max_abs_corr=float(
                getattr(self.config, "fs_decorrelated_stability_min_max_abs_corr", 0.0) or 0.0
            ),
            parallel_n_jobs=int(getattr(self.config, "n_jobs", 1) or 1),
        )
