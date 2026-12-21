"""Configuration cloning and the opt-in benchmark ablation sets."""

from __future__ import annotations

from typing import Any, List, Tuple

from tabnetics.pipeline.pipeline import ClassificationConfig, DFFSConfig, DistributionFitterConfig

from .profile_resolution import _parse_csv_or_space_list


def _build_ablation_configs(base: DFFSConfig, profile: str) -> List[Tuple[str, DFFSConfig]]:
    if profile == "none":
        return [("baseline", base)]

    cfgs: List[Tuple[str, DFFSConfig]] = [("baseline", base)]

    def mk(name: str, **kwargs: Any) -> None:
        cfg = clone_config(base)
        for key, value in kwargs.items():
            apply_config_override(cfg, key, value)
        cfgs.append((name, cfg))

    mk("no_cdf_transform", apply_cdf_transform=False)
    mk("no_cdf_reliability_gate", cdf_reliability_gate=False)
    mk("no_low_gof_downweight", low_gof_downweighting=False)
    mk("df_no_support_filter", dist_config__use_support_filtering=False)
    mk("df_no_robust", dist_config__robust_mode=False)
    mk("df_no_lrt", dist_config__use_lrt=False)
    mk("fs_no_rank_prefilter", use_rank_prefilter=False)
    mk("fs_baseline_core", enabled_methods=("gradient_boosting", "linear_svm", "mutual_information", "anova_f"))
    if "wmw_auc" in base.enabled_methods:
        mk(
            "fs_no_wmw_auc",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "wmw_auc"),
        )
    else:
        mk(
            "fs_add_wmw_auc",
            enabled_methods=tuple(list(base.enabled_methods) + ["wmw_auc"]),
        )
    if "ktsp" in base.enabled_methods:
        mk("fs_no_ktsp", enabled_methods=tuple(m for m in base.enabled_methods if m != "ktsp"))
    else:
        mk("fs_add_ktsp", enabled_methods=tuple(list(base.enabled_methods) + ["ktsp"]))
    if "stability_subsample" in base.enabled_methods:
        mk(
            "fs_no_stability_subsample",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "stability_subsample"),
        )
        if base.fs_stability_use_loss_guided_validation:
            mk(
                "fs_disable_loss_guided_stability",
                fs_stability_use_loss_guided_validation=False,
            )
        else:
            mk(
                "fs_enable_loss_guided_stability",
                fs_stability_use_loss_guided_validation=True,
            )
    else:
        mk(
            "fs_add_stability_subsample",
            enabled_methods=tuple(list(base.enabled_methods) + ["stability_subsample"]),
        )
    rank_mode = str(getattr(base, "fs_rank_aggregation_mode", "none")).strip().lower()
    if rank_mode in {"borda", "rra"}:
        mk("fs_disable_rank_aggregation", fs_rank_aggregation_mode="none")
        alt_mode = "rra" if rank_mode == "borda" else "borda"
        mk(f"fs_switch_rank_aggregation_{alt_mode}", fs_rank_aggregation_mode=alt_mode)
    else:
        mk("fs_enable_rank_aggregation_borda", fs_rank_aggregation_mode="borda")
    if bool(base.fs_wrapper_refine_enabled):
        mk("fs_disable_wrapper_refine", fs_wrapper_refine_enabled=False)
    else:
        mk("fs_enable_wrapper_refine", fs_wrapper_refine_enabled=True)
    if "ova_ensemble" in base.enabled_methods:
        mk(
            "fs_no_ova_ensemble",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "ova_ensemble"),
        )
    else:
        mk(
            "fs_add_ova_ensemble",
            enabled_methods=tuple(list(base.enabled_methods) + ["ova_ensemble"]),
        )
    if "ecoc_class_aware" in base.enabled_methods:
        mk(
            "fs_no_ecoc_class_aware",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "ecoc_class_aware"),
        )
    else:
        mk(
            "fs_add_ecoc_class_aware",
            enabled_methods=tuple(list(base.enabled_methods) + ["ecoc_class_aware"]),
        )
    if "joint_multiclass_support" in base.enabled_methods:
        mk(
            "fs_no_joint_multiclass_support",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "joint_multiclass_support"),
        )
    else:
        mk(
            "fs_add_joint_multiclass_support",
            enabled_methods=tuple(list(base.enabled_methods) + ["joint_multiclass_support"]),
        )
    if "dove_class_specific" in base.enabled_methods:
        mk(
            "fs_no_dove_class_specific",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "dove_class_specific"),
        )
    else:
        mk(
            "fs_add_dove_class_specific",
            enabled_methods=tuple(list(base.enabled_methods) + ["dove_class_specific"]),
        )
    if "sparse_multinomial" in base.enabled_methods:
        mk(
            "fs_no_sparse_multinomial",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "sparse_multinomial"),
        )
    else:
        mk(
            "fs_add_sparse_multinomial",
            enabled_methods=tuple(list(base.enabled_methods) + ["sparse_multinomial"]),
        )
    if "nearest_shrunken_centroid" in base.enabled_methods:
        mk(
            "fs_no_nearest_shrunken_centroid",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "nearest_shrunken_centroid"),
        )
    else:
        mk(
            "fs_add_nearest_shrunken_centroid",
            enabled_methods=tuple(list(base.enabled_methods) + ["nearest_shrunken_centroid"]),
        )
    if "class_pareto_front" in base.enabled_methods:
        mk(
            "fs_no_class_pareto_front",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "class_pareto_front"),
        )
    else:
        mk(
            "fs_add_class_pareto_front",
            enabled_methods=tuple(list(base.enabled_methods) + ["class_pareto_front"]),
        )
    if "hsic_lasso" in base.enabled_methods:
        mk(
            "fs_no_hsic_lasso",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "hsic_lasso"),
        )
    else:
        mk(
            "fs_add_hsic_lasso",
            enabled_methods=tuple(list(base.enabled_methods) + ["hsic_lasso"]),
        )
    if "tigress_stability" in base.enabled_methods:
        mk(
            "fs_no_tigress_stability",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "tigress_stability"),
        )
    else:
        mk(
            "fs_add_tigress_stability",
            enabled_methods=tuple(list(base.enabled_methods) + ["tigress_stability"]),
        )
    if "ipss" in base.enabled_methods:
        mk(
            "fs_no_ipss",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "ipss"),
        )
    else:
        mk(
            "fs_add_ipss",
            enabled_methods=tuple(list(base.enabled_methods) + ["ipss"]),
        )
    if "cluster_stability" in base.enabled_methods:
        mk(
            "fs_no_cluster_stability",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "cluster_stability"),
        )
    else:
        mk(
            "fs_add_cluster_stability",
            enabled_methods=tuple(list(base.enabled_methods) + ["cluster_stability"]),
        )
    if "decorrelated_stability" in base.enabled_methods:
        mk(
            "fs_no_decorrelated_stability",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "decorrelated_stability"),
        )
    else:
        mk(
            "fs_add_decorrelated_stability",
            enabled_methods=tuple(list(base.enabled_methods) + ["decorrelated_stability"]),
        )
    if "subspace_stability" in base.enabled_methods:
        mk(
            "fs_no_subspace_stability",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "subspace_stability"),
        )
    else:
        mk(
            "fs_add_subspace_stability",
            enabled_methods=tuple(list(base.enabled_methods) + ["subspace_stability"]),
        )
    if "iterative_redundancy_pruning" in base.enabled_methods:
        mk(
            "fs_no_iterative_redundancy_pruning",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "iterative_redundancy_pruning"),
        )
    else:
        mk(
            "fs_add_iterative_redundancy_pruning",
            enabled_methods=tuple(list(base.enabled_methods) + ["iterative_redundancy_pruning"]),
        )
    if "iterative_redundancy_pruning_bounded" in base.enabled_methods:
        mk(
            "fs_no_iterative_redundancy_pruning_bounded",
            enabled_methods=tuple(m for m in base.enabled_methods if m != "iterative_redundancy_pruning_bounded"),
        )
        if bool(getattr(base, "fs_iterative_pruning_bounded_use_cpss_overlay", False)):
            mk(
                "fs_disable_iterative_pruning_bounded_cpss_overlay",
                fs_iterative_pruning_bounded_use_cpss_overlay=False,
            )
        else:
            mk(
                "fs_enable_iterative_pruning_bounded_cpss_overlay",
                fs_iterative_pruning_bounded_use_cpss_overlay=True,
            )
        if bool(getattr(base, "fs_iterative_pruning_class_pareto_prefilter_enabled", False)):
            mk(
                "fs_disable_iterative_pruning_class_pareto_prefilter",
                fs_iterative_pruning_class_pareto_prefilter_enabled=False,
            )
        else:
            mk(
                "fs_enable_iterative_pruning_class_pareto_prefilter",
                fs_iterative_pruning_class_pareto_prefilter_enabled=True,
            )
        if bool(getattr(base, "fs_iterative_pruning_class_pareto_stability_gate_enabled", False)):
            mk(
                "fs_disable_iterative_pruning_class_pareto_stability_gate",
                fs_iterative_pruning_class_pareto_stability_gate_enabled=False,
            )
        else:
            mk(
                "fs_enable_iterative_pruning_class_pareto_stability_gate",
                fs_iterative_pruning_class_pareto_stability_gate_enabled=True,
            )
    else:
        mk(
            "fs_add_iterative_redundancy_pruning_bounded",
            enabled_methods=tuple(list(base.enabled_methods) + ["iterative_redundancy_pruning_bounded"]),
        )
    if "copula_knockoff" in base.enabled_methods:
        if base.fs_copula_stabilizer_runs > 1 or base.fs_copula_stabilizer_use_ebh:
            mk(
                "fs_disable_copula_stabilizer",
                fs_copula_stabilizer_runs=1,
                fs_copula_stabilizer_use_ebh=False,
            )
        else:
            mk(
                "fs_enable_copula_stabilizer",
                fs_copula_stabilizer_runs=3,
                fs_copula_stabilizer_use_ebh=True,
            )
    if bool(getattr(base, "fs_runtime_racing_enabled", False)):
        mk("fs_disable_runtime_racing", fs_runtime_racing_enabled=False)
    else:
        mk("fs_enable_runtime_racing", fs_runtime_racing_enabled=True)
    mk("fs_no_tritrust", use_tritrust=False)

    if profile == "full":
        mk("no_df_block", apply_cdf_transform=False, low_gof_downweighting=False)
        mk(
            "minimal_stack",
            apply_cdf_transform=False,
            use_rank_prefilter=False,
            enabled_methods=("gradient_boosting", "linear_svm", "mutual_information", "anova_f"),
            use_tritrust=False,
        )

    return cfgs


def clone_config(cfg: DFFSConfig) -> DFFSConfig:
    dist = DistributionFitterConfig(
        robust_mode=cfg.dist_config.robust_mode,
        use_adaptive_strategy=cfg.dist_config.use_adaptive_strategy,
        use_lrt=cfg.dist_config.use_lrt,
        use_cv=cfg.dist_config.use_cv,
        compute_budget=cfg.dist_config.compute_budget,
        use_support_filtering=cfg.dist_config.use_support_filtering,
        rejection_gate=cfg.dist_config.rejection_gate,
        rejection_p_threshold=cfg.dist_config.rejection_p_threshold,
        confidence_margin=cfg.dist_config.confidence_margin,
        family_set=str(getattr(cfg.dist_config, "family_set", "v6") or "v6"),
        compute_ad=bool(getattr(cfg.dist_config, "compute_ad", False)),
        ad_bootstrap_samples=int(getattr(cfg.dist_config, "ad_bootstrap_samples", 0) or 0),
        compute_qq_pp=bool(getattr(cfg.dist_config, "compute_qq_pp", False)),
        compute_dip=bool(getattr(cfg.dist_config, "compute_dip", True)),
        dip_hist_bins=int(getattr(cfg.dist_config, "dip_hist_bins", 40) or 40),
        interval_likelihood=bool(getattr(cfg.dist_config, "interval_likelihood", False)),
        interval_delta_override=float(getattr(cfg.dist_config, "interval_delta_override", 0.0) or 0.0),
        use_lmoment_prescreen=bool(getattr(cfg.dist_config, "use_lmoment_prescreen", False)),
        lmoment_prescreen_max_candidates=int(
            getattr(cfg.dist_config, "lmoment_prescreen_max_candidates", 0) or 0
        ),
        flex_family_distinct_gate_enabled=bool(
            getattr(cfg.dist_config, "flex_family_distinct_gate_enabled", False)
        ),
        flex_family_min_distinct=int(getattr(cfg.dist_config, "flex_family_min_distinct", 15) or 15),
        flex_family_retention_margin=float(
            getattr(cfg.dist_config, "flex_family_retention_margin", 0.0) or 0.0
        ),
        estimator=str(getattr(cfg.dist_config, "estimator", "mle") or "mle"),
        mps_maxiter=int(getattr(cfg.dist_config, "mps_maxiter", 250) or 250),
        mps_tol=float(getattr(cfg.dist_config, "mps_tol", 1e-6) or 1e-6),
        compute_crps=bool(getattr(cfg.dist_config, "compute_crps", False)),
        crps_mc_samples=int(getattr(cfg.dist_config, "crps_mc_samples", 96) or 96),
        crps_data_subsample=int(getattr(cfg.dist_config, "crps_data_subsample", 256) or 256),
        compute_crps_uq_decomposition=bool(getattr(cfg.dist_config, "compute_crps_uq_decomposition", False)),
        mnpo_use_tritrust=bool(getattr(cfg.dist_config, "mnpo_use_tritrust", True)),
        mnpo_include_crps=bool(getattr(cfg.dist_config, "mnpo_include_crps", False)),
        mnpo_include_preq=bool(getattr(cfg.dist_config, "mnpo_include_preq", False)),
        mnpo_use_tail_risk_oracle=False,
        mnpo_tail_risk_alpha=float(getattr(cfg.dist_config, "mnpo_tail_risk_alpha", 0.33) or 0.33),
        mnpo_use_qre_smoothing=bool(getattr(cfg.dist_config, "mnpo_use_qre_smoothing", False)),
        mnpo_qre_temperature_gamma=float(getattr(cfg.dist_config, "mnpo_qre_temperature_gamma", 1.0) or 1.0),
        mnpo_use_oracle_redundancy_penalty=bool(getattr(cfg.dist_config, "mnpo_use_oracle_redundancy_penalty", False)),
        mnpo_compute_tremble_sensitivity=bool(getattr(cfg.dist_config, "mnpo_compute_tremble_sensitivity", False)),
        preq_holdout_fraction=float(getattr(cfg.dist_config, "preq_holdout_fraction", 0.20) or 0.20),
        preq_min_train=int(getattr(cfg.dist_config, "preq_min_train", 20) or 20),
        preq_max_test_points=int(getattr(cfg.dist_config, "preq_max_test_points", 128) or 128),
        random_state=getattr(cfg.dist_config, "random_state", None),
    )
    return DFFSConfig(
        random_seed=cfg.random_seed,
        test_size=cfg.test_size,
        max_train_samples=cfg.max_train_samples,
        fs_fraction=cfg.fs_fraction,
        n_final_features=cfg.n_final_features,
        classification=ClassificationConfig(**vars(cfg.classification)),
        enable_ratio_features=bool(getattr(cfg, "enable_ratio_features", False)),
        ratio_pool_size=int(getattr(cfg, "ratio_pool_size", 0) or 0),
        ratio_selection_method=str(getattr(cfg, "ratio_selection_method", "ktsp") or "ktsp"),
        ratio_max_pairs=int(getattr(cfg, "ratio_max_pairs", 0) or 0),
        max_ratio_features=int(getattr(cfg, "max_ratio_features", 0) or 0),
        ratio_epsilon=float(getattr(cfg, "ratio_epsilon", 1e-6) or 1e-6),
        ratio_include_originals=bool(getattr(cfg, "ratio_include_originals", True)),
        ratio_abs_value=bool(getattr(cfg, "ratio_abs_value", False)),
        ratio_require_positive=bool(getattr(cfg, "ratio_require_positive", True)),
        multiomics_adapter=str(getattr(cfg, "multiomics_adapter", "none") or "none"),
        multiomics_integrator=str(
            getattr(cfg, "multiomics_integrator", "mb_plsda") or "mb_plsda"
        ),
        multiomics_study_key=getattr(cfg, "multiomics_study_key", "batch_ids"),
        multiomics_n_components=int(getattr(cfg, "multiomics_n_components", 2) or 2),
        dist_config=dist,
        dist_criterion=cfg.dist_criterion,
        apply_cdf_transform=cfg.apply_cdf_transform,
        df_stage_position=str(getattr(cfg, "df_stage_position", "after_fs") or "after_fs"),
        cdf_reliability_gate=cfg.cdf_reliability_gate,
        cdf_min_gof_p=cfg.cdf_min_gof_p,
        cdf_max_confidence_set=cfg.cdf_max_confidence_set,
        cdf_skip_heaped_features=cfg.cdf_skip_heaped_features,
        cdf_block_gating_cv=cfg.cdf_block_gating_cv,
        cdf_block_gating_n_blocks=cfg.cdf_block_gating_n_blocks,
        cdf_block_gating_min_block_size=cfg.cdf_block_gating_min_block_size,
        cdf_block_gating_cv_splits=cfg.cdf_block_gating_cv_splits,
        cdf_block_gating_max_blocks=cfg.cdf_block_gating_max_blocks,
        cdf_block_gating_time_budget_sec=cfg.cdf_block_gating_time_budget_sec,
        cdf_block_gating_min_improvement=cfg.cdf_block_gating_min_improvement,
        multimodal_fallback=str(getattr(cfg, "multimodal_fallback", "gmm") or "gmm"),
        max_dist_features=cfg.max_dist_features,
        low_gof_downweighting=cfg.low_gof_downweighting,
        low_gof_threshold=cfg.low_gof_threshold,
        low_gof_weight=cfg.low_gof_weight,
        use_distribution_stability_weight=cfg.use_distribution_stability_weight,
        stability_bootstrap=cfg.stability_bootstrap,
        fs_oracle_complexity_conditioning=bool(getattr(cfg, "fs_oracle_complexity_conditioning", False)),
        use_rank_prefilter=cfg.use_rank_prefilter,
        rank_prefilter_method=cfg.rank_prefilter_method,
        prefilter_top_k=cfg.prefilter_top_k,
        prefilter_mi_weight=float(getattr(cfg, "prefilter_mi_weight", 0.60) or 0.60),
        prefilter_f_weight=float(getattr(cfg, "prefilter_f_weight", 0.40) or 0.40),
        prefilter_union_enabled=bool(getattr(cfg, "prefilter_union_enabled", False)),
        prefilter_strategies=tuple(
            getattr(cfg, "prefilter_strategies", ("mi_ftest_blend",)) or ("mi_ftest_blend",)
        ),
        prefilter_nondefault_budget_fraction=float(
            getattr(cfg, "prefilter_nondefault_budget_fraction", 0.10) or 0.10
        ),
        prefilter_wsnr_enabled=bool(getattr(cfg, "prefilter_wsnr_enabled", False)),
        prefilter_bh_ttest_enabled=bool(getattr(cfg, "prefilter_bh_ttest_enabled", True)),
        prefilter_bh_ttest_alpha=float(getattr(cfg, "prefilter_bh_ttest_alpha", 0.05) or 0.05),
        prefilter_data_domain=str(getattr(cfg, "prefilter_data_domain", "auto") or "auto"),
        prefilter_rnaseq_transform_enabled=bool(
            getattr(cfg, "prefilter_rnaseq_transform_enabled", True)
        ),
        prefilter_rnaseq_transform_force=bool(
            getattr(cfg, "prefilter_rnaseq_transform_force", False)
        ),
        prefilter_rnaseq_nb_lrt_enabled=bool(
            getattr(cfg, "prefilter_rnaseq_nb_lrt_enabled", False)
        ),
        prefilter_rnaseq_nb_lrt_alpha=float(
            getattr(cfg, "prefilter_rnaseq_nb_lrt_alpha", 0.10) or 0.10
        ),
        batch_correction=str(getattr(cfg, "batch_correction", "none") or "none"),
        batch_correction_combat_prior_strength=float(
            getattr(cfg, "batch_correction_combat_prior_strength", 8.0) or 8.0
        ),
        batch_correction_cdf_n_quantiles=int(
            getattr(cfg, "batch_correction_cdf_n_quantiles", 33) or 33
        ),
        batch_correction_cdf_clip_low=float(
            getattr(cfg, "batch_correction_cdf_clip_low", 0.01) or 0.01
        ),
        batch_correction_cdf_clip_high=float(
            getattr(cfg, "batch_correction_cdf_clip_high", 0.99) or 0.99
        ),
        screening_enabled=bool(getattr(cfg, "screening_enabled", False)),
        screening_method=str(getattr(cfg, "screening_method", "none") or "none"),
        screening_pool_cap=int(getattr(cfg, "screening_pool_cap", 2000) or 2000),
        screening_stir_n_neighbors=int(getattr(cfg, "screening_stir_n_neighbors", 10) or 10),
        screening_stir_n_iter=int(getattr(cfg, "screening_stir_n_iter", 50) or 50),
        screening_stir_keep_fraction=float(
            getattr(cfg, "screening_stir_keep_fraction", 0.5) or 0.5
        ),
        screening_stir_min_features=int(getattr(cfg, "screening_stir_min_features", 20) or 20),
        screening_ebh_alpha=getattr(cfg, "screening_ebh_alpha", None),
        screening_evalue_alpha=float(getattr(cfg, "screening_evalue_alpha", 0.20) or 0.20),
        screening_evalue_min_features=int(
            getattr(cfg, "screening_evalue_min_features", 20) or 20
        ),
        folding_method=cfg.folding_method,
        folding_n_components=cfg.folding_n_components,
        folding_rff_gamma=cfg.folding_rff_gamma,
        folding_pls_components=cfg.folding_pls_components,
        folding_pls_scale=cfg.folding_pls_scale,
        folding_pls_min_classes=cfg.folding_pls_min_classes,
        folding_pls_min_n_per_class=int(getattr(cfg, "folding_pls_min_n_per_class", 3) or 3),
        folding_pls_max_imbalance_ratio=float(
            getattr(cfg, "folding_pls_max_imbalance_ratio", 6.0) or 6.0
        ),
        folding_prefilter_k=cfg.folding_prefilter_k,
        enable_face_domain_projection=cfg.enable_face_domain_projection,
        selection_strategy=str(
            getattr(cfg, "selection_strategy", "mnpo_portfolio") or "mnpo_portfolio"
        ),
        use_balanced_fs_subsample=cfg.use_balanced_fs_subsample,
        fs_min_per_class=cfg.fs_min_per_class,
        fs_augmentation_ranker=str(getattr(cfg, "fs_augmentation_ranker", "mrmr_jmi") or ""),
        fs_augmentation_budget=int(getattr(cfg, "fs_augmentation_budget", 10) or 0),
        fs_augmentation_positive_only=bool(getattr(cfg, "fs_augmentation_positive_only", False)),
        fs_method_timeout_seconds=cfg.fs_method_timeout_seconds,
        fs_method_max_rss_mb=cfg.fs_method_max_rss_mb,
        fs_linear_svm_max_iter=cfg.fs_linear_svm_max_iter,
        fs_runtime_racing_enabled=cfg.fs_runtime_racing_enabled,
        fs_runtime_racing_proxy_splits=cfg.fs_runtime_racing_proxy_splits,
        fs_runtime_racing_keep_fraction=cfg.fs_runtime_racing_keep_fraction,
        fs_runtime_racing_min_candidates=cfg.fs_runtime_racing_min_candidates,
        fs_runtime_racing_runtime_weight=cfg.fs_runtime_racing_runtime_weight,
        fs_runtime_racing_mode=cfg.fs_runtime_racing_mode,
        fs_runtime_racing_stages=cfg.fs_runtime_racing_stages,
        fs_runtime_racing_confidence_bound=cfg.fs_runtime_racing_confidence_bound,
        fs_runtime_racing_delta=cfg.fs_runtime_racing_delta,
        fs_portfolio_size=int(getattr(cfg, "fs_portfolio_size", 6) or 6),
        fs_portfolio_size_guard=str(getattr(cfg, "fs_portfolio_size_guard", "none") or "none"),
        fs_adaptive_portfolio_sizing_enabled=bool(
            getattr(cfg, "fs_adaptive_portfolio_sizing_enabled", False)
        ),
        fs_adaptive_size_min=getattr(cfg, "fs_adaptive_size_min", None),
        fs_adaptive_size_max=getattr(cfg, "fs_adaptive_size_max", None),
        fs_adaptive_sizing_variance_penalty=bool(
            getattr(cfg, "fs_adaptive_sizing_variance_penalty", False)
        ),
        fs_adaptive_sizing_variance_penalty_strength=float(
            getattr(cfg, "fs_adaptive_sizing_variance_penalty_strength", 0.5) or 0.5
        ),
        fs_mnpo_paradigm_aware_prior_enabled=bool(
            getattr(cfg, "fs_mnpo_paradigm_aware_prior_enabled", False)
        ),
        fs_mnpo_interaction_floor=float(getattr(cfg, "fs_mnpo_interaction_floor", 0.12) or 0.12),
        fs_rashomon_enabled=bool(getattr(cfg, "fs_rashomon_enabled", False)),
        fs_rashomon_max_models=int(getattr(cfg, "fs_rashomon_max_models", 12) or 12),
        fs_rashomon_score_tolerance=float(
            getattr(cfg, "fs_rashomon_score_tolerance", 0.01) or 0.01
        ),
        enabled_methods=tuple(cfg.enabled_methods),
        fs_inner_cv_splits=int(getattr(cfg, "fs_inner_cv_splits", 3) or 3),
        fs_inner_cv_repeats=int(getattr(cfg, "fs_inner_cv_repeats", 1) or 1),
        use_tritrust=cfg.use_tritrust,
        use_stability_oracle=cfg.use_stability_oracle,
        fs_oracle_enable_stability=bool(
            getattr(cfg, "fs_oracle_enable_stability", cfg.use_stability_oracle)
        ),
        use_complexity_oracle=cfg.use_complexity_oracle,
        use_robust_oracle=cfg.use_robust_oracle,
        use_diversity_oracle=cfg.use_diversity_oracle,
        fs_use_cvar_oracle=bool(getattr(cfg, "fs_use_cvar_oracle", False)),
        fs_cvar_alpha=float(getattr(cfg, "fs_cvar_alpha", 0.33) or 0.33),
        fs_oracle_weighting_mode=str(
            getattr(cfg, "fs_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        fs_shapley_n_coalitions_max=int(
            getattr(cfg, "fs_shapley_n_coalitions_max", 4096) or 4096
        ),
        fs_shapley_bayesian_shrinkage=bool(
            getattr(cfg, "fs_shapley_bayesian_shrinkage", False)
        ),
        fs_shapley_bayesian_prior_strength=float(
            getattr(cfg, "fs_shapley_bayesian_prior_strength", 8.0) or 8.0
        ),
        fs_use_interaction_oracle=bool(getattr(cfg, "fs_use_interaction_oracle", False)),
        fs_interaction_oracle_min_n_train=int(
            getattr(cfg, "fs_interaction_oracle_min_n_train", 150) or 150
        ),
        fs_interaction_oracle_pool_size_cap=int(
            getattr(cfg, "fs_interaction_oracle_pool_size_cap", 64) or 64
        ),
        fs_interaction_oracle_pair_cap=int(
            getattr(cfg, "fs_interaction_oracle_pair_cap", 20000) or 20000
        ),
        fs_use_ubayfs_oracle=bool(getattr(cfg, "fs_use_ubayfs_oracle", False)),
        fs_ubayfs_n_bootstrap=int(getattr(cfg, "fs_ubayfs_n_bootstrap", 32) or 32),
        fs_ubayfs_min_n=int(getattr(cfg, "fs_ubayfs_min_n", 100) or 100),
        fs_ubayfs_prior_weight=float(getattr(cfg, "fs_ubayfs_prior_weight", 0.0) or 0.0),
        fs_use_conformal_uq=bool(getattr(cfg, "fs_use_conformal_uq", False)),
        fs_conformal_uq_alpha=float(getattr(cfg, "fs_conformal_uq_alpha", 0.10) or 0.10),
        fs_conformal_uq_min_folds=int(getattr(cfg, "fs_conformal_uq_min_folds", 5) or 5),
        fs_fold_preference_mode=str(
            getattr(cfg, "fs_fold_preference_mode", "vote") or "vote"
        ),
        fs_use_conformal_efficiency=bool(
            getattr(cfg, "fs_use_conformal_efficiency", False)
        ),
        fs_conformal_efficiency_method=str(
            getattr(cfg, "fs_conformal_efficiency_method", "split") or "split"
        ),
        fs_oracle_weight_js_shrinkage=bool(
            getattr(cfg, "fs_oracle_weight_js_shrinkage", False)
        ),
        fs_payoff_shrinkage_kappa=float(
            getattr(cfg, "fs_payoff_shrinkage_kappa", 0.0) or 0.0
        ),
        use_tail_risk_oracle=False,
        tail_risk_alpha=float(getattr(cfg, "tail_risk_alpha", 0.33) or 0.33),
        use_regret_oracle=False,
        use_qre_smoothing=bool(getattr(cfg, "use_qre_smoothing", False)),
        qre_temperature_gamma=float(getattr(cfg, "qre_temperature_gamma", 1.0) or 1.0),
        use_oracle_redundancy_penalty=bool(getattr(cfg, "use_oracle_redundancy_penalty", False)),
        compute_tremble_sensitivity=bool(getattr(cfg, "compute_tremble_sensitivity", False)),
        fs_diversity_oracle_mode=cfg.fs_diversity_oracle_mode,
        fs_oracle_fit_mode=cfg.fs_oracle_fit_mode,
        fs_grouped_lasso_policy=cfg.fs_grouped_lasso_policy,
        fs_cap_ranking=cfg.fs_cap_ranking,
        fs_max_selected_features_ratio=cfg.fs_max_selected_features_ratio,
        fs_max_selected_features_cap=cfg.fs_max_selected_features_cap,
        fs_correlation_mode=cfg.fs_correlation_mode,
        fs_correlation_threshold=cfg.fs_correlation_threshold,
        fs_correlation_block_size=cfg.fs_correlation_block_size,
        fs_correlation_min_representatives=cfg.fs_correlation_min_representatives,
        fs_correlation_min_class_count=cfg.fs_correlation_min_class_count,
        fs_correlation_protected_feature_ids=tuple(cfg.fs_correlation_protected_feature_ids),
        fs_diversity_redundancy_weight=cfg.fs_diversity_redundancy_weight,
        fs_diversity_complementarity_weight=cfg.fs_diversity_complementarity_weight,
        fs_performance_balanced_weight=cfg.fs_performance_balanced_weight,
        fs_performance_macro_f1_weight=cfg.fs_performance_macro_f1_weight,
        fs_performance_use_adaptive_imbalance=cfg.fs_performance_use_adaptive_imbalance,
        fs_performance_imbalance_ratio_trigger=cfg.fs_performance_imbalance_ratio_trigger,
        fs_performance_min_classes_for_adaptive=cfg.fs_performance_min_classes_for_adaptive,
        eval_models_enabled=bool(getattr(cfg, "eval_models_enabled", False)),
        eval_models=tuple(getattr(cfg, "eval_models", ("lr_l2", "linear_svc", "rf_small")) or ()),
        eval_aggregate=str(getattr(cfg, "eval_aggregate", "mean") or "mean"),
        eval_cvar_alpha=float(getattr(cfg, "eval_cvar_alpha", 0.33) or 0.33),
        tier_lockout_enabled=bool(getattr(cfg, "tier_lockout_enabled", False)),
        tier_classifier_mode=str(
            getattr(cfg, "tier_classifier_mode", "heuristic") or "heuristic"
        ).strip().lower(),
        tier_classifier_model_path=str(
            getattr(cfg, "tier_classifier_model_path", "") or ""
        ).strip(),
        tier_lockout_tier=str(getattr(cfg, "tier_lockout_tier", "easy") or "easy").strip().lower(),
        tier_lockout_difficulty_source=str(
            getattr(cfg, "tier_lockout_difficulty_source", "historical") or "historical"
        ).strip().lower(),
        tier_lockout_fallback_methods=tuple(
            getattr(cfg, "tier_lockout_fallback_methods", tuple()) or tuple()
        ),
        tier_routing_enabled=bool(getattr(cfg, "tier_routing_enabled", False)),
        tier_routing_difficulty_classifier=str(
            getattr(cfg, "tier_routing_difficulty_classifier", "meta_features") or "meta_features"
        ).strip().lower(),
        tier_routing_table={
            str(k): tuple(v) if isinstance(v, (list, tuple, set)) else tuple(_parse_csv_or_space_list(v))
            for k, v in (getattr(cfg, "tier_routing_table", {}) or {}).items()
        },
        mnpo_performance_oracle_mode=str(
            getattr(cfg, "mnpo_performance_oracle_mode", "single") or "single"
        ).strip().lower(),
        fs_rank_aggregation_mode=cfg.fs_rank_aggregation_mode,
        fs_wrapper_refine_enabled=cfg.fs_wrapper_refine_enabled,
        fs_wrapper_refine_top_k=cfg.fs_wrapper_refine_top_k,
        fs_wrapper_refine_max_add=cfg.fs_wrapper_refine_max_add,
        fs_wrapper_refine_min_gain=cfg.fs_wrapper_refine_min_gain,
        fs_ova_negative_ratio=cfg.fs_ova_negative_ratio,
        fs_ova_min_classes=cfg.fs_ova_min_classes,
        fs_ova_min_pos_samples=cfg.fs_ova_min_pos_samples,
        fs_ova_class_weight_mode=cfg.fs_ova_class_weight_mode,
        fs_ova_aggregation_mode=cfg.fs_ova_aggregation_mode,
        fs_ova_aggregation_p=cfg.fs_ova_aggregation_p,
        fs_ova_linear_backend=cfg.fs_ova_linear_backend,
        fs_ova_enable_calibration=cfg.fs_ova_enable_calibration,
        fs_ova_calibration_cv=cfg.fs_ova_calibration_cv,
        fs_ecoc_min_classes=cfg.fs_ecoc_min_classes,
        fs_ecoc_max_ovo_pairs=cfg.fs_ecoc_max_ovo_pairs,
        fs_ecoc_random_code_bits=cfg.fs_ecoc_random_code_bits,
        fs_ecoc_class_complexity_weight=cfg.fs_ecoc_class_complexity_weight,
        fs_ecoc_include_ova_tasks=cfg.fs_ecoc_include_ova_tasks,
        fs_ecoc_negative_ratio=cfg.fs_ecoc_negative_ratio,
        fs_joint_multiclass_min_classes=cfg.fs_joint_multiclass_min_classes,
        fs_joint_multiclass_max_features=cfg.fs_joint_multiclass_max_features,
        fs_joint_multiclass_path_grid_size=cfg.fs_joint_multiclass_path_grid_size,
        fs_joint_multiclass_min_c=cfg.fs_joint_multiclass_min_c,
        fs_joint_multiclass_max_c=cfg.fs_joint_multiclass_max_c,
        fs_joint_multiclass_l1_ratio=cfg.fs_joint_multiclass_l1_ratio,
        fs_joint_multiclass_univariate_blend=cfg.fs_joint_multiclass_univariate_blend,
        fs_dove_min_classes=cfg.fs_dove_min_classes,
        fs_dove_max_pairs_per_class=cfg.fs_dove_max_pairs_per_class,
        fs_dove_path_grid_size=cfg.fs_dove_path_grid_size,
        fs_dove_specificity_weight=cfg.fs_dove_specificity_weight,
        fs_dove_minority_boost=cfg.fs_dove_minority_boost,
        fs_sparse_multinomial_min_classes=cfg.fs_sparse_multinomial_min_classes,
        fs_sparse_multinomial_max_features=cfg.fs_sparse_multinomial_max_features,
        fs_sparse_multinomial_path_grid_size=cfg.fs_sparse_multinomial_path_grid_size,
        fs_sparse_multinomial_min_c=cfg.fs_sparse_multinomial_min_c,
        fs_sparse_multinomial_max_c=cfg.fs_sparse_multinomial_max_c,
        fs_sparse_multinomial_backend=cfg.fs_sparse_multinomial_backend,
        fs_sparse_multinomial_l1_ratio=cfg.fs_sparse_multinomial_l1_ratio,
        fs_sparse_multinomial_univariate_blend=cfg.fs_sparse_multinomial_univariate_blend,
        fs_sparse_multinomial_max_iter=cfg.fs_sparse_multinomial_max_iter,
        fs_sparse_multinomial_screening_mode=cfg.fs_sparse_multinomial_screening_mode,
        fs_sparse_multinomial_screening_keep_fraction=cfg.fs_sparse_multinomial_screening_keep_fraction,
        fs_sparse_multinomial_screening_min_features=cfg.fs_sparse_multinomial_screening_min_features,
        fs_sparse_multinomial_screening_fallback_on_failure=cfg.fs_sparse_multinomial_screening_fallback_on_failure,
        fs_nsc_shrinkage_grid_size=cfg.fs_nsc_shrinkage_grid_size,
        fs_nsc_min_classes=cfg.fs_nsc_min_classes,
        fs_nsc_thresholding_mode=cfg.fs_nsc_thresholding_mode,
        fs_nsc_order_quantile=cfg.fs_nsc_order_quantile,
        fs_nsc_deep_shrinkage_search=cfg.fs_nsc_deep_shrinkage_search,
        fs_class_pareto_min_classes=cfg.fs_class_pareto_min_classes,
        fs_class_pareto_top_per_class=cfg.fs_class_pareto_top_per_class,
        fs_class_pareto_global_fraction=cfg.fs_class_pareto_global_fraction,
        fs_class_pareto_minority_boost=cfg.fs_class_pareto_minority_boost,
        fs_class_pareto_kw_weight=cfg.fs_class_pareto_kw_weight,
        fs_sdr_min_classes=int(getattr(cfg, "fs_sdr_min_classes", 3) or 3),
        fs_sdr_prefilter_max_features=int(
            getattr(cfg, "fs_sdr_prefilter_max_features", 512) or 512
        ),
        fs_sdr_n_components=int(getattr(cfg, "fs_sdr_n_components", 3) or 3),
        fs_sdr_covariance_ridge=float(
            getattr(cfg, "fs_sdr_covariance_ridge", 1e-3) or 1e-3
        ),
        fs_per_class_quota_enabled=cfg.fs_per_class_quota_enabled,
        fs_per_class_quota_min_per_class=cfg.fs_per_class_quota_min_per_class,
        fs_per_class_quota_max_fraction=cfg.fs_per_class_quota_max_fraction,
        fs_hsic_lasso_alpha=cfg.fs_hsic_lasso_alpha,
        fs_hsic_lasso_prefilter_max_features=cfg.fs_hsic_lasso_prefilter_max_features,
        fs_hsic_lasso_feature_sigma=cfg.fs_hsic_lasso_feature_sigma,
        fs_hsic_lasso_target_sigma=cfg.fs_hsic_lasso_target_sigma,
        fs_hsic_lasso_relevance_blend=cfg.fs_hsic_lasso_relevance_blend,
        fs_hsic_lasso_max_iter=cfg.fs_hsic_lasso_max_iter,
        fs_hsic_lasso_preallocate_design=getattr(cfg, "fs_hsic_lasso_preallocate_design", False),
        fs_mrmr_mi_redundancy_enabled=bool(
            getattr(cfg, "fs_mrmr_mi_redundancy_enabled", False)
        ),
        fs_mrmr_mi_n_bins=int(getattr(cfg, "fs_mrmr_mi_n_bins", 8) or 8),
        fs_mrmr_max_unique_pair_evaluations=int(
            getattr(cfg, "fs_mrmr_max_unique_pair_evaluations", 0) or 0
        ),
        fs_mrmr_max_runtime_seconds=float(
            getattr(cfg, "fs_mrmr_max_runtime_seconds", 0.0) or 0.0
        ),
        fs_mrmr_budget_fallback_mode=str(
            getattr(cfg, "fs_mrmr_budget_fallback_mode", "empty") or "empty"
        ),
        fs_cmim_min_samples=int(getattr(cfg, "fs_cmim_min_samples", 60) or 60),
        fs_cmim_n_bins=int(getattr(cfg, "fs_cmim_n_bins", 8) or 8),
        fs_fcbf_n_bins=int(getattr(cfg, "fs_fcbf_n_bins", 8) or 8),
        fs_ipss_path_grid_size=cfg.fs_ipss_path_grid_size,
        fs_ipss_min_c=cfg.fs_ipss_min_c,
        fs_ipss_max_c=cfg.fs_ipss_max_c,
        fs_ipss_target_fdr=cfg.fs_ipss_target_fdr,
        fs_ipss_null_shuffle_rounds=cfg.fs_ipss_null_shuffle_rounds,
        fs_ipss_use_eats_threshold=cfg.fs_ipss_use_eats_threshold,
        fs_ipss_eats_exclusion_quantile=cfg.fs_ipss_eats_exclusion_quantile,
        fs_ipss_eats_min_threshold=cfg.fs_ipss_eats_min_threshold,
        fs_ipss_importance_model=cfg.fs_ipss_importance_model,
        fs_cluster_stability_corr_threshold=cfg.fs_cluster_stability_corr_threshold,
        fs_cluster_stability_max_per_cluster=cfg.fs_cluster_stability_max_per_cluster,
        fs_cluster_stability_min_cluster_freq=cfg.fs_cluster_stability_min_cluster_freq,
        fs_stability_threshold_method=str(
            getattr(cfg, "fs_stability_threshold_method", "fixed") or "fixed"
        ),
        fs_stability_target_pfer=float(
            getattr(cfg, "fs_stability_target_pfer", 1.0) or 1.0
        ),
        fs_stability_use_loss_guided_validation=cfg.fs_stability_use_loss_guided_validation,
        fs_stability_validation_fraction=cfg.fs_stability_validation_fraction,
        fs_stability_validation_quantile=cfg.fs_stability_validation_quantile,
        fs_stability_validation_min_samples=cfg.fs_stability_validation_min_samples,
        fs_copula_knockoff_draws=cfg.fs_copula_knockoff_draws,
        fs_copula_alpha_kn=cfg.fs_copula_alpha_kn,
        fs_copula_alpha_ebh=cfg.fs_copula_alpha_ebh,
        fs_copula_truncation_level=cfg.fs_copula_truncation_level,
        fs_copula_generator=str(getattr(cfg, "fs_copula_generator", "copula") or "copula"),
        fs_copula_deepdrk_latent_fraction=float(
            getattr(cfg, "fs_copula_deepdrk_latent_fraction", 0.35) or 0.35
        ),
        fs_copula_deepdrk_noise_scale=float(
            getattr(cfg, "fs_copula_deepdrk_noise_scale", 1.0) or 1.0
        ),
        fs_copula_derandomize_runs=int(getattr(cfg, "fs_copula_derandomize_runs", 5) or 5),
        fs_copula_stabilizer_runs=cfg.fs_copula_stabilizer_runs,
        fs_copula_stabilizer_use_ebh=cfg.fs_copula_stabilizer_use_ebh,
        fs_copula_stabilizer_seed_stride=cfg.fs_copula_stabilizer_seed_stride,
        fs_copula_reuse_fitted_vine=getattr(cfg, "fs_copula_reuse_fitted_vine", False),
        fs_importance_uq_enabled=bool(getattr(cfg, "fs_importance_uq_enabled", False)),
        fs_importance_uq_min_cv_folds=int(getattr(cfg, "fs_importance_uq_min_cv_folds", 3) or 3),
        fs_decorrelated_stability_eps=cfg.fs_decorrelated_stability_eps,
        fs_decorrelated_stability_min_max_abs_corr=cfg.fs_decorrelated_stability_min_max_abs_corr,
        fs_iterative_pruning_pool_factor=cfg.fs_iterative_pruning_pool_factor,
        fs_iterative_pruning_max_rounds=cfg.fs_iterative_pruning_max_rounds,
        fs_iterative_pruning_min_improvement=cfg.fs_iterative_pruning_min_improvement,
        fs_iterative_pruning_max_cumulative_loss=getattr(cfg, "fs_iterative_pruning_max_cumulative_loss", 0.02),
        fs_iterative_pruning_redundancy_weight=cfg.fs_iterative_pruning_redundancy_weight,
        fs_iterative_pruning_bounded_prefilter_cap=cfg.fs_iterative_pruning_bounded_prefilter_cap,
        fs_iterative_pruning_bounded_candidate_fraction=cfg.fs_iterative_pruning_bounded_candidate_fraction,
        fs_iterative_pruning_bounded_min_candidates=cfg.fs_iterative_pruning_bounded_min_candidates,
        fs_iterative_pruning_bounded_max_evaluations=cfg.fs_iterative_pruning_bounded_max_evaluations,
        fs_iterative_pruning_bounded_max_runtime_seconds=cfg.fs_iterative_pruning_bounded_max_runtime_seconds,
        fs_iterative_pruning_bounded_enable_class_gating=cfg.fs_iterative_pruning_bounded_enable_class_gating,
        fs_iterative_pruning_bounded_multiclass_scale=cfg.fs_iterative_pruning_bounded_multiclass_scale,
        fs_iterative_pruning_bounded_imbalance_trigger=cfg.fs_iterative_pruning_bounded_imbalance_trigger,
        fs_iterative_pruning_bounded_imbalance_scale=cfg.fs_iterative_pruning_bounded_imbalance_scale,
        fs_iterative_pruning_bounded_use_cpss_overlay=cfg.fs_iterative_pruning_bounded_use_cpss_overlay,
        fs_iterative_pruning_bounded_cpss_pairs=cfg.fs_iterative_pruning_bounded_cpss_pairs,
        fs_iterative_pruning_bounded_cpss_stability_threshold=cfg.fs_iterative_pruning_bounded_cpss_stability_threshold,
        fs_iterative_pruning_bounded_cpss_min_stable_features=cfg.fs_iterative_pruning_bounded_cpss_min_stable_features,
        fs_iterative_pruning_bounded_cpss_min_jaccard=cfg.fs_iterative_pruning_bounded_cpss_min_jaccard,
        fs_iterative_pruning_bounded_cpss_max_score_drop=cfg.fs_iterative_pruning_bounded_cpss_max_score_drop,
        fs_iterative_pruning_class_pareto_prefilter_enabled=cfg.fs_iterative_pruning_class_pareto_prefilter_enabled,
        fs_iterative_pruning_class_pareto_min_classes=cfg.fs_iterative_pruning_class_pareto_min_classes,
        fs_iterative_pruning_class_pareto_top_per_class=cfg.fs_iterative_pruning_class_pareto_top_per_class,
        fs_iterative_pruning_class_pareto_global_fraction=cfg.fs_iterative_pruning_class_pareto_global_fraction,
        fs_iterative_pruning_class_pareto_minority_boost=cfg.fs_iterative_pruning_class_pareto_minority_boost,
        fs_iterative_pruning_class_pareto_stability_gate_enabled=cfg.fs_iterative_pruning_class_pareto_stability_gate_enabled,
        fs_iterative_pruning_class_pareto_stability_subsamples=cfg.fs_iterative_pruning_class_pareto_stability_subsamples,
        fs_iterative_pruning_class_pareto_stability_fraction=cfg.fs_iterative_pruning_class_pareto_stability_fraction,
        fs_iterative_pruning_class_pareto_stability_threshold=cfg.fs_iterative_pruning_class_pareto_stability_threshold,
        fs_iterative_pruning_class_pareto_stability_min_overlap=cfg.fs_iterative_pruning_class_pareto_stability_min_overlap,
        fs_iterative_pruning_class_pareto_stability_min_stable_features=cfg.fs_iterative_pruning_class_pareto_stability_min_stable_features,
        fs_iterative_pruning_class_pareto_stability_fallback_on_failure=cfg.fs_iterative_pruning_class_pareto_stability_fallback_on_failure,
        classification_selection_mode=str(getattr(cfg, "classification_selection_mode", "legacy") or "legacy"),
        model_candidates=tuple(cfg.model_candidates),
        exclude_model_candidates=tuple(getattr(cfg, "exclude_model_candidates", tuple()) or tuple()),
        classifier_regime_candidate_exclusions=tuple(
            getattr(cfg, "classifier_regime_candidate_exclusions", tuple()) or tuple()
        ),
        classifier_oracle_complexity_prior_overrides=tuple(
            getattr(cfg, "classifier_oracle_complexity_prior_overrides", tuple()) or tuple()
        ),
        include_elastic_net_model=cfg.include_elastic_net_model,
        include_rf_model=cfg.include_rf_model,
        include_knn_model=cfg.include_knn_model,
        include_svm_linear_model=cfg.include_svm_linear_model,
        include_dlda_model=cfg.include_dlda_model,
        include_nsc_model=bool(getattr(cfg, "include_nsc_model", False)),
        include_pls_da_model=bool(getattr(cfg, "include_pls_da_model", False)),
        include_gpc_model=bool(getattr(cfg, "include_gpc_model", False)),
        include_nb_model=cfg.include_nb_model,
        include_vote_ensemble_model=cfg.include_vote_ensemble_model,
        include_rp_ensemble_model=bool(getattr(cfg, "include_rp_ensemble_model", False)),
        include_dbda_model=bool(getattr(cfg, "include_dbda_model", False)),
        include_gqda_model=bool(getattr(cfg, "include_gqda_model", False)),
        include_bc_svm_linear_model=bool(getattr(cfg, "include_bc_svm_linear_model", False)),
        include_sglnn_model=bool(getattr(cfg, "include_sglnn_model", False)),
        include_xgb_model=cfg.include_xgb_model,
        include_lgbm_model=bool(getattr(cfg, "include_lgbm_model", False)),
        include_extra_tree_model=bool(getattr(cfg, "include_extra_tree_model", False)),
        include_catboost_model=bool(getattr(cfg, "include_catboost_model", False)),
        include_tabpfn_model=cfg.include_tabpfn_model,
        model_cv_lr_max_iter=cfg.model_cv_lr_max_iter,
        model_cv_use_hybrid_score=cfg.model_cv_use_hybrid_score,
        model_cv_balanced_weight=cfg.model_cv_balanced_weight,
        model_cv_macro_f1_weight=cfg.model_cv_macro_f1_weight,
        model_cv_runtime_containment_enabled=cfg.model_cv_runtime_containment_enabled,
        model_cv_runtime_max_candidates=cfg.model_cv_runtime_max_candidates,
        model_cv_runtime_high_p_over_n_threshold=cfg.model_cv_runtime_high_p_over_n_threshold,
        model_cv_runtime_high_class_threshold=cfg.model_cv_runtime_high_class_threshold,
        model_cv_runtime_min_class_count_threshold=cfg.model_cv_runtime_min_class_count_threshold,
        classifier_oracle_k=int(getattr(cfg, "classifier_oracle_k", 1) or 1),
        classifier_oracle_weighting_mode=str(
            getattr(cfg, "classifier_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        classifier_oracle_include_calibration=bool(
            getattr(cfg, "classifier_oracle_include_calibration", True)
        ),
        classifier_oracle_enable_worst_class=bool(
            getattr(cfg, "classifier_oracle_enable_worst_class", True)
        ),
        classifier_oracle_include_james_stein=bool(
            getattr(cfg, "classifier_oracle_include_james_stein", True)
        ),
        classifier_oracle_complexity_shrinkage=bool(
            getattr(cfg, "classifier_oracle_complexity_shrinkage", False)
        ),
        classifier_oracle_include_cvar=bool(
            getattr(cfg, "classifier_oracle_include_cvar", False)
        ),
        classifier_oracle_cvar_alpha=float(
            getattr(cfg, "classifier_oracle_cvar_alpha", 0.33) or 0.33
        ),
        classifier_oracle_use_dynamic_complexity=bool(
            getattr(cfg, "classifier_oracle_use_dynamic_complexity", False)
        ),
        classifier_oracle_portfolio_diversity=bool(
            getattr(cfg, "classifier_oracle_portfolio_diversity", False)
        ),
        classifier_oracle_portfolio_overlap_threshold=float(
            getattr(cfg, "classifier_oracle_portfolio_overlap_threshold", 0.75) or 0.75
        ),
        classifier_oracle_portfolio_corr_threshold=float(
            getattr(cfg, "classifier_oracle_portfolio_corr_threshold", 0.85) or 0.85
        ),
        classifier_oracle_enable_hoeffding_racing=bool(
            getattr(cfg, "classifier_oracle_enable_hoeffding_racing", True)
        ),
        classifier_oracle_hoeffding_delta=float(
            getattr(cfg, "classifier_oracle_hoeffding_delta", 0.10) or 0.10
        ),
        classifier_oracle_enable_bbc=bool(getattr(cfg, "classifier_oracle_enable_bbc", True)),
        classifier_oracle_bbc_bootstrap_rounds=int(
            getattr(cfg, "classifier_oracle_bbc_bootstrap_rounds", 200) or 200
        ),
        classifier_oracle_bbc_ci_level=float(
            getattr(cfg, "classifier_oracle_bbc_ci_level", 0.90) or 0.90
        ),
        classifier_oracle_enable_ensemble=bool(
            getattr(cfg, "classifier_oracle_enable_ensemble", False)
        ),
        classifier_oracle_ensemble_voting_mode=str(
            getattr(cfg, "classifier_oracle_ensemble_voting_mode", "hard") or "hard"
        ),
        classifier_oracle_greedy_ensemble=bool(
            getattr(cfg, "classifier_oracle_greedy_ensemble", False)
        ),
        classifier_oracle_greedy_ensemble_rounds=int(
            getattr(cfg, "classifier_oracle_greedy_ensemble_rounds", 10) or 10
        ),
        classifier_oracle_candidate_pruning=bool(
            getattr(cfg, "classifier_oracle_candidate_pruning", False)
        ),
        classifier_oracle_candidate_pruning_threshold=float(
            getattr(cfg, "classifier_oracle_candidate_pruning_threshold", 0.0) or 0.0
        ),
        classifier_oracle_incumbent_early_stopping=bool(
            getattr(cfg, "classifier_oracle_incumbent_early_stopping", False)
        ),
        classifier_oracle_behavior_profile=str(
            getattr(cfg, "classifier_oracle_behavior_profile", "current") or "current"
        ).strip().lower(),
        classifier_oracle_use_per_family_flaml=bool(
            getattr(cfg, "classifier_oracle_use_per_family_flaml", True)
        ),
        calibration_reporting_enabled=bool(
            getattr(cfg, "calibration_reporting_enabled", False)
        ),
        classifier_posthoc_calibration_enabled=bool(
            getattr(cfg, "classifier_posthoc_calibration_enabled", False)
        ),
        classifier_posthoc_calibration_method=str(
            getattr(cfg, "classifier_posthoc_calibration_method", "sigmoid") or "sigmoid"
        ),
        classifier_posthoc_calibration_fraction=float(
            getattr(cfg, "classifier_posthoc_calibration_fraction", 0.20) or 0.20
        ),
        classifier_posthoc_calibration_min_calibration=int(
            getattr(cfg, "classifier_posthoc_calibration_min_calibration", 20) or 20
        ),
        classifier_posthoc_calibration_refinement_stopping=bool(
            getattr(cfg, "classifier_posthoc_calibration_refinement_stopping", True)
        ),
        stage2_ratio_augmentation_enabled=bool(
            getattr(cfg, "stage2_ratio_augmentation_enabled", False)
        ),
        stage2_ratio_max_features=int(getattr(cfg, "stage2_ratio_max_features", 16) or 16),
        stage2_ratio_selection_method=str(
            getattr(cfg, "stage2_ratio_selection_method", "correlation") or "correlation"
        ),
        stage2_ratio_epsilon=float(getattr(cfg, "stage2_ratio_epsilon", 1e-6) or 1e-6),
        enable_maqc_pairing=cfg.enable_maqc_pairing,
        maqc_pairing_method_sets=tuple(tuple(methods) for methods in (cfg.maqc_pairing_method_sets or ())),
        maqc_pairing_method_set_names=tuple(cfg.maqc_pairing_method_set_names or ()),
        auto_router_enabled=bool(getattr(cfg, "auto_router_enabled", False)),
        auto_router_artifact_path=str(
            getattr(cfg, "auto_router_artifact_path", "") or ""
        ).strip(),
        auto_router_fail_open=bool(getattr(cfg, "auto_router_fail_open", True)),
        auto_router_descriptor_ood_gate_enabled=bool(
            getattr(cfg, "auto_router_descriptor_ood_gate_enabled", False)
        ),
        meta_learning_selector_mode=str(
            getattr(cfg, "meta_learning_selector_mode", "none") or "none"
        ),
        meta_learning_confidence_threshold=float(
            getattr(cfg, "meta_learning_confidence_threshold", 0.55) or 0.55
        ),
        meta_learning_records_path=str(
            getattr(cfg, "meta_learning_records_path", "") or ""
        ).strip(),
    )


def apply_config_override(cfg: DFFSConfig, key: str, value: Any) -> None:
    if "__" in key:
        root, child = key.split("__", 1)
        if root == "dist_config":
            setattr(cfg.dist_config, child, value)
            return
    setattr(cfg, key, value)
