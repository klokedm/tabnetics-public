"""Fit and transform sequencing for the public FeatureSelector.

Candidate preparation is shared with the fold-local oracle. Candidate dispatch
and report generation remain separate so this stage controls when fitted state
becomes observable to callers.
"""

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(f"{__package__}.base")


class SelectorOrchestration:
    """Prepare fold data, aggregate eligible evidence and publish the fitted result."""

    def _reset_scoring_context(self):
        """Clear state before either a top-level fit or a fold-only preparation."""
        self._copula_scoring_plan = None
        self._copula_scoring_required = False
        self._nsc_scoring_required = False
        self._rfecv_scoring_required = False
        self._oaenet_scoring_required = False
        self._joint_auc_scoring_required = False
        self._iterative_scoring_required = False
        self._ova_scoring_required = False
        self._bootstrap_lasso_scoring_required = False
        self._subsample_scoring_required = False
        self._resampling_plan_provider = None
        self._resampling_context = None

    def _mnpo_select_features(
        self,
        X_uncorr,
        y,
        n_target,
        n_final_features,
        method_results,
        method_runtimes,
        use_oracle_redundancy_penalty: Optional[bool] = None,  # noqa: UP045 - preserve hook signature
        fold_candidate_factory=None,
    ):
        """MNPO-inspired selector strategy."""
        if use_oracle_redundancy_penalty is None:
            use_oracle_redundancy_penalty = self.use_oracle_redundancy_penalty
        from .mnpo.portfolio import mnpo_select_features

        return mnpo_select_features(
            X_uncorr,
            y,
            n_target,
            n_final_features,
            method_results,
            method_runtimes,
            fold_candidate_factory=fold_candidate_factory,
            safe_normalize_scores_fn=self._safe_normalize_scores,
            calculate_weighted_votes_fn=self._calculate_weighted_votes,
            get_inner_cv_splits_fn=self._get_inner_cv_splits,
            fit_and_score_fold_fn=self._fit_and_score_fold,
            augment_training_data_fn=self._augment_training_data,
            oracle=self.oracle,
            problem_type=self.problem_type,
            mnpo_include_legacy_consensus=self.mnpo_include_legacy_consensus,
            mnpo_include_majority_consensus=self.mnpo_include_majority_consensus,
            mnpo_consensus_exclude_methods=self.mnpo_consensus_exclude_methods,
            mnpo_consensus_exclude_protect_top_k=self.mnpo_consensus_exclude_protect_top_k,
            use_tritrust=self.use_tritrust,
            use_oracle_redundancy_penalty=bool(use_oracle_redundancy_penalty),
            compute_tremble_sensitivity=self.compute_tremble_sensitivity,
            mirror_descent_steps=self.mirror_descent_steps,
            mirror_descent_eta=self.mirror_descent_eta,
            mirror_descent_lambda=self.mirror_descent_lambda,
            wrapper_refine_enabled=self.wrapper_refine_enabled,
            rank_aggregation_mode=self.rank_aggregation_mode,
            portfolio_size=self.portfolio_size,
            adaptive_portfolio_sizing_enabled=self.adaptive_portfolio_sizing_enabled,
            adaptive_size_min=self.adaptive_size_min,
            adaptive_size_max=self.adaptive_size_max,
            adaptive_sizing_variance_penalty=self.adaptive_sizing_variance_penalty,
            adaptive_sizing_variance_penalty_strength=self.adaptive_sizing_variance_penalty_strength,
            pareto_portfolio_sizing_enabled=self.pareto_portfolio_sizing_enabled,
            stability_weighted_aggregation_enabled=self.stability_weighted_aggregation_enabled,
            use_diversity_oracle=self.use_diversity_oracle,
            runtime_racing_enabled=self.runtime_racing_enabled,
            runtime_racing_mode=self.runtime_racing_mode,
            runtime_racing_proxy_splits=self.runtime_racing_proxy_splits,
            runtime_racing_keep_fraction=self.runtime_racing_keep_fraction,
            runtime_racing_min_candidates=self.runtime_racing_min_candidates,
            runtime_racing_runtime_weight=self.runtime_racing_runtime_weight,
            runtime_racing_stages=self.runtime_racing_stages,
            runtime_racing_confidence_bound=self.runtime_racing_confidence_bound,
            runtime_racing_delta=self.runtime_racing_delta,
            use_robust_oracle=self.use_robust_oracle,
            complexity_use_runtime_penalty=self.complexity_use_runtime_penalty,
            pairwise_delta=self.pairwise_delta,
            use_cvar=self.use_cvar,
            cvar_alpha=self.cvar_alpha,
            use_tail_risk_oracle=False,
            tail_risk_alpha=self.tail_risk_alpha,
            use_qre_smoothing=self.use_qre_smoothing,
            qre_temperature_gamma=self.qre_temperature_gamma,
            use_regret_oracle=False,
            use_stability_oracle=self.use_stability_oracle,
            use_complexity_oracle=self.use_complexity_oracle,
            diversity_oracle_mode=self.diversity_oracle_mode,
            oracle_weighting_mode=self.oracle_weighting_mode,
            shapley_n_coalitions_max=self.shapley_n_coalitions_max,
            shapley_bayesian_shrinkage=self.shapley_bayesian_shrinkage,
            shapley_bayesian_prior_strength=self.shapley_bayesian_prior_strength,
            use_interaction_oracle=self.use_interaction_oracle,
            interaction_oracle_min_n_train=self.interaction_oracle_min_n_train,
            interaction_oracle_pool_size_cap=self.interaction_oracle_pool_size_cap,
            interaction_oracle_pair_cap=self.interaction_oracle_pair_cap,
            use_ubayfs=self.use_ubayfs,
            ubayfs_n_bootstrap=self.ubayfs_n_bootstrap,
            ubayfs_min_n=self.ubayfs_min_n,
            ubayfs_prior_weight=self.ubayfs_prior_weight,
            use_conformal_uq=self.use_conformal_uq,
            conformal_uq_alpha=self.conformal_uq_alpha,
            conformal_uq_min_folds=self.conformal_uq_min_folds,
            fold_preference_mode=self.fold_preference_mode,
            use_conformal_efficiency=self.use_conformal_efficiency,
            conformal_efficiency_method=self.conformal_efficiency_method,
            oracle_weight_js_shrinkage=self.oracle_weight_js_shrinkage,
            complexity_conditioning=self.complexity_conditioning,
            payoff_shrinkage_kappa=self.payoff_shrinkage_kappa,
            diversity_redundancy_weight=self.diversity_redundancy_weight,
            diversity_complementarity_weight=self.diversity_complementarity_weight,
            wrapper_refine_top_k=self.wrapper_refine_top_k,
            wrapper_refine_max_add=self.wrapper_refine_max_add,
            wrapper_refine_min_gain=self.wrapper_refine_min_gain,
            performance_oracle_mode=self.performance_oracle_mode,
            mnpo_paradigm_aware_prior_enabled=self.mnpo_paradigm_aware_prior_enabled,
            mnpo_interaction_floor=self.mnpo_interaction_floor,
            rashomon_enabled=bool(
                getattr(self, "_fit_rashomon_enabled", self.rashomon_enabled)
            ),
            rashomon_max_models=self.rashomon_max_models,
            rashomon_score_tolerance=self.rashomon_score_tolerance,
            random_state=self.random_state,
        )

    def _configure_scoring_plans(
        self,
        X,
        raw_y,
        *,
        policy_name,
        registry,
        resampling_plan_provider,
        resampling_context,
    ):
        """Check scoring consumers against the original rows before any preprocessing."""

        def requested(name):
            if self.enabled_methods is None:
                return registry[name].default_enabled
            return name in self.enabled_methods

        copula_requested = requested("copula_knockoff")
        self._copula_scoring_required = policy_name != "iid" and copula_requested
        nsc_requested = requested("nearest_shrunken_centroid")
        self._nsc_scoring_required = policy_name != "iid" and nsc_requested
        rfecv_requested = requested("rfecv")
        self._rfecv_scoring_required = policy_name != "iid" and rfecv_requested
        oaenet_requested = requested("oaenet")
        self._oaenet_scoring_required = policy_name != "iid" and oaenet_requested
        joint_auc_requested = requested("joint_auc_l1")
        self._joint_auc_scoring_required = policy_name != "iid" and joint_auc_requested
        from .scoring_plans import ITERATIVE_METHOD_PURPOSES

        iterative_requested = tuple(
            name for name in ITERATIVE_METHOD_PURPOSES if requested(name)
        )
        self._iterative_scoring_required = policy_name != "iid" and bool(
            iterative_requested
        )
        ova_requested = requested("ova_ensemble")
        self._ova_scoring_required = policy_name != "iid" and ova_requested
        bootstrap_lasso_requested = requested("stability_lasso")
        self._bootstrap_lasso_scoring_required = (
            policy_name != "iid" and bootstrap_lasso_requested
        )
        from .scoring_plans import SUBSAMPLE_METHODS

        subsample_requested = tuple(
            name for name in SUBSAMPLE_METHODS if requested(name)
        )
        self._subsample_scoring_required = policy_name != "iid" and bool(
            subsample_requested
        )
        scoring_purpose = (
            "copula_lcd_cv"
            if copula_requested
            else "nsc_proxy_cv"
            if nsc_requested
            else "rfecv_tuning_cv"
            if rfecv_requested
            else "oaenet_tuning_cv"
            if oaenet_requested
            else "joint_auc_tuning_cv"
            if joint_auc_requested
            else ITERATIVE_METHOD_PURPOSES[iterative_requested[0]]
            if iterative_requested
            else "ova_calibration_cv"
            if ova_requested
            else "bootstrap_lasso_cv"
            if bootstrap_lasso_requested
            else "subsample_loss_holdout"
            if subsample_requested
            else "copula_lcd_cv"
        )
        if (
            resampling_context is not None
            or self._copula_scoring_required
            or self._nsc_scoring_required
            or self._rfecv_scoring_required
            or self._oaenet_scoring_required
            or self._joint_auc_scoring_required
            or self._iterative_scoring_required
            or self._ova_scoring_required
            or self._bootstrap_lasso_scoring_required
            or self._subsample_scoring_required
        ):
            self.resampling_diagnostics_ = {}
            from .scoring_plans import (
                scoring_context,
                scoring_contract_violation,
                scoring_prefix,
            )

            self._resampling_context = scoring_context(
                resampling_context, raw_y, policy_name, scoring_purpose
            )
            if np.ndim(X) != 2 or np.shape(X)[0] != self._resampling_context.n_rows:
                raise scoring_contract_violation(
                    "Scoring input rows differ from context.",
                    f"{scoring_prefix(scoring_purpose)}_context_row_mismatch",
                    scoring_purpose,
                )
        if self._nsc_scoring_required:
            from .scoring_plans import validate_nsc_inputs

            validate_nsc_inputs(
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
                self.problem_type,
            )
        if self._rfecv_scoring_required:
            from .scoring_plans import (
                rfecv_counts,
                validate_rfecv_config,
                validate_rfecv_inputs,
            )

            validate_rfecv_inputs(
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
                self.problem_type,
            )
            validate_rfecv_config(
                self.n_bootstrap_iterations, self._derive_method_seed("rfecv")
            )
            rfecv_counts(
                raw_y, self.problem_type, self.inner_cv_splits, self.inner_cv_repeats
            )
        if self._oaenet_scoring_required:
            from .scoring_plans import (
                validate_oaenet_inputs,
                validate_oaenet_seed,
                validate_oaenet_selector_options,
            )

            validate_oaenet_selector_options(self)
            validate_oaenet_inputs(
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
                self.problem_type,
            )
            validate_oaenet_seed(self._derive_method_seed("oaenet"))
        if self._joint_auc_scoring_required:
            from .scoring_plans import (
                validate_joint_auc_inputs,
                validate_joint_auc_seed,
            )

            validate_joint_auc_inputs(
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
                self.problem_type,
            )
            validate_joint_auc_seed(self._derive_method_seed("joint_auc_l1"))
        if self._subsample_scoring_required:
            from .scoring_plans import (
                subsample_selector_options,
                validate_subsample_inputs,
                validate_subsample_options,
            )

            validate_subsample_inputs(
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
                self.problem_type,
            )
            for name in subsample_requested:
                validate_subsample_options(
                    subsample_selector_options(self),
                    self._derive_method_seed(name),
                    self.problem_type,
                )
        nominal_lasso_exclusion = False
        if self._bootstrap_lasso_scoring_required:
            from .scoring_plans import (
                bootstrap_lasso_selector_options,
                exclude_nominal_portfolio_lasso,
                validate_bootstrap_lasso_options,
            )

            nominal_lasso_exclusion = exclude_nominal_portfolio_lasso(
                self,
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
            )
            validate_bootstrap_lasso_options(
                bootstrap_lasso_selector_options(self),
                self._derive_method_seed("stability_lasso"),
            )
        if self._ova_scoring_required:
            from .scoring_plans import (
                ova_selector_options,
                validate_ova_inputs,
                validate_ova_options,
            )

            validate_ova_inputs(
                X,
                raw_y,
                self._resampling_context,
                resampling_plan_provider,
                self.problem_type,
            )
            validate_ova_options(
                ova_selector_options(self), self._derive_method_seed("ova_ensemble")
            )
        if self._iterative_scoring_required:
            from .scoring_plans import (
                iterative_integer,
                iterative_selector_options,
                validate_iterative_inputs,
                validate_iterative_options,
            )

            for name in iterative_requested:
                purpose = ITERATIVE_METHOD_PURPOSES[name]
                validate_iterative_inputs(
                    X,
                    raw_y,
                    self._resampling_context,
                    resampling_plan_provider,
                    self.problem_type,
                    purpose,
                )
                validate_iterative_options(
                    iterative_selector_options(self, preparing=True),
                    self.problem_type,
                    purpose,
                )
                iterative_integer(
                    self._derive_method_seed(name), "seed", 0, purpose, 2**32 - 1
                )
        return copula_requested, nominal_lasso_exclusion

    def _resolve_selector_policy(
        self,
        raw_y,
        *,
        policy_name,
        registry,
        resampling_plan_provider,
        copula_requested,
        nominal_lasso_exclusion,
    ):
        """Restrict the method roster and optional diagnostics to the fitted policy."""
        self._resampling_plan_provider = resampling_plan_provider
        if policy_name != "iid" and resampling_plan_provider is None:
            if copula_requested:
                from .scoring_plans import request_copula_plan

                request_copula_plan(None, self._resampling_context, raw_y)
            raise ValueError(
                "non_iid_internal_resampling_unsupported:"
                "feature_selection_resampling_plan_provider_missing"
            )
        requested_methods = (
            None if self.enabled_methods is None else set(self.enabled_methods)
        )
        effective_methods = (
            {key for key, spec in registry.items() if bool(spec.default_enabled)}
            if requested_methods is None
            else set(requested_methods)
        )
        self.resampling_diagnostics_ = {
            "policy": policy_name,
            "provider_present": bool(resampling_plan_provider is not None),
            "requested_methods": sorted(effective_methods),
            "effective_methods": sorted(effective_methods),
            "excluded_methods": [],
            "exclusion_reason": "",
            "requested_oracles": {
                "conformal_efficiency": bool(self.use_conformal_efficiency),
            },
            "effective_oracles": {
                "conformal_efficiency": bool(self.use_conformal_efficiency),
            },
            "excluded_oracles": [],
            "oracle_exclusion_reason": "",
            "requested_post_selection_diagnostics": {
                "rashomon_importance": bool(self.rashomon_enabled),
            },
            "effective_post_selection_diagnostics": {
                "rashomon_importance": bool(self.rashomon_enabled),
            },
            "excluded_post_selection_diagnostics": [],
            "post_selection_exclusion_reason": "",
        }
        if resampling_plan_provider is not None and policy_name != "iid":
            excluded = sorted(
                key
                for key in effective_methods
                if key in registry
                and registry[key].structured_resampling != "supported"
            )
            if excluded:
                effective_methods.difference_update(excluded)
                self.resampling_diagnostics_["excluded_methods"] = excluded
                self.resampling_diagnostics_["exclusion_reason"] = (
                    "non_iid_internal_resampling_unsupported"
                )
            if nominal_lasso_exclusion:
                effective_methods.remove("stability_lasso")
                reasons = {
                    method: "non_iid_internal_resampling_unsupported"
                    for method in excluded
                }
                reasons["stability_lasso"] = "bootstrap_lasso_requires_numeric_response"
                self.resampling_diagnostics_.update(
                    excluded_methods=sorted(reasons),
                    effective_methods=sorted(effective_methods),
                    exclusion_reason="method_applicability",
                    method_exclusion_reasons=reasons,
                )
                if not effective_methods:
                    raise ValueError(
                        "no_eligible_feature_selection_methods:"
                        + ",".join(sorted(reasons))
                    )
            if not effective_methods:
                raise ValueError(
                    "non_iid_internal_resampling_unsupported:feature_selection_all_methods"
                )
        if policy_name != "iid" and "copula_knockoff" in effective_methods:
            from tabnetics.pipeline.resampling import ResamplingContractError

            from .scoring_plans import (
                COPULA_SCORING_PURPOSE,
                COPULA_SCORING_SPLITS,
                request_copula_plan,
            )

            try:
                self._copula_scoring_plan = request_copula_plan(
                    resampling_plan_provider,
                    self._resampling_context,
                    raw_y,
                )
            except ResamplingContractError as exc:
                details = exc.diagnostics
                if not (
                    self.skip_infeasible_grouped_copula
                    and policy_name in {"group", "stratified_group"}
                    and exc.code == "group_cv_impossible"
                    and details.get("scoring_consumer") == COPULA_SCORING_PURPOSE
                    and details.get("n_splits") == COPULA_SCORING_SPLITS
                    and type(details.get("n_components")) is int
                    and 0 < details["n_components"] < COPULA_SCORING_SPLITS
                ):
                    raise
                effective_methods.remove("copula_knockoff")
                self._copula_scoring_required = False
                diagnostics = self.resampling_diagnostics_
                reasons = {
                    name: "non_iid_internal_resampling_unsupported"
                    for name in diagnostics["excluded_methods"]
                }
                reasons.update(diagnostics.get("method_exclusion_reasons", {}))
                reasons["copula_knockoff"] = exc.code
                diagnostics.update(
                    excluded_methods=sorted(reasons),
                    exclusion_reason="method_applicability",
                    method_exclusion_reasons=reasons,
                    copula_group_floor={
                        "n_splits": details["n_splits"],
                        "n_components": details["n_components"],
                    },
                )
                if not effective_methods:
                    raise ValueError(
                        "no_eligible_feature_selection_methods:"
                        + ",".join(sorted(reasons))
                    ) from exc
        effective_conformal_efficiency = bool(self.use_conformal_efficiency)
        if policy_name != "iid" and effective_conformal_efficiency:
            effective_conformal_efficiency = False
            self.resampling_diagnostics_["excluded_oracles"] = ["conformal_efficiency"]
            self.resampling_diagnostics_["oracle_exclusion_reason"] = (
                "non_iid_internal_resampling_unsupported:"
                "feature_selection_conformal_efficiency"
            )
        self._fit_use_conformal_efficiency = effective_conformal_efficiency
        self.oracle.use_conformal_efficiency = effective_conformal_efficiency
        self.resampling_diagnostics_["effective_oracles"] = {
            "conformal_efficiency": effective_conformal_efficiency,
        }
        effective_rashomon = bool(self.rashomon_enabled)
        if policy_name != "iid" and effective_rashomon:
            effective_rashomon = False
            self.resampling_diagnostics_["excluded_post_selection_diagnostics"] = [
                "rashomon_importance"
            ]
            self.resampling_diagnostics_["post_selection_exclusion_reason"] = (
                "non_iid_internal_resampling_unsupported:"
                "feature_selection_rashomon_importance"
            )
        self._fit_rashomon_enabled = effective_rashomon
        self.resampling_diagnostics_["effective_post_selection_diagnostics"] = {
            "rashomon_importance": effective_rashomon,
        }
        self._fit_enabled_methods = (
            None
            if requested_methods is None
            and not (resampling_plan_provider is not None and policy_name != "iid")
            else effective_methods
        )
        self.resampling_diagnostics_["effective_methods"] = sorted(effective_methods)

    def _fit_candidate_methods(
        self,
        X,
        y,
        n_final_features,
        *,
        resampling_plan_provider,
        resampling_policy,
        resampling_context,
        feature_ids,
        registry,
        variance_selector,
        scaler,
        score_cache,
    ):
        """Prepare features once and execute the effective method roster."""
        self._reset_scoring_context()
        raw_y = y
        policy_name = str(resampling_policy or "iid").strip().lower()
        copula_requested, nominal_lasso_exclusion = self._configure_scoring_plans(
            X,
            raw_y,
            policy_name=policy_name,
            registry=registry,
            resampling_plan_provider=resampling_plan_provider,
            resampling_context=resampling_context,
        )
        from .grouped_preparation import validate_correlation_options

        validate_correlation_options(
            self.correlation_mode,
            self.correlation_block_size,
            self.correlation_min_representatives,
            self.correlation_min_class_count,
            self.correlation_protected_feature_ids,
        )
        grouped_ids = None
        if self.correlation_mode == "grouped":
            from .grouped_preparation import resolve_feature_ids

            grouped_ids = resolve_feature_ids(X, feature_ids)
            if np.ma.isMaskedArray(y):
                raise ValueError("grouped_correlation_masked_target_unsupported")
        self.correlation_prefilter_fit_ = None
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        if not isinstance(y, np.ndarray):
            y = np.array(y)
        self._resolve_selector_policy(
            raw_y,
            policy_name=policy_name,
            registry=registry,
            resampling_plan_provider=resampling_plan_provider,
            copula_requested=copula_requested,
            nominal_lasso_exclusion=nominal_lasso_exclusion,
        )
        # Reset per-fit diagnostics accumulator so repeated calls do not leak memory.
        self._eval_multimodel_fold_log = []

        n_samples, n_features = X.shape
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
        logger.info("Starting ensemble feature selection. Shape: %s", X.shape)

        # Track eliminated features
        eliminated_features = {}
        feature_mapping = np.arange(n_features)  # Maps current indices to original

        # Step 1: Variance filtering
        var_selector = variance_selector(threshold=self.variance_threshold)
        try:
            X_var_filtered = var_selector.fit_transform(X)
            var_support = var_selector.get_support()
        except ValueError as exc:
            if "No feature in X meets the variance threshold" not in str(exc):
                raise
            warnings.warn(
                "VarianceThreshold would drop all features; keeping all features "
                "for this selector fit.",
                RuntimeWarning,
            )
            logger.warning(
                "VarianceThreshold(threshold=%s) would drop all %d features; "
                "keeping all features for this selector fit.",
                self.variance_threshold,
                n_features,
            )
            X_var_filtered = X
            var_support = np.ones(n_features, dtype=bool)
        eliminated_features["low_variance"] = feature_mapping[~var_support].tolist()
        feature_mapping = feature_mapping[var_support]

        logger.info("After variance filtering: %s", X_var_filtered.shape)

        # Step 2: Scaling
        self.scaler_ = scaler()
        X_scaled = self.scaler_.fit_transform(X_var_filtered)

        # Step 3: Correlation removal
        if grouped_ids is None:
            df = pd.DataFrame(X_scaled)
            df_uncorr, _dropped_corr = self._remove_correlated_features(
                df, self.correlation_threshold
            )
            X_uncorr = df_uncorr.values
            kept_cols = [int(col) for col in df_uncorr.columns]
        else:
            from .grouped_correlation import fit_grouped_correlation

            current_ids = tuple(grouped_ids[i] for i in feature_mapping)
            # An explicit protection may already have been removed by the
            # separate variance filter; never silently imply end-to-end retention.
            remaining_protected = tuple(
                name
                for name in self.correlation_protected_feature_ids
                if name in current_ids
            )
            unknown = set(self.correlation_protected_feature_ids) - set(grouped_ids)
            if unknown:
                raise ValueError("protected_feature_ids_not_in_input_schema")
            self.correlation_prefilter_fit_ = fit_grouped_correlation(
                X_scaled,
                y,
                feature_ids=current_ids,
                problem_type=self.problem_type,
                threshold=self.correlation_threshold,
                block_size=self.correlation_block_size,
                min_representatives=self.correlation_min_representatives,
                min_class_count=self.correlation_min_class_count,
                protected_feature_ids=remaining_protected,
            )
            kept_cols = self.correlation_prefilter_fit_.selected_indices.tolist()
            X_uncorr = X_scaled[:, kept_cols]

        # Update feature mapping
        eliminated_features["high_correlation"] = [
            feature_mapping[i]
            for i in range(len(feature_mapping))
            if i not in kept_cols
        ]
        feature_mapping = feature_mapping[kept_cols]

        logger.info(
            "After correlation removal: %d features remaining", X_uncorr.shape[1]
        )

        # Initialize score cache (P1-1: eliminates redundant MI/F-test computations)
        self._score_cache = score_cache(
            X_uncorr, y, random_state=self.random_state, problem_type=self.problem_type
        )

        # GA/SVM-RFE auto-enabling logic REMOVED 2026-02-15
        # (method deprecated due to global state mutation bugs)

        # Calculate target features for initial selection
        n_target = self._calculate_target_features(X_uncorr.shape[1], n_final_features)
        classes = np.unique(np.asarray(y).ravel())
        n_classes = int(classes.size)

        class_pareto_min_classes_effective = int(self.class_pareto_min_classes)
        use_oracle_redundancy_penalty_effective = bool(
            self.use_oracle_redundancy_penalty
        )
        binary_redundancy_penalty_disabled = False
        binary_class_pareto_override = False
        if n_classes == 2:
            if (
                self.disable_redundancy_penalty_binary
                and self.use_oracle_redundancy_penalty
            ):
                use_oracle_redundancy_penalty_effective = False
                binary_redundancy_penalty_disabled = True
            if self.disable_class_pareto_binary:
                class_pareto_min_classes_effective = int(
                    max(3, self.class_pareto_min_classes)
                )
                binary_class_pareto_override = True

        # Step 3b: Tier 2 screening (T-004) — interaction-aware pool reduction
        if self.screening_enabled and self.screening_method != "none":
            try:
                from .methods.screening import screen_features

                screened_idx = screen_features(
                    X_uncorr,
                    y,
                    enabled=self.screening_enabled,
                    method=self.screening_method,
                    pool_cap=self.screening_pool_cap,
                    stir_n_neighbors=self.screening_stir_n_neighbors,
                    stir_n_iter=self.screening_stir_n_iter,
                    stir_keep_fraction=self.screening_stir_keep_fraction,
                    stir_min_features=self.screening_stir_min_features,
                    evalue_alpha=self.screening_evalue_alpha,
                    evalue_min_features=self.screening_evalue_min_features,
                    random_state=self.random_state,
                )
                if screened_idx is not None:
                    X_uncorr = X_uncorr[:, screened_idx]
                    feature_mapping = feature_mapping[screened_idx]
                    # Rebuild score cache for the reduced pool
                    self._score_cache = score_cache(
                        X_uncorr,
                        y,
                        random_state=self.random_state,
                        problem_type=self.problem_type,
                    )
                    n_target = self._calculate_target_features(
                        X_uncorr.shape[1], n_final_features
                    )
                    logger.info(
                        "Tier 2 screening (%s): %d features retained",
                        self.screening_method,
                        X_uncorr.shape[1],
                    )
            except Exception:
                logger.exception(
                    "Tier 2 screening failed; proceeding without screening"
                )

        # The preparation and attribution diagnostics read original input column IDs at dispatch.
        self._current_feature_mapping = np.asarray(feature_mapping, dtype=np.int64)

        # Step 4: Apply all selection methods
        method_results, method_runtimes = self._run_selection_methods(
            X_uncorr,
            y,
            n_target,
            class_pareto_min_classes=(
                class_pareto_min_classes_effective
                if binary_class_pareto_override
                else None
            ),
        )

        from .candidate_preparation import PreparedCandidateMethods

        return PreparedCandidateMethods(
            X=X,
            y=y,
            X_uncorr=X_uncorr,
            feature_mapping=feature_mapping,
            eliminated_features=eliminated_features,
            n_target=n_target,
            n_classes=n_classes,
            class_pareto_min_classes_effective=class_pareto_min_classes_effective,
            use_oracle_redundancy_penalty_effective=use_oracle_redundancy_penalty_effective,
            binary_redundancy_penalty_disabled=binary_redundancy_penalty_disabled,
            binary_class_pareto_override=binary_class_pareto_override,
            method_results=method_results,
            method_runtimes=method_runtimes,
            variance_support=np.asarray(var_support, dtype=bool),
            scaler=self.scaler_,
            correlation_fit=self.correlation_prefilter_fit_,
        )

    def fit_transform(
        self,
        X,
        y,
        n_final_features=30,
        return_result_object=True,
        *,
        resampling_plan_provider=None,
        resampling_policy="iid",
        resampling_context=None,
        feature_ids=None,
        _fold_input_provider=None,
    ):
        """
        Apply ensemble feature selection with voting.

        Args:
            X: Input features
            y: Target variable
            n_final_features: Number of features to select
            return_result_object: If True, returns FeatureSelectionResult object

        Returns:
            If return_result_object is True: (transformed_X, FeatureSelectionResult)
            Otherwise: transformed_X
        """
        self._reset_scoring_context()
        if (
            resampling_context is not None
            or str(resampling_policy or "iid").strip().lower() != "iid"
        ):
            self.resampling_diagnostics_ = {}
        discoveries = None
        if getattr(self, "screening_ebh_alpha", None) is not None:
            from .evalues import full_family_discoveries

            if self.problem_type != "classification":
                raise ValueError(
                    "Full-family ANOVA e-BH requires a classification target"
                )
            discoveries = full_family_discoveries(
                X,
                y,
                alpha=self.screening_ebh_alpha,
                context=resampling_context,
                policy=resampling_policy,
            )
        previous_grouped = getattr(self, "_fit_correlation_mode", None) == "grouped"
        self._fit_correlation_mode = None
        self._grouped_input_feature_ids_ = None
        self._grouped_policy_ = None
        self.correlation_prefilter_fit_ = None
        if self.correlation_mode == "grouped" or previous_grouped:
            self.selected_features_indices_ = None
            self.selection_result_ = None
            self.feature_scores_ = None
            self.mnpo_diagnostics_ = {}
            self.resampling_diagnostics_ = {}
            self._feature_importance_plot_payload = None
            self.feature_importance_plot_ = None
        from .grouped_preparation import validate_correlation_options

        validate_correlation_options(
            self.correlation_mode,
            self.correlation_block_size,
            self.correlation_min_representatives,
            self.correlation_min_class_count,
            self.correlation_protected_feature_ids,
        )
        identity_kwargs = {}
        if self.correlation_mode == "grouped":
            from .grouped_preparation import resolve_feature_ids

            identity_kwargs["feature_ids"] = resolve_feature_ids(X, feature_ids)
            if np.ma.isMaskedArray(y):
                raise ValueError("grouped_correlation_masked_target_unsupported")
        elif feature_ids is not None:
            raise ValueError("feature_ids_keyword_requires_grouped_correlation_mode")
        if _fold_input_provider is not None and self.oracle_fit_mode != "fold_local":
            from .candidate_preparation import FoldCandidateContractError

            raise FoldCandidateContractError("raw_fold_provider_requires_fold_local")
        fold_candidate_factory = None
        if self.oracle_fit_mode == "fold_local":
            from .fold_candidates import FoldCandidateFactory

            fold_candidate_factory = FoldCandidateFactory(
                self,
                X,
                y,
                n_final_features,
                resampling_plan_provider=resampling_plan_provider,
                resampling_policy=resampling_policy,
                resampling_context=resampling_context,
                input_provider=_fold_input_provider,
                **identity_kwargs,
            )
        prepared = self._prepare_candidate_methods(
            X,
            y,
            n_final_features,
            resampling_plan_provider=resampling_plan_provider,
            resampling_policy=resampling_policy,
            resampling_context=resampling_context,
            **identity_kwargs,
        )
        X = prepared.X
        y = prepared.y
        X_uncorr = prepared.X_uncorr
        feature_mapping = prepared.feature_mapping
        n_target = prepared.n_target
        use_oracle_redundancy_penalty_effective = (
            prepared.use_oracle_redundancy_penalty_effective
        )
        method_results = prepared.method_results
        method_runtimes = prepared.method_runtimes
        n_features = X.shape[1]

        # Step 5: Aggregate methods into final feature votes
        mnpo_summary = None
        self.mnpo_diagnostics_ = {}
        from .mnpo.portfolio import resolve_method_result_eligibility

        selector_candidate_statuses = resolve_method_result_eligibility(method_results)
        legacy_vote_method_results = {
            name: payload
            for name, payload in method_results.items()
            if bool(
                selector_candidate_statuses.get(str(name), {}).get(
                    "legacy_vote_eligible", True
                )
            )
        }
        degraded_methods = [
            name
            for name, status in selector_candidate_statuses.items()
            if str(status.get("status", "eligible")) != "eligible"
        ]
        aggregation_status = "legacy_voting"
        if self.selection_strategy == "mnpo_portfolio":
            mnpo_output = self._mnpo_select_features(
                X_uncorr,
                y,
                n_target,
                n_final_features,
                method_results,
                method_runtimes,
                use_oracle_redundancy_penalty=use_oracle_redundancy_penalty_effective,
                fold_candidate_factory=fold_candidate_factory,
            )
            if mnpo_output is not None:
                (
                    selected_indices_local,
                    feature_votes,
                    feature_details,
                    mnpo_diagnostics,
                    mnpo_summary,
                ) = mnpo_output
                self.mnpo_diagnostics_ = mnpo_diagnostics
                aggregation_status = "mnpo_portfolio"
            else:
                logger.warning("MNPO strategy fallback: using legacy weighted voting.")
                feature_votes, feature_details = self._calculate_weighted_votes(
                    legacy_vote_method_results,
                    X_uncorr.shape[1],
                )
                selected_indices_local = np.argsort(feature_votes)[::-1][
                    :n_final_features
                ]
                aggregation_status = "mnpo_legacy_vote_fallback"
                self.mnpo_diagnostics_ = {
                    "status": "no_eligible_mnpo_candidates",
                    "selector_candidate_statuses": {
                        name: dict(status)
                        for name, status in selector_candidate_statuses.items()
                    },
                    "mnpo_degraded_excluded_methods": list(degraded_methods),
                }
        else:
            feature_votes, feature_details = self._calculate_weighted_votes(
                legacy_vote_method_results,
                X_uncorr.shape[1],
            )
            selected_indices_local = np.argsort(feature_votes)[::-1][:n_final_features]

        has_eligible_selector_evidence = bool(
            np.any(np.asarray(feature_votes, dtype=float) > 0.0)
        )
        fail_closed_no_eligible_evidence = bool(
            any(
                bool(status.get("fail_closed", False))
                for status in selector_candidate_statuses.values()
            )
            and not has_eligible_selector_evidence
        )
        if fail_closed_no_eligible_evidence:
            selected_indices_local = np.array([], dtype=int)
            aggregation_status = "fail_closed_no_eligible_selector_evidence"

        # Step 6: Ensure final indices are valid and padded from vote ranking if needed.
        vote_ranking = np.argsort(feature_votes)[::-1]
        if selected_indices_local is None:
            selected_indices_local = np.array([], dtype=int)
        selected_indices_local = np.asarray(selected_indices_local, dtype=int).ravel()
        ordered_selected = []
        seen_selected = set()
        for idx in selected_indices_local:
            idx_i = int(idx)
            if not (0 <= idx_i < X_uncorr.shape[1]) or idx_i in seen_selected:
                continue
            seen_selected.add(idx_i)
            ordered_selected.append(idx_i)
        selected_indices_local = np.asarray(ordered_selected, dtype=int)
        if (
            selected_indices_local.size < n_final_features
            and not fail_closed_no_eligible_evidence
        ):
            fill = []
            selected_set = {int(i) for i in selected_indices_local.tolist()}
            for idx in vote_ranking:
                idx_i = int(idx)
                if idx_i in selected_set:
                    continue
                fill.append(idx_i)
                selected_set.add(idx_i)
                if selected_indices_local.size + len(fill) >= n_final_features:
                    break
            if fill:
                selected_indices_local = np.concatenate(
                    [selected_indices_local, np.asarray(fill, dtype=int)]
                )
        selected_indices_local = selected_indices_local[:n_final_features]

        # Map back to original indices
        selected_indices_original = feature_mapping[selected_indices_local]
        if self.correlation_mode == "grouped":
            selected_indices_original = np.array(
                sorted(
                    selected_indices_original,
                    key=lambda i: identity_kwargs["feature_ids"][i],
                ),
                dtype=int,
            )
        self.augmentation_diagnostics_ = {"applied": False, "reason": "disabled"}
        if self.augmentation_ranker and self.correlation_mode == "grouped":
            self.augmentation_diagnostics_["reason"] = "grouped_correlation"
        elif self.augmentation_ranker:
            # Classical post-selection augmentation over the selector's surviving
            # features (training data only); see selection_augmentation.py.
            from .selection_augmentation import augment_selection

            policy = str(resampling_policy or "iid").strip().lower()
            if resampling_context is not None and resampling_context.is_structured:
                policy = resampling_context.policy.kind
            additions_local, self.augmentation_diagnostics_ = augment_selection(
                np.asarray(X)[:, feature_mapping],
                y,
                selected_indices_local,
                ranker=str(self.augmentation_ranker),
                budget=int(self.augmentation_budget),
                seed=int(
                    self.random_state
                    if isinstance(self.random_state, (int, np.integer))
                    else 0
                ),
                positive_only=self.augmentation_positive_only,
                resampling_policy=policy,
            )
            added_original = feature_mapping[np.asarray(additions_local, dtype=int)]
            self.augmentation_diagnostics_["additions_original"] = (
                added_original.tolist()
            )
            if additions_local:
                selected_indices_original = np.concatenate(
                    [
                        np.asarray(selected_indices_original, dtype=int),
                        added_original,
                    ]
                )

        result = self._build_selection_result(
            prepared,
            n_final_features=n_final_features,
            selected_indices_original=selected_indices_original,
            feature_votes=feature_votes,
            feature_details=feature_details,
            mnpo_summary=mnpo_summary,
            aggregation_status=aggregation_status,
            fail_closed_no_eligible_evidence=fail_closed_no_eligible_evidence,
            has_eligible_selector_evidence=has_eligible_selector_evidence,
            legacy_vote_method_results=legacy_vote_method_results,
            degraded_methods=degraded_methods,
            selector_candidate_statuses=selector_candidate_statuses,
            discoveries=discoveries,
            identity_kwargs=identity_kwargs,
        )
        if self.correlation_mode == "grouped":
            from .grouped_preparation import correlation_policy

            grouped_policy = correlation_policy(self)
        else:
            # Preserve legacy publication/failure semantics; grouped fitting
            # publishes usable state only after every remaining step succeeds.
            self.selection_result_ = result
            self._fit_correlation_mode = self.correlation_mode
            self.selected_features_indices_ = selected_indices_original
            self.feature_scores_ = result.selected_feature_votes

        # Create visualization
        try:
            self._plot_feature_importance(feature_votes, selected_indices_local)
        except Exception:
            if self.correlation_mode == "grouped":
                self.correlation_prefilter_fit_ = None
                self.mnpo_diagnostics_ = {}
                self.resampling_diagnostics_ = {}
                self._feature_importance_plot_payload = None
                self.feature_importance_plot_ = None
            raise

        logger.info(
            "Feature selection completed: selected %d/%d features",
            len(selected_indices_original),
            n_features,
        )

        if self.selection_strategy == "mnpo_portfolio" and self.mnpo_diagnostics_:
            logger.debug("MNPO portfolio summary:")
            portfolio = self.mnpo_diagnostics_.get("portfolio_weights", {})
            oracle_weights = self.mnpo_diagnostics_.get("oracle_weights", {})
            logger.debug(
                "  Portfolio candidates: %s",
                self.mnpo_diagnostics_.get("portfolio_candidates", []),
            )
            logger.debug("  Portfolio weights: %s", portfolio)
            logger.debug("  Oracle trust weights: %s", oracle_weights)
        else:
            logger.debug("Method weights used in voting:")
            method_weights = self._read_method_weights()
            for method, weight in method_weights.items():
                if method in method_results:
                    logger.debug("  %s: %sx weight", method, weight)

        # Transform data
        X_selected = X[:, selected_indices_original]
        if self.correlation_mode == "grouped":
            self._grouped_input_feature_ids_ = identity_kwargs["feature_ids"]
            self._grouped_policy_ = grouped_policy
            self.selection_result_ = result
            self._fit_correlation_mode = self.correlation_mode
            self.selected_features_indices_ = selected_indices_original
            self.feature_scores_ = result.selected_feature_votes

        if return_result_object:
            return X_selected, result
        else:
            return X_selected

    def transform(self, X, *, feature_ids=None):
        """Transform new data using selected features."""
        # Defensive reset for repeated inference-only calls on long-lived instances.
        self._eval_multimodel_fold_log = []
        if self.selected_features_indices_ is None:
            raise RuntimeError("Selector has not been fitted yet.")
        fitted_mode = getattr(self, "_fit_correlation_mode", "legacy")
        if fitted_mode != getattr(self, "correlation_mode", "legacy"):
            raise RuntimeError("correlation_mode_changed_requires_refit")
        if fitted_mode == "grouped":
            from .grouped_preparation import transform_selected

            return transform_selected(self, X, feature_ids)
        if feature_ids is not None:
            raise ValueError("feature_ids_keyword_requires_grouped_correlation_mode")
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        return X[:, self.selected_features_indices_]
