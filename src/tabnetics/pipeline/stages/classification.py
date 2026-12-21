"""Allocate classifier budgets, evaluate training folds and route the final refit."""

from __future__ import annotations

import copy
import warnings
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tabnetics.classification.backends import (
    ClassifierBackend,
    FLAMLBackend,
    MNPOClassifierBackend,
    OptunaBackend,
    SklearnBackend,
)
from tabnetics.classification.registry import (
    ClassifierRuntimeFacts,
    SupportLevel,
    resolve_classifier_capabilities,
)

from ..balancing import (
    TrainingBalanceConfig,
    TrainingBalanceContractError,
    TrainingBalanceResult,
    apply_training_balance,
)
from ..resampling import (
    FitResamplingContext,
    ResamplingContractError,
    ResolvedSplitPlan,
    coerce_sample_weights,
)


class ClassificationStage:
    """Allocate classifier budgets, evaluate training folds and route the final refit."""

    def _classifier_fold_factory(
        self, X, y, seed, context, dataset_name, *, typed, batches=None,
    ):
        """Bind raw outer training rows for ordinary classifier CV, before fitting any stages."""
        if self._classification_cfg().stage2_representation_scope == "conditional":
            return None
        unsupported = [name for name in (
            "enable_maqc_pairing", "auto_router_enabled",
        ) if getattr(self.config, name)]
        if context.policy.kind != "iid":
            unsupported.append(f"structured_resampling={context.policy.kind}")
        if typed or self.config.fs_correlation_mode == "grouped":
            unsupported.append("typed_or_grouped_input")
        if self.config.multiomics_adapter != "none" or self.config.meta_learning_selector_mode != "none":
            unsupported.append("multiomics_or_meta_learning")
        if unsupported:
            raise ValueError("Unsupported fold-local classifier selection: " + ", ".join(unsupported))

        config = copy.deepcopy(self.config)
        raw = np.asarray(X, dtype=float)
        batch_values = batches if batches is not None else context.batch_ids
        batch = np.asarray(batch_values, dtype=object) if len(batch_values) else None

        def fit_fold(train, valid):
            started = self._timer()
            inner = self._new_pipeline(copy.deepcopy(config))
            child_context = context.take(train, parent_split_fingerprint=context.fingerprint)
            view = inner._fit_components(
                raw[train], y[train], dataset_name=dataset_name, seed=seed,
                resampling_context=child_context, batch_labels=None if batch is None else batch[train],
                _classifier_fold_validation=raw[valid],
                _classifier_fold_batches=None if batch is None else batch[valid],
            )
            view.metadata.update(
                train_positions=train.tolist(), validation_positions=valid.tolist(),
                fs_train_positions=train[view.metadata.pop("fs_local_indices")].tolist(),
                wall_seconds=self._timer() - started,
            )
            return view

        return fit_fold

    @contextmanager
    def _classifier_fold_context(self, factory):
        previous = getattr(self, "_active_classifier_fold_factory", None)
        self._active_classifier_fold_factory = factory
        try:
            yield
        finally:
            self._active_classifier_fold_factory = previous

    def _select_model_via_cv(self, X_train: np.ndarray, y_train: np.ndarray, seed: int):
        model, model_name, _, _, _, _ = self._select_model_via_cv_scored(
            X_train=X_train, y_train=y_train, seed=seed
        )
        return model, model_name

    def _training_balance_cfg(self) -> TrainingBalanceConfig:
        value = getattr(self.config, "training_balance", None)
        if isinstance(value, TrainingBalanceConfig):
            return value
        if value is None:
            return TrainingBalanceConfig()
        return TrainingBalanceConfig.from_mapping(value)

    def _validate_training_balance_composition(
        self,
        *,
        fit_context: FitResamplingContext | None,
        callsite: str,
    ) -> TrainingBalanceConfig:
        balance = self._training_balance_cfg()
        if not balance.enabled:
            return balance
        cls_cfg = self._classification_cfg()
        unsupported: list[str] = []
        if str(cls_cfg.selection_mode).strip().lower() != "legacy":
            unsupported.append(f"selection_mode:{cls_cfg.selection_mode}")
        if str(cls_cfg.backend).strip().lower() != "sklearn":
            unsupported.append(f"backend:{cls_cfg.backend}")
        if bool(getattr(cls_cfg, "native_categorical_stage2_enabled", False)):
            unsupported.append("native_categorical_stage2")
        if bool(getattr(cls_cfg, "posthoc_calibration_enabled", False)):
            unsupported.append("posthoc_calibration_internal_refit")
        if bool(getattr(cls_cfg, "conformal_enabled", False)):
            unsupported.append("conformal_internal_refit")
        if bool(getattr(cls_cfg, "enable_svc_probability", False)):
            unsupported.append("svc_probability_internal_refit")
        if bool(getattr(cls_cfg, "include_tabpfn_model", False)):
            unsupported.append("tabpfn_opaque_backend")
        if bool(getattr(self.config, "typed_input_enabled", False)):
            unsupported.append("typed_or_mixed_input")
        if unsupported:
            raise TrainingBalanceContractError(
                "Training balancing v1 rejects classifier compositions with opaque or internal refits.",
                code="training_balance_unsupported_composition",
                diagnostics={"callsite": str(callsite), "unsupported": sorted(unsupported)},
            )
        if fit_context is not None and fit_context.policy.kind not in {"iid", "stratified"}:
            raise TrainingBalanceContractError(
                "Training balancing v1 supports only iid and stratified resampling policies.",
                code="unsupported_resampling_policy",
                diagnostics={
                    "callsite": str(callsite),
                    "policy": str(fit_context.policy.kind),
                },
            )
        return balance

    def _apply_final_training_balance(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        fit_context: FitResamplingContext | None,
        sample_weight: np.ndarray | None,
        callsite: str,
    ) -> TrainingBalanceResult | None:
        balance = self._validate_training_balance_composition(
            fit_context=fit_context,
            callsite=callsite,
        )
        if not balance.enabled:
            return None
        result = apply_training_balance(
            np.asarray(X_train, dtype=float),
            np.asarray(y_train).ravel(),
            config=balance,
            pipeline_seed=int(seed),
            context=fit_context,
            sample_weight=sample_weight,
        )
        records = dict(getattr(self, "_training_balance_final_provenance", {}) or {})
        records[str(callsite)] = result.provenance.to_dict()
        self._training_balance_final_provenance = records
        return result

    def _apply_model_cv_runtime_containment(
        self,
        candidate_names: Sequence[str],
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Tuple[List[str], Dict[str, Any]]:
        cls_cfg = self._classification_cfg()
        requested = [str(name) for name in candidate_names if str(name)]
        X_arr = np.asarray(X_train, dtype=float)
        y_arr = np.asarray(y_train)

        n_train = int(X_arr.shape[0]) if X_arr.ndim == 2 else int(y_arr.shape[0])
        n_features = int(X_arr.shape[1]) if X_arr.ndim == 2 and X_arr.size > 0 else 0
        p_over_n = float(n_features / max(1, n_train))
        classes, counts = np.unique(y_arr, return_counts=True)
        n_classes = int(classes.size)
        min_class_count = int(counts.min()) if counts.size > 0 else 0

        enabled = bool(cls_cfg.runtime_containment_enabled)
        high_p_over_n = p_over_n >= float(max(0.0, cls_cfg.runtime_high_p_over_n_threshold))
        high_class = n_classes >= int(max(2, cls_cfg.runtime_high_class_threshold))
        sparse_class = (
            min_class_count > 0
            and min_class_count <= int(max(1, cls_cfg.runtime_min_class_count_threshold))
        )

        max_candidates_cfg = int(cls_cfg.runtime_max_candidates)
        auto_cap = len(requested)
        if high_p_over_n and high_class:
            auto_cap = 3
        elif high_p_over_n or high_class or sparse_class:
            auto_cap = 4
        target_cap = max_candidates_cfg if max_candidates_cfg > 0 else auto_cap
        target_cap = int(max(1, min(target_cap, len(requested) if requested else 1)))

        meta: Dict[str, Any] = {
            "model_cv_runtime_containment_enabled": bool(enabled),
            "model_cv_runtime_containment_applied": False,
            "model_cv_runtime_containment_reason": "disabled" if not enabled else "not_needed",
            "model_cv_requested_candidates": tuple(requested),
            "model_cv_effective_candidates": tuple(requested),
            "model_cv_dropped_candidates": tuple(),
            "model_cv_runtime_cap": int(target_cap),
            "model_cv_runtime_max_candidates_cfg": int(max_candidates_cfg),
            "model_cv_runtime_p_over_n": float(p_over_n),
            "model_cv_runtime_n_classes": int(n_classes),
            "model_cv_runtime_min_class_count": int(min_class_count),
            "model_cv_runtime_regime_high_p_over_n": bool(high_p_over_n),
            "model_cv_runtime_regime_high_class": bool(high_class),
            "model_cv_runtime_regime_sparse_class": bool(sparse_class),
        }

        if not requested and (cls_cfg.stage2_allocation == "eligible" or cls_cfg.stage2_selection_rule == "paired"):
            raise ValueError("No requested classifiers remain after explicit exclusions")
        if cls_cfg.stage2_allocation == "eligible":
            # Defer the budget until the backend knows actual eligibility.
            return requested, meta
        if not requested:
            meta["model_cv_effective_candidates"] = ("lr",)
            return ["lr"], meta

        if (not enabled) or target_cap >= len(requested):
            return list(requested), meta

        keep: List[str] = []
        for anchor in ("lr", "svm_rbf"):
            if cls_cfg.stage2_selection_rule == "paired" and len(keep) == target_cap:
                break
            if anchor in requested and anchor not in keep:
                keep.append(anchor)

        priority = (
            "dlda",
            "shrinkage_lda",
            "nsc",
            "rp_ensemble",
            "pls_da_classifier",
            "nb",
            "svm_linear",
            "knn",
            "vote_ensemble",
            "elastic_net_lr",
            "rf",
            "lgbm",
            "extra_tree",
            "catboost",
            "gpc",
            "xgb",
            "tabpfn",
        )
        for name in priority:
            if len(keep) >= target_cap:
                break
            if name in requested and name not in keep:
                keep.append(name)

        for name in requested:
            if len(keep) >= target_cap:
                break
            if name not in keep:
                keep.append(name)

        dropped = [name for name in requested if name not in keep]
        reason_parts = []
        if high_p_over_n:
            reason_parts.append("high_p_over_n")
        if high_class:
            reason_parts.append("high_class_count")
        if sparse_class:
            reason_parts.append("sparse_class_count")
        if not reason_parts:
            reason_parts.append("hard_cap")

        meta["model_cv_runtime_containment_applied"] = bool(len(dropped) > 0)
        meta["model_cv_runtime_containment_reason"] = "+".join(reason_parts)
        meta["model_cv_effective_candidates"] = tuple(keep)
        meta["model_cv_dropped_candidates"] = tuple(dropped)
        return keep, meta

    def _make_sklearn_backend(self, candidate_names: Sequence[str]) -> SklearnBackend:
        cls_cfg = self._classification_cfg()
        return SklearnBackend(
            candidate_names=tuple(candidate_names),
            lr_max_iter=int(cls_cfg.lr_max_iter),
            use_hybrid_score=bool(cls_cfg.use_hybrid_score),
            hybrid_balanced_weight=float(cls_cfg.hybrid_balanced_weight),
            hybrid_macro_f1_weight=float(cls_cfg.hybrid_macro_f1_weight),
            max_train_test_gap=float(cls_cfg.stage2_max_train_test_gap),
            selection_rule=cls_cfg.stage2_selection_rule,
            paired_margin=cls_cfg.stage2_paired_margin,
            tree_complexity_penalty_enabled=bool(cls_cfg.stage2_tree_complexity_penalty_enabled),
            tree_complexity_penalty_strength=float(cls_cfg.stage2_tree_complexity_penalty_strength),
            n_jobs=int(getattr(cls_cfg, 'n_jobs', 1) or 1),
            enable_svc_probability=bool(getattr(cls_cfg, "enable_svc_probability", False)),
            build_xgb_model_fn=self._build_xgb_model,
            build_tabpfn_model_fn=self._build_tabpfn_model,
            warn_missing_backend_fn=self._warn_missing_model_backend,
        )

    def _get_classifier_backend(self, *, candidate_names: Sequence[str]) -> Tuple[ClassifierBackend, Dict[str, Any]]:
        cls_cfg = self._classification_cfg()
        selection_mode = str(cls_cfg.selection_mode or "legacy").strip().lower()
        backend_name = str(cls_cfg.backend or "sklearn").strip().lower()
        meta: Dict[str, Any] = {
            "classification_selection_mode": str(selection_mode),
            "classification_backend_requested": backend_name,
            "classification_backend_used": backend_name if selection_mode == "legacy" else "mnpo_hybrid",
        }

        base_optuna_budget = int(max(1, cls_cfg.optuna_time_budget))
        adjusted_optuna_budget = int(base_optuna_budget)
        base_budget = int(max(1, cls_cfg.flaml_time_budget))
        adjusted_budget = int(base_budget)
        if bool(getattr(self.config, "enable_maqc_pairing", False)):
            n_candidates = int(max(1, len(candidate_names)))
            raw_budget = float(base_budget) / float(n_candidates)
            meta["classification_flaml_time_budget_raw"] = int(base_budget)
            meta["classification_flaml_budget_divisor"] = int(n_candidates)
            meta["classification_flaml_time_budget_divided"] = float(raw_budget)
            adjusted_budget = int(max(1, raw_budget))

            raw_optuna_budget = float(base_optuna_budget) / float(n_candidates)
            meta["classification_optuna_time_budget_raw"] = int(base_optuna_budget)
            meta["classification_optuna_budget_divisor"] = int(n_candidates)
            meta["classification_optuna_time_budget_divided"] = float(raw_optuna_budget)
            adjusted_optuna_budget = int(max(1, raw_optuna_budget))

        # Phase 6: new hybrid selector path (regime-gated MNPO classifier oracle).
        if selection_mode in {"mnpo_hybrid", "tune_first"}:
            use_per_family_flaml = bool(getattr(cls_cfg, "oracle_use_per_family_flaml", True))
            tune_first_enabled = selection_mode == "tune_first"
            if backend_name != "flaml":
                use_per_family_flaml = False
                meta["classification_backend_fallback_reason"] = "mnpo_per_family_flaml_disabled_backend_not_flaml"
            if use_per_family_flaml and adjusted_budget < 15:
                warnings.warn(
                    "MNPO hybrid: per-family FLAML disabled because divided time budget fell below 15s floor.",
                    RuntimeWarning,
                )
                use_per_family_flaml = False
                meta["classification_backend_fallback_reason"] = "mnpo_flaml_budget_below_floor"
            if tune_first_enabled and not use_per_family_flaml:
                meta["classification_selection_mode_effective"] = "mnpo_hybrid"
                meta.setdefault(
                    "classification_selection_mode_fallback_reason",
                    "tune_first_requires_per_family_flaml",
                )

            backend = MNPOClassifierBackend(
                candidate_names=tuple(candidate_names),
                exclude_candidate_names=tuple(getattr(cls_cfg, "exclude_model_candidates", tuple()) or tuple()),
                regime_candidate_exclusions=tuple(
                    getattr(cls_cfg, "regime_candidate_exclusions", tuple()) or tuple()
                ),
                oracle_complexity_prior_overrides=tuple(
                    getattr(cls_cfg, "oracle_complexity_prior_overrides", tuple()) or tuple()
                ),
                oracle_k=int(cls_cfg.oracle_k),
                oracle_weighting_mode=str(cls_cfg.oracle_weighting_mode),
                oracle_include_robustness=bool(cls_cfg.oracle_include_robustness),
                oracle_include_complexity=bool(cls_cfg.oracle_include_complexity),
                oracle_include_calibration=bool(cls_cfg.oracle_include_calibration),
                oracle_include_worst_class_recall=bool(
                    getattr(cls_cfg, "oracle_include_worst_class_recall", True)
                ),
                oracle_include_james_stein=bool(cls_cfg.oracle_include_james_stein),
                oracle_complexity_shrinkage=bool(
                    getattr(cls_cfg, "oracle_complexity_shrinkage", False)
                ),
                oracle_include_cvar=bool(getattr(cls_cfg, "oracle_include_cvar", False)),
                oracle_cvar_alpha=float(getattr(cls_cfg, "oracle_cvar_alpha", 0.33) or 0.33),
                oracle_use_dynamic_complexity=bool(
                    getattr(cls_cfg, "oracle_use_dynamic_complexity", False)
                ),
                oracle_portfolio_diversity=bool(
                    getattr(cls_cfg, "oracle_portfolio_diversity", False)
                ),
                oracle_portfolio_overlap_threshold=float(
                    getattr(cls_cfg, "oracle_portfolio_overlap_threshold", 0.75) or 0.75
                ),
                oracle_portfolio_corr_threshold=float(
                    getattr(cls_cfg, "oracle_portfolio_corr_threshold", 0.85) or 0.85
                ),
                enable_hoeffding_racing=bool(cls_cfg.oracle_enable_hoeffding_racing),
                hoeffding_delta=float(cls_cfg.oracle_hoeffding_delta),
                enable_bbc=bool(cls_cfg.oracle_enable_bbc),
                bbc_bootstrap_rounds=int(cls_cfg.oracle_bbc_bootstrap_rounds),
                bbc_ci_level=float(cls_cfg.oracle_bbc_ci_level),
                enable_ensemble=bool(cls_cfg.oracle_enable_ensemble),
                multiclass_ensemble_threshold=int(getattr(cls_cfg, 'oracle_multiclass_ensemble_threshold', 4)),
                ensemble_voting_mode=str(getattr(cls_cfg, "oracle_ensemble_voting_mode", "hard") or "hard"),
                greedy_ensemble=bool(getattr(cls_cfg, "oracle_greedy_ensemble", False)),
                greedy_ensemble_rounds=int(getattr(cls_cfg, "oracle_greedy_ensemble_rounds", 10) or 10),
                candidate_pruning=bool(getattr(cls_cfg, "oracle_candidate_pruning", False)),
                candidate_pruning_threshold=float(getattr(cls_cfg, "oracle_candidate_pruning_threshold", 0.0) or 0.0),
                incumbent_early_stopping=bool(getattr(cls_cfg, "oracle_incumbent_early_stopping", False)),
                oracle_behavior_profile=str(getattr(cls_cfg, "oracle_behavior_profile", "current") or "current"),
                flaml_time_budget=int(max(1, adjusted_budget)),
                flaml_metric=str(cls_cfg.flaml_metric),
                flaml_n_jobs=1,
                use_per_family_flaml=bool(use_per_family_flaml),
                tune_first=bool(tune_first_enabled and use_per_family_flaml),
                min_n_for_automl=int(cls_cfg.min_n_for_automl),
                min_n_per_class_for_automl=int(cls_cfg.min_n_per_class_for_automl),
                min_n_per_class_for_cv=int(cls_cfg.min_n_per_class_for_cv),
                max_p_over_n_for_automl=int(cls_cfg.max_p_over_n_for_automl),
                lr_max_iter=int(cls_cfg.lr_max_iter),
                use_hybrid_score=bool(cls_cfg.use_hybrid_score),
                hybrid_balanced_weight=float(cls_cfg.hybrid_balanced_weight),
                hybrid_macro_f1_weight=float(cls_cfg.hybrid_macro_f1_weight),
                n_jobs=int(getattr(cls_cfg, 'n_jobs', 1) or 1),
                build_xgb_model_fn=self._build_xgb_model,
                build_tabpfn_model_fn=self._build_tabpfn_model,
                warn_missing_backend_fn=self._warn_missing_model_backend,
            )
            meta["classification_backend_used"] = "mnpo_hybrid"
            meta["classification_flaml_time_budget_effective"] = int(max(1, adjusted_budget))
            meta["classification_mnpo_use_per_family_flaml"] = bool(use_per_family_flaml)
            meta["classification_mnpo_oracle_k"] = int(cls_cfg.oracle_k)
            meta["classification_tune_first_enabled"] = bool(tune_first_enabled and use_per_family_flaml)
            return backend, meta

        if backend_name != "flaml":
            if backend_name == "optuna":
                backend = OptunaBackend(
                    candidate_names=tuple(candidate_names),
                    time_budget=int(adjusted_optuna_budget),
                    n_trials=int(cls_cfg.optuna_n_trials),
                    min_n_for_automl=int(cls_cfg.min_n_for_automl),
                    min_n_per_class_for_cv=int(cls_cfg.min_n_per_class_for_cv),
                    min_n_per_class_for_automl=int(cls_cfg.min_n_per_class_for_automl),
                    max_p_over_n_for_automl=int(cls_cfg.max_p_over_n_for_automl),
                    lr_max_iter=int(cls_cfg.lr_max_iter),
                    use_hybrid_score=bool(cls_cfg.use_hybrid_score),
                    hybrid_balanced_weight=float(cls_cfg.hybrid_balanced_weight),
                    hybrid_macro_f1_weight=float(cls_cfg.hybrid_macro_f1_weight),
                    n_jobs=int(getattr(cls_cfg, 'n_jobs', 1) or 1),
                    build_xgb_model_fn=self._build_xgb_model,
                    build_tabpfn_model_fn=self._build_tabpfn_model,
                    warn_missing_backend_fn=self._warn_missing_model_backend,
                )
                meta["classification_optuna_time_budget_effective"] = int(adjusted_optuna_budget)
                meta["classification_optuna_n_trials"] = int(cls_cfg.optuna_n_trials)
                return backend, meta
            return self._make_sklearn_backend(candidate_names), meta

        if bool(getattr(self.config, "enable_maqc_pairing", False)) and float(
            meta.get("classification_flaml_time_budget_divided", 0.0)
        ) < 15.0:
            warnings.warn(
                "FLAML backend skipped: divided time budget below 15s floor under MAQC pairing.",
                RuntimeWarning,
            )
            meta["classification_backend_used"] = "sklearn"
            meta["classification_backend_fallback_reason"] = "flaml_budget_below_floor"
            return self._make_sklearn_backend(candidate_names), meta
        adjusted_budget = int(max(15, adjusted_budget))

        backend = FLAMLBackend(
            time_budget=int(adjusted_budget),
            estimator_list=tuple(cls_cfg.flaml_estimator_list),
            metric=str(cls_cfg.flaml_metric),
            n_jobs=int(cls_cfg.n_jobs),
            min_n_for_automl=int(cls_cfg.min_n_for_automl),
            min_n_per_class_for_cv=int(cls_cfg.min_n_per_class_for_cv),
            min_n_per_class_for_automl=int(cls_cfg.min_n_per_class_for_automl),
            max_p_over_n_for_automl=int(cls_cfg.max_p_over_n_for_automl),
        )
        meta["classification_flaml_time_budget_effective"] = int(adjusted_budget)
        return backend, meta

    def _select_model_via_cv_scored(self, X_train: np.ndarray, y_train: np.ndarray, seed: int):
        requested_candidates = self._resolved_model_candidates()
        candidate_names, runtime_meta = self._apply_model_cv_runtime_containment(
            candidate_names=requested_candidates,
            X_train=X_train,
            y_train=y_train,
        )
        if not candidate_names:
            candidate_names = ["lr"]
            runtime_meta["model_cv_effective_candidates"] = ("lr",)

        classes, counts = np.unique(np.asarray(y_train).ravel(), return_counts=True)
        n_classes = int(classes.size)
        class_counts = np.asarray(counts, dtype=int)
        fit_context = getattr(self, "_active_fit_resampling_context", None)
        training_balance = self._validate_training_balance_composition(
            fit_context=(fit_context if isinstance(fit_context, FitResamplingContext) else None),
            callsite="classifier_selection_cv",
        )
        sample_weight_arr: Optional[np.ndarray] = None
        if isinstance(fit_context, FitResamplingContext) and fit_context.sample_weights:
            sample_weight_arr = np.asarray(
                coerce_sample_weights(
                    fit_context.sample_weights,
                    n_rows=int(np.asarray(y_train).ravel().size),
                    field_name="classifier_selection_sample_weights",
                    require_positive_mass=True,
                ),
                dtype=float,
            )
        if sample_weight_arr is not None:
            cls_cfg = self._classification_cfg()
            capability_config = {
                "enable_svc_probability": bool(
                    getattr(cls_cfg, "enable_svc_probability", False)
                ),
            }
            weighted_admitted: List[str] = []
            weighted_excluded: Dict[str, str] = {}
            for candidate_name in candidate_names:
                resolved = resolve_classifier_capabilities(
                    str(candidate_name),
                    runtime=ClassifierRuntimeFacts(
                        n_classes=max(2, n_classes),
                        sample_weight_requested=True,
                        structured_resampling_requested=bool(
                            fit_context is not None
                            and fit_context.policy.kind != "iid"
                        ),
                    ),
                    config=capability_config,
                )
                if resolved.is_available:
                    weighted_admitted.append(str(candidate_name))
                else:
                    reasons = tuple(resolved.availability_reasons)
                    weighted_excluded[str(candidate_name)] = (
                        str(reasons[0]) if reasons else "sample_weight:unsupported"
                    )
            if not weighted_admitted:
                raise RuntimeError(
                    "sample_weight_no_effectively_supported_classifier:"
                    + ",".join(sorted(weighted_excluded))
                )
            candidate_names = weighted_admitted
            runtime_meta["model_cv_effective_candidates"] = tuple(candidate_names)
            runtime_meta["model_cv_sample_weight_requested"] = True
            runtime_meta["model_cv_sample_weight_excluded_candidates"] = dict(
                weighted_excluded
            )
            runtime_meta["model_cv_sample_weight_admitted_candidates"] = tuple(
                weighted_admitted
            )
        structured_policy = bool(
            isinstance(fit_context, FitResamplingContext)
            and fit_context.policy.kind != "iid"
        )
        if structured_policy:
            if fit_context.n_rows != int(np.asarray(y_train).ravel().size):
                raise ResamplingContractError(
                    "Classifier context is not aligned with y_train.",
                    code="context_row_mismatch",
                    diagnostics={
                        "context_rows": fit_context.n_rows,
                        "y_rows": int(np.asarray(y_train).ravel().size),
                        "callsite": "classifier_selection",
                    },
                )
            admitted_candidates: List[str] = []
            excluded_candidates: Dict[str, str] = {}
            cls_cfg = self._classification_cfg()
            capability_config = {
                "enable_svc_probability": bool(
                    getattr(cls_cfg, "enable_svc_probability", False)
                ),
            }
            for candidate_name in candidate_names:
                resolved = resolve_classifier_capabilities(
                    str(candidate_name),
                    runtime=ClassifierRuntimeFacts(
                        n_classes=max(2, n_classes),
                        structured_resampling_requested=True,
                    ),
                    config=capability_config,
                )
                if resolved.structured_resampling is SupportLevel.SUPPORTED:
                    admitted_candidates.append(str(candidate_name))
                else:
                    excluded_candidates[str(candidate_name)] = (
                        "non_iid_internal_resampling_unsupported:"
                        f"classifier:{resolved.canonical_name}:"
                        f"{resolved.structured_resampling.value}"
                    )
            candidate_names = admitted_candidates
            if not candidate_names:
                if sample_weight_arr is not None:
                    raise RuntimeError(
                        "sample_weight_no_supported_classifier_after_structured_resampling"
                    )
                if cls_cfg.stage2_allocation == "eligible" or cls_cfg.stage2_selection_rule == "paired":
                    raise ValueError("No requested classifier supports structured resampling")
                candidate_names = ["lr"]
            runtime_meta["model_cv_structured_resampling_policy"] = str(
                fit_context.policy.kind
            )
            runtime_meta["model_cv_structured_resampling_excluded"] = dict(
                excluded_candidates
            )
            runtime_meta["model_cv_effective_candidates"] = tuple(candidate_names)

        classifier_cv_plan: Optional[ResolvedSplitPlan] = None
        classifier_cv_pairs = None
        if structured_policy and class_counts.size > 0 and int(np.min(class_counts)) >= 2:
            requested_cv_splits = int(max(2, min(5, int(np.min(class_counts)))))
            classifier_cv_plan = self._resolve_inner_split_plan(
                fit_context,
                np.asarray(y_train).ravel(),
                purpose="classifier_selection_cv",
                n_splits=requested_cv_splits,
                n_repeats=1,
                seed=int(seed),
                stratified=True,
                shuffle=True,
            )
            classifier_cv_pairs = classifier_cv_plan.index_pairs()
            runtime_meta["model_cv_resampling_plan"] = classifier_cv_plan.to_metadata()

        backend, dispatch_meta = self._get_classifier_backend(candidate_names=candidate_names)
        runtime_meta.update(dispatch_meta)

        if training_balance.enabled and not isinstance(backend, SklearnBackend):
            raise TrainingBalanceContractError(
                "Training balancing v1 is implemented only by the sklearn Stage-2 backend.",
                code="training_balance_backend_unsupported",
                diagnostics={"backend": str(backend.name())},
            )

        if sample_weight_arr is not None and not isinstance(backend, SklearnBackend):
            raise RuntimeError(
                "sample_weight_backend_unsupported:" + str(backend.name())
            )

        supports = backend.supports_dataset(
            n_samples=int(np.asarray(X_train).shape[0]),
            n_features=int(np.asarray(X_train).shape[1]),
            n_classes=int(n_classes),
            class_counts=class_counts,
        )
        if (not supports) and backend.name() in {"flaml", "optuna"}:
            runtime_meta["classification_backend_used"] = "sklearn"
            runtime_meta["classification_backend_fallback_reason"] = "dataset_not_supported"
            backend = self._make_sklearn_backend(candidate_names=candidate_names)

        scoring = self._classification_cfg().stage2_scoring
        balance_kwargs = (
            {"training_balance": training_balance, "balance_context": fit_context}
            if isinstance(backend, SklearnBackend) else {}
        )
        if self._classification_cfg().stage2_allocation == "eligible":
            balance_kwargs["eligible_limit"] = (
                runtime_meta["model_cv_runtime_cap"] if runtime_meta["model_cv_runtime_containment_enabled"] else 0
            )
        if self._classification_cfg().stage2_representation_scope == "fold_local":
            factory = getattr(self, "_active_classifier_fold_factory", None)
            if factory is None or not isinstance(backend, SklearnBackend):
                raise ValueError("Fold-local classifier selection requires aligned raw numeric training inputs.")
            balance_kwargs["fold_factory"] = factory
        stage2_start = self._timer()
        try:
            if sample_weight_arr is None:
                model, model_name, score, std, n_splits, backend_meta = backend.fit_and_select(
                    np.asarray(X_train, dtype=float),
                    np.asarray(y_train).ravel(),
                    seed=int(seed),
                    n_classes=int(n_classes),
                    class_counts=class_counts,
                    cv_splits=5,
                    scoring=scoring,
                    cv_plan=classifier_cv_pairs,
                    **balance_kwargs,
                )
            else:
                model, model_name, score, std, n_splits, backend_meta = backend.fit_and_select(
                    np.asarray(X_train, dtype=float),
                    np.asarray(y_train).ravel(),
                    seed=int(seed),
                    n_classes=int(n_classes),
                    class_counts=class_counts,
                    cv_splits=5,
                    scoring=scoring,
                    cv_plan=classifier_cv_pairs,
                    sample_weight=sample_weight_arr,
                    **balance_kwargs,
                )
        except (ImportError, RuntimeError) as exc:
            if backend.name() in {"flaml", "optuna"}:
                warnings.warn(
                    f"{backend.name().upper()} backend unavailable/unsupported ({exc}); falling back to sklearn backend.",
                    RuntimeWarning,
                )
                runtime_meta["classification_backend_used"] = "sklearn"
                runtime_meta["classification_backend_fallback_reason"] = str(type(exc).__name__)
                fallback = self._make_sklearn_backend(candidate_names=candidate_names)
                model, model_name, score, std, n_splits, backend_meta = fallback.fit_and_select(
                    np.asarray(X_train, dtype=float),
                    np.asarray(y_train).ravel(),
                    seed=int(seed),
                    n_classes=int(n_classes),
                    class_counts=class_counts,
                    cv_splits=5,
                    scoring=scoring,
                    cv_plan=classifier_cv_pairs,
                )
            else:
                raise
        runtime_meta["classification_stage2_wall_seconds"] = float(max(0.0, self._timer() - stage2_start))

        if isinstance(backend_meta, dict):
            runtime_meta.update(dict(backend_meta))
        if self._classification_cfg().stage2_allocation == "eligible":
            effective = runtime_meta["model_cv_effective_candidates"]
            runtime_meta["model_cv_dropped_candidates"] = tuple(
                name for name in requested_candidates if name not in effective
            )
        runtime_meta["classification_backend_used"] = str(
            runtime_meta.get("classification_backend_used", getattr(backend, "name", lambda: "sklearn")())
        )
        return model, model_name, float(score), float(std), int(n_splits), runtime_meta

    def _resolved_model_candidates(self) -> List[str]:
        cls_cfg = self._classification_cfg()
        ordered: List[str] = []
        seen: Set[str] = set()
        seen_alias_groups: Set[str] = set()
        alias_groups = {
            "dlda": "lda_shrink",
            "shrinkage_lda": "lda_shrink",
        }

        def _append(name: str) -> None:
            model_name = str(name).strip()
            if not model_name:
                return
            alias_key = str(alias_groups.get(model_name, model_name))
            if alias_key in seen_alias_groups:
                return
            if model_name not in seen:
                ordered.append(model_name)
                seen.add(model_name)
                seen_alias_groups.add(alias_key)

        for name in cls_cfg.model_candidates:
            _append(name)

        if cls_cfg.include_elastic_net_model:
            _append("elastic_net_lr")
        if cls_cfg.include_rf_model:
            _append("rf")
        if cls_cfg.include_knn_model:
            _append("knn")
        if cls_cfg.include_svm_linear_model:
            _append("svm_linear")
        if cls_cfg.include_dlda_model:
            _append("dlda")
        if bool(getattr(cls_cfg, "include_nsc_model", False)):
            _append("nsc")
        if bool(getattr(cls_cfg, "include_pls_da_model", False)):
            _append("pls_da_classifier")
        if bool(getattr(cls_cfg, "include_gpc_model", False)):
            _append("gpc")
        if bool(cls_cfg.include_nb_model):
            _append("nb")
        if bool(cls_cfg.include_vote_ensemble_model):
            _append("vote_ensemble")
        if bool(getattr(cls_cfg, "include_rp_ensemble_model", False)):
            _append("rp_ensemble")
        if bool(getattr(cls_cfg, "include_dbda_model", False)):
            _append("dbda")
        if bool(getattr(cls_cfg, "include_gqda_model", False)):
            _append("gqda")
        if bool(getattr(cls_cfg, "include_bc_svm_linear_model", False)):
            _append("bc_svm_linear")
        if bool(getattr(cls_cfg, "include_sglnn_model", False)):
            _append("sglnn")
        if bool(cls_cfg.include_xgb_model):
            _append("xgb")
        if bool(getattr(cls_cfg, "include_lgbm_model", False)):
            _append("lgbm")
        if bool(getattr(cls_cfg, "include_extra_tree_model", False)):
            _append("extra_tree")
        if bool(getattr(cls_cfg, "include_catboost_model", False)):
            _append("catboost")
        if bool(cls_cfg.include_tabpfn_model):
            _append("tabpfn")
        excluded_alias_groups = {
            str(alias_groups.get(str(name).strip(), str(name).strip()))
            for name in tuple(getattr(cls_cfg, "exclude_model_candidates", tuple()) or tuple())
            if str(name).strip()
        }
        return [
            name
            for name in ordered
            if str(alias_groups.get(name, name)) not in excluded_alias_groups
        ]

    @staticmethod
    def _format_optional_candidate_failure(exc: BaseException) -> str:
        detail = str(exc).strip()
        name = type(exc).__name__
        return name if not detail else f"{name}: {detail}"

    def _warn_missing_model_backend(
        self,
        model_name: str,
        package_name: str,
        reason: Optional[str] = None,
    ) -> None:
        if model_name in self._warned_missing_model_backends:
            return
        detail = str(reason or "").strip()
        if detail:
            message = (
                f"Requested model candidate '{model_name}' could not be constructed via "
                f"optional dependency '{package_name}' ({detail}). Skipping this candidate."
            )
        else:
            message = (
                f"Requested model candidate '{model_name}' but optional dependency "
                f"'{package_name}' is unavailable. Skipping this candidate."
            )
        warnings.warn(
            message,
            RuntimeWarning,
        )
        self._warned_missing_model_backends.add(model_name)
