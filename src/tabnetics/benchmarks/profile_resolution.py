"""Resolve benchmark profiles, feature-selection choices and pipeline options."""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tabnetics.datasets.benchmark_catalog import BenchmarkDatasetSpec
from tabnetics.domains.bio import infer_prefilter_data_domain
from tabnetics.pipeline.pipeline import ClassificationConfig, DFFSConfig, DistributionFitterConfig

from .profiles import FS_METHOD_SETS, MODEL_CANDIDATE_PROFILES


_SPARSE_SCREENING_MODE_ALIASES: Dict[str, str] = {
    "strong": "prefilter_aggressive",
    "gap_safe": "prefilter_balanced",
    "slores": "prefilter_conservative",
}
_SPARSE_SCREENING_MODE_VALID = {
    "none",
    "prefilter_aggressive",
    "prefilter_balanced",
    "prefilter_conservative",
}
_DEPRECATED_TOGGLE_WARNED: set[str] = set()
__tabnetics_execution_ephemeral_globals__ = ("_DEPRECATED_TOGGLE_WARNED",)


def _warn_deprecated_toggle_once(key: str, message: str) -> None:
    if key in _DEPRECATED_TOGGLE_WARNED:
        return
    _DEPRECATED_TOGGLE_WARNED.add(str(key))
    warnings.warn(message, DeprecationWarning)


def _canonicalize_sparse_screening_mode(mode: Any, *, warn_deprecated: bool = False) -> str:
    raw = str(mode if mode is not None else "none").strip().lower()
    if raw in _SPARSE_SCREENING_MODE_ALIASES:
        canonical = _SPARSE_SCREENING_MODE_ALIASES[raw]
        if warn_deprecated:
            warnings.warn(
                f"--fs-sparse-multinomial-screening-mode={raw!r} is deprecated; "
                f"use {canonical!r} instead.",
                DeprecationWarning,
            )
        raw = canonical
    if raw not in _SPARSE_SCREENING_MODE_VALID:
        raw = "none"
    return raw


def _warn_deprecated_df_fastpath_args(args: argparse.Namespace) -> None:
    """Emit one-time warnings for legacy no-op DF fast-path CLI flags."""
    if bool(getattr(args, "enable_df_fastpath", False)):
        _warn_deprecated_toggle_once(
            "enable_df_fastpath",
            "--enable-df-fastpath is deprecated and ignored; the DF fast-path was removed.",
        )
    if str(getattr(args, "df_fastpath_trigger", "small_n_or_low_unique") or "small_n_or_low_unique") != "small_n_or_low_unique":
        _warn_deprecated_toggle_once(
            "df_fastpath_trigger",
            "--df-fastpath-trigger is deprecated and ignored; the DF fast-path was removed.",
        )
    if int(getattr(args, "df_fastpath_small_n_threshold", 250) or 250) != 250:
        _warn_deprecated_toggle_once(
            "df_fastpath_small_n_threshold",
            "--df-fastpath-small-n-threshold is deprecated and ignored; the DF fast-path was removed.",
        )
    if float(getattr(args, "df_fastpath_unique_ratio_threshold", 0.05) or 0.05) != 0.05:
        _warn_deprecated_toggle_once(
            "df_fastpath_unique_ratio_threshold",
            "--df-fastpath-unique-ratio-threshold is deprecated and ignored; the DF fast-path was removed.",
        )
    if int(getattr(args, "df_fastpath_n_unique_threshold", 12) or 12) != 12:
        _warn_deprecated_toggle_once(
            "df_fastpath_n_unique_threshold",
            "--df-fastpath-n-unique-threshold is deprecated and ignored; the DF fast-path was removed.",
        )


def _parse_csv_or_space_list(raw: Any) -> Tuple[str, ...]:
    """Parse a comma/space-separated list argument into a stable tuple."""
    if raw is None:
        return tuple()
    if isinstance(raw, (list, tuple)):
        toks = [str(x) for x in raw]
    else:
        toks = re.split(r"[,\s]+", str(raw))
    cleaned = [t.strip().lower() for t in toks if str(t).strip()]
    return tuple(cleaned)


def _resolve_fs_method_stack(raw: Any) -> Tuple[str, ...]:
    """Resolve a method stack from either a preset name or explicit list."""
    if raw is None:
        return tuple()
    token = str(raw).strip()
    if not token:
        return tuple()
    if token in FS_METHOD_SETS:
        return tuple(str(m) for m in FS_METHOD_SETS[token])
    return tuple(str(m) for m in _parse_csv_or_space_list(token))


def _resolve_tier_lockout_fallback_methods(
    args: argparse.Namespace,
    default_methods: Sequence[str],
) -> Tuple[str, ...]:
    explicit = _resolve_fs_method_stack(getattr(args, "tier_lockout_fallback_methods", ""))
    if explicit:
        return explicit
    preset = _resolve_fs_method_stack(getattr(args, "tier_lockout_fallback_fs_method_set", ""))
    if preset:
        return preset
    return tuple(str(m) for m in default_methods)


def _resolve_regime_gating_simple_methods(
    args: argparse.Namespace,
    default_methods: Sequence[str],
) -> Tuple[str, ...]:
    explicit = _resolve_fs_method_stack(getattr(args, "regime_gating_simple_methods", ""))
    if explicit:
        return explicit
    preset = _resolve_fs_method_stack(getattr(args, "regime_gating_simple_fs_method_set", ""))
    if preset:
        return preset
    return tuple(str(m) for m in default_methods)


def _parse_tier_routing_table(raw: Any) -> Dict[str, Tuple[str, ...]]:
    """Parse tier-routing spec.

    Supports:
    - JSON dict: {"easy":"strict_plus_mrmr","hard":"m1,m2"}
    - ';'-separated k=v pairs: easy=strict_plus_mrmr;hard=m1,m2
    """
    out: Dict[str, Tuple[str, ...]] = {}
    if raw is None:
        return out
    text = str(raw).strip()
    if not text:
        return out

    parsed: Any = None
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
    if isinstance(parsed, dict):
        for tier_raw, methods_raw in parsed.items():
            tier = str(tier_raw).strip().lower()
            if tier not in {"easy", "medium", "hard", "very_hard"}:
                continue
            methods = _resolve_fs_method_stack(methods_raw)
            if methods:
                out[tier] = methods
        return out

    for chunk in text.split(";"):
        entry = str(chunk).strip()
        if not entry or "=" not in entry:
            continue
        tier_raw, methods_raw = entry.split("=", 1)
        tier = str(tier_raw).strip().lower()
        if tier not in {"easy", "medium", "hard", "very_hard"}:
            continue
        methods = _resolve_fs_method_stack(methods_raw)
        if methods:
            out[tier] = methods
    return out


def _apply_integrated_scenario_defaults(cfg: DFFSConfig, spec: BenchmarkDatasetSpec) -> None:
    if spec.validation_pipeline != "integrated":
        return
    scenario = str(spec.validation_scenario or "").strip()
    if scenario == "low_gof_downweighting":
        cfg.low_gof_downweighting = True
    elif scenario == "stability_signal":
        cfg.use_distribution_stability_weight = True
    elif scenario == "cdf_transform":
        cfg.apply_cdf_transform = True


def _resolve_model_candidates_from_args(args: argparse.Namespace) -> Tuple[str, ...]:
    explicit = tuple(getattr(args, "model_candidates", []) or ())
    if explicit:
        return explicit

    profile = str(getattr(args, "model_candidate_profile", "default") or "default").strip().lower()
    profiled = MODEL_CANDIDATE_PROFILES.get(profile, tuple())
    if profiled:
        return tuple(profiled)

    model_candidates: List[str] = ["lr", "svm_rbf"]
    if args.include_elastic_net_model:
        model_candidates.append("elastic_net_lr")
    if args.include_rf_model:
        model_candidates.append("rf")
    if args.include_knn_model:
        model_candidates.append("knn")
    if getattr(args, "include_svm_linear_model", False):
        model_candidates.append("svm_linear")
    if getattr(args, "include_dlda_model", False):
        model_candidates.append("dlda")
    if bool(getattr(args, "include_nsc_model", False)):
        model_candidates.append("nsc")
    if bool(getattr(args, "include_pls_da_model", False)):
        model_candidates.append("pls_da_classifier")
    if bool(getattr(args, "include_gpc_model", False)):
        model_candidates.append("gpc")
    if getattr(args, "include_nb_model", False):
        model_candidates.append("nb")
    if getattr(args, "include_vote_ensemble_model", False):
        model_candidates.append("vote_ensemble")
    if bool(getattr(args, "include_rp_ensemble_model", False)):
        model_candidates.append("rp_ensemble")
    if bool(getattr(args, "include_dbda_model", False)):
        model_candidates.append("dbda")
    if bool(getattr(args, "include_gqda_model", False)):
        model_candidates.append("gqda")
    if bool(getattr(args, "include_bc_svm_linear_model", False)):
        model_candidates.append("bc_svm_linear")
    if bool(getattr(args, "include_sglnn_model", False)):
        model_candidates.append("sglnn")
    if args.include_xgb_model:
        model_candidates.append("xgb")
    if bool(getattr(args, "include_lgbm_model", False)):
        model_candidates.append("lgbm")
    if bool(getattr(args, "include_extra_tree_model", False)):
        model_candidates.append("extra_tree")
    if bool(getattr(args, "include_catboost_model", False)):
        model_candidates.append("catboost")
    if args.include_tabpfn_model:
        model_candidates.append("tabpfn")
    return tuple(model_candidates)


def _flatten_cli_values(raw_values: Any) -> Tuple[str, ...]:
    if raw_values is None:
        return tuple()
    if isinstance(raw_values, (str, bytes)):
        raw_iter = [raw_values]
    else:
        raw_iter = list(raw_values)
    flattened: List[str] = []
    for raw in raw_iter:
        if isinstance(raw, (list, tuple, set)):
            flattened.extend(_flatten_cli_values(list(raw)))
            continue
        tokens = [
            str(token).strip()
            for token in re.split(r"[,\s]+", str(raw))
            if str(token).strip()
        ]
        flattened.extend(tokens)
    out: List[str] = []
    seen: set[str] = set()
    for token in flattened:
        if token in seen:
            continue
        out.append(str(token))
        seen.add(str(token))
    return tuple(out)


def _resolve_maqc_pairing_method_sets_from_args(args: argparse.Namespace) -> Tuple[Tuple[str, ...], Tuple[Tuple[str, ...], ...]]:
    if not bool(getattr(args, "enable_maqc_pairing", False)):
        return tuple(), tuple()

    names = tuple(getattr(args, "maqc_fs_method_sets", []) or ())
    if not names:
        # Conservative default: baseline strict selector plus two selectors that
        # directly target measured multiclass failure modes.
        names = tuple(
            name
            for name in (
                "strict_plus_mrmr",
                "mnpo_rankagg_extended",
                "mnpo_ova_extended",
            )
            if name in FS_METHOD_SETS
        )

    method_sets: List[Tuple[str, ...]] = []
    resolved_names: List[str] = []
    for name in names:
        if name in FS_METHOD_SETS:
            resolved_names.append(str(name))
            method_sets.append(FS_METHOD_SETS[name])

    return tuple(resolved_names), tuple(method_sets)


def _resolve_inner_n_jobs(args: argparse.Namespace) -> int:
    """Resolve adaptive inner parallelism from --inner-n-jobs and --max-workers.

    Strategy (TOP-1):
    - "auto" + max_workers > 1 → 1  (no inner parallelism to avoid over-subscription)
    - "auto" + max_workers == 1 → max(1, cpu_count // 2)
    - explicit integer → use as-is (-1 maps to cpu_count)
    """
    raw = str(getattr(args, "inner_n_jobs", "auto") or "auto").strip().lower()
    max_workers = int(getattr(args, "max_workers", 1) or 1)
    if raw == "auto":
        if max_workers > 1:
            return 1
        return max(1, (os.cpu_count() or 1) // 2)
    n = int(raw)
    if n == -1:
        return os.cpu_count() or 1
    return max(1, n)


def _build_base_config(args: argparse.Namespace, spec: BenchmarkDatasetSpec, seed: int) -> DFFSConfig:
    # Some method-set names are aliases for a shared method stack with additional
    # opt-in overlays enabled by default. Keep these presets local to config
    # construction so programmatic callers that use `_build_base_config()` (e.g.
    # tests) see consistent behavior.
    fs_method_set = str(getattr(args, "fs_method_set", "") or "").strip()
    preset_iter_pruning_bounded_cpss = fs_method_set == "mnpo_iterative_pruning_bounded_cpss_extended"
    preset_iter_pruning_bounded_pareto = fs_method_set in {
        "mnpo_iterative_pruning_bounded_pareto_extended",
        "mnpo_iterative_pruning_bounded_pareto_stability_extended",
    }
    preset_iter_pruning_bounded_pareto_stability = (
        fs_method_set == "mnpo_iterative_pruning_bounded_pareto_stability_extended"
    )
    preset_broad_bundle_a = fs_method_set == "mnpo_broad_bundle_a"
    preset_broad_bundle_b = fs_method_set == "mnpo_broad_bundle_b"
    preset_broad_bundle_c = fs_method_set == "mnpo_broad_bundle_c"

    model_candidates = _resolve_model_candidates_from_args(args)
    exclude_model_candidates = _flatten_cli_values(getattr(args, "exclude_classifiers", []))
    regime_candidate_exclusions = _flatten_cli_values(
        getattr(args, "classifier_regime_candidate_exclusions", [])
    )
    complexity_prior_overrides = _flatten_cli_values(
        getattr(args, "classifier_complexity_prior_override", [])
    )
    include_elastic = bool(args.include_elastic_net_model) or ("elastic_net_lr" in set(model_candidates))
    include_rf = bool(args.include_rf_model) or ("rf" in set(model_candidates))
    include_knn = bool(args.include_knn_model) or ("knn" in set(model_candidates))
    include_svm_linear = bool(getattr(args, "include_svm_linear_model", False)) or ("svm_linear" in set(model_candidates))
    include_dlda = bool(getattr(args, "include_dlda_model", False)) or ("dlda" in set(model_candidates))
    include_nsc = bool(getattr(args, "include_nsc_model", False)) or ("nsc" in set(model_candidates))
    include_pls_da = bool(getattr(args, "include_pls_da_model", False)) or ("pls_da_classifier" in set(model_candidates))
    include_gpc = bool(getattr(args, "include_gpc_model", False)) or ("gpc" in set(model_candidates))
    include_nb = bool(getattr(args, "include_nb_model", False)) or ("nb" in set(model_candidates))
    include_vote_ensemble = bool(getattr(args, "include_vote_ensemble_model", False)) or ("vote_ensemble" in set(model_candidates))
    include_rp_ensemble = bool(getattr(args, "include_rp_ensemble_model", False)) or ("rp_ensemble" in set(model_candidates))
    include_dbda = bool(getattr(args, "include_dbda_model", False)) or ("dbda" in set(model_candidates))
    include_gqda = bool(getattr(args, "include_gqda_model", False)) or ("gqda" in set(model_candidates))
    include_bc_svm_linear = bool(getattr(args, "include_bc_svm_linear_model", False)) or ("bc_svm_linear" in set(model_candidates))
    include_sglnn = bool(getattr(args, "include_sglnn_model", False)) or ("sglnn" in set(model_candidates))
    include_xgb = bool(args.include_xgb_model) or ("xgb" in set(model_candidates))
    include_lgbm = bool(getattr(args, "include_lgbm_model", False)) or ("lgbm" in set(model_candidates))
    include_extra_tree = bool(getattr(args, "include_extra_tree_model", False)) or ("extra_tree" in set(model_candidates))
    include_catboost = bool(getattr(args, "include_catboost_model", False)) or ("catboost" in set(model_candidates))
    include_tabpfn = bool(args.include_tabpfn_model) or ("tabpfn" in set(model_candidates))
    # TOP-1: Resolve adaptive inner parallelism.
    inner_n_jobs = _resolve_inner_n_jobs(args)
    classification_cfg = ClassificationConfig(
        selection_mode=str(getattr(args, "classifier_selection_mode", "legacy") or "legacy"),
        backend=str(getattr(args, "classification_backend", "sklearn") or "sklearn"),
        flaml_time_budget=int(getattr(args, "flaml_time_budget", 60) or 60),
        optuna_time_budget=int(getattr(args, "optuna_time_budget", 120) or 120),
        optuna_n_trials=int(getattr(args, "optuna_n_trials", 25) or 25),
        model_candidates=tuple(model_candidates),
        exclude_model_candidates=tuple(exclude_model_candidates),
        regime_candidate_exclusions=tuple(regime_candidate_exclusions),
        oracle_complexity_prior_overrides=tuple(complexity_prior_overrides),
        include_elastic_net_model=bool(include_elastic),
        include_rf_model=bool(include_rf),
        include_knn_model=bool(include_knn),
        include_svm_linear_model=bool(include_svm_linear),
        include_dlda_model=bool(include_dlda),
        include_nsc_model=bool(include_nsc),
        include_pls_da_model=bool(include_pls_da),
        include_gpc_model=bool(include_gpc),
        include_nb_model=bool(include_nb),
        include_vote_ensemble_model=bool(include_vote_ensemble),
        include_rp_ensemble_model=bool(include_rp_ensemble),
        include_dbda_model=bool(include_dbda),
        include_gqda_model=bool(include_gqda),
        include_bc_svm_linear_model=bool(include_bc_svm_linear),
        include_sglnn_model=bool(include_sglnn),
        include_xgb_model=bool(include_xgb),
        include_lgbm_model=bool(include_lgbm),
        include_extra_tree_model=bool(include_extra_tree),
        include_catboost_model=bool(include_catboost),
        include_tabpfn_model=bool(include_tabpfn),
        use_hybrid_score=bool(args.enable_hybrid_model_cv),
        hybrid_balanced_weight=float(getattr(args, "model_cv_balanced_weight", 0.6) or 0.6),
        hybrid_macro_f1_weight=float(getattr(args, "model_cv_macro_f1_weight", 0.4) or 0.4),
        runtime_containment_enabled=bool(getattr(args, "enable_model_cv_runtime_containment", False)),
        runtime_max_candidates=int(getattr(args, "model_cv_runtime_max_candidates", 0) or 0),
        runtime_high_p_over_n_threshold=float(
            getattr(args, "model_cv_runtime_high_p_over_n_threshold", 40.0) or 40.0
        ),
        runtime_high_class_threshold=int(getattr(args, "model_cv_runtime_high_class_threshold", 6) or 6),
        runtime_min_class_count_threshold=int(
            getattr(args, "model_cv_runtime_min_class_count_threshold", 12) or 12
        ),
        lr_max_iter=int(getattr(args, "model_cv_lr_max_iter", 10000) or 10000),
        oracle_k=int(getattr(args, "classifier_oracle_k", 1) or 1),
        oracle_weighting_mode=str(
            getattr(args, "classifier_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        oracle_include_calibration=not bool(
            getattr(args, "disable_classifier_oracle_calibration", False)
        ),
        oracle_include_worst_class_recall=not bool(
            getattr(args, "disable_classifier_oracle_worst_class", False)
        ),
        oracle_include_james_stein=not bool(
            getattr(args, "disable_classifier_oracle_james_stein", False)
        ),
        oracle_complexity_shrinkage=bool(
            getattr(args, "classifier_oracle_complexity_shrinkage", False)
        ),
        oracle_include_cvar=bool(
            getattr(args, "enable_classifier_oracle_cvar", False)
        ),
        oracle_cvar_alpha=float(
            getattr(args, "classifier_oracle_cvar_alpha", 0.33) or 0.33
        ),
        oracle_use_dynamic_complexity=bool(
            getattr(args, "enable_classifier_oracle_dynamic_complexity", False)
        ),
        oracle_portfolio_diversity=bool(
            getattr(args, "enable_classifier_oracle_portfolio_diversity", False)
        ),
        oracle_portfolio_overlap_threshold=float(
            getattr(args, "classifier_oracle_portfolio_overlap_threshold", 0.75) or 0.75
        ),
        oracle_portfolio_corr_threshold=float(
            getattr(args, "classifier_oracle_portfolio_corr_threshold", 0.85) or 0.85
        ),
        oracle_enable_hoeffding_racing=not bool(
            getattr(args, "disable_classifier_oracle_hoeffding_racing", False)
        ),
        oracle_hoeffding_delta=float(
            getattr(args, "classifier_oracle_hoeffding_delta", 0.10) or 0.10
        ),
        oracle_enable_bbc=not bool(getattr(args, "disable_classifier_oracle_bbc", False)),
        oracle_bbc_bootstrap_rounds=int(
            getattr(args, "classifier_oracle_bbc_bootstrap_rounds", 200) or 200
        ),
        oracle_bbc_ci_level=float(
            getattr(args, "classifier_oracle_bbc_ci_level", 0.90) or 0.90
        ),
        oracle_enable_ensemble=bool(getattr(args, "enable_classifier_oracle_ensemble", False)),
        oracle_ensemble_voting_mode=str(
            getattr(args, "classifier_oracle_ensemble_voting_mode", "hard") or "hard"
        ),
        oracle_greedy_ensemble=bool(
            getattr(args, "enable_classifier_oracle_greedy_ensemble", False)
        ),
        oracle_greedy_ensemble_rounds=int(
            getattr(args, "classifier_oracle_greedy_ensemble_rounds", 10) or 10
        ),
        oracle_candidate_pruning=bool(
            getattr(args, "enable_classifier_oracle_candidate_pruning", False)
        ),
        oracle_candidate_pruning_threshold=float(
            getattr(args, "classifier_oracle_candidate_pruning_threshold", 0.0) or 0.0
        ),
        oracle_incumbent_early_stopping=bool(
            getattr(args, "enable_classifier_oracle_incumbent_early_stopping", False)
        ),
        oracle_behavior_profile=str(
            getattr(args, "classifier_oracle_behavior_profile", "current") or "current"
        ).strip().lower(),
        oracle_use_per_family_flaml=not bool(
            getattr(args, "disable_classifier_oracle_per_family_flaml", False)
        ),
        posthoc_calibration_enabled=bool(
            getattr(args, "enable_classifier_posthoc_calibration", False)
        ),
        posthoc_calibration_method=str(
            getattr(args, "classifier_posthoc_calibration_method", "sigmoid") or "sigmoid"
        ),
        posthoc_calibration_fraction=float(
            getattr(args, "classifier_posthoc_calibration_fraction", 0.20) or 0.20
        ),
        posthoc_calibration_min_calibration=int(
            getattr(args, "classifier_posthoc_calibration_min_calibration", 20) or 20
        ),
        posthoc_calibration_refinement_stopping=not bool(
            getattr(args, "disable_classifier_posthoc_calibration_refinement_stopping", False)
        ),
        stage2_ratio_augmentation_enabled=bool(
            getattr(args, "enable_stage2_ratio_augmentation", False)
        ),
        stage2_ratio_max_features=int(
            getattr(args, "stage2_ratio_max_features", 16) or 16
        ),
        stage2_ratio_selection_method=str(
            getattr(args, "stage2_ratio_selection_method", "correlation") or "correlation"
        ),
        stage2_ratio_epsilon=float(
            getattr(args, "stage2_ratio_epsilon", 1e-6) or 1e-6
        ),
        conformal_enabled=bool(getattr(args, "enable_classifier_conformal", False)),
        conformal_alpha=float(getattr(args, "classifier_conformal_alpha", 0.10) or 0.10),
        conformal_calibration_fraction=float(
            getattr(args, "classifier_conformal_calibration_fraction", 0.25) or 0.25
        ),
        conformal_min_calibration=int(
            getattr(args, "classifier_conformal_min_calibration", 20) or 20
        ),
        conformal_output_sets=bool(
            getattr(args, "classifier_conformal_output_sets", False)
        ),
        conformal_method=str(
            getattr(args, "classifier_conformal_method", "split") or "split"
        ).strip().lower(),
        stage2_scoring=getattr(args, "stage2_scoring", "balanced_accuracy"),
        stage2_representation_scope=getattr(args, "stage2_representation_scope", "conditional"),
        stage2_allocation=getattr(args, "stage2_allocation", "legacy"),
        stage2_selection_rule=getattr(args, "stage2_selection_rule", "mean"),
        stage2_paired_margin=getattr(args, "stage2_paired_margin", 0.0),
        stage2_max_train_test_gap=float(
            getattr(args, "stage2_max_train_test_gap", 0.0) or 0.0
        ),
        stage2_tree_complexity_penalty_enabled=bool(
            getattr(args, "stage2_tree_complexity_penalty_enabled", False)
        ),
        stage2_tree_complexity_penalty_strength=float(
            getattr(args, "stage2_tree_complexity_penalty_strength", 0.1) or 0.1
        ),
        n_jobs=inner_n_jobs,
    )
    maqc_names, maqc_method_sets = _resolve_maqc_pairing_method_sets_from_args(args)
    # T-DS2: DF fast-path removed; retain CLI/config compatibility as no-op.
    _warn_deprecated_df_fastpath_args(args)
    df_fastpath_enabled = False
    forced_train_cap = int(getattr(args, "max_train_samples", 0) or 0)
    effective_max_train_samples: Optional[int] = None
    if forced_train_cap > 0:
        effective_max_train_samples = int(forced_train_cap)
    elif spec.max_train_samples is not None:
        effective_max_train_samples = int(spec.max_train_samples)

    explicit_iter_pruning_bounded_cpss = bool(
        getattr(args, "enable_fs_iterative_pruning_bounded_cpss_overlay", False)
    )
    explicit_iter_pruning_pareto_prefilter = bool(
        getattr(args, "enable_fs_iterative_pruning_class_pareto_prefilter", False)
    )
    explicit_iter_pruning_pareto_stability_gate = bool(
        getattr(args, "enable_fs_iterative_pruning_class_pareto_stability_gate", False)
    )
    effective_iter_pruning_bounded_cpss = explicit_iter_pruning_bounded_cpss or preset_iter_pruning_bounded_cpss
    effective_iter_pruning_pareto_stability_gate = (
        explicit_iter_pruning_pareto_stability_gate or preset_iter_pruning_bounded_pareto_stability
    )
    # Pareto stability gate requires the Pareto prefilter; enable prefilter when the gate is enabled.
    effective_iter_pruning_pareto_prefilter = (
        explicit_iter_pruning_pareto_prefilter
        or preset_iter_pruning_bounded_pareto
        or effective_iter_pruning_pareto_stability_gate
    )
    effective_wrapper_refine_enabled = bool(getattr(args, "enable_fs_wrapper_refine", False)) or preset_broad_bundle_b
    effective_rashomon_enabled = bool(getattr(args, "enable_fs_rashomon", False)) or preset_broad_bundle_b
    effective_screening_enabled = bool(getattr(args, "screening_enabled", False)) or preset_broad_bundle_c
    effective_screening_method = str(getattr(args, "screening_method", "none") or "none")
    if preset_broad_bundle_c and effective_screening_method == "none":
        effective_screening_method = "stir"
    enabled_method_stack = tuple(FS_METHOD_SETS[args.fs_method_set])
    tier_lockout_fallback_methods = _resolve_tier_lockout_fallback_methods(
        args,
        enabled_method_stack,
    )
    tier_routing_table = _parse_tier_routing_table(getattr(args, "tier_routing_table", ""))
    regime_default_methods = tuple(FS_METHOD_SETS.get("strict_plus_mrmr", enabled_method_stack))
    regime_gating_simple_methods = _resolve_regime_gating_simple_methods(
        args,
        regime_default_methods,
    )
    fs_portfolio_size = int(getattr(args, "fs_portfolio_size", 6) or 6)
    adaptive_enabled = bool(getattr(args, "enable_fs_adaptive_portfolio_sizing", False)) or preset_broad_bundle_a
    adaptive_size_min_raw = getattr(args, "fs_adaptive_size_min", None)
    adaptive_size_max_raw = getattr(args, "fs_adaptive_size_max", None)
    if adaptive_enabled and (adaptive_size_min_raw is None or adaptive_size_max_raw is None):
        adaptive_size_min_raw = int(max(1, fs_portfolio_size - 2))
        adaptive_size_max_raw = int(max(adaptive_size_min_raw, fs_portfolio_size + 2))
    effective_fs_qre = bool(getattr(args, "fs_use_qre_smoothing", False)) or preset_broad_bundle_a
    effective_fs_oracle_redundancy = bool(getattr(args, "fs_use_oracle_redundancy_penalty", False)) or preset_broad_bundle_a
    parsed_prefilter_strategies = tuple(
        _parse_csv_or_space_list(getattr(args, "prefilter_strategies", ""))
        or ("mi_ftest_blend",)
    )
    effective_prefilter_wsnr_enabled = bool(getattr(args, "prefilter_wsnr_enabled", False))
    if effective_prefilter_wsnr_enabled and "wsnr" not in set(parsed_prefilter_strategies):
        parsed_prefilter_strategies = tuple(list(parsed_prefilter_strategies) + ["wsnr"])
    # T-R-265: auto-add bh_fdr strategy when prefilter_bh_ttest_enabled flag is on.
    effective_prefilter_bh_ttest_enabled = bool(getattr(args, "prefilter_bh_ttest_enabled", True))
    if effective_prefilter_bh_ttest_enabled and "bh_fdr" not in set(parsed_prefilter_strategies):
        parsed_prefilter_strategies = tuple(list(parsed_prefilter_strategies) + ["bh_fdr"])
    effective_prefilter_union_enabled = bool(
        bool(getattr(args, "prefilter_union_enabled", False)) or effective_prefilter_wsnr_enabled
    )

    fs_fraction_override = float(getattr(args, "fs_fraction", 0.0) or 0.0)
    if fs_fraction_override > 0.0:
        fs_fraction_value = float(np.clip(fs_fraction_override, 0.05, 1.0))
    else:
        fs_fraction_value = float(spec.fs_fraction)

    core_override = getattr(args, "n_final_features", None)
    if core_override is not None and core_override < 1:
        raise ValueError("--n-final-features must be positive")

    cfg = DFFSConfig(
        random_seed=seed,
        test_size=args.test_size,
        max_train_samples=effective_max_train_samples,
        fs_fraction=float(fs_fraction_value),
        n_final_features=int(spec.n_final_features if core_override is None else core_override),
        n_jobs=inner_n_jobs,
        classification=classification_cfg,
        dist_config=DistributionFitterConfig(
            robust_mode=not args.disable_df_robust,
            use_adaptive_strategy=True,
            use_lrt=not args.disable_df_lrt,
            use_cv=args.enable_df_cv,
            compute_budget=args.compute_budget,
            use_support_filtering=not args.disable_support_filter,
            rejection_gate=True,
            rejection_p_threshold=args.df_rejection_threshold,
            confidence_margin=args.df_confidence_margin,
            family_set=str(getattr(args, "df_family_set", "v6") or "v6"),
            compute_ad=bool(getattr(args, "df_compute_ad", False)),
            ad_bootstrap_samples=int(getattr(args, "df_ad_bootstrap_samples", 0) or 0),
            compute_qq_pp=bool(getattr(args, "df_compute_qq_pp", False)),
            compute_dip=bool(getattr(args, "df_compute_dip", True)),
            dip_hist_bins=int(getattr(args, "df_dip_hist_bins", 40) or 40),
            interval_likelihood=bool(getattr(args, "df_interval_likelihood", False)),
            interval_delta_override=float(getattr(args, "df_interval_delta_override", 0.0) or 0.0),
            use_lmoment_prescreen=bool(getattr(args, "df_lmoment_prescreen", False)),
            lmoment_prescreen_max_candidates=(
                int(getattr(args, "df_lmoment_prescreen_max_candidates", 12) or 12)
                if bool(getattr(args, "df_lmoment_prescreen", False))
                else 0
            ),
            flex_family_distinct_gate_enabled=bool(getattr(args, "df_flex_distinct_gate", False)),
            flex_family_min_distinct=int(getattr(args, "df_flex_min_distinct", 15) or 15),
            flex_family_retention_margin=float(getattr(args, "df_flex_retention_margin", 0.0) or 0.0),
            estimator=str(getattr(args, "df_estimator", "mle") or "mle"),
            mps_maxiter=int(getattr(args, "df_mps_maxiter", 250) or 250),
            mps_tol=float(getattr(args, "df_mps_tol", 1e-6) or 1e-6),
            compute_crps=bool(getattr(args, "df_compute_crps", False)),
            crps_mc_samples=int(getattr(args, "df_crps_mc_samples", 96) or 96),
            crps_data_subsample=int(getattr(args, "df_crps_data_subsample", 256) or 256),
            compute_crps_uq_decomposition=bool(getattr(args, "df_crps_uq_decomposition", False)),
            mnpo_use_tritrust=not bool(getattr(args, "df_mnpo_disable_tritrust", False)),
            mnpo_include_crps=bool(getattr(args, "df_mnpo_include_crps", False)),
            mnpo_include_preq=bool(getattr(args, "df_mnpo_include_preq", False)),
            mnpo_use_tail_risk_oracle=False,
            mnpo_tail_risk_alpha=float(getattr(args, "df_tail_risk_alpha", 0.33) or 0.33),
            mnpo_use_qre_smoothing=bool(getattr(args, "df_use_qre_smoothing", False)),
            mnpo_qre_temperature_gamma=float(getattr(args, "df_qre_temperature_gamma", 1.0) or 1.0),
            mnpo_use_oracle_redundancy_penalty=bool(getattr(args, "df_use_oracle_redundancy_penalty", False)),
            mnpo_compute_tremble_sensitivity=bool(getattr(args, "df_compute_tremble_sensitivity", False)),
            preq_holdout_fraction=float(getattr(args, "df_preq_holdout_fraction", 0.20) or 0.20),
            preq_min_train=int(getattr(args, "df_preq_min_train", 20) or 20),
            preq_max_test_points=int(getattr(args, "df_preq_max_test_points", 128) or 128),
            random_state=int(seed),
        ),
        dist_criterion=args.dist_criterion,
        apply_cdf_transform=not args.disable_cdf_transform,
        df_stage_position=str(getattr(args, "df_stage_position", "after_fs") or "after_fs"),
        df_fastpath_enabled=df_fastpath_enabled,
        df_fastpath_trigger=str(getattr(args, "df_fastpath_trigger", "small_n_or_low_unique") or "small_n_or_low_unique"),
        df_fastpath_small_n_threshold=int(getattr(args, "df_fastpath_small_n_threshold", 250) or 250),
        df_fastpath_unique_ratio_threshold=float(getattr(args, "df_fastpath_unique_ratio_threshold", 0.05) or 0.05),
        df_fastpath_n_unique_threshold=int(getattr(args, "df_fastpath_n_unique_threshold", 12) or 12),
        multimodal_fallback=str(getattr(args, "df_multimodal_fallback", "gmm") or "gmm"),
        cdf_reliability_gate=not args.disable_cdf_reliability_gate,
        cdf_min_gof_p=args.cdf_min_gof_p,
        cdf_max_confidence_set=args.cdf_max_confidence_set,
        cdf_skip_heaped_features=args.cdf_skip_heaped_features,
        cdf_block_gating_cv=args.enable_cdf_block_gating_cv,
        cdf_block_gating_n_blocks=args.cdf_block_gating_n_blocks,
        cdf_block_gating_min_block_size=args.cdf_block_gating_min_block_size,
        cdf_block_gating_cv_splits=args.cdf_block_gating_cv_splits,
        cdf_block_gating_max_blocks=args.cdf_block_gating_max_blocks,
        cdf_block_gating_time_budget_sec=args.cdf_block_gating_time_budget_sec,
        cdf_block_gating_min_improvement=args.cdf_block_gating_min_improvement,
        max_dist_features=args.max_dist_features,
        low_gof_downweighting=not args.disable_low_gof_downweight,
        low_gof_threshold=args.low_gof_threshold,
        low_gof_weight=args.low_gof_weight,
        use_distribution_stability_weight=args.enable_dist_stability_weight,
        stability_bootstrap=args.stability_bootstrap,
        use_rank_prefilter=not args.disable_rank_prefilter,
        rank_prefilter_method=getattr(args, "rank_prefilter_method", "mi_f_svm"),
        prefilter_top_k=args.prefilter_top_k,
        prefilter_adaptive_top_k=bool(getattr(args, "prefilter_adaptive_top_k", False)),
        prefilter_adaptive_top_k_scaling=float(
            getattr(args, "prefilter_adaptive_top_k_scaling", 0.5) or 0.5
        ),
        prefilter_mi_weight=float(getattr(args, "prefilter_mi_weight", 0.60) or 0.60),
        prefilter_f_weight=float(getattr(args, "prefilter_f_weight", 0.40) or 0.40),
        prefilter_union_enabled=bool(effective_prefilter_union_enabled),
        prefilter_strategies=tuple(parsed_prefilter_strategies),
        prefilter_nondefault_budget_fraction=float(
            getattr(args, "prefilter_nondefault_budget_fraction", 0.10) or 0.10
        ),
        prefilter_wsnr_enabled=bool(effective_prefilter_wsnr_enabled),
        prefilter_bh_ttest_enabled=bool(getattr(args, "prefilter_bh_ttest_enabled", True)),
        prefilter_bh_ttest_alpha=float(getattr(args, "prefilter_bh_ttest_alpha", 0.05) or 0.05),
        # T-R-272: variance floor config.
        prefilter_variance_floor_enabled=bool(getattr(args, "prefilter_variance_floor_enabled", True)),
        prefilter_variance_floor_threshold=float(getattr(args, "prefilter_variance_floor_threshold", 1e-6) or 1e-6),
        prefilter_variance_floor_mode_freq=float(getattr(args, "prefilter_variance_floor_mode_freq", 0.99) or 0.99),
        prefilter_data_domain=infer_prefilter_data_domain(getattr(spec, "platform", "")),
        prefilter_rnaseq_transform_enabled=bool(
            not getattr(args, "disable_prefilter_rnaseq_transform", False)
        ),
        prefilter_rnaseq_transform_force=bool(
            getattr(args, "force_prefilter_rnaseq_transform", False)
        ),
        prefilter_rnaseq_nb_lrt_enabled=bool(
            getattr(args, "enable_prefilter_rnaseq_nb_lrt", False)
        ),
        prefilter_rnaseq_nb_lrt_alpha=float(
            getattr(args, "prefilter_rnaseq_nb_lrt_alpha", 0.10) or 0.10
        ),
        batch_correction=str(getattr(args, "batch_correction", "none") or "none"),
        batch_correction_combat_prior_strength=float(
            getattr(args, "batch_correction_combat_prior_strength", 8.0) or 8.0
        ),
        batch_correction_cdf_n_quantiles=int(
            getattr(args, "batch_correction_cdf_n_quantiles", 33) or 33
        ),
        batch_correction_cdf_clip_low=float(
            getattr(args, "batch_correction_cdf_clip_low", 0.01) or 0.01
        ),
        batch_correction_cdf_clip_high=float(
            getattr(args, "batch_correction_cdf_clip_high", 0.99) or 0.99
        ),
        screening_enabled=bool(effective_screening_enabled),
        screening_method=str(effective_screening_method),
        screening_pool_cap=int(getattr(args, "screening_pool_cap", 2000) or 2000),
        screening_stir_n_neighbors=int(getattr(args, "screening_stir_n_neighbors", 10) or 10),
        screening_stir_n_iter=int(getattr(args, "screening_stir_n_iter", 50) or 50),
        screening_stir_keep_fraction=float(
            getattr(args, "screening_stir_keep_fraction", 0.5) or 0.5
        ),
        screening_stir_min_features=int(getattr(args, "screening_stir_min_features", 20) or 20),
        screening_ebh_alpha=getattr(args, "screening_ebh_alpha", None),
        screening_evalue_alpha=float(getattr(args, "screening_evalue_alpha", 0.20) or 0.20),
        screening_evalue_min_features=int(
            getattr(args, "screening_evalue_min_features", 20) or 20
        ),
        eval_models_enabled=bool(getattr(args, "eval_models_enabled", False)),
        eval_models=(
            _parse_csv_or_space_list(getattr(args, "eval_models", ""))
            or ("lr_l2", "linear_svc", "rf_small")
        ),
        eval_aggregate=str(getattr(args, "eval_aggregate", "mean") or "mean"),
        eval_cvar_alpha=float(getattr(args, "eval_cvar_alpha", 0.33) or 0.33),
        tier_lockout_enabled=bool(getattr(args, "tier_lockout_enabled", False)),
        tier_classifier_mode=str(
            getattr(args, "tier_classifier_mode", "heuristic") or "heuristic"
        ).strip().lower(),
        tier_classifier_model_path=str(
            getattr(args, "tier_classifier_model_path", "") or ""
        ).strip(),
        tier_lockout_tier=str(getattr(args, "tier_lockout_tier", "easy") or "easy").strip().lower(),
        tier_lockout_difficulty_source=str(
            getattr(args, "tier_lockout_difficulty_source", "historical") or "historical"
        ).strip().lower(),
        tier_lockout_fallback_methods=tier_lockout_fallback_methods,
        tier_routing_enabled=bool(getattr(args, "tier_routing_enabled", False)),
        tier_routing_difficulty_classifier=str(
            getattr(args, "tier_routing_difficulty_classifier", "meta_features") or "meta_features"
        ).strip().lower(),
        tier_routing_table=tier_routing_table,
        regime_gating_enabled=bool(getattr(args, "regime_gating_enabled", False)),
        regime_gating_difficulty_source=str(
            getattr(args, "regime_gating_difficulty_source", "historical") or "historical"
        ).strip().lower(),
        regime_gating_target_tier=str(
            getattr(args, "regime_gating_target_tier", "very_hard") or "very_hard"
        ).strip().lower(),
        regime_gating_min_samples_per_class=float(
            getattr(args, "regime_gating_min_samples_per_class", 7.0) or 7.0
        ),
        regime_gating_use_expanded_features=bool(
            getattr(args, "regime_gating_use_expanded_features", False)
        ),
        regime_gating_min_fisher_f1=float(
            getattr(args, "regime_gating_min_fisher_f1", 0.10) or 0.10
        ),
        regime_gating_max_n1_borderline=float(
            getattr(args, "regime_gating_max_n1_borderline", 0.40) or 0.40
        ),
        regime_gating_low_p_over_n_threshold=float(
            getattr(args, "regime_gating_low_p_over_n_threshold", 0.0) or 0.0
        ),
        regime_gating_simple_methods=tuple(regime_gating_simple_methods),
        regime_gating_very_hard_portfolio_max_methods=int(
            getattr(args, "regime_gating_very_hard_portfolio_max_methods", 4) or 4
        ),
        regime_gating_very_hard_copula_derandomize_runs=int(
            getattr(args, "regime_gating_very_hard_copula_derandomize_runs", 5) or 5
        ),
        regime_gating_low_p_over_n_mode=str(
            getattr(args, "regime_gating_low_p_over_n_mode", "fast_univariate_filter") or "fast_univariate_filter"
        ).strip().lower(),
        regime_gating_low_p_over_n_filter_max_k=int(
            getattr(args, "regime_gating_low_p_over_n_filter_max_k", 200) or 200
        ),
        regime_gating_very_hard_min_classes=int(
            getattr(args, "regime_gating_very_hard_min_classes", 5) or 5
        ),
        # T-R-268: extreme multiclass gate config.
        regime_gating_extreme_multiclass_enabled=bool(
            getattr(args, "regime_gating_extreme_multiclass_enabled", True)
        ),
        regime_gating_extreme_multiclass_threshold=int(
            getattr(args, "regime_gating_extreme_multiclass_threshold", 8) or 8
        ),
        regime_gating_extreme_multiclass_min_samples_per_class=float(
            getattr(args, "regime_gating_extreme_multiclass_min_samples_per_class", 11.0) or 11.0
        ),
        mnpo_performance_oracle_mode=str(
            getattr(args, "mnpo_performance_oracle_mode", "single") or "single"
        ).strip().lower(),
        selection_strategy=str(
            getattr(args, "selection_strategy", "mnpo_portfolio") or "mnpo_portfolio"
        ).strip().lower(),
        folding_method=str(getattr(args, "folding_method", "pls_da") or "pls_da"),
        folding_n_components=int(getattr(args, "folding_n_components", 512) or 512),
        folding_rff_gamma=(
            None
            if getattr(args, "folding_rff_gamma", None) is None
            else float(getattr(args, "folding_rff_gamma"))
        ),
        folding_pls_components=int(getattr(args, "folding_pls_components", 32) or 32),
        folding_pls_scale=not bool(getattr(args, "disable_folding_pls_scale", False)),
        folding_pls_min_classes=int(getattr(args, "folding_pls_min_classes", 5) or 5),
        folding_pls_min_n_per_class=int(
            getattr(args, "folding_pls_min_n_per_class", 3) or 3
        ),
        folding_pls_max_imbalance_ratio=float(
            getattr(args, "folding_pls_max_imbalance_ratio", 6.0) or 6.0
        ),
        folding_prefilter_k=(
            None
            if int(getattr(args, "folding_prefilter_k", 0) or 0) <= 0
            else int(getattr(args, "folding_prefilter_k", 0) or 0)
        ),
        enable_face_domain_projection=bool(getattr(args, "enable_face_domain_projection", False)),
        enable_ratio_features=bool(getattr(args, "enable_ratio_features", False)),
        ratio_pool_size=int(getattr(args, "ratio_pool_size", 80) or 80),
        ratio_selection_method=str(getattr(args, "ratio_selection_method", "ktsp") or "ktsp"),
        ratio_max_pairs=int(getattr(args, "ratio_max_pairs", 12000) or 12000),
        max_ratio_features=int(getattr(args, "max_ratio_features", 30) or 30),
        ratio_epsilon=float(getattr(args, "ratio_epsilon", 1e-6) or 1e-6),
        ratio_abs_value=bool(getattr(args, "ratio_abs_value", False)),
        ratio_require_positive=not bool(getattr(args, "ratio_allow_nonpositive", False)),
        multiomics_adapter=str(getattr(args, "multiomics_adapter", "none") or "none"),
        multiomics_integrator=str(
            getattr(args, "multiomics_integrator", "mb_plsda") or "mb_plsda"
        ),
        multiomics_study_key=getattr(args, "multiomics_study_key", "batch_ids"),
        multiomics_n_components=int(getattr(args, "multiomics_n_components", 2) or 2),
        use_balanced_fs_subsample=args.enable_balanced_fs_subsample,
        fs_min_per_class=args.fs_min_per_class,
        fs_augmentation_ranker=str(getattr(args, "fs_augmentation_ranker", "mrmr_jmi") or "").replace("off", ""),
        fs_augmentation_budget=int(getattr(args, "fs_augmentation_budget", 10) or 0),
        fs_augmentation_positive_only=bool(getattr(args, "fs_augmentation_positive_only", False)),
        fs_method_timeout_seconds=float(getattr(args, "fs_method_timeout_sec", 0.0) or 0.0),
        fs_method_max_rss_mb=float(getattr(args, "fs_method_max_rss_mb", 0.0) or 0.0),
        fs_linear_svm_max_iter=int(getattr(args, "fs_linear_svm_max_iter", 10000) or 10000),
        fs_runtime_racing_enabled=bool(getattr(args, "enable_fs_runtime_racing", False)),
        fs_runtime_racing_proxy_splits=int(getattr(args, "fs_runtime_racing_proxy_splits", 1) or 1),
        fs_runtime_racing_keep_fraction=float(
            getattr(args, "fs_runtime_racing_keep_fraction", 0.60) or 0.60
        ),
        fs_runtime_racing_min_candidates=int(
            getattr(args, "fs_runtime_racing_min_candidates", 4) or 4
        ),
        fs_runtime_racing_runtime_weight=float(
            getattr(args, "fs_runtime_racing_runtime_weight", 0.15) or 0.15
        ),
        fs_runtime_racing_mode=str(getattr(args, "fs_runtime_racing_mode", "single_stage") or "single_stage"),
        fs_runtime_racing_stages=int(getattr(args, "fs_runtime_racing_stages", 2) or 2),
        fs_runtime_racing_confidence_bound=str(
            getattr(args, "fs_runtime_racing_confidence_bound", "none") or "none"
        ),
        fs_runtime_racing_delta=float(getattr(args, "fs_runtime_racing_delta", 0.10) or 0.10),
        enabled_methods=enabled_method_stack,
        fs_portfolio_size=fs_portfolio_size,
        fs_portfolio_size_guard=str(getattr(args, "fs_portfolio_size_guard", "none") or "none"),
        fs_adaptive_portfolio_sizing_enabled=bool(adaptive_enabled),
        fs_adaptive_size_min=(
            None
            if adaptive_size_min_raw is None
            else int(adaptive_size_min_raw)
        ),
        fs_adaptive_size_max=(
            None
            if adaptive_size_max_raw is None
            else int(adaptive_size_max_raw)
        ),
        fs_adaptive_sizing_variance_penalty=bool(
            getattr(args, "fs_adaptive_sizing_variance_penalty", False)
        ),
        fs_adaptive_sizing_variance_penalty_strength=float(
            getattr(args, "fs_adaptive_sizing_variance_penalty_strength", 0.5) or 0.5
        ),
        # T-R-266: Pareto portfolio sizing.
        fs_pareto_portfolio_sizing_enabled=bool(
            getattr(args, "fs_pareto_portfolio_sizing_enabled", False)
        ),
        # T-R-271: stability-weighted portfolio aggregation.
        fs_stability_weighted_aggregation_enabled=bool(
            getattr(args, "fs_stability_weighted_aggregation_enabled", False)
        ),
        # VAL12_Suggestions: Post-FS feature count safety cap.
        fs_cap_ranking=getattr(args, "fs_cap_ranking", "importance"),
        **({
            "fs_max_selected_features_ratio": float(args.fs_max_selected_features_ratio),
        } if getattr(args, "fs_max_selected_features_ratio", None) is not None else {}),
        **({
            "fs_max_selected_features_cap": int(args.fs_max_selected_features_cap),
        } if getattr(args, "fs_max_selected_features_cap", None) is not None else {}),
        fs_mnpo_paradigm_aware_prior_enabled=bool(
            getattr(args, "enable_fs_mnpo_paradigm_aware_prior", False)
        ),
        fs_mnpo_interaction_floor=float(
            getattr(args, "fs_mnpo_interaction_floor", 0.12) or 0.12
        ),
        fs_rashomon_enabled=bool(effective_rashomon_enabled),
        fs_rashomon_max_models=int(getattr(args, "fs_rashomon_max_models", 12) or 12),
        fs_rashomon_score_tolerance=float(
            getattr(args, "fs_rashomon_score_tolerance", 0.01) or 0.01
        ),
        fs_mnpo_consensus_exclude_methods=tuple(getattr(args, "fs_mnpo_consensus_exclude_methods", ()) or ()),
        fs_mnpo_consensus_exclude_protect_top_k=int(
            getattr(args, "fs_mnpo_consensus_exclude_protect_top_k", 0) or 0
        ),
        fs_mnpo_include_legacy_consensus=not bool(getattr(args, "disable_fs_mnpo_legacy_consensus", False)),
        fs_mnpo_include_majority_consensus=not bool(getattr(args, "disable_fs_mnpo_majority_consensus", False)),
        fs_inner_cv_splits=int(getattr(args, "fs_inner_cv_splits", 3) or 3),
        fs_inner_cv_repeats=int(getattr(args, "fs_inner_cv_repeats", 1) or 1),
        use_stability_oracle=not bool(getattr(args, "disable_fs_stability_oracle", False)),
        fs_oracle_enable_stability=not bool(getattr(args, "disable_fs_stability_oracle", False)),
        use_complexity_oracle=not bool(getattr(args, "disable_fs_complexity_oracle", False)),
        use_robust_oracle=not bool(getattr(args, "disable_fs_robust_oracle", False)),
        fs_diversity_oracle_mode=args.fs_diversity_oracle_mode,
        fs_oracle_fit_mode=args.fs_oracle_fit_mode,
        fs_grouped_lasso_policy=getattr(args, "fs_grouped_lasso_policy", "strict"),
        fs_correlation_mode=getattr(args, "fs_correlation_mode", "legacy"),
        fs_correlation_threshold=getattr(args, "fs_correlation_threshold", 0.9),
        fs_correlation_block_size=getattr(args, "fs_correlation_block_size", 256),
        fs_correlation_min_representatives=getattr(args, "fs_correlation_min_representatives", 2),
        fs_correlation_min_class_count=getattr(args, "fs_correlation_min_class_count", 2),
        fs_correlation_protected_feature_ids=tuple(getattr(args, "fs_correlation_protected_feature_ids", ())),
        fs_diversity_redundancy_weight=args.fs_diversity_redundancy_weight,
        fs_diversity_complementarity_weight=args.fs_diversity_complementarity_weight,
        fs_use_cvar_oracle=bool(getattr(args, "fs_use_cvar_oracle", False)),
        fs_cvar_alpha=float(getattr(args, "fs_cvar_alpha", 0.33) or 0.33),
        fs_oracle_weighting_mode=str(
            getattr(args, "fs_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        fs_shapley_n_coalitions_max=int(
            getattr(args, "fs_shapley_n_coalitions_max", 4096) or 4096
        ),
        fs_shapley_bayesian_shrinkage=bool(
            getattr(args, "fs_shapley_bayesian_shrinkage", False)
        ),
        fs_shapley_bayesian_prior_strength=float(
            getattr(args, "fs_shapley_bayesian_prior_strength", 8.0) or 8.0
        ),
        fs_use_interaction_oracle=bool(getattr(args, "fs_use_interaction_oracle", False)),
        fs_interaction_oracle_min_n_train=int(
            getattr(args, "fs_interaction_oracle_min_n_train", 150) or 150
        ),
        fs_interaction_oracle_pool_size_cap=int(
            getattr(args, "fs_interaction_oracle_pool_size_cap", 64) or 64
        ),
        fs_interaction_oracle_pair_cap=int(
            getattr(args, "fs_interaction_oracle_pair_cap", 20000) or 20000
        ),
        fs_use_ubayfs_oracle=bool(getattr(args, "fs_use_ubayfs_oracle", False)),
        fs_ubayfs_n_bootstrap=int(getattr(args, "fs_ubayfs_n_bootstrap", 32) or 32),
        fs_ubayfs_min_n=int(getattr(args, "fs_ubayfs_min_n", 100) or 100),
        fs_ubayfs_prior_weight=float(getattr(args, "fs_ubayfs_prior_weight", 0.0) or 0.0),
        fs_use_conformal_uq=bool(getattr(args, "fs_use_conformal_uq", False)),
        fs_conformal_uq_alpha=float(getattr(args, "fs_conformal_uq_alpha", 0.10) or 0.10),
        fs_conformal_uq_min_folds=int(getattr(args, "fs_conformal_uq_min_folds", 5) or 5),
        fs_fold_preference_mode=str(
            getattr(args, "fs_fold_preference_mode", "vote") or "vote"
        ),
        fs_use_conformal_efficiency=bool(
            getattr(args, "fs_use_conformal_efficiency", False)
        ),
        fs_conformal_efficiency_method=str(
            getattr(args, "fs_conformal_efficiency_method", "split") or "split"
        ),
        fs_oracle_weight_js_shrinkage=bool(
            getattr(args, "fs_oracle_weight_js_shrinkage", False)
        ),
        fs_oracle_complexity_conditioning=bool(
            getattr(args, "fs_oracle_complexity_conditioning", False)
        ),
        fs_payoff_shrinkage_kappa=float(
            getattr(args, "fs_payoff_shrinkage_kappa", 0.0) or 0.0
        ),
        fs_performance_balanced_weight=args.fs_performance_balanced_weight,
        fs_performance_macro_f1_weight=args.fs_performance_macro_f1_weight,
        fs_performance_use_adaptive_imbalance=args.enable_fs_adaptive_imbalance_score,
        fs_performance_imbalance_ratio_trigger=args.fs_imbalance_ratio_trigger,
        fs_performance_min_classes_for_adaptive=args.fs_imbalance_min_classes,
        fs_rank_aggregation_mode=args.fs_rank_aggregation_mode,
        fs_wrapper_refine_enabled=bool(effective_wrapper_refine_enabled),
        fs_wrapper_refine_top_k=args.fs_wrapper_refine_top_k,
        fs_wrapper_refine_max_add=args.fs_wrapper_refine_max_add,
        fs_wrapper_refine_min_gain=args.fs_wrapper_refine_min_gain,
        fs_ova_negative_ratio=args.fs_ova_negative_ratio,
        fs_ova_min_classes=args.fs_ova_min_classes,
        fs_ova_min_pos_samples=args.fs_ova_min_pos_samples,
        fs_ova_class_weight_mode=args.fs_ova_class_weight_mode,
        fs_ova_aggregation_mode=args.fs_ova_aggregation_mode,
        fs_ova_aggregation_p=args.fs_ova_aggregation_p,
        fs_ova_linear_backend=args.fs_ova_linear_backend,
        fs_ova_enable_calibration=bool(getattr(args, "enable_fs_ova_calibration", False)),
        fs_ova_calibration_cv=int(getattr(args, "fs_ova_calibration_cv", 3) or 3),
        fs_ecoc_min_classes=int(getattr(args, "fs_ecoc_min_classes", 4) or 4),
        fs_ecoc_max_ovo_pairs=int(getattr(args, "fs_ecoc_max_ovo_pairs", 8) or 8),
        fs_ecoc_random_code_bits=int(getattr(args, "fs_ecoc_random_code_bits", 4) or 4),
        fs_ecoc_class_complexity_weight=float(
            getattr(args, "fs_ecoc_class_complexity_weight", 1.0) or 1.0
        ),
        fs_ecoc_include_ova_tasks=not bool(getattr(args, "disable_fs_ecoc_include_ova_tasks", False)),
        fs_ecoc_negative_ratio=float(getattr(args, "fs_ecoc_negative_ratio", 2.0) or 2.0),
        fs_joint_multiclass_min_classes=int(getattr(args, "fs_joint_multiclass_min_classes", 3) or 3),
        fs_joint_multiclass_max_features=int(getattr(args, "fs_joint_multiclass_max_features", 256) or 256),
        fs_joint_multiclass_path_grid_size=int(getattr(args, "fs_joint_multiclass_path_grid_size", 6) or 6),
        fs_joint_multiclass_min_c=float(getattr(args, "fs_joint_multiclass_min_c", 0.05) or 0.05),
        fs_joint_multiclass_max_c=float(getattr(args, "fs_joint_multiclass_max_c", 1.6) or 1.6),
        fs_joint_multiclass_l1_ratio=float(getattr(args, "fs_joint_multiclass_l1_ratio", 0.55) or 0.55),
        fs_joint_multiclass_univariate_blend=float(
            getattr(args, "fs_joint_multiclass_univariate_blend", 0.20) or 0.20
        ),
        fs_dove_min_classes=int(getattr(args, "fs_dove_min_classes", 3) or 3),
        fs_dove_max_pairs_per_class=int(getattr(args, "fs_dove_max_pairs_per_class", 4) or 4),
        fs_dove_path_grid_size=int(getattr(args, "fs_dove_path_grid_size", 5) or 5),
        fs_dove_specificity_weight=float(getattr(args, "fs_dove_specificity_weight", 0.35) or 0.35),
        fs_dove_minority_boost=float(getattr(args, "fs_dove_minority_boost", 0.50) or 0.50),
        fs_sparse_multinomial_min_classes=int(
            getattr(args, "fs_sparse_multinomial_min_classes", 3) or 3
        ),
        fs_sparse_multinomial_max_features=int(
            getattr(args, "fs_sparse_multinomial_max_features", 320) or 320
        ),
        fs_sparse_multinomial_path_grid_size=int(
            getattr(args, "fs_sparse_multinomial_path_grid_size", 6) or 6
        ),
        fs_sparse_multinomial_min_c=float(getattr(args, "fs_sparse_multinomial_min_c", 0.05) or 0.05),
        fs_sparse_multinomial_max_c=float(getattr(args, "fs_sparse_multinomial_max_c", 1.6) or 1.6),
        fs_sparse_multinomial_backend=str(
            getattr(args, "fs_sparse_multinomial_backend", "mixed") or "mixed"
        ),
        fs_sparse_multinomial_l1_ratio=float(
            getattr(args, "fs_sparse_multinomial_l1_ratio", 0.70) or 0.70
        ),
        fs_sparse_multinomial_univariate_blend=float(
            getattr(args, "fs_sparse_multinomial_univariate_blend", 0.20) or 0.20
        ),
        fs_sparse_multinomial_max_iter=int(getattr(args, "fs_sparse_multinomial_max_iter", 5000) or 5000),
        fs_sparse_multinomial_screening_mode=_canonicalize_sparse_screening_mode(
            getattr(args, "fs_sparse_multinomial_screening_mode", "none"),
            warn_deprecated=True,
        ),
        fs_sparse_multinomial_screening_keep_fraction=float(
            getattr(args, "fs_sparse_multinomial_screening_keep_fraction", 1.0) or 1.0
        ),
        fs_sparse_multinomial_screening_min_features=int(
            getattr(args, "fs_sparse_multinomial_screening_min_features", 64) or 64
        ),
        fs_sparse_multinomial_screening_fallback_on_failure=not bool(
            getattr(args, "disable_fs_sparse_multinomial_screening_fallback_on_failure", False)
        ),
        fs_nsc_shrinkage_grid_size=int(getattr(args, "fs_nsc_shrinkage_grid_size", 6) or 6),
        fs_nsc_min_classes=int(getattr(args, "fs_nsc_min_classes", 3) or 3),
        fs_nsc_thresholding_mode=str(getattr(args, "fs_nsc_thresholding_mode", "soft") or "soft"),
        fs_nsc_order_quantile=float(getattr(args, "fs_nsc_order_quantile", 0.75) or 0.75),
        fs_nsc_deep_shrinkage_search=bool(getattr(args, "enable_fs_nsc_deep_shrinkage_search", False)),
        fs_class_pareto_min_classes=int(getattr(args, "fs_class_pareto_min_classes", 3) or 3),
        fs_class_pareto_top_per_class=int(getattr(args, "fs_class_pareto_top_per_class", 64) or 64),
        fs_class_pareto_global_fraction=float(
            getattr(args, "fs_class_pareto_global_fraction", 0.40) or 0.40
        ),
        fs_class_pareto_minority_boost=float(
            getattr(args, "fs_class_pareto_minority_boost", 0.50) or 0.50
        ),
        fs_class_pareto_kw_weight=float(getattr(args, "fs_class_pareto_kw_weight", 0.25) or 0.25),
        fs_sdr_min_classes=int(getattr(args, "fs_sdr_min_classes", 3) or 3),
        fs_sdr_prefilter_max_features=int(
            getattr(args, "fs_sdr_prefilter_max_features", 512) or 512
        ),
        fs_sdr_n_components=int(getattr(args, "fs_sdr_n_components", 3) or 3),
        fs_sdr_covariance_ridge=float(
            getattr(args, "fs_sdr_covariance_ridge", 1e-3) or 1e-3
        ),
        fs_per_class_quota_enabled=bool(getattr(args, "enable_fs_per_class_quota", False)),
        fs_per_class_quota_min_per_class=int(getattr(args, "fs_per_class_quota_min_per_class", 1) or 1),
        fs_per_class_quota_max_fraction=float(
            getattr(args, "fs_per_class_quota_max_fraction", 0.60) or 0.60
        ),
        fs_hsic_lasso_alpha=float(getattr(args, "fs_hsic_lasso_alpha", 0.01) or 0.01),
        fs_hsic_lasso_prefilter_max_features=int(
            getattr(args, "fs_hsic_lasso_prefilter_max_features", 128) or 128
        ),
        fs_hsic_lasso_feature_sigma=float(getattr(args, "fs_hsic_lasso_feature_sigma", 0.0) or 0.0),
        fs_hsic_lasso_target_sigma=float(getattr(args, "fs_hsic_lasso_target_sigma", 0.0) or 0.0),
        fs_hsic_lasso_relevance_blend=float(
            getattr(args, "fs_hsic_lasso_relevance_blend", 0.20) or 0.20
        ),
        fs_hsic_lasso_max_iter=int(getattr(args, "fs_hsic_lasso_max_iter", 4000) or 4000),
        fs_hsic_lasso_preallocate_design=getattr(args, "fs_hsic_lasso_preallocate_design", False),
        fs_mrmr_mi_redundancy_enabled=bool(
            getattr(args, "enable_fs_mrmr_mi_redundancy", False)
        ),
        fs_mrmr_mi_n_bins=int(getattr(args, "fs_mrmr_mi_n_bins", 8) or 8),
        fs_mrmr_max_unique_pair_evaluations=int(
            getattr(args, "fs_mrmr_max_unique_pair_evaluations", 0) or 0
        ),
        fs_mrmr_max_runtime_seconds=float(
            getattr(args, "fs_mrmr_max_runtime_seconds", 0.0) or 0.0
        ),
        fs_mrmr_budget_fallback_mode=str(
            getattr(args, "fs_mrmr_budget_fallback_mode", "empty") or "empty"
        ),
        fs_cmim_min_samples=int(getattr(args, "fs_cmim_min_samples", 60) or 60),
        fs_cmim_n_bins=int(getattr(args, "fs_cmim_n_bins", 8) or 8),
        fs_fcbf_n_bins=int(getattr(args, "fs_fcbf_n_bins", 8) or 8),
        fs_ipss_path_grid_size=args.fs_ipss_path_grid_size,
        fs_ipss_min_c=args.fs_ipss_min_c,
        fs_ipss_max_c=args.fs_ipss_max_c,
        fs_ipss_target_fdr=args.fs_ipss_target_fdr,
        fs_ipss_null_shuffle_rounds=args.fs_ipss_null_shuffle_rounds,
        fs_ipss_use_eats_threshold=args.enable_fs_ipss_eats_threshold,
        fs_ipss_eats_exclusion_quantile=args.fs_ipss_eats_exclusion_quantile,
        fs_ipss_eats_min_threshold=args.fs_ipss_eats_min_threshold,
        fs_ipss_importance_model=args.fs_ipss_importance_model,
        fs_ipss_gate_min_classes=int(getattr(args, "fs_ipss_gate_min_classes", 0) or 0),
        fs_ipss_gate_min_p_over_n=float(getattr(args, "fs_ipss_gate_min_p_over_n", 0.0) or 0.0),
        fs_cluster_stability_corr_threshold=args.fs_cluster_corr_threshold,
        fs_cluster_stability_max_per_cluster=args.fs_cluster_max_per_cluster,
        fs_cluster_stability_min_cluster_freq=args.fs_cluster_min_freq,
        fs_stability_threshold_method=str(
            getattr(args, "fs_stability_threshold_method", "fixed") or "fixed"
        ).strip().lower(),
        fs_stability_target_pfer=float(
            getattr(args, "fs_stability_target_pfer", 1.0) or 1.0
        ),
        fs_stability_use_loss_guided_validation=args.enable_fs_stability_loss_guided_validation,
        fs_stability_validation_fraction=args.fs_stability_validation_fraction,
        fs_stability_validation_quantile=args.fs_stability_validation_quantile,
        fs_stability_validation_min_samples=args.fs_stability_validation_min_samples,
        fs_copula_knockoff_draws=args.fs_copula_knockoff_draws,
        fs_copula_alpha_kn=args.fs_copula_alpha_kn,
        fs_copula_alpha_ebh=args.fs_copula_alpha_ebh,
        fs_copula_truncation_level=args.fs_copula_truncation_level,
        fs_copula_generator=str(getattr(args, "fs_copula_generator", "copula") or "copula"),
        fs_copula_deepdrk_latent_fraction=float(
            getattr(args, "fs_copula_deepdrk_latent_fraction", 0.35) or 0.35
        ),
        fs_copula_deepdrk_noise_scale=float(
            getattr(args, "fs_copula_deepdrk_noise_scale", 1.0) or 1.0
        ),
        fs_copula_derandomize_runs=int(
            getattr(args, "fs_copula_derandomize_runs", 5) or 5
        ),
        fs_copula_stabilizer_runs=args.fs_copula_stabilizer_runs,
        fs_copula_stabilizer_use_ebh=args.enable_fs_copula_stabilizer_ebh,
        fs_copula_stabilizer_seed_stride=args.fs_copula_stabilizer_seed_stride,
        fs_copula_reuse_fitted_vine=getattr(args, "fs_copula_reuse_fitted_vine", False),
        fs_importance_uq_enabled=bool(getattr(args, "fs_importance_uq_enabled", False)),
        fs_importance_uq_min_cv_folds=int(
            max(1, int(getattr(args, "fs_importance_uq_min_cv_folds", 3) or 3))
        ),
        fs_decorrelated_stability_eps=args.fs_decorrelated_stability_eps,
        fs_decorrelated_stability_min_max_abs_corr=float(
            getattr(args, "fs_decorrelated_stability_min_max_abs_corr", 0.0) or 0.0
        ),
        fs_iterative_pruning_pool_factor=float(
            getattr(args, "fs_iterative_pruning_pool_factor", 2.5) or 2.5
        ),
        fs_iterative_pruning_max_rounds=int(
            getattr(args, "fs_iterative_pruning_max_rounds", 32) or 32
        ),
        fs_iterative_pruning_min_improvement=float(
            getattr(args, "fs_iterative_pruning_min_improvement", -0.002) or -0.002
        ),
        fs_iterative_pruning_max_cumulative_loss=float(
            getattr(args, "fs_iterative_pruning_max_cumulative_loss", 0.02) or 0.02
        ),
        fs_iterative_pruning_redundancy_weight=float(
            getattr(args, "fs_iterative_pruning_redundancy_weight", 0.65) or 0.65
        ),
        fs_iterative_pruning_bounded_prefilter_cap=int(
            getattr(args, "fs_iterative_pruning_bounded_prefilter_cap", 220) or 220
        ),
        fs_iterative_pruning_bounded_candidate_fraction=float(
            getattr(args, "fs_iterative_pruning_bounded_candidate_fraction", 0.35) or 0.35
        ),
        fs_iterative_pruning_bounded_min_candidates=int(
            getattr(args, "fs_iterative_pruning_bounded_min_candidates", 4) or 4
        ),
        fs_iterative_pruning_bounded_max_evaluations=int(
            getattr(args, "fs_iterative_pruning_bounded_max_evaluations", 48) or 48
        ),
        fs_iterative_pruning_bounded_max_runtime_seconds=float(
            getattr(args, "fs_iterative_pruning_bounded_max_runtime_seconds", 30.0) or 30.0
        ),
        fs_iterative_pruning_bounded_enable_class_gating=not bool(
            getattr(args, "disable_fs_iterative_pruning_bounded_class_gating", False)
        ),
        fs_iterative_pruning_bounded_multiclass_scale=float(
            getattr(args, "fs_iterative_pruning_bounded_multiclass_scale", 0.70) or 0.70
        ),
        fs_iterative_pruning_bounded_imbalance_trigger=float(
            getattr(args, "fs_iterative_pruning_bounded_imbalance_trigger", 2.5) or 2.5
        ),
        fs_iterative_pruning_bounded_imbalance_scale=float(
            getattr(args, "fs_iterative_pruning_bounded_imbalance_scale", 0.75) or 0.75
        ),
        fs_iterative_pruning_bounded_use_cpss_overlay=bool(effective_iter_pruning_bounded_cpss),
        fs_iterative_pruning_bounded_cpss_pairs=int(
            getattr(args, "fs_iterative_pruning_bounded_cpss_pairs", 4) or 4
        ),
        fs_iterative_pruning_bounded_cpss_stability_threshold=float(
            getattr(args, "fs_iterative_pruning_bounded_cpss_stability_threshold", 0.60) or 0.60
        ),
        fs_iterative_pruning_bounded_cpss_min_stable_features=int(
            getattr(args, "fs_iterative_pruning_bounded_cpss_min_stable_features", 2) or 2
        ),
        fs_iterative_pruning_bounded_cpss_min_jaccard=float(
            getattr(args, "fs_iterative_pruning_bounded_cpss_min_jaccard", 0.35) or 0.35
        ),
        fs_iterative_pruning_bounded_cpss_max_score_drop=float(
            getattr(args, "fs_iterative_pruning_bounded_cpss_max_score_drop", 0.005) or 0.005
        ),
        fs_iterative_pruning_class_pareto_prefilter_enabled=bool(effective_iter_pruning_pareto_prefilter),
        fs_iterative_pruning_class_pareto_min_classes=int(
            getattr(args, "fs_iterative_pruning_class_pareto_min_classes", 3) or 3
        ),
        fs_iterative_pruning_class_pareto_top_per_class=int(
            getattr(args, "fs_iterative_pruning_class_pareto_top_per_class", 64) or 64
        ),
        fs_iterative_pruning_class_pareto_global_fraction=float(
            getattr(args, "fs_iterative_pruning_class_pareto_global_fraction", 0.40) or 0.40
        ),
        fs_iterative_pruning_class_pareto_minority_boost=float(
            getattr(args, "fs_iterative_pruning_class_pareto_minority_boost", 0.50) or 0.50
        ),
        fs_iterative_pruning_class_pareto_stability_gate_enabled=bool(effective_iter_pruning_pareto_stability_gate),
        fs_iterative_pruning_class_pareto_stability_subsamples=int(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_subsamples", 6) or 6
        ),
        fs_iterative_pruning_class_pareto_stability_fraction=float(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_fraction", 0.70) or 0.70
        ),
        fs_iterative_pruning_class_pareto_stability_threshold=float(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_threshold", 0.55) or 0.55
        ),
        fs_iterative_pruning_class_pareto_stability_min_overlap=float(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_min_overlap", 0.50) or 0.50
        ),
        fs_iterative_pruning_class_pareto_stability_min_stable_features=int(
            getattr(args, "fs_iterative_pruning_class_pareto_stability_min_stable_features", 4) or 4
        ),
        fs_iterative_pruning_class_pareto_stability_fallback_on_failure=not bool(
            getattr(args, "disable_fs_iterative_pruning_class_pareto_stability_fallback_on_failure", False)
        ),
        use_diversity_oracle=args.enable_diversity_oracle,
        use_tail_risk_oracle=False,
        tail_risk_alpha=float(getattr(args, "fs_tail_risk_alpha", 0.33) or 0.33),
        use_regret_oracle=False,
        use_qre_smoothing=bool(effective_fs_qre),
        qre_temperature_gamma=float(getattr(args, "fs_qre_temperature_gamma", 1.0) or 1.0),
        use_oracle_redundancy_penalty=bool(effective_fs_oracle_redundancy),
        compute_tremble_sensitivity=bool(getattr(args, "fs_compute_tremble_sensitivity", False)),
        classification_selection_mode=str(
            getattr(args, "classifier_selection_mode", "legacy") or "legacy"
        ),
        model_candidates=model_candidates,
        exclude_model_candidates=tuple(exclude_model_candidates),
        classifier_regime_candidate_exclusions=tuple(regime_candidate_exclusions),
        classifier_oracle_complexity_prior_overrides=tuple(complexity_prior_overrides),
        include_elastic_net_model=include_elastic,
        include_rf_model=include_rf,
        include_knn_model=include_knn,
        include_svm_linear_model=include_svm_linear,
        include_dlda_model=include_dlda,
        include_nsc_model=include_nsc,
        include_pls_da_model=include_pls_da,
        include_gpc_model=include_gpc,
        include_nb_model=include_nb,
        include_vote_ensemble_model=include_vote_ensemble,
        include_rp_ensemble_model=include_rp_ensemble,
        include_dbda_model=include_dbda,
        include_gqda_model=include_gqda,
        include_bc_svm_linear_model=include_bc_svm_linear,
        include_sglnn_model=include_sglnn,
        include_xgb_model=include_xgb,
        include_lgbm_model=include_lgbm,
        include_extra_tree_model=include_extra_tree,
        include_catboost_model=include_catboost,
        include_tabpfn_model=include_tabpfn,
        model_cv_lr_max_iter=int(getattr(args, "model_cv_lr_max_iter", 10000) or 10000),
        model_cv_use_hybrid_score=args.enable_hybrid_model_cv,
        model_cv_balanced_weight=args.model_cv_balanced_weight,
        model_cv_macro_f1_weight=args.model_cv_macro_f1_weight,
        model_cv_runtime_containment_enabled=bool(
            getattr(args, "enable_model_cv_runtime_containment", False)
        ),
        model_cv_runtime_max_candidates=int(
            getattr(args, "model_cv_runtime_max_candidates", 0) or 0
        ),
        model_cv_runtime_high_p_over_n_threshold=float(
            getattr(args, "model_cv_runtime_high_p_over_n_threshold", 40.0) or 40.0
        ),
        model_cv_runtime_high_class_threshold=int(
            getattr(args, "model_cv_runtime_high_class_threshold", 6) or 6
        ),
        model_cv_runtime_min_class_count_threshold=int(
            getattr(args, "model_cv_runtime_min_class_count_threshold", 12) or 12
        ),
        classifier_oracle_k=int(getattr(args, "classifier_oracle_k", 1) or 1),
        classifier_oracle_weighting_mode=str(
            getattr(args, "classifier_oracle_weighting_mode", "tritrust") or "tritrust"
        ),
        classifier_oracle_include_calibration=not bool(
            getattr(args, "disable_classifier_oracle_calibration", False)
        ),
        classifier_oracle_enable_worst_class=not bool(
            getattr(args, "disable_classifier_oracle_worst_class", False)
        ),
        classifier_oracle_include_james_stein=not bool(
            getattr(args, "disable_classifier_oracle_james_stein", False)
        ),
        classifier_oracle_complexity_shrinkage=bool(
            getattr(args, "classifier_oracle_complexity_shrinkage", False)
        ),
        classifier_oracle_include_cvar=bool(
            getattr(args, "enable_classifier_oracle_cvar", False)
        ),
        classifier_oracle_cvar_alpha=float(
            getattr(args, "classifier_oracle_cvar_alpha", 0.33) or 0.33
        ),
        classifier_oracle_use_dynamic_complexity=bool(
            getattr(args, "enable_classifier_oracle_dynamic_complexity", False)
        ),
        calibration_reporting_enabled=bool(
            getattr(args, "enable_calibration_reporting", False)
        ),
        classifier_posthoc_calibration_enabled=bool(
            getattr(args, "enable_classifier_posthoc_calibration", False)
        ),
        classifier_posthoc_calibration_method=str(
            getattr(args, "classifier_posthoc_calibration_method", "sigmoid") or "sigmoid"
        ),
        classifier_posthoc_calibration_fraction=float(
            getattr(args, "classifier_posthoc_calibration_fraction", 0.20) or 0.20
        ),
        classifier_posthoc_calibration_min_calibration=int(
            getattr(args, "classifier_posthoc_calibration_min_calibration", 20) or 20
        ),
        classifier_posthoc_calibration_refinement_stopping=not bool(
            getattr(args, "disable_classifier_posthoc_calibration_refinement_stopping", False)
        ),
        classifier_oracle_portfolio_diversity=bool(
            getattr(args, "enable_classifier_oracle_portfolio_diversity", False)
        ),
        classifier_oracle_portfolio_overlap_threshold=float(
            getattr(args, "classifier_oracle_portfolio_overlap_threshold", 0.75) or 0.75
        ),
        classifier_oracle_portfolio_corr_threshold=float(
            getattr(args, "classifier_oracle_portfolio_corr_threshold", 0.85) or 0.85
        ),
        classifier_oracle_enable_hoeffding_racing=not bool(
            getattr(args, "disable_classifier_oracle_hoeffding_racing", False)
        ),
        classifier_oracle_hoeffding_delta=float(
            getattr(args, "classifier_oracle_hoeffding_delta", 0.10) or 0.10
        ),
        classifier_oracle_enable_bbc=not bool(
            getattr(args, "disable_classifier_oracle_bbc", False)
        ),
        classifier_oracle_bbc_bootstrap_rounds=int(
            getattr(args, "classifier_oracle_bbc_bootstrap_rounds", 200) or 200
        ),
        classifier_oracle_bbc_ci_level=float(
            getattr(args, "classifier_oracle_bbc_ci_level", 0.90) or 0.90
        ),
        classifier_oracle_enable_ensemble=bool(
            getattr(args, "enable_classifier_oracle_ensemble", False)
        ),
        classifier_oracle_ensemble_voting_mode=str(
            getattr(args, "classifier_oracle_ensemble_voting_mode", "hard") or "hard"
        ),
        classifier_oracle_greedy_ensemble=bool(
            getattr(args, "enable_classifier_oracle_greedy_ensemble", False)
        ),
        classifier_oracle_greedy_ensemble_rounds=int(
            getattr(args, "classifier_oracle_greedy_ensemble_rounds", 10) or 10
        ),
        classifier_oracle_candidate_pruning=bool(
            getattr(args, "enable_classifier_oracle_candidate_pruning", False)
        ),
        classifier_oracle_candidate_pruning_threshold=float(
            getattr(args, "classifier_oracle_candidate_pruning_threshold", 0.0) or 0.0
        ),
        classifier_oracle_incumbent_early_stopping=bool(
            getattr(args, "enable_classifier_oracle_incumbent_early_stopping", False)
        ),
        classifier_oracle_behavior_profile=str(
            getattr(args, "classifier_oracle_behavior_profile", "current") or "current"
        ).strip().lower(),
        classifier_oracle_use_per_family_flaml=not bool(
            getattr(args, "disable_classifier_oracle_per_family_flaml", False)
        ),
        stage2_ratio_augmentation_enabled=bool(
            getattr(args, "enable_stage2_ratio_augmentation", False)
        ),
        stage2_ratio_max_features=int(
            getattr(args, "stage2_ratio_max_features", 16) or 16
        ),
        stage2_ratio_selection_method=str(
            getattr(args, "stage2_ratio_selection_method", "correlation") or "correlation"
        ),
        stage2_ratio_epsilon=float(
            getattr(args, "stage2_ratio_epsilon", 1e-6) or 1e-6
        ),
        enable_maqc_pairing=bool(getattr(args, "enable_maqc_pairing", False)),
        maqc_pairing_method_sets=maqc_method_sets,
        maqc_pairing_method_set_names=maqc_names,
        maqc_pairing_min_improvement=float(getattr(args, "maqc_pairing_min_improvement", 0.0) or 0.0),
        maqc_pairing_min_improvement_se_mult=float(getattr(args, "maqc_pairing_min_improvement_se_mult", 0.0) or 0.0),
        auto_router_enabled=False,
        meta_learning_selector_mode=str(
            getattr(args, "meta_learning_selector", "none") or "none"
        ),
        meta_learning_confidence_threshold=float(
            getattr(args, "meta_learning_confidence_threshold", 0.55) or 0.55
        ),
        meta_learning_records_path=str(
            getattr(args, "meta_learning_records_path", "") or ""
        ).strip(),
    )
    _apply_integrated_scenario_defaults(cfg, spec)
    return cfg
