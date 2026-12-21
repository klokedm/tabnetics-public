"""Unified validation suite for FS, DF, and integrated pipeline benchmarks, backing ``tabnetics-validation-suite`` while enforcing the packaged dataset-integrity defaults and the HuggingFace public-source mirror workflow for evidence-bearing validation datasets.

This module implements the datasets listed in the validation guide and exposes:
1. Dataset-set selection (`--dataset-sets`, `--datasets`, `--exclude-datasets`)
2. Component ablation profiles (`--ablation-profile`, enable/disable overrides)
3. Run artifact recording (run-level CSV, summaries, metadata)

Operational policy in the packaged public surface:
- validation-catalog datasets are expected to load from the authoritative
  HuggingFace mirror of the public upstream sources when configured
- the CLI defaults to ``--no-synthetic-fallback`` and
  ``--dataset-integrity-policy error`` for evidence-bearing runs
- if synthetic fallback is explicitly re-enabled for non-authoritative
  workflows, the chosen data source is still recorded in the run metadata
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.stats as sps
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tabnetics.core.compat import make_logistic_regression
from tabnetics.core.errors import DatasetIntegrityPolicyError as DatasetIntegrityPolicyError
from tabnetics.core.errors import DatasetIntegritySkipError as DatasetIntegritySkipError
from tabnetics.core.paths import find_repo_root_or_none
from tabnetics.datasets.distribution_cases import (
    DistributionCase,
    _random_params_for_family as _random_params_for_family,
    _generate_distribution_cases,
)
from tabnetics.datasets.loaders import (
    _load_feature_selection_dataset,
    _load_feature_selector_cls,
    _class_diversity_summary as _class_diversity_summary,
    _check_class_diversity as _check_class_diversity,
    _enforce_loaded_dataset_integrity_policy as _enforce_loaded_dataset_integrity_policy,
)
from tabnetics.datasets.synthetic_fs import (
    _balanced_weights as _balanced_weights,
    _normalize_weights as _normalize_weights,
    _generate_synthetic_fs_dataset as _generate_synthetic_fs_dataset,
)
from tabnetics.datasets.validation_sources import (
    _retry_with_backoff as _retry_with_backoff,
    LoadedTabularDataset,
    _safe_label_encode as _safe_label_encode,
    _stratified_subsample_indices as _stratified_subsample_indices,
    _cap_sparse_features as _cap_sparse_features,
    _cap_dense_features_by_variance as _cap_dense_features_by_variance,
    _download_url_bytes,
    _extract_mat_array as _extract_mat_array,
    _load_mat_dataset_from_url_options as _load_mat_dataset_from_url_options,
    _load_tab_url_dataset as _load_tab_url_dataset,
    _fetch_openml_dataset as _fetch_openml_dataset,
    _load_nci60_from_url as _load_nci60_from_url,
    _load_nci60_8class_proxy_dataset as _load_nci60_8class_proxy_dataset,
    _load_hf_parquet_dataset,
    _HF_AUTHORITATIVE_SKIP_KINDS,
    _hf_bundle_is_configured as _hf_bundle_is_configured,
    _require_hf_bundle_configuration,
    _load_manual_tabular_dataset as _load_manual_tabular_dataset,
    _is_git_lfs_pointer_file as _is_git_lfs_pointer_file,
    _load_dense_arff_dataset as _load_dense_arff_dataset,
)
from tabnetics.datasets.registry import DATASET_REGISTRY as DATASET_REGISTRY
from tabnetics.datasets.registry import DatasetSpec as ValidationDatasetSpec
from tabnetics.datasets.validation_catalog import _build_catalog, _build_dataset_sets
from tabnetics.distribution.selector import UnifiedDistributionSelectorV6
from tabnetics.validation.core.provenance import build_code_provenance

from tabnetics.validation.suite_cli import _print_dataset_listing, build_arg_parser
from tabnetics.validation.suite_reports import _dataset_to_json as _dataset_to_json
from tabnetics.validation.suite_reports import write_suite_report
from tabnetics.validation.suite_summary import _summarize_runs

if TYPE_CHECKING:
    from tabnetics.pipeline.resampling import FitResamplingContext, ResolvedSplitPlan


logger = logging.getLogger(__name__)
REPO_ROOT = find_repo_root_or_none(__file__)


FS_BASE_METHODS: List[str] = [
    "gradient_boosting",
    "linear_svm",
    "mutual_information",
    "anova_f",
]


@dataclass
class AblationConfig:
    name: str
    components: Dict[str, bool]


# ---------------------------------------------------------------------------
# Meta-feature extractor (T-P3-INFRA-001)
# ---------------------------------------------------------------------------

def extract_meta_features(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Extract dataset meta-features useful for tier assignment / analysis.

    Parameters
    ----------
    X : np.ndarray, shape (n, p)
        Feature matrix.
    y : np.ndarray, shape (n,)
        Target vector (class labels for classification).

    Returns
    -------
    dict with keys:
        n, p, p_over_n, class_count, class_balance_entropy,
        correlation_spectrum_decay, heaping_fraction
    """
    from scipy.stats import entropy as _shannon_entropy
    from scipy.optimize import curve_fit

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)

    n, p = X.shape if X.ndim == 2 else (X.shape[0], 1)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # --- class statistics ---
    classes, counts = np.unique(y, return_counts=True)
    class_count = float(len(classes))
    if class_count > 1:
        proportions = counts / counts.sum()
        raw_entropy = _shannon_entropy(proportions, base=np.e)
        class_balance_entropy = float(raw_entropy / np.log(class_count))
    else:
        class_balance_entropy = 0.0

    # --- p / n ratio ---
    p_over_n = float(p) / float(n) if n > 0 else 0.0

    # --- correlation spectrum decay ---
    if p >= 3 and n >= 2:
        rng = np.random.RandomState(42)
        max_cols = 200
        if p > max_cols:
            col_idx = rng.choice(p, max_cols, replace=False)
            X_sub = X[:, col_idx]
        else:
            X_sub = X
        # compute correlation matrix (handle constant columns)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(X_sub, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        # extract upper triangle absolute values
        tri_idx = np.triu_indices_from(corr, k=1)
        abs_corr = np.sort(np.abs(corr[tri_idx]))[::-1]
        # fit a * exp(-b * i)
        xs = np.arange(len(abs_corr), dtype=float)
        try:
            def _exp_decay(x, a, b):
                return a * np.exp(-b * x)
            popt, _ = curve_fit(
                _exp_decay, xs, abs_corr,
                p0=[abs_corr[0] if len(abs_corr) else 1.0, 0.01],
                maxfev=2000,
            )
            correlation_spectrum_decay = float(max(popt[1], 0.0))
        except Exception:
            correlation_spectrum_decay = 0.0
    else:
        correlation_spectrum_decay = 0.0

    # --- heaping fraction ---
    if p > 0:
        heaping_count = 0
        for j in range(p):
            col = X[:, j]
            valid = col[~np.isnan(col)]
            if len(valid) > 0 and np.all(valid == np.round(valid)):
                heaping_count += 1
        heaping_fraction = float(heaping_count) / float(p)
    else:
        heaping_fraction = 0.0

    return {
        "n": float(n),
        "p": float(p),
        "p_over_n": float(p_over_n),
        "class_count": float(class_count),
        "class_balance_entropy": float(class_balance_entropy),
        "correlation_spectrum_decay": float(correlation_spectrum_decay),
        "heaping_fraction": float(heaping_fraction),
    }


CATALOG = _build_catalog()
DATASET_SETS = _build_dataset_sets(CATALOG)
__tabnetics_execution_isolated_state__ = {
    "CATALOG": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "DATASET_SETS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "REPO_ROOT": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}


COMPONENT_DEFAULTS: Dict[str, bool] = {
    "fs.tritrust": True,
    "fs.stability_oracle": True,
    "fs.complexity_oracle": True,
    "fs.robust_oracle": True,
    "fs.diversity_oracle": False,
    "fs.method_mrmr_jmi": True,
    "fs.method_ktsp": True,
    "fs.method_stability_subsample": True,
    "df.robust_mode": True,
    "df.use_adaptive_strategy": True,
    "df.use_lrt": True,
    "df.use_cv": False,
    "df.rejection_gate": True,
    # Listed in the validation guide protocol. `df.interval_likelihood` and
    # `df.contamination_em` remain placeholders until implemented upstream.
    "df.interval_likelihood": False,
    "df.contamination_em": False,
    "df.tritrust": False,
    "df.mnpo_aggregation": False,
    "integrated.cdf_transform": True,
    "integrated.low_gof_downweighting": False,
    "integrated.dist_stability_signal": False,
}


NOOP_COMPONENTS = {
    "df.contamination_em",
}


def _dataset_promotion_metadata(spec: ValidationDatasetSpec) -> Dict[str, Any]:
    params = dict(spec.params or {})
    eligible = bool(params.get("promotion_eligible", True))
    blocker = str(params.get("promotion_blocker", "") or "").strip()
    source_policy = str(params.get("source_policy", "standard") or "standard").strip().lower()
    if eligible:
        blocker = ""
    return {
        "promotion_eligible": int(bool(eligible)),
        "promotion_blocker": blocker,
        "source_policy": source_policy,
    }


def load_feature_selection_dataset(
    spec: ValidationDatasetSpec,
    seed: int,
    allow_synthetic_fallback: bool,
    sample_cap: int,
    feature_cap: int,
    source_policy: Optional[str] = None,
    class_integrity_policy: str = "error",
    class_min_classes: int = 2,
    class_min_class_count: int = 1,
    require_hf_source: bool = False,
) -> LoadedTabularDataset:
    """Bind the suite catalog, checkout and injectable source readers for this call."""
    return _load_feature_selection_dataset(
        spec, seed, allow_synthetic_fallback, sample_cap, feature_cap,
        source_policy=source_policy,
        class_integrity_policy=class_integrity_policy,
        class_min_classes=class_min_classes,
        class_min_class_count=class_min_class_count,
        require_hf_source=require_hf_source,
        catalog=CATALOG,
        repo_root=REPO_ROOT,
        download_url=_download_url_bytes,
        load_bundle=_load_hf_parquet_dataset,
    )


def _resolve_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
    max_train_samples: Optional[int] = None,
    *,
    resampling_context: Optional[FitResamplingContext] = None,
    supplied_split_id: Optional[str] = None,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    FitResamplingContext,
    ResolvedSplitPlan,
]:
    from tabnetics.pipeline.resampling import (
        ensure_fit_resampling_context,
        resolve_holdout,
    )

    forced_train_n: Optional[int] = None
    n_total = int(X.shape[0])
    if max_train_samples is not None and int(max_train_samples) > 0 and n_total >= 4:
        train_n = int(max(2, int(max_train_samples)))
        # Cap-mode must still preserve a minimum 80/20 split.
        min_test_n = int(max(2, np.ceil(0.20 * float(n_total))))
        train_n = int(min(train_n, n_total - min_test_n))
        forced_train_n = int(train_n)

    context = ensure_fit_resampling_context(
        resampling_context,
        n_rows=n_total,
    )
    plan = resolve_holdout(
        context,
        np.asarray(y).ravel(),
        seed=int(seed),
        test_size=float(test_size),
        train_size=forced_train_n,
        purpose="outer",
        supplied_split_id=supplied_split_id,
    )
    train_idx = np.asarray(plan.primary.train_indices, dtype=int)
    test_idx = np.asarray(plan.primary.test_indices, dtype=int)
    return (
        np.asarray(X)[train_idx],
        np.asarray(X)[test_idx],
        np.asarray(y)[train_idx],
        np.asarray(y)[test_idx],
        context,
        plan,
    )


def _safe_train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
    max_train_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compatibility wrapper returning only the four legacy array partitions."""

    X_train, X_test, y_train, y_test, _, _ = _resolve_train_test_split(
        X,
        y,
        test_size,
        seed,
        max_train_samples,
    )
    return X_train, X_test, y_train, y_test


def _select_model_via_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    *,
    cv_plan: Optional[ResolvedSplitPlan] = None,
):
    models = {
        "lr": make_logistic_regression(
            random_state=seed,
            max_iter=3000,
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
        ),
        "svm_rbf": SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            random_state=seed,
        ),
    }

    classes, counts = np.unique(y_train, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        return models["lr"], "lr"

    n_splits = int(max(2, min(5, counts.min())))
    cv: Any = (
        cv_plan.index_pairs()
        if cv_plan is not None
        else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    )

    best_name = "lr"
    best_score = -np.inf
    for name, model in models.items():
        try:
            scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="balanced_accuracy")
            score = float(np.mean(scores))
            if score > best_score:
                best_name = name
                best_score = score
        except Exception:
            continue
    return models[best_name], best_name


def _select_fs_subsample(
    X_train: np.ndarray,
    y_train: np.ndarray,
    fs_fraction: float,
    seed: int,
    *,
    resampling_context: Optional[FitResamplingContext] = None,
    return_indices: bool = False,
) -> Any:
    from tabnetics.pipeline.resampling import (
        FitResamplingContext,
        resolve_fit_subsample,
    )

    fs_fraction = float(max(0.05, min(1.0, fs_fraction)))
    if fs_fraction >= 0.999:
        fs_idx = np.arange(int(X_train.shape[0]), dtype=int)
        return (X_train, y_train, fs_idx) if return_indices else (X_train, y_train)

    classes, counts = np.unique(y_train, return_counts=True)
    n_samples = X_train.shape[0]
    n_fs = int(max(2, round(fs_fraction * n_samples)))

    if (
        isinstance(resampling_context, FitResamplingContext)
        and resampling_context.policy.kind != "iid"
    ):
        fs_idx = np.asarray(
            resolve_fit_subsample(
                resampling_context,
                np.asarray(y_train).ravel(),
                fraction=fs_fraction,
                seed=int(seed),
                balanced=True,
                min_per_class=2,
            ),
            dtype=int,
        )
    elif len(classes) < 2 or counts.min() < 2:
        rng = np.random.default_rng(seed)
        fs_idx = rng.choice(np.arange(n_samples), size=n_fs, replace=False)
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=fs_fraction, random_state=seed)
        fs_idx, _ = next(splitter.split(X_train, y_train))

    selected = (X_train[fs_idx], y_train[fs_idx])
    return (*selected, fs_idx) if return_indices else selected


def _build_fs_enabled_methods(components: Dict[str, bool]) -> List[str]:
    methods = list(FS_BASE_METHODS)
    if components.get("fs.method_mrmr_jmi", False):
        methods.append("mrmr_jmi")
    if components.get("fs.method_ktsp", False):
        methods.append("ktsp")
    if components.get("fs.method_stability_subsample", False):
        methods.append("stability_subsample")
    # Preserve order + unique
    seen = set()
    uniq = []
    for m in methods:
        if m not in seen:
            uniq.append(m)
            seen.add(m)
    return uniq


def _run_fs_core(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    components: Dict[str, bool],
    fs_fraction: float,
    n_final_features: int,
    seed: int,
    already_preprocessed: bool = False,
    fit_resampling_context: Optional[FitResamplingContext] = None,
) -> Dict[str, Any]:
    from tabnetics.pipeline.resampling import (
        ensure_fit_resampling_context,
        resolve_cv,
    )

    FeatureSelector = _load_feature_selector_cls()

    if already_preprocessed:
        X_train_proc = X_train
        X_test_proc = X_test
    else:
        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train_proc = scaler.fit_transform(X_train_imp)
        X_test_proc = scaler.transform(X_test_imp)

    fit_context = ensure_fit_resampling_context(
        fit_resampling_context,
        n_rows=int(np.asarray(y_train).size),
    )
    X_fs, y_fs, fs_idx = _select_fs_subsample(
        X_train_proc,
        y_train,
        fs_fraction=fs_fraction,
        seed=seed,
        resampling_context=fit_context,
        return_indices=True,
    )
    fs_context = fit_context.take(fs_idx)

    selector = FeatureSelector(
        n_bootstrap_iterations=3,
        random_state=seed,
        problem_type="classification",
        selection_strategy="mnpo_portfolio",
        inner_cv_splits=3,
        inner_cv_repeats=1,
        mirror_descent_steps=100,
        portfolio_size=5,
        enabled_methods=_build_fs_enabled_methods(components),
        use_tritrust=bool(components.get("fs.tritrust", True)),
        use_stability_oracle=bool(components.get("fs.stability_oracle", True)),
        use_complexity_oracle=bool(components.get("fs.complexity_oracle", True)),
        use_robust_oracle=bool(components.get("fs.robust_oracle", True)),
        use_diversity_oracle=bool(components.get("fs.diversity_oracle", False)),
        ktsp_k_pairs=16,
        mrmr_redundancy_weight=0.55,
        stability_selection_threshold=0.6,
        stability_subsample_fraction=0.5,
    )

    split_plan_provider = None
    if fs_context.policy.kind != "iid":
        def split_plan_provider(**request: Any) -> ResolvedSplitPlan:
            return resolve_cv(
                fs_context,
                request["y"],
                n_splits=int(request["n_splits"]),
                seed=int(seed),
                purpose=str(request["purpose"]),
                n_repeats=int(request["n_repeats"]),
                stratified=bool(request["stratified"]),
                shuffle=bool(request.get("shuffle", True)),
            )

    t0 = time.perf_counter()
    selector.fit_transform(
        X_fs,
        y_fs,
        n_final_features=n_final_features,
        return_result_object=True,
        resampling_plan_provider=split_plan_provider,
        resampling_policy=str(fs_context.policy.kind),
    )
    fs_time = time.perf_counter() - t0

    X_train_sel = selector.transform(X_train_proc)
    X_test_sel = selector.transform(X_test_proc)

    classifier_cv_plan: Optional[ResolvedSplitPlan] = None
    if fit_context.policy.kind != "iid":
        _, class_counts = np.unique(np.asarray(y_train).ravel(), return_counts=True)
        if class_counts.size and int(class_counts.min()) >= 2:
            classifier_cv_plan = resolve_cv(
                fit_context,
                np.asarray(y_train).ravel(),
                n_splits=int(max(2, min(5, class_counts.min()))),
                seed=int(seed),
                purpose="validation_classifier_cv",
                n_repeats=1,
                stratified=True,
                shuffle=True,
            )
    model, model_name = _select_model_via_cv(
        X_train_sel,
        y_train,
        seed,
        cv_plan=classifier_cv_plan,
    )
    model.fit(X_train_sel, y_train)
    y_pred = model.predict(X_test_sel)

    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "hybrid_score": float(0.6 * bal_acc + 0.4 * macro_f1),
        "selected_features": int(X_train_sel.shape[1]),
        "model": model_name,
        "fs_time_sec": float(fs_time),
        "fit_context_fingerprint": str(fit_context.fingerprint),
        "fs_context_fingerprint": str(fs_context.fingerprint),
        "resampling_policy": fit_context.policy.to_record(),
        "feature_selection_resampling": dict(
            getattr(selector, "resampling_diagnostics_", {}) or {}
        ),
        "classifier_cv_plan": (
            {} if classifier_cv_plan is None else classifier_cv_plan.to_metadata()
        ),
    }


def _selector_for_distribution(components: Dict[str, bool], *, criterion: str = "simple") -> UnifiedDistributionSelectorV6:
    crit = str(criterion).strip().lower()
    return UnifiedDistributionSelectorV6(
        robust_mode=bool(components.get("df.robust_mode", True)),
        use_adaptive_strategy=bool(components.get("df.use_adaptive_strategy", True)),
        use_lrt=bool(components.get("df.use_lrt", True)),
        use_cv=bool(components.get("df.use_cv", False)),
        n_jobs=1,
        compute_crps=bool(crit == "crps"),
        interval_likelihood=bool(components.get("df.interval_likelihood", False)),
        mnpo_use_tritrust=bool(components.get("df.tritrust", False)),
    )


def _maybe_reject(
    best_name: Optional[str],
    best_result: Any,
    components: Dict[str, bool],
    threshold: float,
) -> bool:
    if not components.get("df.rejection_gate", True):
        return False
    if best_name is None or best_result is None:
        return True

    cvm_p = getattr(best_result, "cvm_p", None)
    ks_p = getattr(best_result, "ks_p", None)

    if cvm_p is None and ks_p is None:
        return False

    cvm_bad = (cvm_p is not None) and (not np.isfinite(cvm_p) or cvm_p < threshold)
    ks_bad = (ks_p is not None) and (not np.isfinite(ks_p) or ks_p < threshold)
    return bool(cvm_bad and ks_bad)


def _parameter_rel_error(true_params: Sequence[float], est_params: Sequence[float]) -> float:
    true_arr = np.asarray(true_params, dtype=float).ravel()
    est_arr = np.asarray(est_params, dtype=float).ravel()
    k = int(min(true_arr.size, est_arr.size))
    if k == 0:
        return float("nan")
    denom = np.abs(true_arr[:k]) + 1e-8
    return float(np.mean(np.abs(est_arr[:k] - true_arr[:k]) / denom))


def _fit_single_distribution_case(
    case: DistributionCase,
    components: Dict[str, bool],
    criterion: str,
    rejection_threshold: float,
) -> Dict[str, Any]:
    effective_criterion = str(criterion).strip()
    if bool(components.get("df.mnpo_aggregation", False)) and effective_criterion.lower() != "mnpo_oracle":
        effective_criterion = "mnpo_oracle"

    selector = _selector_for_distribution(components, criterion=effective_criterion)

    t0 = time.perf_counter()
    best_name, best_result, all_results = selector.select_best_distribution(
        case.data,
        criterion=effective_criterion,
        verbose=False,
    )
    fit_time = time.perf_counter() - t0

    rejected = _maybe_reject(best_name, best_result, components, rejection_threshold)

    if case.expect_rejection:
        correct = float(rejected)
    else:
        if rejected:
            correct = 0.0
        elif case.true_family is not None:
            correct = float(best_name == case.true_family)
        elif case.acceptable_families is not None:
            correct = float(best_name in set(case.acceptable_families))
        else:
            correct = float("nan")

    rel_error = float("nan")
    if (
        case.true_params is not None
        and best_name is not None
        and best_result is not None
        and best_name == case.true_family
        and getattr(best_result, "params", None) is not None
    ):
        try:
            rel_error = _parameter_rel_error(case.true_params, best_result.params)
        except Exception:
            rel_error = float("nan")

    cvm_p = float(getattr(best_result, "cvm_p", np.nan)) if best_result is not None else float("nan")
    ks_p = float(getattr(best_result, "ks_p", np.nan)) if best_result is not None else float("nan")
    score_simple = float(getattr(best_result, "simple_score", np.nan)) if best_result is not None else float("nan")

    return {
        "case_id": case.case_id,
        "predicted_family": best_name,
        "true_family": case.true_family,
        "expect_rejection": int(case.expect_rejection),
        "rejected": int(rejected),
        "family_correct": correct,
        "parameter_rel_error": rel_error,
        "best_cvm_p": cvm_p,
        "best_ks_p": ks_p,
        "simple_score": score_simple,
        "n_candidates": int(len(all_results) if all_results is not None else 0),
        "fit_time_sec": float(fit_time),
        "notes": case.notes,
    }


def _transform_feature_with_distribution(
    x_train: np.ndarray,
    x_test: np.ndarray,
    selector: UnifiedDistributionSelectorV6,
    criterion: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    x_train = np.asarray(x_train, dtype=float)
    x_test = np.asarray(x_test, dtype=float)

    train_clean = x_train[np.isfinite(x_train)]
    if train_clean.size < 12 or np.nanstd(train_clean) < 1e-12:
        return x_train, x_test, {"status": "skipped", "reason": "insufficient_variation"}

    best_name, best_result, _ = selector.select_best_distribution(
        train_clean,
        criterion=criterion,
        verbose=False,
    )
    if best_name is None or best_result is None or getattr(best_result, "params", None) is None:
        return x_train, x_test, {"status": "skipped", "reason": "fit_failed"}

    dist_obj = selector.distributions.get(best_name)
    if dist_obj is None:
        return x_train, x_test, {"status": "skipped", "reason": "dist_missing"}

    params = best_result.params

    def to_gauss(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        out = arr.copy()
        mask = np.isfinite(arr)
        if np.any(mask):
            cdf_vals = dist_obj.cdf(arr[mask], *params)
            cdf_vals = np.clip(cdf_vals, 1e-8, 1 - 1e-8)
            out[mask] = sps.norm.ppf(cdf_vals)
        return out

    transformed_train = to_gauss(x_train)
    transformed_test = to_gauss(x_test)

    meta = {
        "status": "ok",
        "best_name": best_name,
        "cvm_p": float(getattr(best_result, "cvm_p", np.nan)),
        "ks_p": float(getattr(best_result, "ks_p", np.nan)),
    }
    return transformed_train, transformed_test, meta


def _estimate_family_stability(
    values: np.ndarray,
    components: Dict[str, bool],
    criterion: str,
    seed: int,
    n_bootstrap: int = 3,
) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 20:
        return 1.0

    rng = np.random.default_rng(seed)
    votes: List[str] = []
    for _ in range(max(2, n_bootstrap)):
        idx = rng.choice(np.arange(arr.size), size=arr.size, replace=True)
        boot = arr[idx]
        selector = _selector_for_distribution(components, criterion=criterion)
        name, _, _ = selector.select_best_distribution(boot, criterion=criterion, verbose=False)
        votes.append(str(name))

    mode_count = max(votes.count(v) for v in set(votes)) if votes else 0
    return float(mode_count / max(1, len(votes)))


def _run_integrated_preprocessing(
    X_train: np.ndarray,
    X_test: np.ndarray,
    components: Dict[str, bool],
    criterion: str,
    max_dist_features: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train_imp)
    X_test_std = scaler.transform(X_test_imp)

    if not components.get("integrated.cdf_transform", True):
        return X_train_std, X_test_std, {
            "n_transformed_features": 0,
            "n_downweighted_low_gof": 0,
            "mean_stability_weight": 1.0,
            "transform_time_sec": 0.0,
        }

    effective_criterion = str(criterion).strip()
    if bool(components.get("df.mnpo_aggregation", False)) and effective_criterion.lower() != "mnpo_oracle":
        effective_criterion = "mnpo_oracle"

    n_features = X_train_std.shape[1]
    if n_features <= 0:
        return X_train_std, X_test_std, {
            "n_transformed_features": 0,
            "n_downweighted_low_gof": 0,
            "mean_stability_weight": 1.0,
            "transform_time_sec": 0.0,
        }

    max_dist_features = int(max(1, min(max_dist_features, n_features)))
    variances = np.nanvar(X_train_imp, axis=0)
    transform_idx = np.argsort(variances)[::-1][:max_dist_features]

    selector = _selector_for_distribution(components, criterion=effective_criterion)
    X_train_out = X_train_std.copy()
    X_test_out = X_test_std.copy()

    t0 = time.perf_counter()
    transformed = 0
    downweighted = 0
    stability_weights: List[float] = []

    for idx in transform_idx:
        tr_col, te_col, meta = _transform_feature_with_distribution(
            X_train_imp[:, idx],
            X_test_imp[:, idx],
            selector=selector,
            criterion=effective_criterion,
        )
        if meta.get("status") != "ok":
            continue

        weight = 1.0
        cvm_p = meta.get("cvm_p", np.nan)

        if components.get("integrated.low_gof_downweighting", False):
            if np.isfinite(cvm_p) and cvm_p < 0.01:
                weight *= 0.5
                downweighted += 1

        if components.get("integrated.dist_stability_signal", False):
            stability = _estimate_family_stability(
                X_train_imp[:, idx],
                components=components,
                criterion=effective_criterion,
                seed=seed + int(idx),
                n_bootstrap=3,
            )
            weight *= 0.5 + 0.5 * stability
            stability_weights.append(0.5 + 0.5 * stability)

        X_train_out[:, idx] = tr_col * weight
        X_test_out[:, idx] = te_col * weight
        transformed += 1

    transform_time = time.perf_counter() - t0
    mean_weight = float(np.mean(stability_weights)) if stability_weights else 1.0

    return X_train_out, X_test_out, {
        "n_transformed_features": int(transformed),
        "n_downweighted_low_gof": int(downweighted),
        "mean_stability_weight": mean_weight,
        "transform_time_sec": float(transform_time),
    }


def _component_relevant_to_pipeline(component: str, pipeline: str) -> bool:
    if component.startswith("fs."):
        return pipeline in {"fs", "integrated"}
    if component.startswith("df."):
        return pipeline in {"df", "integrated"}
    if component.startswith("integrated."):
        return pipeline == "integrated"
    return False


def _project_components_for_pipeline(components: Dict[str, bool], pipeline: str) -> Dict[str, bool]:
    return {
        k: v
        for k, v in components.items()
        if _component_relevant_to_pipeline(k, pipeline)
    }


def resolve_dataset_ids(
    catalog: Dict[str, ValidationDatasetSpec],
    dataset_sets: Sequence[str],
    explicit_ids: Sequence[str],
    exclude_ids: Sequence[str],
    pipelines: Sequence[str],
    max_datasets: Optional[int],
) -> List[str]:
    requested: List[str] = []

    for set_name in dataset_sets:
        if set_name not in DATASET_SETS:
            raise ValueError(f"Unknown dataset set: {set_name}")
        requested.extend(DATASET_SETS[set_name])

    for ds_id in explicit_ids:
        if ds_id not in catalog:
            raise ValueError(f"Unknown dataset id: {ds_id}")
        requested.append(ds_id)

    if not requested:
        requested = [ds_id for ds_id, spec in catalog.items() if spec.pipeline in set(pipelines)]

    # Preserve order, unique.
    seen = set()
    selected: List[str] = []
    pipeline_set = set(pipelines)
    exclude_set = set(exclude_ids)
    for ds_id in requested:
        if ds_id in seen:
            continue
        seen.add(ds_id)

        spec = catalog[ds_id]
        if spec.pipeline not in pipeline_set:
            continue
        if ds_id in exclude_set:
            continue
        selected.append(ds_id)

    if max_datasets is not None and max_datasets > 0:
        selected = selected[:max_datasets]

    if not selected:
        raise ValueError("Dataset selection is empty after filtering.")

    return selected


def build_ablation_configs(
    profile: str,
    base_components: Dict[str, bool],
    pipelines: Sequence[str],
    constrained_components: Optional[Sequence[str]] = None,
) -> List[AblationConfig]:
    pipeline_set = set(pipelines)

    if constrained_components is not None:
        for comp in constrained_components:
            if comp not in base_components:
                raise ValueError(f"Unknown component in --ablation-components: {comp}")

    relevant = [
        comp
        for comp in base_components.keys()
        if any(_component_relevant_to_pipeline(comp, p) for p in pipeline_set)
    ]

    if constrained_components is not None:
        constrained = set(constrained_components)
        relevant = [comp for comp in relevant if comp in constrained]

    baseline = AblationConfig(name="baseline", components=dict(base_components))

    if profile == "none":
        return [baseline]

    configs = [baseline]
    for comp in relevant:
        if profile == "single_off":
            if not base_components[comp]:
                continue
            modified = dict(base_components)
            modified[comp] = False
            configs.append(
                AblationConfig(name=f"disable_{comp.replace('.', '_')}", components=modified)
            )
        elif profile == "single_toggle":
            modified = dict(base_components)
            modified[comp] = not bool(base_components[comp])
            configs.append(
                AblationConfig(name=f"toggle_{comp.replace('.', '_')}", components=modified)
            )
        else:
            raise ValueError(f"Unknown ablation profile: {profile}")

    return configs


def _dedupe_pipeline_configs(
    configs: Sequence[AblationConfig],
    pipeline: str,
) -> List[AblationConfig]:
    deduped: Dict[Tuple[Tuple[str, bool], ...], AblationConfig] = {}
    for cfg in configs:
        projection = _project_components_for_pipeline(cfg.components, pipeline)
        key = tuple(sorted(projection.items()))
        if key not in deduped:
            deduped[key] = AblationConfig(name=cfg.name, components=projection)
    return list(deduped.values())


def _integrated_scenario_defaults(spec: ValidationDatasetSpec) -> Dict[str, bool]:
    scenario = str(spec.params.get("scenario", "")).strip().lower()
    if scenario == "low_gof_downweighting":
        return {"integrated.low_gof_downweighting": True}
    if scenario == "stability_signal":
        return {"integrated.dist_stability_signal": True}
    if scenario == "cdf_transform":
        return {"integrated.cdf_transform": True}
    return {}


def _apply_scenario_defaults_to_configs(
    configs: Sequence[AblationConfig],
    base_projection: Dict[str, bool],
    scenario_defaults: Dict[str, bool],
) -> List[AblationConfig]:
    if not scenario_defaults:
        return list(configs)

    updated: List[AblationConfig] = []
    for cfg in configs:
        merged = dict(cfg.components)
        # Scenario defaults define baseline behavior for scenario-specific tests.
        merged.update(scenario_defaults)

        # Preserve ablation deltas relative to the global base projection.
        for key, value in cfg.components.items():
            if key in base_projection and value != base_projection[key]:
                merged[key] = value

        updated.append(AblationConfig(name=cfg.name, components=merged))
    return updated


def run_validation_suite(args: argparse.Namespace) -> Path:
    if args.list_datasets:
        _print_dataset_listing(CATALOG)
        raise SystemExit(0)
    if bool(args.allow_synthetic_fallback):
        raise ValueError(
            "Synthetic fallback is forbidden for validation-suite runs. "
            "Use the HuggingFace bundle via TABNETICS_HF_ORG or TABNETICS_HF_REPO_ID."
        )

    selected_ids = resolve_dataset_ids(
        catalog=CATALOG,
        dataset_sets=args.dataset_sets,
        explicit_ids=args.datasets,
        exclude_ids=args.exclude_datasets,
        pipelines=args.pipelines,
        max_datasets=args.max_datasets,
    )
    for ds_id in selected_ids:
        spec = CATALOG[ds_id]
        if spec.loader_kind not in _HF_AUTHORITATIVE_SKIP_KINDS:
            _require_hf_bundle_configuration(dataset_id=str(ds_id), loader_kind=str(spec.loader_kind))

    base_components = dict(COMPONENT_DEFAULTS)
    for name in args.enable_components:
        if name not in base_components:
            raise ValueError(f"Unknown component in --enable-components: {name}")
        base_components[name] = True
    for name in args.disable_components:
        if name not in base_components:
            raise ValueError(f"Unknown component in --disable-components: {name}")
        base_components[name] = False

    ablation_configs_all = build_ablation_configs(
        profile=args.ablation_profile,
        base_components=base_components,
        pipelines=args.pipelines,
        constrained_components=args.ablation_components,
    )

    pipeline_configs = {
        "fs": _dedupe_pipeline_configs(ablation_configs_all, "fs"),
        "df": _dedupe_pipeline_configs(ablation_configs_all, "df"),
        "integrated": _dedupe_pipeline_configs(ablation_configs_all, "integrated"),
    }

    from tabnetics.benchmarks.artifacts import create_timestamped_run_dir

    run_output_dir = create_timestamped_run_dir(args.output_dir, "validation_suite")

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for ds_id in selected_ids:
        spec = CATALOG[ds_id]
        promotion_meta = _dataset_promotion_metadata(spec)
        print(f"[dataset] {ds_id} ({spec.pipeline}/{spec.tier})", flush=True)

        if spec.pipeline == "fs":
            cfgs = pipeline_configs["fs"]
            for seed in args.seeds:
                try:
                    loaded = load_feature_selection_dataset(
                        spec,
                        seed=seed,
                        allow_synthetic_fallback=False,
                        sample_cap=args.synthetic_sample_cap,
                        feature_cap=args.synthetic_feature_cap,
                        class_integrity_policy=args.dataset_integrity_policy,
                        class_min_classes=args.dataset_min_classes,
                        class_min_class_count=args.dataset_min_class_count,
                        source_policy="real_only",
                        require_hf_source=True,
                    )
                    (
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        full_resampling_context,
                        outer_split_plan,
                    ) = _resolve_train_test_split(
                        loaded.X,
                        loaded.y,
                        test_size=0.20,
                        seed=seed,
                        max_train_samples=spec.params.get("max_train_samples"),
                    )
                    fit_resampling_context = full_resampling_context.take(
                        outer_split_plan.primary.train_indices,
                        parent_split_fingerprint=outer_split_plan.primary.fingerprint,
                    )
                except DatasetIntegritySkipError as exc:
                    failures.append(
                        {
                            "dataset_id": ds_id,
                            "seed": seed,
                            "status": "skipped_dataset_integrity",
                            "error": str(exc),
                        }
                    )
                    continue
                except Exception as exc:
                    failures.append({"dataset_id": ds_id, "seed": seed, "error": str(exc)})
                    continue

                fs_fraction = float(spec.params.get("fs_fraction", args.fs_fraction))
                n_final = int(spec.params.get("n_final_features", args.n_final_features))

                for cfg in cfgs:
                    try:
                        metrics = _run_fs_core(
                            X_train,
                            y_train,
                            X_test,
                            y_test,
                            components=cfg.components,
                            fs_fraction=fs_fraction,
                            n_final_features=n_final,
                            seed=seed,
                            already_preprocessed=False,
                            fit_resampling_context=fit_resampling_context,
                        )
                        metrics.update(
                            {
                                "resampling_context_fingerprint": str(
                                    full_resampling_context.fingerprint
                                ),
                                "outer_split_fingerprint": str(
                                    outer_split_plan.primary.fingerprint
                                ),
                                "outer_leakage_audit": (
                                    outer_split_plan.primary.audit.to_dict()
                                ),
                                "pipeline": "fs",
                                "dataset_id": ds_id,
                                "dataset_name": spec.display_name,
                                "tier": spec.tier,
                                "domain": str(getattr(spec, "domain", "genomics") or "genomics"),
                                "platform": str(getattr(spec, "platform", "cDNA") or "cDNA"),
                                "seed": seed,
                                "config_name": cfg.name,
                                "n_samples_total": int(loaded.X.shape[0]),
                                "n_features_total": int(loaded.X.shape[1]),
                                "data_source": loaded.data_source,
                                "data_notes": loaded.notes,
                                "promotion_eligible": int(promotion_meta["promotion_eligible"]),
                                "promotion_blocker": str(promotion_meta["promotion_blocker"]),
                                "source_policy": str(promotion_meta["source_policy"]),
                            }
                        )
                        rows.append(metrics)
                    except Exception as exc:
                        failures.append(
                            {
                                "dataset_id": ds_id,
                                "seed": seed,
                                "config": cfg.name,
                                "error": str(exc),
                            }
                        )

        elif spec.pipeline == "df":
            cfgs = pipeline_configs["df"]
            for seed in args.seeds:
                try:
                    cases = _generate_distribution_cases(spec, seed)
                except Exception as exc:
                    failures.append({"dataset_id": ds_id, "seed": seed, "error": str(exc)})
                    continue

                for cfg in cfgs:
                    for case in cases:
                        try:
                            case_metrics = _fit_single_distribution_case(
                                case,
                                components=cfg.components,
                                criterion=args.df_criterion,
                                rejection_threshold=args.df_rejection_threshold,
                            )
                            case_metrics.update(
                                {
                                    "pipeline": "df",
                                    "dataset_id": ds_id,
                                    "dataset_name": spec.display_name,
                                    "tier": spec.tier,
                                    "domain": str(getattr(spec, "domain", "genomics") or "genomics"),
                                    "platform": str(getattr(spec, "platform", "cDNA") or "cDNA"),
                                    "seed": seed,
                                    "config_name": cfg.name,
                                    "n_samples_total": int(case.data.size),
                                    "n_features_total": 1,
                                    "data_source": "benchmark_synthetic",
                                    "data_notes": case.notes,
                                    "promotion_eligible": int(promotion_meta["promotion_eligible"]),
                                    "promotion_blocker": str(promotion_meta["promotion_blocker"]),
                                    "source_policy": str(promotion_meta["source_policy"]),
                                }
                            )
                            rows.append(case_metrics)
                        except Exception as exc:
                            failures.append(
                                {
                                    "dataset_id": ds_id,
                                    "seed": seed,
                                    "config": cfg.name,
                                    "case_id": case.case_id,
                                    "error": str(exc),
                                }
                            )

        elif spec.pipeline == "integrated":
            scenario_defaults = _integrated_scenario_defaults(spec)
            integrated_base_projection = _project_components_for_pipeline(base_components, "integrated")
            cfgs = _apply_scenario_defaults_to_configs(
                pipeline_configs["integrated"],
                base_projection=integrated_base_projection,
                scenario_defaults=scenario_defaults,
            )
            for seed in args.seeds:
                try:
                    loaded = load_feature_selection_dataset(
                        spec,
                        seed=seed,
                        allow_synthetic_fallback=False,
                        sample_cap=args.synthetic_sample_cap,
                        feature_cap=args.synthetic_feature_cap,
                        class_integrity_policy=args.dataset_integrity_policy,
                        class_min_classes=args.dataset_min_classes,
                        class_min_class_count=args.dataset_min_class_count,
                        source_policy="real_only",
                        require_hf_source=True,
                    )
                    (
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        full_resampling_context,
                        outer_split_plan,
                    ) = _resolve_train_test_split(
                        loaded.X,
                        loaded.y,
                        test_size=0.20,
                        seed=seed,
                        max_train_samples=spec.params.get("max_train_samples"),
                    )
                    fit_resampling_context = full_resampling_context.take(
                        outer_split_plan.primary.train_indices,
                        parent_split_fingerprint=outer_split_plan.primary.fingerprint,
                    )
                except DatasetIntegritySkipError as exc:
                    failures.append(
                        {
                            "dataset_id": ds_id,
                            "seed": seed,
                            "status": "skipped_dataset_integrity",
                            "error": str(exc),
                        }
                    )
                    continue
                except Exception as exc:
                    failures.append({"dataset_id": ds_id, "seed": seed, "error": str(exc)})
                    continue

                fs_fraction = float(args.fs_fraction)
                n_final = int(args.n_final_features)

                for cfg in cfgs:
                    try:
                        X_train_int, X_test_int, integ_meta = _run_integrated_preprocessing(
                            X_train,
                            X_test,
                            components=cfg.components,
                            criterion=args.integrated_dist_criterion,
                            max_dist_features=args.integrated_max_dist_features,
                            seed=seed,
                        )

                        metrics = _run_fs_core(
                            X_train_int,
                            y_train,
                            X_test_int,
                            y_test,
                            components=cfg.components,
                            fs_fraction=fs_fraction,
                            n_final_features=n_final,
                            seed=seed,
                            already_preprocessed=True,
                            fit_resampling_context=fit_resampling_context,
                        )

                        metrics.update(integ_meta)
                        metrics.update(
                            {
                                "resampling_context_fingerprint": str(
                                    full_resampling_context.fingerprint
                                ),
                                "outer_split_fingerprint": str(
                                    outer_split_plan.primary.fingerprint
                                ),
                                "outer_leakage_audit": (
                                    outer_split_plan.primary.audit.to_dict()
                                ),
                                "pipeline": "integrated",
                                "dataset_id": ds_id,
                                "dataset_name": spec.display_name,
                                "tier": spec.tier,
                                "domain": str(getattr(spec, "domain", "genomics") or "genomics"),
                                "platform": str(getattr(spec, "platform", "cDNA") or "cDNA"),
                                "seed": seed,
                                "config_name": cfg.name,
                                "n_samples_total": int(loaded.X.shape[0]),
                                "n_features_total": int(loaded.X.shape[1]),
                                "data_source": loaded.data_source,
                                "data_notes": loaded.notes,
                                "promotion_eligible": int(promotion_meta["promotion_eligible"]),
                                "promotion_blocker": str(promotion_meta["promotion_blocker"]),
                                "source_policy": str(promotion_meta["source_policy"]),
                            }
                        )
                        rows.append(metrics)
                    except Exception as exc:
                        failures.append(
                            {
                                "dataset_id": ds_id,
                                "seed": seed,
                                "config": cfg.name,
                                "error": str(exc),
                            }
                        )

        else:
            failures.append({"dataset_id": ds_id, "error": f"Unsupported pipeline: {spec.pipeline}"})

    if not rows:
        raise RuntimeError("Validation run produced no rows. Check failures metadata.")

    runs_df = pd.DataFrame(rows)
    return write_suite_report(
        run_output_dir,
        args=args,
        runs_df=runs_df,
        summaries=_summarize_runs(runs_df),
        failures=failures,
        selected_ids=selected_ids,
        catalog=CATALOG,
        base_components=base_components,
        noop_components=NOOP_COMPONENTS,
        pipeline_config_counts={k: len(v) for k, v in pipeline_configs.items()},
        repo_root=REPO_ROOT,
        build_code_provenance=build_code_provenance,
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_validation_suite(args)


if __name__ == "__main__":
    main()
