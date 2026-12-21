"""Fold planning and nested cross-validation audits for a benchmark task."""

from __future__ import annotations

import argparse
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.stats as sps

from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline
from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ensure_fit_resampling_context,
    resolve_assignment,
    resolve_cv,
)


def _mean_std_ci(values: Sequence[float], ci_level: float = 0.95) -> Tuple[float, float, float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if arr.size < 2:
        return mean, 0.0, mean, mean
    std = float(np.std(arr, ddof=1))
    se = std / float(np.sqrt(arr.size))
    if not np.isfinite(se) or se <= 0.0:
        return mean, std, mean, mean
    alpha = float(max(0.0, min(1.0, ci_level)))
    q = 0.5 * (1.0 + alpha)
    try:
        tcrit = float(sps.t.ppf(q, df=int(arr.size - 1)))
    except Exception:
        tcrit = 1.96
    half = float(tcrit * se)
    return mean, std, float(mean - half), float(mean + half)


def _pick_safe_nestedcv_splits(
    y: np.ndarray,
    requested_splits: int,
    min_train_per_class: int,
) -> Tuple[Optional[int], str]:
    y_arr = np.asarray(y)
    classes, counts = np.unique(y_arr, return_counts=True)
    if classes.size < 2:
        return None, "single_class"

    max_splits = int(counts.min()) if counts.size else 0
    if max_splits < 2:
        return None, "min_class_count<2"

    desired = int(max(2, requested_splits))
    desired = int(min(desired, max_splits))
    min_train_per_class = int(max(1, min_train_per_class))

    for n_splits in range(desired, 1, -1):
        ok = True
        for m in counts:
            m_int = int(m)
            if m_int < n_splits:
                ok = False
                break
            worst_test = int(math.ceil(m_int / n_splits))
            worst_train = int(m_int - worst_test)
            if worst_train < min_train_per_class:
                ok = False
                break
        if ok:
            return int(n_splits), ""

    return None, (
        f"no_safe_n_splits(requested={requested_splits}, "
        f"min_train_per_class={min_train_per_class}, "
        f"min_class_count={max_splits})"
    )


def _protocol_audit_note_nestedcv() -> str:
    return (
        "Protocol audit: repeated nested CV overlay on the strict-holdout training split. "
        "Strict holdout remains the primary benchmark row."
    )


def _run_nestedcv_audit(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    cfg: DFFSConfig,
    ds_id: str,
    seed: int,
    args: argparse.Namespace,
    resampling_context: Optional[FitResamplingContext] = None,
) -> Dict[str, Any]:
    # Returns a dict with nested-CV aggregate metrics + CI. Any failures are reported in the row.
    out: Dict[str, Any] = {
        "n_samples_total": int(np.asarray(X_pool).shape[0]),
        "n_features_total": int(np.asarray(X_pool).shape[1]) if np.asarray(X_pool).ndim == 2 else 0,
        "n_train": 0,
        "n_test": 0,
        "n_fs_subset": 0,
        "accuracy": float("nan"),
        "balanced_accuracy": float("nan"),
        "macro_f1": float("nan"),
        "hybrid_score": float("nan"),
        "roc_auc": float("nan"),
        "roc_curve_type": "nestedcv_not_available",
        "roc_auc_source": "nestedcv_not_available",
        "roc_curve_points": [],
        "roc_curves_by_method": {},
        "selected_features": 0,
        "model": "",
        "fs_time_sec": float("nan"),
        "dist_time_sec": float("nan"),
        "transform_time_sec": float("nan"),
        "n_dist_features_fitted": 0,
        "n_dist_features_transformed": 0,
        "n_dist_rejected": 0,
        "n_dist_skipped_unreliable": 0,
        "n_dist_skipped_block_cv": 0,
        "n_low_gof_downweighted": 0,
        "mean_dist_stability_weight": float("nan"),
        "cdf_block_gating_time_sec": float("nan"),
        "cdf_block_gating_budget_hit": 0,
        "cdf_block_gating_blocks_evaluated": 0,
        "cdf_block_gating_blocks_applied": 0,
        "nestedcv_skipped": 0,
        "nestedcv_skip_reason": "",
        "nestedcv_failures": 0,
        "nestedcv_failure_example": "",
        "nestedcv_outer_splits_requested": int(args.nestedcv_outer_splits),
        "nestedcv_outer_repeats": int(args.nestedcv_outer_repeats),
        "nestedcv_min_train_per_class": int(args.nestedcv_min_train_per_class),
        "nestedcv_seed_stride": int(args.nestedcv_seed_stride),
        "balanced_accuracy_ci_low": float("nan"),
        "balanced_accuracy_ci_high": float("nan"),
        "macro_f1_ci_low": float("nan"),
        "macro_f1_ci_high": float("nan"),
        "hybrid_score_ci_low": float("nan"),
        "hybrid_score_ci_high": float("nan"),
    }

    y_arr = np.asarray(y_pool)
    n_splits, reason = _pick_safe_nestedcv_splits(
        y_arr,
        requested_splits=int(args.nestedcv_outer_splits),
        min_train_per_class=int(args.nestedcv_min_train_per_class),
    )
    if n_splits is None:
        out["nestedcv_skipped"] = 1
        out["nestedcv_skip_reason"] = reason
        out["nestedcv_outer_splits_used"] = 0
        out["nestedcv_n_evals"] = 0
        return out

    out["nestedcv_outer_splits_used"] = int(n_splits)

    bal_scores: List[float] = []
    f1_scores: List[float] = []
    hybrid_scores: List[float] = []
    acc_scores: List[float] = []
    roc_auc_scores: List[float] = []
    n_train_sizes: List[int] = []
    n_test_sizes: List[int] = []
    n_fs_sizes: List[int] = []
    selected_features: List[int] = []
    fs_times: List[float] = []
    dist_times: List[float] = []
    transform_times: List[float] = []
    dist_fit_counts: List[int] = []
    dist_transform_counts: List[int] = []
    dist_reject_counts: List[int] = []
    dist_skip_unreliable_counts: List[int] = []
    dist_skip_block_counts: List[int] = []
    low_gof_downweighted_counts: List[int] = []
    mean_stability_weights: List[float] = []
    cdf_block_time_secs: List[float] = []
    cdf_block_budget_hits: List[int] = []
    cdf_block_blocks_evaluated: List[int] = []
    cdf_block_blocks_applied: List[int] = []
    model_names: List[str] = []

    pipeline = DistributionFeatureSelectionPipeline(cfg)
    X_pool_arr = X_pool if cfg.fs_correlation_mode == "grouped" else np.asarray(X_pool, dtype=float)
    pool_context = ensure_fit_resampling_context(
        resampling_context,
        n_rows=int(y_arr.size),
    )
    plan_fingerprints: List[str] = []
    split_fingerprints: List[str] = []

    eval_idx = 0
    for rep in range(int(max(1, args.nestedcv_outer_repeats))):
        cv_seed = int(seed + rep * int(args.nestedcv_seed_stride))
        try:
            rep_plan = resolve_cv(
                pool_context,
                y_arr,
                n_splits=int(n_splits),
                seed=cv_seed,
                purpose="nestedcv_outer",
                n_repeats=1,
                stratified=True,
                shuffle=True,
            )
            plan_fingerprints.append(str(rep_plan.fingerprint))
        except Exception as exc:
            out["nestedcv_failures"] += 1
            out["nestedcv_failure_example"] = str(exc)
            continue

        for fold_idx, resolved_fold in enumerate(rep_plan.splits):
            fold_seed = int(seed + rep * int(args.nestedcv_seed_stride) + 17 * fold_idx)
            eval_idx += 1
            try:
                fold_plan = resolve_assignment(
                    pool_context,
                    resolved_fold.assignment,
                    y=y_arr,
                    purpose="outer",
                )
                split_fingerprints.append(str(fold_plan.primary.fingerprint))
                tr_idx = np.asarray(fold_plan.primary.train_indices, dtype=int)
                te_idx = np.asarray(fold_plan.primary.test_indices, dtype=int)
                res = pipeline.run_pre_split(
                    X_train=pipeline._take_input_rows(X_pool_arr, tr_idx),
                    y_train=y_arr[tr_idx],
                    X_test=pipeline._take_input_rows(X_pool_arr, te_idx),
                    y_test=y_arr[te_idx],
                    dataset_name=f"{ds_id}__nestedcv",
                    seed=fold_seed,
                    split_indices_train=tr_idx,
                    split_indices_test=te_idx,
                    resampling_context=pool_context,
                    resolved_outer_split=fold_plan,
                )
            except Exception as exc:
                out["nestedcv_failures"] += 1
                if not out["nestedcv_failure_example"]:
                    out["nestedcv_failure_example"] = str(exc)
                continue

            bal_scores.append(float(res.balanced_accuracy))
            f1_scores.append(float(res.macro_f1))
            hybrid_scores.append(float(res.hybrid_score))
            acc_scores.append(float(res.accuracy))
            roc_auc_scores.append(float(res.roc_auc))
            n_train_sizes.append(int(res.n_train))
            n_test_sizes.append(int(res.n_test))
            n_fs_sizes.append(int(res.n_fs_subset))
            selected_features.append(int(res.selected_features_count))
            fs_times.append(float(res.fs_time_sec))
            dist_times.append(float(res.dist_time_sec))
            transform_times.append(float(res.transform_time_sec))
            dist_fit_counts.append(int(res.n_dist_features_fitted))
            dist_transform_counts.append(int(res.n_dist_features_transformed))
            dist_reject_counts.append(int(res.n_dist_rejected))
            dist_skip_unreliable_counts.append(int(res.n_dist_skipped_unreliable))
            dist_skip_block_counts.append(int(res.n_dist_skipped_block_cv))
            low_gof_downweighted_counts.append(int(res.n_low_gof_downweighted))
            mean_stability_weights.append(float(res.mean_dist_stability_weight))
            cdf_block_time_secs.append(float(res.cdf_block_gating_time_sec))
            cdf_block_budget_hits.append(int(bool(res.cdf_block_gating_budget_hit)))
            cdf_block_blocks_evaluated.append(int(res.cdf_block_gating_blocks_evaluated))
            cdf_block_blocks_applied.append(int(res.cdf_block_gating_blocks_applied))
            model_names.append(str(res.model_name))

    out["nestedcv_n_evals"] = int(len(bal_scores))
    out["nestedcv_resampling_context_fingerprint"] = str(
        pool_context.fingerprint
    )
    out["nestedcv_resampling_policy"] = pool_context.policy.to_record()
    out["nestedcv_resampling_plan_fingerprints"] = plan_fingerprints
    out["nestedcv_split_fingerprints"] = split_fingerprints
    if not bal_scores:
        out["nestedcv_skipped"] = 1
        out["nestedcv_skip_reason"] = out["nestedcv_skip_reason"] or "no_successful_folds"
        return out

    bal_mean, bal_std, bal_lo, bal_hi = _mean_std_ci(bal_scores, ci_level=float(args.nestedcv_ci_level))
    f1_mean, f1_std, f1_lo, f1_hi = _mean_std_ci(f1_scores, ci_level=float(args.nestedcv_ci_level))
    hyb_mean, hyb_std, hyb_lo, hyb_hi = _mean_std_ci(hybrid_scores, ci_level=float(args.nestedcv_ci_level))
    acc_mean, _, _, _ = _mean_std_ci(acc_scores, ci_level=float(args.nestedcv_ci_level))

    out.update(
        {
            "nestedcv_balanced_accuracy_std": float(bal_std),
            "nestedcv_macro_f1_std": float(f1_std),
            "nestedcv_hybrid_score_std": float(hyb_std),
            "balanced_accuracy": float(bal_mean),
            "macro_f1": float(f1_mean),
            "hybrid_score": float(hyb_mean),
            "accuracy": float(acc_mean),
            "roc_auc": float(np.nanmean(np.asarray(roc_auc_scores, dtype=float))) if roc_auc_scores else float("nan"),
            "roc_curve_type": "nestedcv_fold_mean_auc_only",
            "roc_auc_source": "nestedcv_fold_mean",
            "roc_curve_points": [],
            "roc_curves_by_method": {},
            "balanced_accuracy_ci_low": float(bal_lo),
            "balanced_accuracy_ci_high": float(bal_hi),
            "macro_f1_ci_low": float(f1_lo),
            "macro_f1_ci_high": float(f1_hi),
            "hybrid_score_ci_low": float(hyb_lo),
            "hybrid_score_ci_high": float(hyb_hi),
            "n_train": int(round(float(np.mean(n_train_sizes)))) if n_train_sizes else 0,
            "n_test": int(round(float(np.mean(n_test_sizes)))) if n_test_sizes else 0,
            "n_fs_subset": int(round(float(np.mean(n_fs_sizes)))) if n_fs_sizes else 0,
            "selected_features": int(round(float(np.mean(selected_features)))) if selected_features else 0,
            "fs_time_sec": float(np.mean(fs_times)) if fs_times else float("nan"),
            "dist_time_sec": float(np.mean(dist_times)) if dist_times else float("nan"),
            "transform_time_sec": float(np.mean(transform_times)) if transform_times else float("nan"),
            "n_dist_features_fitted": int(round(float(np.mean(dist_fit_counts)))) if dist_fit_counts else 0,
            "n_dist_features_transformed": int(round(float(np.mean(dist_transform_counts)))) if dist_transform_counts else 0,
            "n_dist_rejected": int(round(float(np.mean(dist_reject_counts)))) if dist_reject_counts else 0,
            "n_dist_skipped_unreliable": int(round(float(np.mean(dist_skip_unreliable_counts)))) if dist_skip_unreliable_counts else 0,
            "n_dist_skipped_block_cv": int(round(float(np.mean(dist_skip_block_counts)))) if dist_skip_block_counts else 0,
            "n_low_gof_downweighted": int(round(float(np.mean(low_gof_downweighted_counts)))) if low_gof_downweighted_counts else 0,
            "mean_dist_stability_weight": float(np.mean(mean_stability_weights)) if mean_stability_weights else float("nan"),
            "cdf_block_gating_time_sec": float(np.mean(cdf_block_time_secs)) if cdf_block_time_secs else float("nan"),
            "cdf_block_gating_budget_hit": int(bool(np.any(np.asarray(cdf_block_budget_hits, dtype=int) > 0))) if cdf_block_budget_hits else 0,
            "cdf_block_gating_blocks_evaluated": int(round(float(np.mean(cdf_block_blocks_evaluated)))) if cdf_block_blocks_evaluated else 0,
            "cdf_block_gating_blocks_applied": int(round(float(np.mean(cdf_block_blocks_applied)))) if cdf_block_blocks_applied else 0,
        }
    )

    if cdf_block_budget_hits:
        out["nestedcv_cdf_block_budget_hit_frac"] = float(np.mean(np.asarray(cdf_block_budget_hits, dtype=float)))

    # Report the most common selected model as a compact diagnostic.
    if model_names:
        values, counts = np.unique(np.asarray(model_names, dtype=str), return_counts=True)
        if values.size:
            best = int(np.argmax(counts))
            out["model"] = str(values[best])
            out["nestedcv_model_mode_frac"] = float(counts[best] / max(1, int(np.sum(counts))))

    return out
