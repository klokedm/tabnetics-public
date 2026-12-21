"""Fit the distribution maps on training rows and apply them to both partitions."""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.stats as sps
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import cross_val_score

from tabnetics.core.compat import make_logistic_regression

from ..resampling import FitResamplingContext, ResolvedSplitPlan
from .audit import DataAuditReport
from .fitting import DistributionFitSummary

logger = logging.getLogger("tabnetics.pipeline.pipeline")


class DistributionStage:
    """Fit the distribution maps on training rows and apply them to both partitions."""

    @staticmethod
    def _empty_distribution_stage_meta() -> Dict[str, Any]:
        return {
            "transform_time_sec": 0.0,
            "n_fitted": 0,
            "n_transformed": 0,
            "n_rejected": 0,
            "n_skipped_unreliable": 0,
            "n_skipped_block_cv": 0,
            "n_downweighted": 0,
            "mean_stability_weight": 1.0,
            "cdf_block_gating_time_sec": 0.0,
            "cdf_block_gating_budget_hit": 0.0,
            "cdf_block_gating_blocks_evaluated": 0,
            "cdf_block_gating_blocks_applied": 0,
        }

    def _df_stage_position(self) -> str:
        stage_position = str(getattr(self.config, "df_stage_position", "after_fs") or "after_fs").strip().lower()
        return "before_fs" if stage_position == "before_fs" else "after_fs"

    def _annotate_distribution_stage_meta(
        self,
        meta: Dict[str, Any],
        *,
        stage_position: str,
        source_space: str,
    ) -> Dict[str, Any]:
        out = dict(self._empty_distribution_stage_meta())
        out.update(dict(meta or {}))
        out["df_stage_position"] = str(stage_position)
        out["df_stage_source_space"] = str(source_space)
        plan = dict(self._last_distribution_plan or {})
        plan["df_stage_position"] = str(stage_position)
        plan["df_stage_source_space"] = str(source_space)
        self._last_distribution_plan = plan
        return out

    def _apply_post_selection_distribution_transform(
        self,
        *,
        X_train_selected: np.ndarray,
        X_test_selected: np.ndarray,
        selected_indices: Sequence[int],
        y_train: np.ndarray,
        seed: int,
        source_space: str,
        source_raw_train: Optional[np.ndarray] = None,
        source_raw_test: Optional[np.ndarray] = None,
        source_base_train: Optional[np.ndarray] = None,
        source_base_test: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[DistributionFitSummary], Dict[str, Any], float]:
        if self._df_stage_position() != "after_fs":
            meta = self._annotate_distribution_stage_meta(
                {},
                stage_position="before_fs",
                source_space="model_input",
            )
            return (
                np.asarray(X_train_selected, dtype=float),
                np.asarray(X_test_selected, dtype=float),
                [],
                meta,
                0.0,
            )

        selected_train = np.asarray(X_train_selected, dtype=float)
        selected_test = np.asarray(X_test_selected, dtype=float)
        effective_source_space = str(source_space or "selected_selector_input")
        raw_train = selected_train
        raw_test = selected_test
        base_train = selected_train
        base_test = selected_test

        if effective_source_space != "folded_selector_input":
            idx = np.asarray(list(selected_indices), dtype=int).ravel()
            raw_full_train = None if source_raw_train is None else np.asarray(source_raw_train, dtype=float)
            raw_full_test = None if source_raw_test is None else np.asarray(source_raw_test, dtype=float)
            base_full_train = None if source_base_train is None else np.asarray(source_base_train, dtype=float)
            base_full_test = None if source_base_test is None else np.asarray(source_base_test, dtype=float)
            can_slice = (
                raw_full_train is not None
                and raw_full_test is not None
                and base_full_train is not None
                and base_full_test is not None
                and idx.size > 0
                and raw_full_train.ndim == 2
                and raw_full_test.ndim == 2
                and base_full_train.ndim == 2
                and base_full_test.ndim == 2
                and int(np.min(idx)) >= 0
                and int(np.max(idx)) < raw_full_train.shape[1]
                and int(np.max(idx)) < raw_full_test.shape[1]
                and int(np.max(idx)) < base_full_train.shape[1]
                and int(np.max(idx)) < base_full_test.shape[1]
            )
            if can_slice and int(idx.size) == int(selected_train.shape[1]):
                raw_train = np.asarray(raw_full_train[:, idx], dtype=float)
                raw_test = np.asarray(raw_full_test[:, idx], dtype=float)
                base_train = np.asarray(base_full_train[:, idx], dtype=float)
                base_test = np.asarray(base_full_test[:, idx], dtype=float)
            else:
                effective_source_space = "selected_selector_input"

        dist_start = self._timer()
        X_train_out, X_test_out, summaries, meta = self._distribution_transform_block(
            np.asarray(raw_train, dtype=float),
            np.asarray(raw_test, dtype=float),
            np.asarray(base_train, dtype=float),
            np.asarray(base_test, dtype=float),
            np.asarray(y_train),
            int(seed),
            np.random.default_rng(int(seed)),
        )
        time_sec = float(self._timer() - dist_start)
        meta = self._annotate_distribution_stage_meta(
            meta,
            stage_position="after_fs",
            source_space=effective_source_space,
        )
        return X_train_out, X_test_out, summaries, meta, time_sec

    def _rank_transform_fallback_result(
        self,
        *,
        feat_idx: int,
        train_col: np.ndarray,
        test_col: np.ndarray,
        summary: DistributionFitSummary,
        apply_reason: str,
        fallback_reason: str,
        fit_method: str,
        fallback_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        original_family = None if summary.family is None else str(summary.family)
        original_params = None if summary.params is None else [float(v) for v in tuple(summary.params)]
        train_g, test_g = self._rank_gaussian_transform_train_test(train_col, test_col)
        train_sorted = np.sort(np.asarray(train_col, dtype=float).ravel())
        train_sorted = train_sorted[np.isfinite(train_sorted)]
        meta = {
            "fallback_mode": "rank_transform",
            "fallback_reason": str(fallback_reason),
            "selected_family_before_fallback": original_family,
            "selected_params_before_fallback": original_params,
            "train_sorted": [float(v) for v in train_sorted.tolist()],
        }
        meta.update(dict(fallback_meta or {}))

        summary.family = "multimodal_fallback_rank_transform"
        summary.params = None
        summary.rejected = False
        summary.rejection_reason = str(fallback_reason)
        summary.selected_family_support = "real"
        summary.fit_method = str(fit_method)

        mu = float(np.mean(train_g))
        sigma = float(np.std(train_g))
        if sigma < 1e-8:
            sigma = 1.0
        return {
            "feat_idx": int(feat_idx),
            "summary": summary,
            "rejected": False,
            "skipped_unreliable": False,
            "downweighted": False,
            "stability_weight": None,
            "stability_source": None,
            "weight": 1.0,
            "train_mean": float(mu),
            "train_std": float(sigma),
            "apply_reason": str(apply_reason),
            "fallback_meta": meta,
            "train_z": (np.asarray(train_g, dtype=float) - mu) / sigma,
            "test_z": (np.asarray(test_g, dtype=float) - mu) / sigma,
        }

    def _fit_transform_one_feature(
        self,
        feat_idx: int,
        X_train_imp: np.ndarray,
        X_test_imp: np.ndarray,
        seed: int,
    ) -> Dict[str, Any]:
        """Fit DF and compute CDF-Gaussian transform for a single feature.

        Thread-safe: no shared mutable state is modified.
        Returns a dict with all per-feature results for aggregation.
        """
        train_col = X_train_imp[:, feat_idx]
        test_col = X_test_imp[:, feat_idx]
        audit = self.dist_fitter.audit_data(train_col)

        fallback_payload = self._try_multimodal_fallback_transform(
            feat_idx=int(feat_idx),
            train_col=train_col,
            test_col=test_col,
            audit=audit,
            seed=int(seed),
            criterion=str(getattr(self.config, "dist_criterion", "simple") or "simple"),
        )

        if fallback_payload is not None:
            return {
                "feat_idx": int(feat_idx),
                "summary": fallback_payload["summary"],
                "rejected": False,
                "skipped_unreliable": False,
                "downweighted": False,
                "stability_weight": None,
                "stability_source": None,
                "weight": 1.0,
                "train_mean": float(fallback_payload["train_mean"]),
                "train_std": float(fallback_payload["train_std"]),
                "apply_reason": "multimodal_fallback",
                "fallback_meta": dict(fallback_payload.get("fallback_meta") or {}),
                "train_z": np.asarray(fallback_payload["train_z"], dtype=float),
                "test_z": np.asarray(fallback_payload["test_z"], dtype=float),
            }

        summary = self.dist_fitter.select_best_distribution(
            train_col,
            criterion=self.config.dist_criterion,
            feature_index=int(feat_idx),
            audit=audit,
        )

        result: Dict[str, Any] = {
            "feat_idx": int(feat_idx),
            "summary": summary,
            "rejected": False,
            "skipped_unreliable": False,
            "downweighted": False,
            "stability_weight": None,
            "stability_source": None,
            "weight": 1.0,
            "train_mean": None,
            "train_std": None,
            "apply_reason": "pending",
            "fallback_meta": {},
            "train_z": None,
            "test_z": None,
        }

        if summary.rejected or summary.family is None or summary.params is None:
            result["rejected"] = True
            result["apply_reason"] = "rejected_or_missing_family"
            return result


        if not self._should_apply_cdf_transform(summary):
            result["skipped_unreliable"] = True
            result["apply_reason"] = "cdf_reliability_gate"
            return result

        dist_obj = self.dist_fitter._base_distributions.get(summary.family)
        if dist_obj is None:
            result["rejected"] = True
            result["apply_reason"] = "missing_distribution_object"
            return result

        train_g = self._cdf_gaussian_transform(train_col, dist_obj, summary.params)
        test_g = self._cdf_gaussian_transform(test_col, dist_obj, summary.params)

        weight = 1.0
        gof_p = self._combined_gof_p(summary)
        if self.config.low_gof_downweighting and gof_p < self.config.low_gof_threshold:
            weight *= float(self.config.low_gof_weight)
            result["downweighted"] = True

        if self.config.use_distribution_stability_weight:
            stability = self._family_stability_bootstrap(
                train_col,
                expected_family=summary.family,
                n_bootstrap=self.config.stability_bootstrap,
                seed=seed + int(feat_idx),
            )
            result["stability_source"] = "bootstrap"
            w_stability = 0.5 + 0.5 * stability
            weight *= w_stability
            result["stability_weight"] = w_stability

        mu = float(np.mean(train_g))
        sigma = float(np.std(train_g))
        if sigma < 1e-8:
            sigma = 1.0
        train_z = (train_g - mu) / sigma * weight
        test_z = (test_g - mu) / sigma * weight
        result["train_z"] = train_z
        result["test_z"] = test_z
        result["weight"] = float(weight)
        result["train_mean"] = float(mu)
        result["train_std"] = float(sigma)
        result["apply_reason"] = "ok"
        return result

    def _distribution_transform_block(
        self,
        X_train_imp: np.ndarray,
        X_test_imp: np.ndarray,
        X_train_base: np.ndarray,
        X_test_base: np.ndarray,
        y_train: np.ndarray,
        seed: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, List[DistributionFitSummary], Dict[str, Any]]:
        X_train_out = X_train_base.copy()
        X_test_out = X_test_base.copy()

        if not self.config.apply_cdf_transform:
            self._last_distribution_plan = {
                "schema_version": "1.0",
                "apply_cdf_transform": False,
                "n_input_features": int(X_train_imp.shape[1]) if X_train_imp.ndim == 2 else 0,
                "dist_feature_indices": [],
                "feature_plans": [],
            }
            return X_train_out, X_test_out, [], {
                "transform_time_sec": 0.0,
                "n_fitted": 0,
                "n_transformed": 0,
                "n_rejected": 0,
                "n_skipped_unreliable": 0,
                "n_skipped_block_cv": 0,
                "n_downweighted": 0,
                "mean_stability_weight": 1.0,
                "cdf_block_gating_time_sec": 0.0,
                "cdf_block_gating_budget_hit": 0.0,
                "cdf_block_gating_blocks_evaluated": 0,
                "cdf_block_gating_blocks_applied": 0,
            }

        n_features = X_train_imp.shape[1]
        if n_features == 0:
            self._last_distribution_plan = {
                "schema_version": "1.0",
                "apply_cdf_transform": True,
                "n_input_features": 0,
                "dist_feature_indices": [],
                "feature_plans": [],
            }
            return X_train_out, X_test_out, [], {
                "transform_time_sec": 0.0,
                "n_fitted": 0,
                "n_transformed": 0,
                "n_rejected": 0,
                "n_skipped_unreliable": 0,
                "n_skipped_block_cv": 0,
                "n_downweighted": 0,
                "mean_stability_weight": 1.0,
                "cdf_block_gating_time_sec": 0.0,
                "cdf_block_gating_budget_hit": 0.0,
                "cdf_block_gating_blocks_evaluated": 0,
                "cdf_block_gating_blocks_applied": 0,
            }

        max_dist = n_features if self.config.max_dist_features is None else int(max(1, self.config.max_dist_features))
        max_dist = int(min(max_dist, n_features))

        variances = np.nanvar(X_train_imp, axis=0)
        dist_feature_indices = np.argsort(variances)[::-1][:max_dist]

        transform_start = self._timer()
        summaries: List[DistributionFitSummary] = []
        summary_map: Dict[int, DistributionFitSummary] = {}
        n_rejected = 0
        n_transformed = 0
        n_skipped_unreliable = 0
        n_skipped_block_cv = 0
        n_downweighted = 0
        stability_weights: List[float] = []
        transformed_payloads: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        feature_plans: Dict[int, Dict[str, Any]] = {}

        # Determine effective parallelism for DF feature loop.
        _df_n_jobs = int(getattr(self.config, "n_jobs", 1) or 1)
        if _df_n_jobs == -1:
            import os as _os
            _df_n_jobs = _os.cpu_count() or 1

        fit_results: List[Dict[str, Any]]
        if _df_n_jobs > 1 and len(dist_feature_indices) > 1:
            # Parallel per-feature DF fitting (DF-1).
            try:
                from tabnetics.core.compat import Parallel, delayed
            except Exception:
                from tabnetics.core.compat import Parallel, delayed  # type: ignore
            fit_results = Parallel(n_jobs=_df_n_jobs, prefer="threads")(
                delayed(self._fit_transform_one_feature)(
                    int(feat_idx), X_train_imp, X_test_imp, seed,
                )
                for feat_idx in dist_feature_indices
            )
        else:
            fit_results = [
                self._fit_transform_one_feature(int(feat_idx), X_train_imp, X_test_imp, seed)
                for feat_idx in dist_feature_indices
            ]

        for r in fit_results:
            summaries.append(r["summary"])
            summary_map[int(r["feat_idx"])] = r["summary"]
            feat_idx = int(r["feat_idx"])
            summary = r["summary"]
            feature_plans[feat_idx] = {
                "feature_index": int(feat_idx),
                "family": None if summary.family is None else str(summary.family),
                "params": (
                    None
                    if summary.params is None
                    else [float(v) for v in tuple(summary.params)]
                ),
                "rejected": bool(r.get("rejected", False)),
                "skipped_unreliable": bool(r.get("skipped_unreliable", False)),
                "downweighted": bool(r.get("downweighted", False)),
                "stability_weight": (
                    None
                    if r.get("stability_weight", None) is None
                    else float(r.get("stability_weight"))
                ),
                "stability_source": (
                    None
                    if r.get("stability_source", None) is None
                    else str(r.get("stability_source"))
                ),
                "weight": float(r.get("weight", 1.0) or 1.0),
                "train_mean": (
                    None
                    if r.get("train_mean", None) is None
                    else float(r.get("train_mean"))
                ),
                "train_std": (
                    None
                    if r.get("train_std", None) is None
                    else float(r.get("train_std"))
                ),
                "apply_reason": str(r.get("apply_reason", "")),
                "fallback_meta": dict(r.get("fallback_meta") or {}),
                "applied": False,
            }
            if r["rejected"]:
                n_rejected += 1
            elif r["skipped_unreliable"]:
                n_skipped_unreliable += 1
            else:
                if r["downweighted"]:
                    n_downweighted += 1
                if r["stability_weight"] is not None:
                    stability_weights.append(r["stability_weight"])
                if r["train_z"] is not None and r["test_z"] is not None:
                    transformed_payloads[int(r["feat_idx"])] = (r["train_z"], r["test_z"])

        apply_features: Set[int] = set(transformed_payloads.keys())
        block_stats: Dict[str, float] = {
            "n_blocks_evaluated": 0,
            "n_blocks_applied": 0,
            "n_features_skipped_cv": 0,
            "time_sec": 0.0,
            "budget_hit": 0.0,
        }
        if self.config.cdf_block_gating_cv and transformed_payloads:
            apply_features, block_stats = self._apply_cdf_block_gating_cv(
                X_train_base=X_train_base,
                y_train=y_train,
                transformed_payloads=transformed_payloads,
                summary_map=summary_map,
                seed=seed,
            )
            n_skipped_block_cv = int(block_stats["n_features_skipped_cv"])

        for feat_idx in sorted(apply_features):
            train_z, test_z = transformed_payloads[feat_idx]
            X_train_out[:, feat_idx] = train_z
            X_test_out[:, feat_idx] = test_z
            n_transformed += 1
            if feat_idx in feature_plans:
                feature_plans[int(feat_idx)]["applied"] = True
        for feat_idx, plan in feature_plans.items():
            if bool(plan.get("applied", False)):
                continue
            if bool(plan.get("rejected", False)) or bool(plan.get("skipped_unreliable", False)):
                continue
            reason = str(plan.get("apply_reason", "") or "")
            if reason == "ok":
                plan["apply_reason"] = "cdf_block_gating_cv"

        transform_time_sec = self._timer() - transform_start
        mean_stability_weight = float(np.mean(stability_weights)) if stability_weights else 1.0

        meta = {
            "transform_time_sec": float(transform_time_sec),
            "n_fitted": int(len(summaries)),
            "n_transformed": int(n_transformed),
            "n_rejected": int(n_rejected),
            "n_skipped_unreliable": int(n_skipped_unreliable),
            "n_skipped_block_cv": int(n_skipped_block_cv),
            "n_downweighted": int(n_downweighted),
            "mean_stability_weight": float(mean_stability_weight),
            "cdf_block_gating_time_sec": float(block_stats["time_sec"]),
            "cdf_block_gating_budget_hit": float(block_stats["budget_hit"]),
            "cdf_block_gating_blocks_evaluated": int(block_stats["n_blocks_evaluated"]),
            "cdf_block_gating_blocks_applied": int(block_stats["n_blocks_applied"]),
        }
        self._last_distribution_plan = {
            "schema_version": "1.0",
            "apply_cdf_transform": True,
            "n_input_features": int(n_features),
            "dist_feature_indices": [int(i) for i in np.asarray(dist_feature_indices, dtype=int).ravel().tolist()],
            "feature_plans": [
                dict(feature_plans[idx]) for idx in sorted(feature_plans.keys())
            ],
        }
        return X_train_out, X_test_out, summaries, meta

    @staticmethod
    def _combined_gof_p(summary: DistributionFitSummary) -> float:
        pvals: List[float] = []
        if np.isfinite(summary.cvm_p):
            pvals.append(float(summary.cvm_p))
        if np.isfinite(summary.ks_p):
            pvals.append(float(summary.ks_p))
        if not pvals:
            return 0.0
        return float(min(pvals))

    def _build_cdf_profile_blocks(
        self,
        feature_indices: Sequence[int],
        summary_map: Dict[int, DistributionFitSummary],
    ) -> List[List[int]]:
        features = [int(i) for i in feature_indices]
        if not features:
            return []

        # Sort by a compact GOF/profile key to group similar reliability behavior.
        def _profile_key(feat_idx: int) -> Tuple[float, float, float, int]:
            summary = summary_map.get(feat_idx)
            if summary is None:
                return (0.0, 0.0, 1.0, 0)
            return (
                float(self._combined_gof_p(summary)),
                -float(len(summary.confidence_set)),
                -float(summary.audit.outlier_fraction),
                int(bool(summary.audit.has_heaping)),
            )

        ordered = sorted(features, key=_profile_key, reverse=True)
        min_block_size = int(max(1, self.config.cdf_block_gating_min_block_size))
        n_blocks = int(max(1, self.config.cdf_block_gating_n_blocks))

        if len(ordered) < min_block_size:
            return [ordered]

        n_blocks = int(min(n_blocks, max(1, len(ordered) // min_block_size)))
        if n_blocks <= 1:
            return [ordered]

        blocks_raw = np.array_split(np.asarray(ordered, dtype=int), n_blocks)
        blocks = [list(map(int, b.tolist())) for b in blocks_raw if b.size > 0]
        return blocks if blocks else [ordered]

    def _block_cv_score(
        self,
        X_block: np.ndarray,
        y_train: np.ndarray,
        seed: int,
        cv_plan: Optional[ResolvedSplitPlan] = None,
    ) -> float:
        y_arr = np.asarray(y_train)
        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) < 2 or counts.min() < 2:
            return float("nan")

        n_splits = int(max(2, min(int(self.config.cdf_block_gating_cv_splits), int(counts.min()))))
        cv: Any
        if cv_plan is None:
            cv = self._stratified_folds(
                n_splits=n_splits,
                shuffle=True,
                random_state=seed,
            )
        else:
            cv = [
                (
                    np.asarray(train, dtype=int),
                    np.asarray(test, dtype=int),
                )
                for train, test in cv_plan.index_pairs()
            ]
        model = make_logistic_regression(
            random_state=seed,
            max_iter=2000,
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
        )
        try:
            scores = cross_val_score(model, X_block, y_arr, cv=cv, scoring="balanced_accuracy")
            return float(np.mean(scores))
        except Exception:
            return float("nan")

    def _apply_cdf_block_gating_cv(
        self,
        X_train_base: np.ndarray,
        y_train: np.ndarray,
        transformed_payloads: Dict[int, Tuple[np.ndarray, np.ndarray]],
        summary_map: Dict[int, DistributionFitSummary],
        seed: int,
    ) -> Tuple[Set[int], Dict[str, float]]:
        feature_indices = sorted(int(i) for i in transformed_payloads.keys())
        if not feature_indices:
            return set(), {
                "n_blocks_evaluated": 0,
                "n_blocks_applied": 0,
                "n_features_skipped_cv": 0,
                "time_sec": 0.0,
                "budget_hit": 0.0,
            }

        blocks = self._build_cdf_profile_blocks(feature_indices, summary_map)
        if not blocks:
            return set(feature_indices), {
                "n_blocks_evaluated": 0,
                "n_blocks_applied": 0,
                "n_features_skipped_cv": 0,
                "time_sec": 0.0,
                "budget_hit": 0.0,
            }

        max_blocks = int(max(1, self.config.cdf_block_gating_max_blocks))
        budget_sec = float(max(0.0, self.config.cdf_block_gating_time_budget_sec))
        min_gain = float(self.config.cdf_block_gating_min_improvement)

        start = self._timer()
        selected: Set[int] = set()
        n_blocks_evaluated = 0
        n_blocks_applied = 0
        n_features_skipped = 0
        budget_hit = False
        structured_cv_plan: Optional[ResolvedSplitPlan] = None
        fit_context = getattr(self, "_active_fit_resampling_context", None)
        if (
            isinstance(fit_context, FitResamplingContext)
            and fit_context.policy.kind != "iid"
        ):
            classes, counts = np.unique(np.asarray(y_train).ravel(), return_counts=True)
            if len(classes) >= 2 and int(np.min(counts)) >= 2:
                n_splits = int(
                    max(
                        2,
                        min(
                            int(self.config.cdf_block_gating_cv_splits),
                            int(np.min(counts)),
                        ),
                    )
                )
                structured_cv_plan = self._resolve_inner_split_plan(
                    fit_context,
                    np.asarray(y_train).ravel(),
                    purpose="cdf_block_gating_cv",
                    n_splits=n_splits,
                    n_repeats=1,
                    seed=int(seed),
                    stratified=True,
                    shuffle=True,
                )

        for block_idx, block_feats in enumerate(blocks):
            if n_blocks_evaluated >= max_blocks:
                selected.update(block_feats)
                continue

            if (self._timer() - start) >= budget_sec:
                budget_hit = True
                selected.update(block_feats)
                continue

            X_base_block = X_train_base[:, block_feats]
            X_cdf_block = np.column_stack([transformed_payloads[int(i)][0] for i in block_feats])

            cv_kwargs = (
                {}
                if structured_cv_plan is None
                else {"cv_plan": structured_cv_plan}
            )
            base_score = self._block_cv_score(
                X_base_block,
                y_train,
                seed=seed + block_idx * 17 + 1,
                **cv_kwargs,
            )
            cdf_score = self._block_cv_score(
                X_cdf_block,
                y_train,
                seed=seed + block_idx * 17 + 2,
                **cv_kwargs,
            )
            n_blocks_evaluated += 1

            # Fall back to per-feature gating whenever CV scoring is not reliable.
            if not (np.isfinite(base_score) and np.isfinite(cdf_score)):
                selected.update(block_feats)
                continue

            if cdf_score >= base_score + min_gain:
                selected.update(block_feats)
                n_blocks_applied += 1
            else:
                n_features_skipped += len(block_feats)

        stats = {
            "n_blocks_evaluated": int(n_blocks_evaluated),
            "n_blocks_applied": int(n_blocks_applied),
            "n_features_skipped_cv": int(n_features_skipped),
            "time_sec": float(self._timer() - start),
            "budget_hit": float(budget_hit),
        }
        return selected, stats

    def _should_apply_cdf_transform(self, summary: DistributionFitSummary) -> bool:
        if not self.config.cdf_reliability_gate:
            return True
        if self.config.cdf_skip_heaped_features and summary.audit.has_heaping:
            return False

        gof_p = self._combined_gof_p(summary)
        if gof_p < float(self.config.cdf_min_gof_p):
            return False

        cset_size = len(summary.confidence_set)
        if cset_size == 0:
            return False
        if cset_size > int(max(1, self.config.cdf_max_confidence_set)):
            return False
        return True

    def _rank_gaussian_transform_train_test(self, train_col: np.ndarray, test_col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Rank-based inverse-normal transform using the train empirical CDF.

        This is a cheap fallback for small-n / low-unique features where
        parametric DF can be unstable or expensive.
        """
        train = np.asarray(train_col, dtype=float).ravel()
        test = np.asarray(test_col, dtype=float).ravel()
        n = int(train.size)
        if n <= 1:
            return np.zeros_like(train), np.zeros_like(test)

        ranks = sps.rankdata(train, method="average")
        eps = float(max(1e-8, 0.5 / float(n)))

        q_train = (np.asarray(ranks, dtype=float) - 0.5) / float(n)
        q_train = np.clip(q_train, eps, 1.0 - eps)
        train_g = sps.norm.ppf(q_train)

        train_sorted = np.sort(train)
        left = np.searchsorted(train_sorted, test, side="left")
        right = np.searchsorted(train_sorted, test, side="right")
        mid = (np.asarray(left, dtype=float) + np.asarray(right, dtype=float)) / 2.0
        q_test = mid / float(n)
        q_test = np.clip(q_test, eps, 1.0 - eps)
        test_g = sps.norm.ppf(q_test)

        train_g = np.nan_to_num(np.asarray(train_g, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        test_g = np.nan_to_num(np.asarray(test_g, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        return train_g, test_g

    @staticmethod
    def _mixture_cdf_1d(values: np.ndarray, *, means: np.ndarray, stds: np.ndarray, weights: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=float).ravel()
        cdf = np.zeros(x.shape[0], dtype=float)
        for idx in range(int(means.size)):
            mu = float(means[idx])
            sig = float(max(1e-9, stds[idx]))
            w = float(weights[idx])
            cdf += w * np.asarray(sps.norm.cdf(x, loc=mu, scale=sig), dtype=float)
        cdf = np.clip(np.nan_to_num(cdf, nan=0.5, posinf=1.0, neginf=0.0), 1e-8, 1.0 - 1e-8)
        return cdf

    def _gmm_gaussian_transform_train_test(
        self,
        train_col: np.ndarray,
        test_col: np.ndarray,
        *,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        train = np.asarray(train_col, dtype=float).ravel()
        test = np.asarray(test_col, dtype=float).ravel()
        x_train = train.reshape(-1, 1)
        best_model: Optional[GaussianMixture] = None
        best_bic = float("inf")
        bic_by_k: Dict[str, float] = {}
        fit_candidates: Dict[str, Dict[str, Any]] = {}
        for n_components in (2, 3):
            if int(train.size) <= int(n_components):
                continue
            model = GaussianMixture(
                n_components=int(n_components),
                covariance_type="full",
                random_state=int(seed) + int(n_components) * 97,
                reg_covar=1e-6,
                max_iter=300,
            )
            model.fit(x_train)
            bic = float(model.bic(x_train))
            aic = float(model.aic(x_train))
            bic_by_k[str(int(n_components))] = bic
            fit_candidates[str(int(n_components))] = {
                "bic": float(bic),
                "aic": float(aic),
                "converged": bool(getattr(model, "converged_", False)),
                "n_iter": int(getattr(model, "n_iter_", 0) or 0),
                "lower_bound": float(getattr(model, "lower_bound_", float("nan"))),
            }
            if np.isfinite(bic) and bic < best_bic:
                best_bic = bic
                best_model = model
        if best_model is None:
            raise RuntimeError("No valid GMM fit for multimodal fallback")

        means = np.asarray(best_model.means_, dtype=float).ravel()
        cov = np.asarray(best_model.covariances_, dtype=float)
        if cov.ndim == 3:
            vars_ = cov[:, 0, 0]
        elif cov.ndim == 2:
            vars_ = cov[:, 0]
        else:
            vars_ = cov.ravel()
        stds = np.sqrt(np.maximum(1e-12, np.asarray(vars_, dtype=float)))
        weights = np.asarray(best_model.weights_, dtype=float).ravel()
        total_w = float(np.sum(weights))
        if not np.isfinite(total_w) or total_w <= 0.0:
            weights = np.full(means.size, 1.0 / float(max(1, means.size)), dtype=float)
        else:
            weights = weights / total_w

        order = np.argsort(means)
        means = means[order]
        stds = stds[order]
        weights = weights[order]

        selected_aic = float(best_model.aic(x_train))
        selected_bic = float(best_model.bic(x_train))
        train_loglik_mean = float(best_model.score(x_train))
        train_loglik_total = float(train_loglik_mean * float(train.size))
        min_pairwise_separation_z = None
        if int(means.size) >= 2:
            min_sep = float("inf")
            for i in range(int(means.size)):
                for j in range(i + 1, int(means.size)):
                    denom = math.sqrt(float(stds[i] ** 2 + stds[j] ** 2))
                    sep = float(abs(means[i] - means[j]) / max(1e-9, denom))
                    if np.isfinite(sep):
                        min_sep = min(min_sep, sep)
            if np.isfinite(min_sep):
                min_pairwise_separation_z = float(min_sep)
        entropy = -float(np.sum(weights * np.log(np.maximum(1e-12, weights))))
        effective_components = float(np.exp(entropy))

        train_cdf = self._mixture_cdf_1d(train, means=means, stds=stds, weights=weights)
        test_cdf = self._mixture_cdf_1d(test, means=means, stds=stds, weights=weights)
        train_g = sps.norm.ppf(train_cdf)
        test_g = sps.norm.ppf(test_cdf)
        train_g = np.nan_to_num(np.asarray(train_g, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        test_g = np.nan_to_num(np.asarray(test_g, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)

        meta = {
            "fallback_mode": "gmm",
            "selected_components": int(means.size),
            "bic_by_components": dict(bic_by_k),
            "components": [
                {
                    "weight": float(weights[idx]),
                    "mean": float(means[idx]),
                    "std": float(stds[idx]),
                }
                for idx in range(int(means.size))
            ],
            "fit_diagnostics": {
                "criterion": "bic",
                "selected_components": int(means.size),
                "selected_bic": float(selected_bic),
                "selected_aic": float(selected_aic),
                "train_loglik_mean": float(train_loglik_mean),
                "train_loglik_total": float(train_loglik_total),
                "converged": bool(getattr(best_model, "converged_", False)),
                "n_iter": int(getattr(best_model, "n_iter_", 0) or 0),
                "lower_bound": float(getattr(best_model, "lower_bound_", float("nan"))),
                "min_component_weight": float(np.min(weights)),
                "max_component_weight": float(np.max(weights)),
                "effective_components": float(effective_components),
                "min_pairwise_separation_z": (
                    None if min_pairwise_separation_z is None else float(min_pairwise_separation_z)
                ),
                "candidate_metrics": dict(fit_candidates),
            },
        }
        return train_g, test_g, meta

    def _try_multimodal_fallback_transform(
        self,
        *,
        feat_idx: int,
        train_col: np.ndarray,
        test_col: np.ndarray,
        audit: DataAuditReport,
        seed: int,
        criterion: str,
    ) -> Optional[Dict[str, Any]]:
        if not bool(getattr(self.config.dist_config, "compute_dip", False)):
            return None
        if not bool(getattr(audit, "is_multimodal", False)):
            return None

        mode = str(getattr(self.config, "multimodal_fallback", "none") or "none").strip().lower()
        if mode in {"rank", "rank_gaussian", "quantile"}:
            mode = "rank_transform"
        if mode not in {"gmm", "rank_transform"}:
            return None

        crit = str(criterion or "simple").strip().lower()
        mnpo_routed = bool(crit == "mnpo_oracle")
        candidates_post = int(len(self.dist_fitter.generate_candidates(audit)))
        summary = self.dist_fitter._distribution_summary(
            feature_index=int(feat_idx),
            family=f"multimodal_fallback_{mode}",
            params=None,
            cvm_p=float("nan"),
            ks_p=float("nan"),
            simple_score=float("nan"),
            confidence_set=tuple(),
            rejected=False,
            audit=audit,
            rejection_reason="multimodal_fallback",
            selected_family_support="real",
            candidates_pre_filter=int(len(self.dist_fitter._base_distributions)),
            candidates_post_filter=candidates_post,
            fit_method=("multimodal_gmm_bic" if mode == "gmm" else "multimodal_rank_transform"),
            mnpo_weight=(1.0 if mnpo_routed else None),
        )

        fallback_meta: Dict[str, Any] = {
            "fallback_mode": str(mode),
            "is_multimodal": bool(audit.is_multimodal),
            "mode_count": None if audit.mode_count is None else int(audit.mode_count),
        }
        try:
            if mode == "gmm":
                train_g, test_g, gmm_meta = self._gmm_gaussian_transform_train_test(
                    train_col,
                    test_col,
                    seed=int(seed) + int(feat_idx) * 4099,
                )
                fallback_meta.update(gmm_meta)
                fit_diag = dict(fallback_meta.get("fit_diagnostics") or {})
                bic_val = fit_diag.get("selected_bic")
                aic_val = fit_diag.get("selected_aic")
                loglik_total_val = fit_diag.get("train_loglik_total")
                if bic_val is not None and np.isfinite(float(bic_val)):
                    summary.bic = float(bic_val)
                if aic_val is not None and np.isfinite(float(aic_val)):
                    summary.aic = float(aic_val)
                if loglik_total_val is not None and np.isfinite(float(loglik_total_val)):
                    summary.loglik = float(loglik_total_val)
            else:
                train_g, test_g = self._rank_gaussian_transform_train_test(train_col, test_col)
        except Exception as exc:
            logger.warning(
                "Multimodal GMM fallback failed for feature %d (%s); using rank transform fallback.",
                int(feat_idx),
                exc,
            )
            train_g, test_g = self._rank_gaussian_transform_train_test(train_col, test_col)
            fallback_meta["fallback_mode"] = "rank_transform"
            fallback_meta["fallback_reason"] = "gmm_failure"
            summary.family = "multimodal_fallback_rank_transform"
            summary.fit_method = "multimodal_rank_transform"

        if str(fallback_meta.get("fallback_mode", "") or "") == "rank_transform":
            train_sorted = np.sort(np.asarray(train_col, dtype=float).ravel())
            train_sorted = train_sorted[np.isfinite(train_sorted)]
            fallback_meta["train_sorted"] = [float(v) for v in train_sorted.tolist()]

        mu = float(np.mean(train_g))
        sigma = float(np.std(train_g))
        if sigma < 1e-8:
            sigma = 1.0
        train_z = (train_g - mu) / sigma
        test_z = (test_g - mu) / sigma
        fallback_meta["mnpo_context"] = {
            "criterion": str(crit),
            "included_in_mnpo": bool(mnpo_routed),
            "assigned_weight": (None if summary.mnpo_weight is None else float(summary.mnpo_weight)),
            "routing_reason": "multimodal_fallback_bypasses_unimodal_family_competition",
        }
        return {
            "summary": summary,
            "train_z": np.asarray(train_z, dtype=float),
            "test_z": np.asarray(test_z, dtype=float),
            "train_mean": float(mu),
            "train_std": float(sigma),
            "fallback_meta": fallback_meta,
        }

    def audit_distribution_summaries(self, summaries: Sequence[DistributionFitSummary]) -> Dict[str, Any]:
        """Summarize DF rejection and CDF reliability-gate behavior for a fitted feature batch.

        This is intended for empirical debugging of datasets with high DF rejection/skip rates
        (e.g., `lung_gordon`) without changing any production defaults.
        """
        rows = list(summaries or [])
        support_counts: Counter[str] = Counter()
        family_counts_all: Counter[str] = Counter()
        family_counts_non_rejected: Counter[str] = Counter()
        rejection_reasons: Counter[str] = Counter()
        cdf_skip_reasons: Counter[str] = Counter()

        n_heaped = 0
        n_non_rejected = 0
        n_cdf_should_apply = 0
        n_support_conflict_selected = 0
        n_true_gof_failure = 0
        n_multimodal_fallback = 0

        for summary in rows:
            support_counts[str(summary.audit.support.inferred_support)] += 1
            if bool(summary.audit.has_heaping):
                n_heaped += 1

            if summary.family is not None:
                family_counts_all[str(summary.family)] += 1

            conflict_selected = bool(
                str(summary.audit.support.inferred_support) == "real"
                and str(summary.selected_family_support or "") == "positive"
                and float(getattr(summary.audit, "frac_negative", 0.0) or 0.0) >= 0.05
            )
            if conflict_selected:
                n_support_conflict_selected += 1

            reason_raw = summary.rejection_reason
            reason = None if reason_raw is None else str(reason_raw)
            is_multimodal_fallback = bool(reason == "multimodal_fallback")
            if is_multimodal_fallback:
                n_multimodal_fallback += 1

            rejected = bool(
                (not is_multimodal_fallback)
                and (summary.rejected or summary.family is None or summary.params is None)
            )
            if rejected:
                if reason is None:
                    if summary.family is None or summary.params is None:
                        if int(summary.audit.n_clean) < 10:
                            reason = "insufficient_clean"
                        elif bool(summary.audit.support.is_near_constant):
                            reason = "near_constant"
                        else:
                            reason = "fit_failed"
                    else:
                        reason = "gof_reject"
                if reason == "gof_reject":
                    n_true_gof_failure += 1
                rejection_reasons[str(reason)] += 1
                continue

            n_non_rejected += 1
            if summary.family is not None:
                family_counts_non_rejected[str(summary.family)] += 1

            if is_multimodal_fallback:
                n_cdf_should_apply += 1
                continue

            skip_reason: Optional[str] = None
            if self.config.cdf_reliability_gate:
                if self.config.cdf_skip_heaped_features and summary.audit.has_heaping:
                    skip_reason = "heaping"
                else:
                    gof_p = self._combined_gof_p(summary)
                    if gof_p < float(self.config.cdf_min_gof_p):
                        skip_reason = "low_gof"
                    else:
                        cset_size = len(summary.confidence_set)
                        if cset_size == 0:
                            skip_reason = "confidence_empty"
                        elif cset_size > int(max(1, self.config.cdf_max_confidence_set)):
                            skip_reason = "confidence_too_large"

            if skip_reason is None:
                n_cdf_should_apply += 1
            else:
                cdf_skip_reasons[skip_reason] += 1

        out_rejection_reasons = dict(rejection_reasons)
        if n_multimodal_fallback > 0:
            out_rejection_reasons["multimodal_fallback"] = int(n_multimodal_fallback)

        return {
            "n_total": int(len(rows)),
            "n_rejected": int(sum(rejection_reasons.values())),
            "rejection_reasons": out_rejection_reasons,
            "support_counts": dict(support_counts),
            "n_heaped": int(n_heaped),
            "family_counts_all": dict(family_counts_all),
            "family_counts_non_rejected": dict(family_counts_non_rejected),
            "n_non_rejected": int(n_non_rejected),
            "cdf_gate_enabled": bool(self.config.cdf_reliability_gate),
            "cdf_skip_heaped_features": bool(self.config.cdf_skip_heaped_features),
            "cdf_min_gof_p": float(self.config.cdf_min_gof_p),
            "cdf_max_confidence_set": int(self.config.cdf_max_confidence_set),
            "n_cdf_should_apply": int(n_cdf_should_apply),
            "n_cdf_skipped": int(sum(cdf_skip_reasons.values())),
            "cdf_skip_reasons": dict(cdf_skip_reasons),
            "support_conflict_selected": int(n_support_conflict_selected),
            "true_gof_failure": int(n_true_gof_failure),
            "multimodal_fallback": int(n_multimodal_fallback),
        }

    def _cdf_gaussian_transform(
        self,
        data: np.ndarray,
        dist_obj: sps.rv_continuous,
        params: Sequence[float],
    ) -> np.ndarray:
        arr = np.asarray(data, dtype=float)
        cdf_vals = dist_obj.cdf(arr, *params)
        cdf_vals = np.clip(cdf_vals, 1e-8, 1 - 1e-8)
        return sps.norm.ppf(cdf_vals)

    def _family_stability_bootstrap(
        self,
        train_col: np.ndarray,
        expected_family: str,
        n_bootstrap: int,
        seed: int,
    ) -> float:
        clean = np.asarray(train_col, dtype=float)
        clean = clean[np.isfinite(clean)]
        if clean.size < 20:
            return 1.0

        rng = np.random.default_rng(seed)
        n_bootstrap = int(max(2, n_bootstrap))

        # Pre-generate all bootstrap samples for reproducibility.
        samples = []
        for _ in range(n_bootstrap):
            idx = rng.choice(np.arange(clean.size), size=clean.size, replace=True)
            samples.append(clean[idx])

        _n_jobs = int(getattr(self.config, "n_jobs", 1) or 1)
        if _n_jobs == -1:
            import os as _os
            _n_jobs = _os.cpu_count() or 1

        def _check_one(sample):
            summary = self.dist_fitter.select_best_distribution(
                sample, criterion=self.config.dist_criterion
            )
            return 1 if summary.family == expected_family else 0

        if _n_jobs > 1 and n_bootstrap > 2:
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(_n_jobs, n_bootstrap)) as executor:
                hits = sum(executor.map(_check_one, samples))
        else:
            hits = sum(_check_one(s) for s in samples)

        return float(hits / n_bootstrap)
