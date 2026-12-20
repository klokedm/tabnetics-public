"""Compute training-only filters, feature ratios and folding transforms."""

from __future__ import annotations

import logging
import warnings
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.kernel_approximation import PolynomialCountSketch, RBFSampler
from sklearn.svm import LinearSVC

from tabnetics.datasets.tier_classifier import (
    adaptive_prefilter_top_k as _adaptive_prefilter_top_k,
)

from ..grouped_identity import validate_grouped_input

logger = logging.getLogger("tabnetics.pipeline.pipeline")


class RepresentationStage:
    """Compute training-only filters, feature ratios and folding transforms."""

    def _ratio_feature_generation(
        self,
        X_train_imp: np.ndarray,
        y_train: np.ndarray,
        X_test_imp: np.ndarray,
        seed: int,
        face_projection_applied: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Optional pre-DF log-ratio feature construction stage (RP-1).

        Generates up to `max_ratio_features` log-ratio features from a small
        screened pool of columns, then appends them to the design matrix.
        """
        method = str(getattr(self.config, "ratio_selection_method", "ktsp") or "ktsp").strip().lower()
        if method not in {"ktsp", "correlation"}:
            method = "ktsp"

        meta: Dict[str, Any] = {
            "enable_ratio_features": bool(getattr(self.config, "enable_ratio_features", False)),
            "ratio_features_applied": False,
            "ratio_features_reason": "disabled",
            "ratio_selection_method": str(method),
            "ratio_pool_size": int(max(0, getattr(self.config, "ratio_pool_size", 0) or 0)),
            "ratio_pool_size_effective": 0,
            "ratio_max_pairs": int(max(0, getattr(self.config, "ratio_max_pairs", 0) or 0)),
            "max_ratio_features": int(max(0, getattr(self.config, "max_ratio_features", 0) or 0)),
            "ratio_epsilon": float(getattr(self.config, "ratio_epsilon", 1e-6) or 1e-6),
            "ratio_include_originals": bool(getattr(self.config, "ratio_include_originals", True)),
            "ratio_abs_value": bool(getattr(self.config, "ratio_abs_value", False)),
            "ratio_require_positive": bool(getattr(self.config, "ratio_require_positive", True)),
            "ratio_features_added": 0,
            "ratio_feature_start_index": int(X_train_imp.shape[1]) if X_train_imp.ndim == 2 else 0,
            "ratio_pairs": [],
        }

        if not bool(getattr(self.config, "enable_ratio_features", False)):
            return X_train_imp, X_test_imp, meta
        if bool(face_projection_applied):
            meta["ratio_features_reason"] = "skipped_due_to_face_projection"
            return X_train_imp, X_test_imp, meta

        X_train_arr = np.asarray(X_train_imp, dtype=float)
        X_test_arr = np.asarray(X_test_imp, dtype=float)
        y_arr = np.asarray(y_train)
        if X_train_arr.ndim != 2 or X_test_arr.ndim != 2:
            meta["ratio_features_reason"] = "invalid_input_rank"
            return X_train_imp, X_test_imp, meta
        if X_train_arr.shape[1] != X_test_arr.shape[1]:
            meta["ratio_features_reason"] = "feature_dim_mismatch"
            return X_train_imp, X_test_imp, meta

        n_features = int(X_train_arr.shape[1])
        if n_features < 2:
            meta["ratio_features_reason"] = "insufficient_features"
            return X_train_imp, X_test_imp, meta

        pool_size = int(max(2, min(n_features, int(meta["ratio_pool_size"]))))
        max_pairs = int(max(1, int(meta["ratio_max_pairs"]))) if int(meta["ratio_max_pairs"]) > 0 else 0
        max_ratio = int(max(0, int(meta["max_ratio_features"])))
        if max_ratio <= 0:
            meta["ratio_features_reason"] = "max_ratio_features_zero"
            return X_train_imp, X_test_imp, meta

        eps = float(max(1e-12, float(meta["ratio_epsilon"])))
        require_positive = bool(meta["ratio_require_positive"])

        # Screen a small candidate pool using the same cheap rankers as the
        # downstream rank-prefilter (MI + ANOVA-F + linear SVM).
        mi = self._safe_mi(X_train_arr, y_arr, seed)
        fs = self._safe_fscore(X_train_arr, y_arr)
        svm = self._safe_linear_svm_scores(X_train_arr, y_arr, seed)
        combined = 0.45 * self._normalize01(mi) + 0.35 * self._normalize01(fs) + 0.20 * self._normalize01(svm)
        order = np.argsort(combined)[::-1]
        pool_idx = np.asarray(order[:pool_size], dtype=int).ravel()
        pool_idx = np.array(sorted(set(int(i) for i in pool_idx if 0 <= int(i) < n_features)), dtype=int)

        if require_positive:
            mins = np.nanmin(X_train_arr[:, pool_idx], axis=0) if pool_idx.size else np.array([], dtype=float)
            pos_mask = np.isfinite(mins) & (mins > 0.0)
            pool_idx = pool_idx[pos_mask] if pos_mask.size else pool_idx

        meta["ratio_pool_size_effective"] = int(pool_idx.size)
        if pool_idx.size < 2:
            meta["ratio_features_reason"] = "insufficient_positive_pool" if require_positive else "insufficient_pool"
            return X_train_imp, X_test_imp, meta

        rng = np.random.default_rng(int(seed) + 15173)
        pair_candidates = list(combinations(range(pool_idx.size), 2))
        if max_pairs > 0 and len(pair_candidates) > max_pairs:
            sampled = rng.choice(len(pair_candidates), size=max_pairs, replace=False)
            pair_candidates = [pair_candidates[int(i)] for i in sampled]

        feature_pair_scores: List[Tuple[float, int, int]] = []
        classes = np.unique(y_arr)

        if method == "correlation":
            # Correlation-guided pairing (unsupervised heuristic): favor moderately-to-strongly
            # correlated pairs so ratios can remove shared components.
            X_pool = X_train_arr[:, pool_idx]
            with np.errstate(invalid="ignore"):
                corr = np.corrcoef(X_pool, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            for a_local, b_local in pair_candidates:
                a = int(pool_idx[a_local])
                b = int(pool_idx[b_local])
                score = float(abs(corr[a_local, b_local]))
                feature_pair_scores.append((score, a, b))
        else:
            # k-TSP-style reversal-gap scoring (supervised, works for binary and multiclass).
            if classes.size < 2:
                meta["ratio_features_reason"] = "insufficient_classes"
                return X_train_imp, X_test_imp, meta

            class_masks = {cls: (y_arr == cls) for cls in classes}
            for a_local, b_local in pair_candidates:
                a = int(pool_idx[a_local])
                b = int(pool_idx[b_local])
                cmp_vec = X_train_arr[:, a] > X_train_arr[:, b]
                class_probs = []
                for cls in classes:
                    mask = class_masks[cls]
                    if np.sum(mask) == 0:
                        class_probs.append(0.5)
                    else:
                        class_probs.append(float(np.mean(cmp_vec[mask])))
                best_gap = 0.0
                for i, j in combinations(range(len(class_probs)), 2):
                    gap = abs(class_probs[i] - class_probs[j])
                    if gap > best_gap:
                        best_gap = gap
                feature_pair_scores.append((float(best_gap), a, b))

        if not feature_pair_scores:
            meta["ratio_features_reason"] = "no_pairs_scored"
            return X_train_imp, X_test_imp, meta

        feature_pair_scores.sort(key=lambda row: row[0], reverse=True)
        selected_pairs = feature_pair_scores[: min(max_ratio, len(feature_pair_scores))]
        if not selected_pairs:
            meta["ratio_features_reason"] = "no_pairs_selected"
            return X_train_imp, X_test_imp, meta

        ratio_cols_train: List[np.ndarray] = []
        ratio_cols_test: List[np.ndarray] = []
        ratio_pairs_meta: List[Dict[str, Any]] = []

        for score, a, b in selected_pairs:
            num_train = X_train_arr[:, int(a)]
            den_train = X_train_arr[:, int(b)]
            num_test = X_test_arr[:, int(a)]
            den_test = X_test_arr[:, int(b)]
            with np.errstate(divide="ignore", invalid="ignore"):
                r_train = np.log((num_train + eps) / (den_train + eps))
                r_test = np.log((num_test + eps) / (den_test + eps))
            if bool(meta["ratio_abs_value"]):
                r_train = np.abs(r_train)
                r_test = np.abs(r_test)
            if not (np.all(np.isfinite(r_train)) and np.all(np.isfinite(r_test))):
                continue
            ratio_cols_train.append(np.asarray(r_train, dtype=float).reshape(-1, 1))
            ratio_cols_test.append(np.asarray(r_test, dtype=float).reshape(-1, 1))
            ratio_pairs_meta.append({"numerator": int(a), "denominator": int(b), "score": float(score)})

        if not ratio_cols_train:
            meta["ratio_features_reason"] = "nonfinite_ratio_features"
            return X_train_imp, X_test_imp, meta

        X_ratio_train = np.hstack(ratio_cols_train)
        X_ratio_test = np.hstack(ratio_cols_test)
        if bool(meta["ratio_include_originals"]):
            X_train_out = np.hstack([X_train_arr, X_ratio_train])
            X_test_out = np.hstack([X_test_arr, X_ratio_test])
            meta["ratio_feature_start_index"] = int(X_train_arr.shape[1])
        else:
            X_train_out = X_ratio_train
            X_test_out = X_ratio_test
            meta["ratio_feature_start_index"] = 0

        meta["ratio_features_applied"] = True
        meta["ratio_features_reason"] = "ok"
        meta["ratio_features_added"] = int(X_ratio_train.shape[1])
        meta["ratio_pairs"] = ratio_pairs_meta
        return X_train_out, X_test_out, meta

    def _apply_folding_stage(
        self,
        X_train_fs_input: np.ndarray,
        X_test_fs_input: np.ndarray,
        y_train: np.ndarray,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        method = str(getattr(self.config, "folding_method", "pls_da") or "pls_da").strip().lower()
        if method not in {"none", "rff", "tensor_sketch", "pls_da"}:
            method = "none"
        n_in = int(X_train_fs_input.shape[1]) if X_train_fs_input.ndim == 2 else 0
        folding_gamma_raw = getattr(self.config, "folding_rff_gamma", None)
        folding_gamma = None if folding_gamma_raw is None else float(folding_gamma_raw)
        meta: Dict[str, Any] = {
            "folding_method": method,
            "folding_applied": False,
            "folding_reason": "disabled" if method == "none" else "pending",
            "folding_input_dim": int(n_in),
            "folding_output_dim": int(n_in),
            "folding_n_components": int(max(2, int(getattr(self.config, "folding_n_components", 512) or 512))),
            "folding_rff_gamma": folding_gamma,
            "folding_pls_components_requested": int(max(2, int(getattr(self.config, "folding_pls_components", 32) or 32))),
            "folding_pls_components_used": 0,
            "folding_pls_scale": bool(getattr(self.config, "folding_pls_scale", True)),
            "folding_pls_min_classes": int(getattr(self.config, "folding_pls_min_classes", 5) or 5),
            "folding_pls_min_n_per_class": int(
                getattr(self.config, "folding_pls_min_n_per_class", 3) or 3
            ),
            "folding_pls_max_imbalance_ratio": float(
                getattr(self.config, "folding_pls_max_imbalance_ratio", 6.0) or 6.0
            ),
            "folding_prefilter_k": getattr(self.config, "folding_prefilter_k", None),
            "folding_standardize_applied": False,
            "folding_standardize_constant_dims": 0,
            "folding_standardize_min_train_std": float("nan"),
        }
        state: Dict[str, Any] = {
            "transformer": None,
            "standardize_mean": None,
            "standardize_scale": None,
            "seed": int(seed),
            "method": str(method),
        }
        self._last_folding_state = dict(state)
        if method == "none":
            return X_train_fs_input, X_test_fs_input, meta
        if n_in <= 0:
            meta["folding_reason"] = "empty_input"
            return X_train_fs_input, X_test_fs_input, meta

        n_components = int(max(2, int(getattr(self.config, "folding_n_components", 512) or 512)))
        try:
            if method == "rff":
                gamma_raw = getattr(self.config, "folding_rff_gamma", None)
                gamma = None if gamma_raw is None else float(gamma_raw)
                if gamma is None or (not np.isfinite(gamma)) or gamma <= 0.0:
                    gamma = 1.0 / max(1.0, float(n_in))
                folding = RBFSampler(
                    gamma=gamma,
                    n_components=n_components,
                    random_state=int(seed),
                )
                X_train_out = np.asarray(folding.fit_transform(X_train_fs_input), dtype=float)
                X_test_out = np.asarray(folding.transform(X_test_fs_input), dtype=float)
                meta["folding_rff_gamma"] = float(gamma)
                state["transformer"] = folding
            elif method == "pls_da":
                y_arr = np.asarray(y_train)
                classes = np.unique(y_arr)
                can_use_pls, guard_reason, guard_meta = self._can_use_pls_da(y_arr)
                meta.update(guard_meta)
                if not can_use_pls:
                    meta["folding_reason"] = f"pls_da_{guard_reason}"
                    return X_train_fs_input, X_test_fs_input, meta

                requested_components = int(max(2, int(getattr(self.config, "folding_pls_components", 32) or 32)))
                max_allowed = int(
                    max(
                        1,
                        min(
                            requested_components,
                            n_in,
                            max(1, int(X_train_fs_input.shape[0]) - 1),
                            max(1, int(classes.size) - 1),
                        ),
                    )
                )
                _, y_codes = np.unique(y_arr, return_inverse=True)
                y_codes = np.asarray(y_codes, dtype=int)
                y_onehot = np.eye(classes.size, dtype=float)[y_codes]

                pls = PLSRegression(
                    n_components=max_allowed,
                    scale=bool(getattr(self.config, "folding_pls_scale", True)),
                    max_iter=500,
                    tol=1e-06,
                )
                pls.fit(X_train_fs_input, y_onehot)
                X_train_out = np.asarray(pls.transform(X_train_fs_input), dtype=float)
                X_test_out = np.asarray(pls.transform(X_test_fs_input), dtype=float)
                state["transformer"] = pls
                meta["folding_pls_components_used"] = int(
                    X_train_out.shape[1] if X_train_out.ndim == 2 else 0
                )
                if int(meta["folding_pls_components_used"]) <= 0:
                    meta["folding_reason"] = "pls_da_empty_projection"
                    return X_train_fs_input, X_test_fs_input, meta
            else:
                folding = PolynomialCountSketch(
                    degree=2,
                    n_components=n_components,
                    random_state=int(seed),
                )
                X_train_out = np.asarray(folding.fit_transform(X_train_fs_input), dtype=float)
                X_test_out = np.asarray(folding.transform(X_test_fs_input), dtype=float)
                state["transformer"] = folding

            # Folded feature maps (especially RFF) can have globally low raw variance by
            # construction, which can trip downstream variance-threshold gates. Normalize
            # with train-only statistics to keep the folded representation usable.
            if X_train_out.ndim == 2 and X_train_out.shape[1] > 0:
                train_mean = np.asarray(np.mean(X_train_out, axis=0), dtype=float)
                train_std = np.asarray(np.std(X_train_out, axis=0), dtype=float)
                finite_std = np.where(np.isfinite(train_std), train_std, 0.0)
                safe_scale = np.where(finite_std > 1e-12, finite_std, 1.0)
                X_train_out = (X_train_out - train_mean) / safe_scale
                X_test_out = (X_test_out - train_mean) / safe_scale
                meta["folding_standardize_applied"] = True
                meta["folding_standardize_constant_dims"] = int(np.sum(finite_std <= 1e-12))
                meta["folding_standardize_min_train_std"] = float(np.nanmin(finite_std)) if finite_std.size else float("nan")
                state["standardize_mean"] = np.asarray(train_mean, dtype=float).ravel()
                state["standardize_scale"] = np.asarray(safe_scale, dtype=float).ravel()

            meta["folding_applied"] = True
            meta["folding_reason"] = "ok"
            meta["folding_output_dim"] = int(X_train_out.shape[1]) if X_train_out.ndim == 2 else 0
            meta["folding_n_components"] = int(meta["folding_output_dim"])
            self._last_folding_state = dict(state)
            return X_train_out, X_test_out, meta
        except Exception as exc:
            # FIX HIGH-003: Log exception instead of silent fallback (T-AUDIT-001-FIX-004)
            logger.warning(f"Folding transform failed with {type(exc).__name__}: {exc}; falling back to original features")
            meta["folding_reason"] = f"failed:{type(exc).__name__}"
            self._last_folding_state = dict(state)
            return X_train_fs_input, X_test_fs_input, meta

    def _can_use_pls_da(self, y_train: np.ndarray) -> Tuple[bool, str, Dict[str, Any]]:
        y_arr = np.asarray(y_train).ravel()
        classes, counts = np.unique(y_arr, return_counts=True)
        n_classes = int(classes.size)
        min_count = int(np.min(counts)) if counts.size > 0 else 0
        max_count = int(np.max(counts)) if counts.size > 0 else 0
        imbalance_ratio = float(max_count / max(1, min_count)) if counts.size > 0 else float("inf")

        min_classes = int(getattr(self.config, "folding_pls_min_classes", 5) or 5)
        min_n_per_class = int(getattr(self.config, "folding_pls_min_n_per_class", 3) or 3)
        max_imbalance_ratio = float(
            getattr(self.config, "folding_pls_max_imbalance_ratio", 6.0) or 6.0
        )

        meta = {
            "folding_pls_n_classes": int(n_classes),
            "folding_pls_min_class_count": int(min_count),
            "folding_pls_max_class_count": int(max_count),
            "folding_pls_observed_imbalance_ratio": float(imbalance_ratio),
            "folding_pls_min_classes": int(min_classes),
            "folding_pls_min_n_per_class": int(min_n_per_class),
            "folding_pls_max_imbalance_ratio": float(max_imbalance_ratio),
        }

        if n_classes < min_classes:
            return False, "insufficient_classes", meta
        if min_count < min_n_per_class:
            return False, "insufficient_per_class", meta
        if imbalance_ratio > max_imbalance_ratio:
            return False, "class_imbalance", meta
        return True, "ok", meta

    def _rank_prefilter(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        seed: int,
        top_k_override: Optional[int] = None,
        *,
        feature_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_features = int(X_train.shape[1])
        rank_order = None
        X_rank = X_train
        if self.config.fs_correlation_mode == "grouped":
            # MI jitter, coordinate solvers and adaptive meta-features must
            # see the same feature order for the same supplied identities.
            named = validate_grouped_input(
                X_train, feature_ids, allow_missing=False
            )
            if self.config.use_rank_prefilter:
                rank_order = np.asarray(
                    sorted(range(n_features), key=lambda i: named.columns[i]),
                    dtype=int,
                )
                X_rank = np.ascontiguousarray(X_train[:, rank_order])
        classical_keep_idx = np.arange(n_features, dtype=int)

        if bool(self.config.use_rank_prefilter) and n_features > 1:
            if top_k_override is not None:
                top_k = int(max(1, top_k_override))
            else:
                top_k = (
                    n_features
                    if self.config.prefilter_top_k is None
                    else int(max(1, self.config.prefilter_top_k))
                )
            if bool(getattr(self.config, "prefilter_adaptive_top_k", False)) and top_k_override is None:
                try:
                    try:
                        from tabnetics.datasets.meta_features import (
                            extract_meta_features,
                        )
                    except Exception:
                        from tabnetics.datasets.meta_features import (
                            extract_meta_features,  # type: ignore
                        )
                    meta = extract_meta_features(
                        np.asarray(X_rank, dtype=float),
                        np.asarray(y_train).ravel(),
                        expanded=True,
                    )
                    top_k = _adaptive_prefilter_top_k(
                        base_top_k=int(top_k),
                        n_features=int(n_features),
                        meta_features=meta,
                        scaling_factor=float(
                            getattr(self.config, "prefilter_adaptive_top_k_scaling", 0.5) or 0.5
                        ),
                    )
                except Exception:
                    pass
            if top_k < n_features and self.config.rank_prefilter_method == "pair_coverage":
                from tabnetics.feature_selection import PairCoverageSelector

                ranker = PairCoverageSelector(top_k).fit(X_rank, y_train)
                classical_keep_idx = ranker.get_support(indices=True)
                if rank_order is not None:
                    # Rank in canonical ID order, replay in input coordinates.
                    classical_keep_idx = np.sort(rank_order[classical_keep_idx])
            elif top_k < n_features:
                mi = self._safe_mi(X_rank, y_train, seed)
                fs = self._safe_fscore(X_rank, y_train)
                svm = self._safe_linear_svm_scores(X_rank, y_train, seed)
                combined = (
                    0.45 * self._normalize01(mi)
                    + 0.35 * self._normalize01(fs)
                    + 0.20 * self._normalize01(svm)
                )
                if rank_order is None:
                    classical_keep_idx = np.argsort(combined)[::-1][:top_k]
                else:
                    # Stable descending scores retain canonical ID order for
                    # ties. P and every diagnostic remain in original M space.
                    classical_keep_idx = rank_order[
                        np.argsort(-combined, kind="stable")[:top_k]
                    ]
                classical_keep_idx = np.array(
                    sorted(set(int(i) for i in classical_keep_idx)), dtype=int
                )
        return X_train[:, classical_keep_idx], X_test[:, classical_keep_idx], classical_keep_idx

    @staticmethod
    def _safe_mi(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
        try:
            out = mutual_info_classif(X, y, random_state=seed)
            return np.asarray(out, dtype=float)
        except Exception:
            return np.zeros(X.shape[1], dtype=float)

    @staticmethod
    def _safe_fscore(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        try:
            f_vals, _ = f_classif(X, y)
            return np.asarray(f_vals, dtype=float)
        except Exception:
            return np.zeros(X.shape[1], dtype=float)

    @staticmethod
    def _safe_linear_svm_scores(X: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
        def _coef_scores(clf: LinearSVC) -> np.ndarray:
            clf.fit(X, y)
            coef = np.asarray(clf.coef_, dtype=float)
            if coef.ndim == 2:
                scores = np.mean(np.abs(coef), axis=0)
            else:
                scores = np.abs(coef)
            return np.asarray(scores, dtype=float)

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", category=ConvergenceWarning)
                l1_clf = LinearSVC(
                    penalty="l1",
                    dual=False,
                    C=0.5,
                    class_weight="balanced",
                    random_state=seed,
                    max_iter=12000,
                    tol=1e-3,
                )
                scores = _coef_scores(l1_clf)
                has_conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                if not has_conv_warn:
                    return scores
        except Exception:
            pass

        try:
            l2_clf = LinearSVC(
                penalty="l2",
                C=0.3,
                class_weight="balanced",
                random_state=seed,
                max_iter=8000,
                tol=1e-3,
            )
            return _coef_scores(l2_clf)
        except Exception:
            return np.zeros(X.shape[1], dtype=float)

    @staticmethod
    def _normalize01(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.size == 0:
            return arr
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        if hi <= lo + 1e-12:
            return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    def _stage2_ratio_augmentation(
        self,
        X_train_sel: np.ndarray,
        y_train: np.ndarray,
        X_test_sel: np.ndarray,
        *,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Optional post-FS ratio augmentation applied at Stage-2 model training."""
        cls_cfg = self._classification_cfg()
        enabled = bool(getattr(cls_cfg, "stage2_ratio_augmentation_enabled", False))
        method = str(getattr(cls_cfg, "stage2_ratio_selection_method", "correlation") or "correlation").strip().lower()
        if method not in {"correlation", "ktsp"}:
            method = "correlation"

        meta: Dict[str, Any] = {
            "stage2_ratio_augmentation_enabled": bool(enabled),
            "stage2_ratio_features_applied": False,
            "stage2_ratio_features_reason": "disabled",
            "stage2_ratio_selection_method": str(method),
            "stage2_ratio_max_features": int(max(0, getattr(cls_cfg, "stage2_ratio_max_features", 0) or 0)),
            "stage2_ratio_epsilon": float(getattr(cls_cfg, "stage2_ratio_epsilon", 1e-6) or 1e-6),
            "stage2_ratio_pool_size_effective": 0,
            "stage2_ratio_pairs_considered": 0,
            "stage2_ratio_features_added": 0,
            "stage2_ratio_feature_start_index": int(X_train_sel.shape[1]) if np.asarray(X_train_sel).ndim == 2 else 0,
            "stage2_ratio_pairs": [],
        }
        if not enabled:
            return np.asarray(X_train_sel, dtype=float), np.asarray(X_test_sel, dtype=float), meta

        x_tr = np.asarray(X_train_sel, dtype=float)
        x_te = np.asarray(X_test_sel, dtype=float)
        y_arr = np.asarray(y_train).ravel()
        if x_tr.ndim != 2 or x_te.ndim != 2:
            meta["stage2_ratio_features_reason"] = "invalid_input_rank"
            return x_tr, x_te, meta
        if x_tr.shape[1] != x_te.shape[1]:
            meta["stage2_ratio_features_reason"] = "feature_dim_mismatch"
            return x_tr, x_te, meta
        if x_tr.shape[1] < 2:
            meta["stage2_ratio_features_reason"] = "insufficient_features"
            return x_tr, x_te, meta
        max_ratio = int(max(0, meta["stage2_ratio_max_features"]))
        if max_ratio <= 0:
            meta["stage2_ratio_features_reason"] = "max_ratio_features_zero"
            return x_tr, x_te, meta

        eps = float(max(1e-12, float(meta["stage2_ratio_epsilon"])))
        n_features = int(x_tr.shape[1])
        pool_size = int(max(2, min(n_features, max(8, 4 * max_ratio))))

        mi = self._safe_mi(x_tr, y_arr, seed)
        fs = self._safe_fscore(x_tr, y_arr)
        svm = self._safe_linear_svm_scores(x_tr, y_arr, seed)
        combined = 0.45 * self._normalize01(mi) + 0.35 * self._normalize01(fs) + 0.20 * self._normalize01(svm)
        order = np.argsort(np.asarray(combined, dtype=float))[::-1]
        pool_idx = np.asarray(order[:pool_size], dtype=int).ravel()
        pool_idx = np.array(sorted(set(int(i) for i in pool_idx if 0 <= int(i) < n_features)), dtype=int)
        meta["stage2_ratio_pool_size_effective"] = int(pool_idx.size)
        if pool_idx.size < 2:
            meta["stage2_ratio_features_reason"] = "insufficient_pool"
            return x_tr, x_te, meta

        pair_candidates = list(combinations(range(int(pool_idx.size)), 2))
        max_pairs = int(min(len(pair_candidates), max(256, 256 * max_ratio)))
        if len(pair_candidates) > max_pairs:
            rng = np.random.default_rng(int(seed) + 19331)
            sampled = rng.choice(len(pair_candidates), size=max_pairs, replace=False)
            pair_candidates = [pair_candidates[int(i)] for i in sampled]
        meta["stage2_ratio_pairs_considered"] = int(len(pair_candidates))

        feature_pair_scores: List[Tuple[float, int, int]] = []
        if method == "correlation":
            x_pool = x_tr[:, pool_idx]
            with np.errstate(invalid="ignore"):
                corr = np.corrcoef(x_pool, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            for a_local, b_local in pair_candidates:
                a = int(pool_idx[a_local])
                b = int(pool_idx[b_local])
                feature_pair_scores.append((float(abs(corr[a_local, b_local])), a, b))
        else:
            classes = np.unique(y_arr)
            if classes.size < 2:
                meta["stage2_ratio_features_reason"] = "insufficient_classes"
                return x_tr, x_te, meta
            class_masks = {cls: (y_arr == cls) for cls in classes}
            for a_local, b_local in pair_candidates:
                a = int(pool_idx[a_local])
                b = int(pool_idx[b_local])
                cmp_vec = x_tr[:, a] > x_tr[:, b]
                class_probs = []
                for cls in classes:
                    mask = class_masks[cls]
                    if int(np.sum(mask)) <= 0:
                        class_probs.append(0.5)
                    else:
                        class_probs.append(float(np.mean(cmp_vec[mask])))
                best_gap = 0.0
                for i, j in combinations(range(len(class_probs)), 2):
                    best_gap = max(best_gap, abs(float(class_probs[i]) - float(class_probs[j])))
                feature_pair_scores.append((float(best_gap), a, b))

        if not feature_pair_scores:
            meta["stage2_ratio_features_reason"] = "no_pairs_scored"
            return x_tr, x_te, meta
        feature_pair_scores.sort(key=lambda row: row[0], reverse=True)
        selected_pairs = feature_pair_scores[: min(max_ratio, len(feature_pair_scores))]
        if not selected_pairs:
            meta["stage2_ratio_features_reason"] = "no_pairs_selected"
            return x_tr, x_te, meta

        ratio_cols_train: List[np.ndarray] = []
        ratio_cols_test: List[np.ndarray] = []
        ratio_pairs_meta: List[Dict[str, Any]] = []
        for score, a, b in selected_pairs:
            a_i = int(a)
            b_i = int(b)
            num_train = x_tr[:, a_i]
            den_train = x_tr[:, b_i]
            num_test = x_te[:, a_i]
            den_test = x_te[:, b_i]
            num_shift = float(max(0.0, -float(np.min(num_train)) + eps))
            den_shift = float(max(0.0, -float(np.min(den_train)) + eps))
            with np.errstate(divide="ignore", invalid="ignore"):
                r_train = np.log((num_train + num_shift + eps) / (den_train + den_shift + eps))
                r_test = np.log((num_test + num_shift + eps) / (den_test + den_shift + eps))
            # Route admission is train-only.  Rejecting a pair because an
            # evaluation/inference covariate happens to fall outside the
            # training support would change the final model width from the
            # held-out matrix.  The runtime route uses the same deterministic
            # finite-value sanitisation for those out-of-support values.
            if not np.all(np.isfinite(r_train)):
                continue
            r_test = np.asarray(
                np.nan_to_num(r_test, nan=0.0, posinf=0.0, neginf=0.0),
                dtype=float,
            )
            ratio_cols_train.append(np.asarray(r_train, dtype=float).reshape(-1, 1))
            ratio_cols_test.append(np.asarray(r_test, dtype=float).reshape(-1, 1))
            ratio_pairs_meta.append(
                {
                    "numerator": int(a_i),
                    "denominator": int(b_i),
                    "score": float(score),
                    "numerator_shift": float(num_shift),
                    "denominator_shift": float(den_shift),
                    "epsilon": float(eps),
                }
            )

        if not ratio_cols_train:
            meta["stage2_ratio_features_reason"] = "nonfinite_ratio_features"
            return x_tr, x_te, meta

        x_ratio_train = np.hstack(ratio_cols_train)
        x_ratio_test = np.hstack(ratio_cols_test)
        x_train_out = np.hstack([x_tr, x_ratio_train])
        x_test_out = np.hstack([x_te, x_ratio_test])

        meta["stage2_ratio_features_applied"] = True
        meta["stage2_ratio_features_reason"] = "ok"
        meta["stage2_ratio_features_added"] = int(x_ratio_train.shape[1])
        meta["stage2_ratio_pairs"] = ratio_pairs_meta
        return x_train_out, x_test_out, meta
