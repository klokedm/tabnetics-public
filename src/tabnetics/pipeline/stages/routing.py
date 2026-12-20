"""Resolve method, regime, tier and dataset routing policy on training inputs."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tabnetics.datasets.tier_classifier import (
    normalized_complexity_score as _normalized_complexity_score,
)
from tabnetics.datasets.tier_classifier import (
    predict_tier_with_details as _predict_tier_with_details,
)
from tabnetics.domains.base import base_dataset_name, resolve_dataset_catalog_context
from tabnetics.feature_selection.registry import require_registered_methods

from ..preprocessing import TypedInputCapabilityError, admit_feature_selector_methods

if TYPE_CHECKING:
    from ..pipeline import DFFSConfig


class RoutingStage:
    """Resolve method, regime, tier and dataset routing policy on training inputs."""

    def _resolve_meta_learning_runtime_config(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> Tuple[Optional[DFFSConfig], Dict[str, Any]]:
        if bool(getattr(self.config, "auto_router_enabled", False)):
            selected_meta: Dict[str, Any]
            try:
                from tabnetics.auto_router import (
                    apply_router_output,
                    predict_auto_router,
                )

                model_path = str(getattr(self.config, "auto_router_artifact_path", "") or "").strip()
                output = predict_auto_router(
                    np.asarray(X_train, dtype=float),
                    np.asarray(y_train).ravel(),
                    metadata={},
                    model_dir=(Path(model_path) if model_path else None),
                    descriptor_ood_gate_enabled=bool(
                        getattr(self.config, "auto_router_descriptor_ood_gate_enabled", False)
                    ),
                    crossfit_uncertainty_enabled=bool(
                        getattr(self.config, "auto_router_crossfit_uncertainty_enabled", False)
                    ),
                )
                selected_meta = output.to_snapshot()
                active_config = copy.deepcopy(self.config)
                apply_router_output(active_config, output)
                active_config.meta_learning_selector_mode = "none"
                active_config.auto_router_enabled = False
                return active_config, selected_meta
            except Exception as exc:
                selected_meta = {
                    "auto_router_enabled": True,
                    "auto_router_used": False,
                    "auto_router_version": "v25_calibrated_score_router",
                    "auto_router_error": str(type(exc).__name__),
                    "auto_router_error_message": str(exc),
                    "auto_router_fail_open": bool(getattr(self.config, "auto_router_fail_open", True)),
                }
                if not bool(getattr(self.config, "auto_router_fail_open", True)):
                    raise
                active_config = copy.deepcopy(self.config)
                active_config.auto_router_enabled = False
                return active_config, selected_meta
        mode = str(getattr(self.config, "meta_learning_selector_mode", "none") or "none").strip().lower()
        if mode == "none":
            return None, {}
        if mode == "flag_selector_v1":
            try:
                from meta.data_adapter import compute_descriptor
            except Exception:
                compute_descriptor = None  # type: ignore[assignment]
            try:
                from tabnetics.feature_selection.flag_selector_runtime import (
                    FlagSelector,
                    apply_selector_output,
                )
            except Exception:
                from tabnetics.feature_selection.flag_selector_runtime import (  # type: ignore
                    FlagSelector,
                    apply_selector_output,
                )
            selected_meta: Dict[str, Any]
            selector = None
            try:
                model_path = str(getattr(self.config, "meta_learning_records_path", "") or "").strip()
                if not model_path:
                    raise ValueError("flag_selector_v1 requires meta_learning_records_path to point at an artifact directory.")
                selector = FlagSelector.load(Path(model_path))
                if compute_descriptor is None:
                    raise ImportError("meta.data_adapter.compute_descriptor is unavailable for flag_selector_v1.")
                descriptor = compute_descriptor(
                    np.asarray(X_train, dtype=float),
                    np.asarray(y_train).ravel(),
                    metadata={},
                )
                output = selector.predict(descriptor)
                selected_meta = output.to_snapshot()
            except Exception as exc:
                fallback_profile = (
                    str(getattr(getattr(selector, "config", None), "fallback_profile", "v16_ref") or "v16_ref")
                    if selector is not None
                    else "v16_ref"
                )
                selected_meta = {
                    "selector_predicted_profile": fallback_profile,
                    "selector_raw_profile": fallback_profile,
                    "selector_confidence": 0.0,
                    "selector_raw_confidence": 0.0,
                    "selector_used": False,
                    "selector_abstain": True,
                    "selector_fallback_profile": fallback_profile,
                    "selector_ranked_topk": [fallback_profile],
                    "meta_learning_profile_selected": fallback_profile,
                    "meta_learning_profile_raw": fallback_profile,
                    "meta_learning_confidence": 0.0,
                    "meta_learning_fallback_applied": True,
                    "meta_learning_candidate_profiles": [fallback_profile],
                    "meta_learning_fallback_profile": fallback_profile,
                    "meta_learning_error": str(type(exc).__name__),
                }
                output = None
            active_config = copy.deepcopy(self.config)
            active_config.meta_learning_selector_mode = "none"
            if output is not None:
                apply_selector_output(active_config, output)
            return active_config, selected_meta
        try:
            from tabnetics.feature_selection.meta_learning import (
                SUPPORTED_RUNTIME_PROFILES,
                MetaLearningSelector,
                apply_runtime_profile_overlay,
            )
        except Exception:
            from tabnetics.feature_selection.meta_learning import (  # type: ignore
                SUPPORTED_RUNTIME_PROFILES,
                MetaLearningSelector,
                apply_runtime_profile_overlay,
            )

        selected_meta: Dict[str, Any]
        selector = None
        try:
            selector = MetaLearningSelector(
                mode=str(mode),
                confidence_threshold=float(
                    getattr(self.config, "meta_learning_confidence_threshold", 0.55) or 0.55
                ),
                records_path=(
                    Path(str(getattr(self.config, "meta_learning_records_path", "")).strip())
                    if str(getattr(self.config, "meta_learning_records_path", "")).strip()
                    else None
                ),
                random_state=int(getattr(self.config, "random_seed", 42) or 42),
            ).fit()
            selected_meta = selector.predict_from_arrays(
                np.asarray(X_train, dtype=float),
                np.asarray(y_train).ravel(),
            )
        except Exception as exc:
            fallback_profile = (
                str(getattr(selector, "fallback_profile_", "v16_ref") or "v16_ref")
                if selector is not None
                else "v16_ref"
            )
            selected_meta = {
                "meta_learning_profile_selected": fallback_profile,
                "meta_learning_profile_raw": fallback_profile,
                "meta_learning_confidence": 0.0,
                "meta_learning_fallback_applied": True,
                "meta_learning_candidate_profiles": list(
                    getattr(selector, "profile_labels_", SUPPORTED_RUNTIME_PROFILES)
                    if selector is not None
                    else SUPPORTED_RUNTIME_PROFILES
                ),
                "meta_learning_fallback_profile": fallback_profile,
                "meta_learning_error": str(type(exc).__name__),
            }

        active_config = copy.deepcopy(self.config)
        active_config.meta_learning_selector_mode = "none"
        apply_runtime_profile_overlay(
            active_config,
            str(selected_meta.get("meta_learning_profile_selected", "v16_ref") or "v16_ref"),
            runtime_profile_overlays=getattr(selector, "runtime_profile_overlays_", None),
        )
        return active_config, selected_meta

    @staticmethod
    def _base_dataset_name(dataset_name: str) -> str:
        return base_dataset_name(dataset_name)

    def _resolve_dataset_catalog_context(self, dataset_name: str) -> Dict[str, Any]:
        return resolve_dataset_catalog_context(dataset_name).as_dict()

    def _normalize_method_set(self, methods: Sequence[str], *, source: str = "config") -> Tuple[str, ...]:
        normalized: List[str] = []
        seen: Set[str] = set()
        for method in methods or ():
            key = str(method).strip()
            if not key or key in seen:
                continue
            normalized.append(key)
            seen.add(key)
        try:
            require_registered_methods(normalized)
        except ValueError as exc:
            if getattr(self, "_typed_feature_selector_runtime", None) is None:
                raise
            raise TypedInputCapabilityError(
                "unknown_typed_feature_selector_method",
                str(exc),
                diagnostics={"requested_methods": normalized, "source": source, "error": str(exc)},
            ) from exc
        return tuple(normalized)

    def _admit_typed_selector_methods(
        self,
        enabled_methods: Sequence[str],
        *,
        source: str,
    ) -> Tuple[str, ...]:
        """Resolve typed-input FS admission before the selector receives data.

        The legacy numeric core sees only the fold-local numeric adapter.  This
        method makes that adaptation explicit and refuses a method set that has
        no capability-honored candidate instead of silently changing the set.
        """

        requested = self._normalize_method_set(enabled_methods, source=source)
        runtime = getattr(self, "_typed_feature_selector_runtime", None)
        if runtime is None:
            return requested
        try:
            admitted, rejected, records = admit_feature_selector_methods(
                requested,
                runtime=runtime,
            )
        except KeyError as exc:
            raise TypedInputCapabilityError(
                "unknown_typed_feature_selector_method",
                "A typed-input selector method is not present in the authoritative "
                "feature-selector registry.",
                diagnostics={
                    "requested_methods": list(requested),
                    "source": str(source),
                    "error": str(exc),
                },
            ) from exc

        self._typed_feature_selector_admission = {
            "requested_methods": list(requested),
            "admitted_methods": list(admitted),
            "rejected_methods": dict(rejected),
            "source": str(source),
            "runtime": {
                "input_is_sparse": bool(runtime.input_is_sparse),
                "input_has_categorical": bool(runtime.input_has_categorical),
                "input_has_missing": bool(runtime.input_has_missing),
                "sample_weight_requested": bool(runtime.sample_weight_requested),
                "sample_weight_stage2_only": bool(
                    getattr(
                        self,
                        "_typed_feature_selector_sample_weight_requested",
                        False,
                    )
                ),
                "sample_weight_consumed": False,
                "structured_resampling_requested": bool(
                    runtime.structured_resampling_requested
                ),
                "fold_local_adapter": str(runtime.fold_local_adapter),
                "structured_output_required": bool(
                    runtime.structured_output_required
                ),
            },
            "capabilities": [record.to_record() for record in records],
        }
        if not admitted:
            raise TypedInputCapabilityError(
                "no_typed_feature_selector_methods_admitted",
                "No configured feature-selection method can honor the typed input "
                "and resampling contract.",
                diagnostics=dict(self._typed_feature_selector_admission),
            )
        return tuple(admitted)

    def _meta_features_to_tier(self, meta: Dict[str, float]) -> str:
        prediction = _predict_tier_with_details(
            meta,
            mode=str(getattr(self.config, "tier_classifier_mode", "heuristic") or "heuristic"),
            model_path=(
                Path(str(getattr(self.config, "tier_classifier_model_path", "")).strip())
                if str(getattr(self.config, "tier_classifier_model_path", "")).strip()
                else None
            ),
        )
        return str(prediction.tier)

    def _resolve_dataset_tier(
        self,
        dataset_name: str,
        X_ref: np.ndarray,
        y_ref: np.ndarray,
        source: str,
    ) -> Tuple[str, str, Dict[str, Any]]:
        mode = str(source or "historical").strip().lower()
        if mode not in {"historical", "meta_features"}:
            mode = "historical"

        context = self._resolve_dataset_catalog_context(dataset_name)
        historical_tier = str(context.get("tier", "") or "").strip().lower()

        if mode == "historical" and historical_tier:
            return historical_tier, "historical", {}

        if mode == "meta_features":
            try:
                try:
                    from tabnetics.datasets.meta_features import extract_meta_features
                except Exception:
                    from tabnetics.datasets.meta_features import (
                        extract_meta_features,  # type: ignore
                    )
                tier_mode = str(getattr(self.config, "tier_classifier_mode", "heuristic") or "heuristic")
                use_expanded = bool(
                    tier_mode == "learned"
                    or getattr(self.config, "regime_gating_use_expanded_features", False)
                    or getattr(self.config, "prefilter_adaptive_top_k", False)
                )
                meta = extract_meta_features(
                    np.asarray(X_ref, dtype=float),
                    np.asarray(y_ref),
                    expanded=bool(use_expanded),
                )
                prediction = _predict_tier_with_details(
                    meta,
                    mode=tier_mode,
                    model_path=(
                        Path(str(getattr(self.config, "tier_classifier_model_path", "")).strip())
                        if str(getattr(self.config, "tier_classifier_model_path", "")).strip()
                        else None
                    ),
                )
                meta_payload = {str(k): float(v) for k, v in meta.items()}
                meta_payload["complexity_score"] = float(_normalized_complexity_score(meta_payload))
                meta_payload["tier_classifier_mode"] = str(prediction.mode)
                meta_payload["tier_classifier_model_source"] = str(prediction.model_source)
                meta_payload["tier_classifier_confidence"] = float(prediction.confidence)
                meta_payload["tier_classifier_fallback_applied"] = bool(prediction.fallback_applied)
                meta_payload["tier_classifier_model_path"] = str(prediction.model_path)
                meta_payload["tier_classifier_model_sha256"] = str(prediction.model_sha256)
                meta_payload["tier_classifier_model_size_bytes"] = int(
                    prediction.model_size_bytes
                )
                meta_payload["tier_classifier_fallback_reason"] = str(
                    prediction.fallback_reason
                )
                meta_payload["tier_classifier_prediction"] = prediction.to_snapshot()
                return str(prediction.tier), "meta_features", meta_payload
            except Exception:
                # Fall through to historical/default if extraction fails.
                pass

        if historical_tier:
            return historical_tier, "historical_fallback", {}
        return "unknown", "none", {}

    def _resolve_regime_policy(
        self,
        dataset_name: str,
        X_ref: np.ndarray,
        y_ref: np.ndarray,
        configured_methods: Tuple[str, ...],
    ) -> Dict[str, Any]:
        X_arr = np.asarray(X_ref, dtype=float)
        y_arr = np.asarray(y_ref).ravel()
        n_samples = int(X_arr.shape[0]) if X_arr.ndim == 2 else int(y_arr.size)
        n_features = int(X_arr.shape[1]) if X_arr.ndim == 2 and X_arr.size > 0 else 0
        class_count = int(np.unique(y_arr).size) if y_arr.size > 0 else 0
        p_over_n = float(n_features / max(1, n_samples))
        samples_per_class = float(n_samples / max(1, class_count if class_count > 0 else 1))

        source = str(
            getattr(self.config, "regime_gating_difficulty_source", "historical") or "historical"
        ).strip().lower()
        tier, tier_source, tier_meta = self._resolve_dataset_tier(
            dataset_name=dataset_name,
            X_ref=X_arr,
            y_ref=y_arr,
            source=source,
        )

        target_tier = str(
            getattr(self.config, "regime_gating_target_tier", "very_hard") or "very_hard"
        ).strip().lower()
        min_samples_per_class = float(
            getattr(self.config, "regime_gating_min_samples_per_class", 7.0) or 7.0
        )
        low_p_over_n_threshold = float(
            getattr(self.config, "regime_gating_low_p_over_n_threshold", 0.0) or 0.0
        )
        use_expanded_features = bool(
            getattr(self.config, "regime_gating_use_expanded_features", False)
        )
        fisher_f1 = float(tier_meta.get("fisher_f1", 0.0) or 0.0)
        n1_borderline = float(tier_meta.get("n1_borderline", 0.0) or 0.0)
        fisher_threshold = float(
            getattr(self.config, "regime_gating_min_fisher_f1", 0.10) or 0.10
        )
        n1_threshold = float(
            getattr(self.config, "regime_gating_max_n1_borderline", 0.40) or 0.40
        )
        expanded_trigger = bool(use_expanded_features) and (
            bool(fisher_f1 > 0.0 and fisher_f1 <= fisher_threshold)
            or bool(n1_borderline >= n1_threshold)
        )

        very_hard_trigger = (
            bool(tier == target_tier)
            or bool(samples_per_class < min_samples_per_class)
            or bool(expanded_trigger)
        )
        low_p_over_n_trigger = bool(low_p_over_n_threshold > 0.0) and bool(p_over_n < low_p_over_n_threshold)

        out: Dict[str, Any] = {
            "regime_policy_applied": False,
            "regime_policy_mode": "none",
            "regime_policy_reason": "none",
            "regime_policy_enabled": bool(getattr(self.config, "regime_gating_enabled", False)),
            "regime_policy_target_tier": target_tier,
            "regime_policy_tier": str(tier),
            "regime_policy_tier_source": str(tier_source),
            "regime_policy_tier_meta_features": dict(tier_meta or {}),
            "regime_policy_n_samples": int(n_samples),
            "regime_policy_n_features": int(n_features),
            "regime_policy_n_classes": int(class_count),
            "regime_policy_samples_per_class": float(samples_per_class),
            "regime_policy_p_over_n": float(p_over_n),
            "regime_policy_min_samples_per_class_threshold": float(min_samples_per_class),
            "regime_policy_low_p_over_n_threshold": float(low_p_over_n_threshold),
            "regime_policy_use_expanded_features": bool(use_expanded_features),
            "regime_policy_fisher_f1": float(fisher_f1),
            "regime_policy_n1_borderline": float(n1_borderline),
            "regime_policy_min_fisher_f1_threshold": float(fisher_threshold),
            "regime_policy_max_n1_borderline_threshold": float(n1_threshold),
            "regime_policy_trigger_very_hard": bool(very_hard_trigger),
            "regime_policy_trigger_low_p_over_n": bool(low_p_over_n_trigger),
            "regime_policy_trigger_expanded_features": bool(expanded_trigger),
            "regime_policy_enabled_methods_before": list(configured_methods),
            "regime_policy_enabled_methods_after": list(configured_methods),
            "regime_policy_enabled_methods": tuple(configured_methods),
            "regime_policy_enabled_methods_source": "config",
            "regime_policy_bypass_fs": False,
            "regime_policy_bypass_mode": "",
            "regime_policy_selector_overrides": {},
        }

        if not bool(getattr(self.config, "regime_gating_enabled", False)):
            return out

        # Gate 2 (T-R-259) takes precedence to avoid unnecessary FS overhead when n >> p.
        if low_p_over_n_trigger:
            bypass_mode = str(
                getattr(self.config, "regime_gating_low_p_over_n_mode", "fast_univariate_filter") or "fast_univariate_filter"
            ).strip().lower()
            out.update(
                {
                    "regime_policy_applied": True,
                    "regime_policy_mode": "low_p_over_n_bypass",
                    "regime_policy_reason": f"p_over_n<{low_p_over_n_threshold:g}",
                    "regime_policy_enabled_methods_source": "regime_gate:low_p_over_n",
                    "regime_policy_bypass_fs": True,
                    "regime_policy_bypass_mode": str(bypass_mode),
                    "regime_policy_low_p_over_n_filter_max_k": int(
                        getattr(self.config, "regime_gating_low_p_over_n_filter_max_k", 200) or 200
                    ),
                }
            )
            return out

        # Gate 1/3 (T-R-257/T-R-258): very-hard and low-samples-per-class safeguards.
        # T-R-270: Gate 1 class-count qualifier — only trigger when c >= min_classes.
        min_classes_for_gate1 = int(
            max(0, int(getattr(self.config, "regime_gating_very_hard_min_classes", 5) or 5))
        )
        if min_classes_for_gate1 > 0 and class_count < min_classes_for_gate1:
            very_hard_trigger = False
            out["regime_policy_trigger_very_hard"] = False
            out["regime_policy_reason"] = f"class_count({class_count})<min_classes({min_classes_for_gate1})"
        if very_hard_trigger:
            simple_methods = self._normalize_method_set(
                getattr(self.config, "regime_gating_simple_methods", tuple()) or tuple()
            )
            if not simple_methods:
                simple_methods = configured_methods
            very_hard_cap = int(
                max(1, int(getattr(self.config, "regime_gating_very_hard_portfolio_max_methods", 4) or 4))
            )
            very_hard_cap = int(min(very_hard_cap, max(1, len(simple_methods))))
            adaptive_min_cfg = getattr(self.config, "fs_adaptive_size_min", None)
            adaptive_min = int(max(1, very_hard_cap))
            if adaptive_min_cfg is not None:
                adaptive_min = int(min(very_hard_cap, max(1, int(adaptive_min_cfg))))
            selector_overrides: Dict[str, Any] = {
                "selection_strategy": "legacy_voting",
                "fs_portfolio_size": int(very_hard_cap),
                "fs_adaptive_portfolio_sizing_enabled": True,
                "fs_adaptive_size_min": int(adaptive_min),
                "fs_adaptive_size_max": int(very_hard_cap),
                "fs_copula_derandomize_runs": int(
                    max(
                        1,
                        int(getattr(self.config, "regime_gating_very_hard_copula_derandomize_runs", 5) or 5),
                    )
                ),
            }
            out.update(
                {
                    "regime_policy_applied": True,
                    "regime_policy_mode": "very_hard_fallback",
                    "regime_policy_reason": "tier_or_low_samples_per_class",
                    "regime_policy_enabled_methods_after": list(simple_methods),
                    "regime_policy_enabled_methods": tuple(simple_methods),
                    "regime_policy_enabled_methods_source": "regime_gate:very_hard",
                    "regime_policy_selector_overrides": dict(selector_overrides),
                }
            )
            return out

        # Gate 3 (T-R-268): extreme multiclass classifier recovery gate.
        # When c >= threshold AND n/c >= guard: keep MNPO FS but request
        # OVA ensemble classifier mode for better multi-class decomposition.
        extreme_mc_enabled = bool(getattr(self.config, "regime_gating_extreme_multiclass_enabled", True))
        extreme_mc_threshold = int(
            getattr(self.config, "regime_gating_extreme_multiclass_threshold", 8) or 8
        )
        extreme_mc_min_spc = float(
            getattr(self.config, "regime_gating_extreme_multiclass_min_samples_per_class", 11.0) or 11.0
        )
        if (
            extreme_mc_enabled
            and class_count >= extreme_mc_threshold
            and samples_per_class >= extreme_mc_min_spc
        ):
            multiclass_overrides: Dict[str, Any] = {
                "classification_selection_mode": "mnpo_hybrid",
                "include_vote_ensemble_model": True,
            }
            out.update(
                {
                    "regime_policy_applied": True,
                    "regime_policy_mode": "extreme_multiclass_recovery",
                    "regime_policy_reason": (
                        f"class_count({class_count})>={extreme_mc_threshold} "
                        f"and spc({samples_per_class:.1f})>={extreme_mc_min_spc:.1f}"
                    ),
                    "regime_policy_enabled_methods_source": "regime_gate:extreme_multiclass",
                    "regime_policy_selector_overrides": dict(multiclass_overrides),
                    "regime_policy_bypass_fs": False,
                }
            )
            return out

        return out

    def _resolve_method_policy(
        self,
        dataset_name: str,
        X_ref: np.ndarray,
        y_ref: np.ndarray,
    ) -> Dict[str, Any]:
        configured = self._normalize_method_set(self.config.enabled_methods)
        if not configured:
            configured = tuple()

        policy: Dict[str, Any] = {
            "enabled_methods": configured,
            "enabled_methods_source": "config",
            "tier_policy_applied": False,
            "tier_policy_mode": "none",
            "tier_policy_target_tier": "",
            "tier_policy_resolved_tier": "unknown",
            "tier_policy_source": "none",
            "tier_policy_meta_features": {},
            "tier_policy_enabled_methods_before": list(configured),
            "tier_policy_enabled_methods_after": list(configured),
            "regime_policy_applied": False,
            "regime_policy_mode": "none",
            "regime_policy_reason": "none",
            "regime_policy_enabled": bool(getattr(self.config, "regime_gating_enabled", False)),
            "regime_policy_target_tier": str(
                getattr(self.config, "regime_gating_target_tier", "very_hard") or "very_hard"
            ).strip().lower(),
            "regime_policy_tier": "unknown",
            "regime_policy_tier_source": "none",
            "regime_policy_tier_meta_features": {},
            "regime_policy_n_samples": int(np.asarray(X_ref).shape[0]) if np.asarray(X_ref).ndim == 2 else int(np.asarray(y_ref).size),
            "regime_policy_n_features": int(np.asarray(X_ref).shape[1]) if np.asarray(X_ref).ndim == 2 and np.asarray(X_ref).size > 0 else 0,
            "regime_policy_n_classes": int(np.unique(np.asarray(y_ref).ravel()).size) if np.asarray(y_ref).size > 0 else 0,
            "regime_policy_samples_per_class": 0.0,
            "regime_policy_p_over_n": 0.0,
            "regime_policy_min_samples_per_class_threshold": float(
                getattr(self.config, "regime_gating_min_samples_per_class", 7.0) or 7.0
            ),
            "regime_policy_low_p_over_n_threshold": float(
                getattr(self.config, "regime_gating_low_p_over_n_threshold", 0.0) or 0.0
            ),
            "regime_policy_trigger_very_hard": False,
            "regime_policy_trigger_low_p_over_n": False,
            "regime_policy_enabled_methods_before": list(configured),
            "regime_policy_enabled_methods_after": list(configured),
            "regime_policy_enabled_methods_source": "config",
            "regime_policy_bypass_fs": False,
            "regime_policy_bypass_mode": "",
            "regime_policy_selector_overrides": {},
        }

        regime = self._resolve_regime_policy(
            dataset_name=dataset_name,
            X_ref=X_ref,
            y_ref=y_ref,
            configured_methods=configured,
        )
        for key, value in regime.items():
            policy[key] = value
        if bool(regime.get("regime_policy_applied", False)):
            methods = tuple(regime.get("regime_policy_enabled_methods") or configured)
            policy["enabled_methods"] = methods
            policy["enabled_methods_source"] = str(
                regime.get("regime_policy_enabled_methods_source", "regime_gate")
            )
            policy["regime_policy_enabled_methods_after"] = list(methods)
            return policy

        lockout_enabled = bool(getattr(self.config, "tier_lockout_enabled", False))
        routing_enabled = bool(getattr(self.config, "tier_routing_enabled", False))
        if not lockout_enabled and not routing_enabled:
            return policy

        # Resolve tier for lockout/routing independently so each policy can use
        # its own source setting.
        lock_tier, lock_source, lock_meta = self._resolve_dataset_tier(
            dataset_name=dataset_name,
            X_ref=X_ref,
            y_ref=y_ref,
            source=str(getattr(self.config, "tier_lockout_difficulty_source", "historical") or "historical"),
        )
        route_tier, route_source, route_meta = self._resolve_dataset_tier(
            dataset_name=dataset_name,
            X_ref=X_ref,
            y_ref=y_ref,
            source=str(getattr(self.config, "tier_routing_difficulty_classifier", "meta_features") or "meta_features"),
        )

        # Lockout has precedence over routing when both are enabled.
        if lockout_enabled:
            target_tier = str(getattr(self.config, "tier_lockout_tier", "easy") or "easy").strip().lower()
            if lock_tier == target_tier:
                fallback = self._normalize_method_set(
                    getattr(self.config, "tier_lockout_fallback_methods", tuple()) or tuple()
                )
                if not fallback:
                    fallback = configured
                policy.update(
                    {
                        "enabled_methods": fallback,
                        "enabled_methods_source": f"tier_lockout:{target_tier}",
                        "tier_policy_applied": True,
                        "tier_policy_mode": "lockout",
                        "tier_policy_target_tier": target_tier,
                        "tier_policy_resolved_tier": lock_tier,
                        "tier_policy_source": lock_source,
                        "tier_policy_meta_features": lock_meta,
                        "tier_policy_enabled_methods_after": list(fallback),
                    }
                )
                return policy

        if routing_enabled:
            table = getattr(self.config, "tier_routing_table", {}) or {}
            routed_raw = None
            if isinstance(table, dict):
                routed_raw = table.get(route_tier)
            routed_methods = self._normalize_method_set(routed_raw or tuple())
            if routed_methods:
                policy.update(
                    {
                        "enabled_methods": routed_methods,
                        "enabled_methods_source": f"tier_routing:{route_tier}",
                        "tier_policy_applied": True,
                        "tier_policy_mode": "routing",
                        "tier_policy_target_tier": route_tier,
                        "tier_policy_resolved_tier": route_tier,
                        "tier_policy_source": route_source,
                        "tier_policy_meta_features": route_meta,
                        "tier_policy_enabled_methods_after": list(routed_methods),
                    }
                )
                return policy

        # No policy applied but expose the most specific resolved tier context.
        if lockout_enabled:
            policy["tier_policy_resolved_tier"] = lock_tier
            policy["tier_policy_source"] = lock_source
            policy["tier_policy_meta_features"] = lock_meta
        elif routing_enabled:
            policy["tier_policy_resolved_tier"] = route_tier
            policy["tier_policy_source"] = route_source
            policy["tier_policy_meta_features"] = route_meta
        return policy
