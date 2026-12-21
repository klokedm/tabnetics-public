"""Coordinate feature selection, bypass paths and fitted candidate choice."""

from __future__ import annotations

import copy
import logging
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

from tabnetics.classification.backends import (
    fit_native_categorical_stage2_singleton,
)
from tabnetics.classification.conformance import ProbabilityRequirement
from tabnetics.core.runtime import resolve_sklearn_n_jobs
from tabnetics.feature_selection.conformal import (
    compute_mapie_conformal_sets,
    compute_split_conformal_sets,
)
from tabnetics.feature_selection.registry import require_registered_methods

from ..fold_inputs import RawNumericFoldInputProvider
from ..grouped_identity import mapped_ids
from ..numeric_stage_graph import variance_floor_mask
from ..preprocessing import TypedInputCapabilityError
from ..resampling import (
    FitResamplingContext,
    ResamplingContractError,
    resolve_holdout,
    typed_scalar_key,
)
from .inputs import _NativeCategoricalStage2Context
from .pairing import (
    NestedPairing,
    NestedPairingEvaluationError,
    _NestedPairingRawContext,
)
from .reporting import _json_safe
from .selector_factory import SelectorFactory

logger = logging.getLogger("tabnetics.pipeline.pipeline")


class IncompleteFeatureSelectionError(RuntimeError):
    """Fail-closed selector outcome that must not enter Stage 2.

    A capped selector can intentionally return no features.  This error keeps
    that outcome distinct from an arbitrary empty matrix so callers can record
    a truthful skipped run rather than a downstream classifier failure.
    """

    code = "incomplete_feature_selection"

    def __init__(
        self,
        *,
        candidate_name: str,
        selection_aggregation_status: str,
        selector_candidate_statuses: Mapping[str, Any],
        selected_feature_count: int,
    ) -> None:
        statuses = copy.deepcopy(dict(selector_candidate_statuses or {}))
        mrmr_status = statuses.get("mrmr_jmi", {})
        if not isinstance(mrmr_status, Mapping):
            mrmr_status = {}
        mrmr_execution = {
            field: mrmr_status.get(field)
            for field in (
                "status",
                "complete",
                "incomplete",
                "fallback_applied",
                "budget_status",
                "budget_exhausted",
                "stop_reason",
            )
        }
        self.candidate_name = str(candidate_name)
        self.selection_aggregation_status = str(selection_aggregation_status)
        self.diagnostics = MappingProxyType(
            {
                "candidate_name": self.candidate_name,
                "selection_aggregation_status": self.selection_aggregation_status,
                "selection_aggregation_fail_closed": True,
                "selected_feature_count": int(selected_feature_count),
                "selector_candidate_statuses": statuses,
                "mrmr_jmi_execution": mrmr_execution,
            }
        )
        super().__init__(
            "Feature selection produced no usable features after a fail-closed "
            f"selector outcome for candidate {self.candidate_name!r} "
            f"({self.selection_aggregation_status})."
        )


class SelectionStage(SelectorFactory, NestedPairing):
    """Coordinate feature selection, bypass paths and fitted candidate choice."""

    def _run_feature_selection(
        self,
        X_fs: np.ndarray,
        y_fs: np.ndarray,
        X_train_full: np.ndarray,
        X_test_full: np.ndarray,
        y_train_full: np.ndarray,
        y_test: np.ndarray,
        seed: int,
        dataset_name: str = "dataset",
        fit_resampling_context: Optional[FitResamplingContext] = None,
        fs_resampling_context: Optional[FitResamplingContext] = None,
        post_df_source_raw_train: Optional[np.ndarray] = None,
        post_df_source_raw_test: Optional[np.ndarray] = None,
        post_df_source_base_train: Optional[np.ndarray] = None,
        post_df_source_base_test: Optional[np.ndarray] = None,
        post_df_source_space: str = "prefilter_raw",
        sample_weight_train: Optional[np.ndarray] = None,
        sample_weight_test: Optional[np.ndarray] = None,
        native_stage2_context: _NativeCategoricalStage2Context | None = None,
        nested_pairing_raw_context: _NestedPairingRawContext | None = None,
        capture_evaluation_predictions: bool = False,
        selector_feature_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        # T-R-272: apply variance floor before any feature-selection logic.
        variance_floor_meta: Dict[str, Any] = {
            "variance_floor_enabled": bool(getattr(self.config, "prefilter_variance_floor_enabled", True)),
            "variance_floor_n_removed": 0,
            "variance_floor_n_before": int(X_train_full.shape[1]),
        }
        selector_input_indices = np.arange(int(X_train_full.shape[1]), dtype=int)
        if bool(getattr(self.config, "prefilter_variance_floor_enabled", True)):
            vf_threshold = float(getattr(self.config, "prefilter_variance_floor_threshold", 1e-6))
            vf_mode_freq = float(getattr(self.config, "prefilter_variance_floor_mode_freq", 0.99))
            n_features_before = int(X_train_full.shape[1])
            keep_mask = variance_floor_mask(
                X_train_full, threshold=vf_threshold, mode_frequency=vf_mode_freq,
            )
            n_removed = int(n_features_before - keep_mask.sum())
            if n_removed > 0 and keep_mask.sum() > 0:
                X_fs = X_fs[:, keep_mask]
                X_train_full = X_train_full[:, keep_mask]
                X_test_full = X_test_full[:, keep_mask]
                selector_input_indices = selector_input_indices[keep_mask]
                if (
                    post_df_source_raw_train is not None
                    and np.asarray(post_df_source_raw_train).ndim == 2
                    and np.asarray(post_df_source_raw_train).shape[1] == n_features_before
                ):
                    post_df_source_raw_train = np.asarray(post_df_source_raw_train, dtype=float)[:, keep_mask]
                if (
                    post_df_source_raw_test is not None
                    and np.asarray(post_df_source_raw_test).ndim == 2
                    and np.asarray(post_df_source_raw_test).shape[1] == n_features_before
                ):
                    post_df_source_raw_test = np.asarray(post_df_source_raw_test, dtype=float)[:, keep_mask]
                if (
                    post_df_source_base_train is not None
                    and np.asarray(post_df_source_base_train).ndim == 2
                    and np.asarray(post_df_source_base_train).shape[1] == n_features_before
                ):
                    post_df_source_base_train = np.asarray(post_df_source_base_train, dtype=float)[:, keep_mask]
                if (
                    post_df_source_base_test is not None
                    and np.asarray(post_df_source_base_test).ndim == 2
                    and np.asarray(post_df_source_base_test).shape[1] == n_features_before
                ):
                    post_df_source_base_test = np.asarray(post_df_source_base_test, dtype=float)[:, keep_mask]
                logger.info(
                    "T-R-272 variance floor: removed %d / %d near-constant features for %s",
                    n_removed, n_features_before, dataset_name,
                )
            elif keep_mask.sum() == 0:
                # Edge case: all features would be removed — keep all.
                n_removed = 0
                logger.warning(
                    "T-R-272 variance floor: would remove ALL features; keeping all for %s",
                    dataset_name,
                )
            variance_floor_meta["variance_floor_n_removed"] = n_removed
        variance_floor_meta["variance_floor_active_input_indices"] = tuple(
            int(value) for value in selector_input_indices.tolist()
        )
        if native_stage2_context is not None:
            base_positions = tuple(native_stage2_context.selector_numeric_positions)
            if not base_positions:
                raise TypedInputCapabilityError(
                    "native_stage2_selector_context_unavailable",
                    "Native Stage-2 routing has no precomputed numeric selector mapping.",
                )
            if np.any(selector_input_indices < 0) or np.any(
                selector_input_indices >= len(base_positions)
            ):
                raise TypedInputCapabilityError(
                    "native_stage2_selector_mapping_out_of_range",
                    "Variance-floor selection cannot be mapped to the native Stage-2 numeric schema.",
                    diagnostics={
                        "active_indices": [int(value) for value in selector_input_indices.tolist()],
                        "selector_mapping_width": len(base_positions),
                    },
                )
            native_stage2_context = native_stage2_context.with_selector_numeric_positions(
                [base_positions[int(value)] for value in selector_input_indices.tolist()]
            )

        if selector_feature_ids is not None:
            selector_feature_ids = mapped_ids(selector_feature_ids, selector_input_indices, name="V", output_width=X_fs.shape[1])
        candidate = self._choose_selector_candidate(
            X_fs=X_fs,
            y_fs=y_fs,
            selector_feature_ids=selector_feature_ids,
            X_train_full=X_train_full,
            X_test_full=X_test_full,
            y_train_full=y_train_full,
            seed=seed,
            dataset_name=dataset_name,
            fit_resampling_context=fit_resampling_context,
            fs_resampling_context=fs_resampling_context,
            post_df_source_raw_train=post_df_source_raw_train,
            post_df_source_raw_test=post_df_source_raw_test,
            post_df_source_base_train=post_df_source_base_train,
            post_df_source_base_test=post_df_source_base_test,
            post_df_source_space=post_df_source_space,
            native_stage2_context=native_stage2_context,
            nested_pairing_raw_context=nested_pairing_raw_context,
        )

        if native_stage2_context is not None:
            return self._finalize_native_categorical_stage2(
                candidate=candidate,
                y_train_full=y_train_full,
                y_test=y_test,
                seed=int(seed),
                variance_floor_meta=variance_floor_meta,
            )

        X_train_sel = np.asarray(candidate["X_train_sel"], dtype=float)
        X_test_sel = np.asarray(candidate["X_test_sel"], dtype=float)
        model = candidate["model"]
        model_name = str(candidate["model_name"])
        model_cv_meta = dict(candidate.get("model_cv_meta") or {})
        if bool(model_cv_meta.get("model_cv_sample_weight_cv_routed", False)):
            self._sample_weight_provenance["sample_weight_stage2_cv_consumed"] = True
        selection_identity = dict(
            model_cv_meta.get("classification_selected_identity") or {}
        )

        final_balance = self._apply_final_training_balance(
            X_train_sel,
            y_train_full,
            seed=int(seed),
            fit_context=fit_resampling_context,
            sample_weight=sample_weight_train,
            callsite="run_feature_selection_final_fit",
        )
        if final_balance is None:
            final_X_train = X_train_sel
            final_y_train = y_train_full
            final_sample_weight = sample_weight_train
        else:
            final_X_train = final_balance.X
            final_y_train = final_balance.y
            final_sample_weight = final_balance.sample_weight
            model_cv_meta["training_balance_final_fit_provenance"] = (
                final_balance.provenance.to_dict()
            )
        final_weight_route = self._fit_estimator(
            model,
            final_X_train,
            final_y_train,
            sample_weight=final_sample_weight,
        )
        if final_sample_weight is not None:
            self._sample_weight_provenance["sample_weight_stage2_fit_consumed"] = True
        base_fitted_descriptor = self._inspect_selected_classifier(
            model,
            final_X_train,
            model_cv_meta=model_cv_meta,
            effective_model_name=model_name,
            sample_weight_requested=final_sample_weight is not None,
            sample_weight_routed_observation=final_weight_route,
        )
        cls_cfg = self._classification_cfg()
        fitted_selection_identity = dict(selection_identity)
        if base_fitted_descriptor.members:
            fitted_selection_identity["members"] = [
                member.to_dict() for member in base_fitted_descriptor.members
            ]
        model, posthoc_calibration_meta = self._apply_posthoc_calibration(
            model,
            X_train_sel,
            y_train_full,
            seed=int(seed),
            base_descriptor=base_fitted_descriptor,
            selection_identity=fitted_selection_identity,
            backend=str(
                model_cv_meta.get("classification_backend_used", "unknown")
            ),
            fit_resampling_context=fit_resampling_context,
            sample_weight=sample_weight_train,
        )
        if bool(
            posthoc_calibration_meta.get(
                "classifier_posthoc_calibration_sample_weight_consumed", False
            )
        ):
            self._sample_weight_provenance[
                "sample_weight_posthoc_calibration_consumed"
            ] = True
        if bool(posthoc_calibration_meta.get("classifier_posthoc_calibration_applied", False)):
            model_name = f"{model_name}_calibrated_{posthoc_calibration_meta.get('classifier_posthoc_calibration_method', 'sigmoid')}"
        final_fitted_descriptor = self._inspect_selected_classifier(
            model,
            final_X_train,
            model_cv_meta=model_cv_meta,
            effective_model_name=model_name,
            requested_device=base_fitted_descriptor.requested_device,
            sample_weight_requested=final_sample_weight is not None,
            sample_weight_routed_observation=str(
                posthoc_calibration_meta.get(
                    "classifier_posthoc_calibration_sample_weight_route",
                    final_weight_route,
                )
            ),
        )
        fitted_descriptor_meta = self._fitted_descriptor_metadata(
            base_descriptor=base_fitted_descriptor,
            final_descriptor=final_fitted_descriptor,
        )
        if (
            isinstance(model, VotingClassifier)
            and str(getattr(model, "voting", "")).lower() == "soft"
            and not final_fitted_descriptor.probability_matrix_available
        ):
            raise RuntimeError(
                "soft_vote_probability_conformance_failed:"
                + str(final_fitted_descriptor.matrix_reason)
            )
        y_pred = model.predict(X_test_sel)

        bal_acc = self._safe_balanced_accuracy(
            y_test, y_pred, sample_weight=sample_weight_test
        )
        macro_f1 = self._safe_macro_f1(
            y_test, y_pred, sample_weight=sample_weight_test
        )
        _log_loss_val, log_loss_meta = self._safe_log_loss_with_meta(
            model,
            X_test_sel,
            y_test,
            final_fitted_descriptor,
            sample_weight=sample_weight_test,
        )
        calibration_eval_meta: Dict[str, Any] = {
            "calibration_reporting_enabled": bool(getattr(self.config, "calibration_reporting_enabled", False)),
            "calibration_metrics_available": False,
            "calibration_brier": float("nan"),
            "calibration_ece": float("nan"),
            "calibration_n_eval": 0,
            "calibration_n_classes": 0,
            "calibration_skip_reason": "disabled",
            "calibration_probability_kind": (
                final_fitted_descriptor.fitted_probability_kind.value
            ),
            "calibration_probability_source": str(
                final_fitted_descriptor.probability_source
            ),
            "calibration_class_order": [
                value.to_dict() for value in final_fitted_descriptor.class_order
            ],
            "calibration_class_alignment": "unobserved",
        }
        if bool(getattr(self.config, "calibration_reporting_enabled", False)) or bool(
            posthoc_calibration_meta.get("classifier_posthoc_calibration_enabled", False)
        ):
            calibration_eval_meta.update(
                self._safe_probability_calibration_metrics(
                model,
                X_test_sel,
                y_test,
                final_fitted_descriptor,
                sample_weight=sample_weight_test,
                )
            )
        roc_meta = self._safe_roc_auc_bundle(
            model=model,
            X_eval=X_test_sel,
            y_true=y_test,
            y_pred=y_pred,
            sample_weight=sample_weight_test,
        )
        roc_curves_by_method = self._collect_roc_curves_by_method(
            model=model,
            model_name=str(model_name),
            X_eval=X_test_sel,
            y_true=y_test,
            y_pred=y_pred,
            root_meta=roc_meta,
            sample_weight=sample_weight_test,
        )
        cls_cfg = self._classification_cfg()
        conformal_meta: Dict[str, Any] = {
            "classifier_conformal_enabled": bool(getattr(cls_cfg, "conformal_enabled", False)),
            "classifier_conformal_method": str(
                getattr(cls_cfg, "conformal_method", "split") or "split"
            ).strip().lower(),
            "classifier_conformal_applied": False,
            "classifier_conformal_skip_reason": "disabled",
            "classifier_conformal_alpha": float(getattr(cls_cfg, "conformal_alpha", 0.10) or 0.10),
            "classifier_conformal_calibration_fraction": float(
                getattr(cls_cfg, "conformal_calibration_fraction", 0.25) or 0.25
            ),
            "classifier_conformal_min_calibration": int(
                getattr(cls_cfg, "conformal_min_calibration", 20) or 20
            ),
            "classifier_conformal_calibration_size": 0,
            "classifier_conformal_fit_size": 0,
            "classifier_conformal_qhat": float("nan"),
            "classifier_conformal_threshold": float("nan"),
            "classifier_conformal_set_size_mean": float("nan"),
            "classifier_conformal_set_size_median": float("nan"),
            "classifier_conformal_singleton_rate": float("nan"),
            "classifier_conformal_empty_set_rate": float("nan"),
            "classifier_conformal_coverage": float("nan"),
            "classifier_conformal_classes": [],
            "classifier_conformal_prediction_sets": [],
            "classifier_conformal_model_probability_kind": (
                final_fitted_descriptor.fitted_probability_kind.value
            ),
            "classifier_conformal_conformity_kind": "unavailable",
            "classifier_conformal_score_source": "unavailable",
            "classifier_conformal_calibration_score_source": "unavailable",
            "classifier_conformal_evaluation_score_source": "unavailable",
            "classifier_conformal_class_order": [],
            "classifier_conformal_source_consistent": False,
            "classifier_conformal_probability_required": False,
            "classifier_conformal_probability_claim": False,
            "classifier_conformal_used_predict_proba": False,
            "classifier_conformal_model_supports_predict_proba": False,
            "classifier_conformal_source_errors": {},
            "classifier_conformal_mapie_enabled": False,
            "classifier_conformal_mapie_applied": False,
            "classifier_conformal_mapie_skip_reason": "not_requested",
            "classifier_conformal_mapie_method": "none",
            "classifier_conformal_mapie_alpha": float("nan"),
            "classifier_conformal_mapie_set_size_mean": float("nan"),
            "classifier_conformal_mapie_set_size_median": float("nan"),
            "classifier_conformal_mapie_singleton_rate": float("nan"),
            "classifier_conformal_mapie_empty_set_rate": float("nan"),
            "classifier_conformal_mapie_coverage": float("nan"),
            "classifier_conformal_mapie_classes": [],
            "classifier_conformal_mapie_prediction_sets": [],
            "classifier_conformal_mapie_probability_requirement": (
                ProbabilityRequirement.MATRIX.value
            ),
            "classifier_conformal_mapie_probability_kind": (
                final_fitted_descriptor.fitted_probability_kind.value
            ),
            "classifier_conformal_mapie_probability_source": str(
                final_fitted_descriptor.probability_source
            ),
            "classifier_conformal_mapie_probability_admitted": False,
            "classifier_conformal_mapie_probability_reason": "not_requested",
            "classifier_conformal_mapie_class_order": [],
        }
        if bool(getattr(cls_cfg, "conformal_enabled", False)) and sample_weight_train is not None:
            # Split/APS/RAPS refit internally without a weighted contract.  Do
            # not present an unweighted set as a weighted decision artifact.
            conformal_meta["classifier_conformal_skip_reason"] = (
                "sample_weight_unsupported"
            )
        elif bool(getattr(cls_cfg, "conformal_enabled", False)):
            structured_conformal = bool(
                isinstance(fit_resampling_context, FitResamplingContext)
                and fit_resampling_context.policy.kind != "iid"
            )
            split_calibration_indices = None
            if structured_conformal:
                n_conformal = int(np.asarray(y_train_full).ravel().size)
                n_conformal_classes = len(
                    {
                        typed_scalar_key(value)
                        for value in np.asarray(
                            y_train_full, dtype=object
                        ).ravel().tolist()
                    }
                )
                split_min_cal = int(
                    max(2, getattr(cls_cfg, "conformal_min_calibration", 20) or 20)
                )
                split_min_required = int(
                    max(
                        split_min_cal + n_conformal_classes,
                        2 * n_conformal_classes + 2,
                    )
                )
                if n_conformal >= split_min_required:
                    split_cal_size = int(
                        max(
                            split_min_cal,
                            round(
                                float(
                                    getattr(
                                        cls_cfg,
                                        "conformal_calibration_fraction",
                                        0.25,
                                    )
                                    or 0.25
                                )
                                * n_conformal
                            ),
                        )
                    )
                    split_cal_size = int(
                        min(
                            split_cal_size,
                            n_conformal - max(2, n_conformal_classes),
                        )
                    )
                    if split_cal_size >= split_min_cal:
                        split_plan = resolve_holdout(
                            fit_resampling_context,
                            np.asarray(y_train_full).ravel(),
                            seed=int(seed),
                            train_size=int(n_conformal - split_cal_size),
                            purpose="classifier_conformal_split",
                        )
                        split_calibration_indices = (
                            split_plan.primary.train_indices,
                            split_plan.primary.test_indices,
                        )
                        self._active_resampling_plans[
                            "classifier_conformal_split"
                        ] = split_plan.to_metadata()
            try:
                split_meta = compute_split_conformal_sets(
                    model=model,
                    X_train=np.asarray(X_train_sel, dtype=float),
                    y_train=np.asarray(y_train_full).ravel(),
                    X_eval=np.asarray(X_test_sel, dtype=float),
                    y_eval=np.asarray(y_test).ravel(),
                    alpha=float(getattr(cls_cfg, "conformal_alpha", 0.10) or 0.10),
                    calibration_fraction=float(
                        getattr(cls_cfg, "conformal_calibration_fraction", 0.25) or 0.25
                    ),
                    min_calibration=int(getattr(cls_cfg, "conformal_min_calibration", 20) or 20),
                    seed=int(seed),
                    include_prediction_sets=bool(getattr(cls_cfg, "conformal_output_sets", False)),
                    include_score_source=True,
                    classifier_identity=selection_identity,
                    classifier_backend=str(
                        model_cv_meta.get("classification_backend_used", "unknown")
                    ),
                    calibration_indices=split_calibration_indices,
                )
                conformal_meta.update(split_meta)
            except Exception as exc:
                conformal_meta["classifier_conformal_applied"] = False
                conformal_meta["classifier_conformal_skip_reason"] = str(type(exc).__name__)
                conformal_meta["classifier_conformal_prediction_sets"] = []

            # VAL12_Suggestions §2.3: MAPIE APS/RAPS/cross conformal (opt-in).
            _conformal_method = str(getattr(cls_cfg, "conformal_method", "split") or "split").strip().lower()
            if _conformal_method in {"aps", "raps", "cross"}:
                mapie_calibration_indices = None
                if structured_conformal and _conformal_method in {"aps", "raps"}:
                    mapie_n = int(np.asarray(y_train_full).ravel().size)
                    mapie_classes = n_conformal_classes
                    mapie_cal_size = int(max(20, round(0.25 * mapie_n)))
                    mapie_cal_size = int(
                        min(mapie_cal_size, mapie_n - max(2, mapie_classes))
                    )
                    if mapie_cal_size >= mapie_classes and mapie_cal_size >= 10:
                        mapie_plan = resolve_holdout(
                            fit_resampling_context,
                            np.asarray(y_train_full).ravel(),
                            seed=int(seed),
                            train_size=int(mapie_n - mapie_cal_size),
                            purpose="classifier_conformal_mapie",
                        )
                        mapie_calibration_indices = (
                            mapie_plan.primary.train_indices,
                            mapie_plan.primary.test_indices,
                        )
                        self._active_resampling_plans[
                            "classifier_conformal_mapie"
                        ] = mapie_plan.to_metadata()
                try:
                    mapie_meta = compute_mapie_conformal_sets(
                        model=model,
                        X_train=np.asarray(X_train_sel, dtype=float),
                        y_train=np.asarray(y_train_full).ravel(),
                        X_eval=np.asarray(X_test_sel, dtype=float),
                        y_eval=np.asarray(y_test).ravel(),
                        alpha=float(getattr(cls_cfg, "conformal_alpha", 0.10) or 0.10),
                        method=_conformal_method,
                        seed=int(seed),
                        include_prediction_sets=bool(getattr(cls_cfg, "conformal_output_sets", False)),
                        classifier_descriptor=final_fitted_descriptor,
                        classifier_identity=selection_identity,
                        classifier_backend=str(
                            model_cv_meta.get(
                                "classification_backend_used", "unknown"
                            )
                        ),
                        calibration_indices=mapie_calibration_indices,
                        structured_resampling=structured_conformal,
                    )
                    conformal_meta.update(mapie_meta)
                except Exception as exc:
                    conformal_meta["classifier_conformal_mapie_applied"] = False
                    conformal_meta["classifier_conformal_mapie_skip_reason"] = str(type(exc).__name__)

        selected_indices = candidate.get("selected_indices")
        if selected_indices is None:
            selected_indices = np.arange(X_train_sel.shape[1], dtype=int)

        accuracy = (
            float(accuracy_score(y_test, y_pred))
            if sample_weight_test is None
            else float(accuracy_score(y_test, y_pred, sample_weight=sample_weight_test))
        )
        out: Dict[str, Any] = {
            "accuracy": accuracy,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "log_loss": _log_loss_val,
            "hybrid_score": float(0.6 * bal_acc + 0.4 * macro_f1),
            "roc_auc": float(roc_meta.get("roc_auc", float("nan"))),
            "roc_curve_type": str(roc_meta.get("roc_curve_type", "unavailable")),
            "roc_auc_source": str(roc_meta.get("roc_auc_source", "unavailable")),
            "roc_curve_points": tuple(roc_meta.get("roc_curve_points", tuple()) or tuple()),
            "roc_curves_by_method": dict(roc_curves_by_method),
            "selected_features": int(X_train_sel.shape[1]),
            "selected_indices": tuple(int(i) for i in np.asarray(selected_indices, dtype=int).tolist()),
            "model_name": str(model_name),
            "effective_enabled_methods": tuple(str(m) for m in candidate.get("enabled_methods") or tuple(self.config.enabled_methods)),
            "requested_enabled_methods": tuple(
                str(m)
                for m in candidate.get("requested_enabled_methods")
                or candidate.get("enabled_methods")
                or tuple(self.config.enabled_methods)
            ),
            "enabled_methods_source": str(candidate.get("enabled_methods_source", "config")),
            "feature_selection_resampling": dict(
                candidate.get("feature_selection_resampling") or {}
            ),
            "sample_weight_provenance": dict(
                getattr(self, "_sample_weight_provenance", {}) or {}
            ),
        }
        out.update(calibration_eval_meta)
        out.update(log_loss_meta)
        out.update(posthoc_calibration_meta)
        out.update(fitted_descriptor_meta)
        out.update(conformal_meta)
        # T-R-272: attach variance floor diagnostics.
        out.update(variance_floor_meta)
        typed_admission = dict(
            getattr(self, "_typed_feature_selector_admission", {}) or {}
        )
        if typed_admission:
            out["typed_feature_selector_admission"] = _json_safe(typed_admission)

        model_cv_meta = candidate.get("model_cv_meta")
        if isinstance(model_cv_meta, dict):
            out.update(model_cv_meta)

        # Optional pairing diagnostics (kept lightweight and JSON-safe).
        pairing_meta = candidate.get("pairing_meta")
        if isinstance(pairing_meta, dict):
            out.update(pairing_meta)

        stage2_ratio_meta = candidate.get("stage2_ratio_meta")
        if isinstance(stage2_ratio_meta, dict):
            out.update(stage2_ratio_meta)


        # Tier-policy metadata (T-P3-002 / T-P3-005)
        for key in (
            "tier_policy_applied",
            "tier_policy_mode",
            "tier_policy_target_tier",
            "tier_policy_resolved_tier",
            "tier_policy_source",
            "tier_policy_enabled_methods_before",
            "tier_policy_enabled_methods_after",
            "tier_policy_meta_features",
        ):
            if key in candidate:
                out[key] = candidate[key]
        for key in (
            "regime_policy_applied",
            "regime_policy_mode",
            "regime_policy_reason",
            "regime_policy_enabled",
            "regime_policy_target_tier",
            "regime_policy_tier",
            "regime_policy_tier_source",
            "regime_policy_tier_meta_features",
            "regime_policy_n_samples",
            "regime_policy_n_features",
            "regime_policy_n_classes",
            "regime_policy_samples_per_class",
            "regime_policy_p_over_n",
            "regime_policy_min_samples_per_class_threshold",
            "regime_policy_low_p_over_n_threshold",
            "regime_policy_trigger_very_hard",
            "regime_policy_trigger_low_p_over_n",
            "regime_policy_enabled_methods_before",
            "regime_policy_enabled_methods_after",
            "regime_policy_enabled_methods_source",
            "regime_policy_bypass_fs",
            "regime_policy_bypass_mode",
            "regime_policy_selector_overrides",
            "selector_overrides_applied",
        ):
            if key in candidate:
                out[key] = candidate[key]
        for key in (
            "importance_uq_enabled",
            "importance_uq_computed",
            "importance_uq_reason",
            "importance_uq_n_folds",
            "importance_uq_unstable_threshold",
            "importance_uq_unstable_feature_count",
            "importance_uq_unstable_feature_indices",
        ):
            if key in candidate:
                out[key] = candidate[key]

        for key in ("fs_selection_summary", "fs_diagnostics", "feature_budget", "selector_time_sec", "fs_cap_applied", "fs_cap_meta"):
            if key in candidate:
                out[key] = candidate[key]

        out["_fitted_selector"] = candidate.get("_fitted_selector")
        out["_selection_result"] = candidate.get("_selection_result")
        out["_fitted_model"] = model
        out["_post_df_summaries"] = list(candidate.get("_post_df_summaries") or [])
        out["_post_df_meta"] = dict(candidate.get("_post_df_meta") or {})
        out["_post_df_time_sec"] = float(candidate.get("_post_df_time_sec", 0.0) or 0.0)
        out["_folding_meta"] = dict(candidate.get("_folding_meta") or {})
        out["_folding_state"] = dict(candidate.get("_folding_state") or {})
        if bool(capture_evaluation_predictions):
            y_capture = tuple(np.asarray(y_test, dtype=object).ravel().tolist())
            pred_capture = tuple(np.asarray(y_pred, dtype=object).ravel().tolist())
            if len(y_capture) != len(pred_capture):
                raise NestedPairingEvaluationError(
                    "nested_pairing_prediction_length_mismatch",
                    "The private nested-evaluation prediction capture is not row aligned.",
                    diagnostics={
                        "y_true_rows": int(len(y_capture)),
                        "y_pred_rows": int(len(pred_capture)),
                    },
                )
            weight_capture = (
                tuple(1.0 for _ in range(len(y_capture)))
                if sample_weight_test is None
                else tuple(
                    float(value)
                    for value in np.asarray(sample_weight_test, dtype=float)
                    .ravel()
                    .tolist()
                )
            )
            if len(weight_capture) != len(y_capture):
                raise NestedPairingEvaluationError(
                    "nested_pairing_prediction_weight_length_mismatch",
                    "The private nested-evaluation weights are not row aligned.",
                    diagnostics={
                        "y_true_rows": int(len(y_capture)),
                        "sample_weight_rows": int(len(weight_capture)),
                    },
                )
            out["_evaluation_prediction_capture"] = {
                "y_true": y_capture,
                "y_pred": pred_capture,
                "sample_weights": weight_capture,
            }

        return out

    @staticmethod
    def _feature_budget_snapshot(candidate, original_indices):
        budget = dict(candidate.get("feature_budget", {}))
        if budget:
            # A projection or a typed expansion can break raw-column identity.
            if len(original_indices) == len(candidate.get("selected_indices", ())):
                budget["retained_indices_original"] = list(original_indices)
                budget["retained_additions_original"] = [
                    original_indices[i] for i in budget["retained_addition_positions"]
                ]
            else:
                budget["retained_indices_original"] = None
                budget["retained_additions_original"] = None
        return {
            "feature_budget": budget,
            "fs_cap_applied": bool(candidate.get("fs_cap_applied", False)),
            "fs_cap_meta": dict(candidate.get("fs_cap_meta", {})),
        }

    def _evaluate_selector_candidate(
        self,
        X_fs: np.ndarray,
        y_fs: np.ndarray,
        X_train_full: np.ndarray,
        X_test_full: np.ndarray,
        y_train_full: np.ndarray,
        seed: int,
        enabled_methods: Sequence[str],
        candidate_name: str,
        dataset_name: str = "",
        selector_overrides: Optional[Dict[str, Any]] = None,
        post_df_source_raw_train: Optional[np.ndarray] = None,
        post_df_source_raw_test: Optional[np.ndarray] = None,
        post_df_source_base_train: Optional[np.ndarray] = None,
        post_df_source_base_test: Optional[np.ndarray] = None,
        post_df_source_space: str = "prefilter_raw",
        native_stage2_context: _NativeCategoricalStage2Context | None = None,
        selector_feature_ids: Optional[Sequence[str]] = None,
        representation_only: bool = False,
    ) -> Dict[str, Any]:
        seed_seq = np.random.SeedSequence(int(seed))
        child_streams = seed_seq.spawn(5)
        selector_seed = int(child_streams[0].generate_state(1, dtype=np.uint32)[0])
        folding_seed = int(child_streams[1].generate_state(1, dtype=np.uint32)[0])
        stage2_seed = int(child_streams[2].generate_state(1, dtype=np.uint32)[0])
        model_seed = int(child_streams[3].generate_state(1, dtype=np.uint32)[0])
        post_df_seed = int(child_streams[4].generate_state(1, dtype=np.uint32)[0])

        requested_enabled_methods = tuple(str(m) for m in enabled_methods)
        admitted_enabled_methods = self._admit_typed_selector_methods(
            requested_enabled_methods,
            source=f"candidate:{candidate_name}",
        )
        selector = self._build_feature_selector(
            seed=selector_seed,
            enabled_methods=admitted_enabled_methods,
            dataset_name=dataset_name,
            selector_overrides=selector_overrides,
        )
        selector.augmentation_ranker = str(getattr(self.config, "fs_augmentation_ranker", "") or "") or None
        selector.augmentation_budget = int(getattr(self.config, "fs_augmentation_budget", 10) or 0)
        selector.augmentation_positive_only = self.config.fs_augmentation_positive_only
        selector_identity_kwargs = {}
        if self.config.fs_correlation_mode == "grouped":
            if selector_feature_ids is None:
                raise ValueError("grouped_selector_identity_or_composition_invalid")
            selector_feature_ids = mapped_ids(selector_feature_ids, np.arange(X_fs.shape[1]), name="classical", output_width=X_fs.shape[1])
            selector.correlation_protected_feature_ids = tuple(
                name for name in self.config.fs_correlation_protected_feature_ids
                if name in selector_feature_ids
            )
            selector_identity_kwargs = {"feature_ids": selector_feature_ids}
        fs_context = getattr(self, "_active_fs_resampling_context", None)
        adapted_scoring = {"copula_knockoff", "nearest_shrunken_centroid", "rfecv", "oaenet", "joint_auc_l1", "iterative_redundancy_pruning", "iterative_redundancy_pruning_bounded", "ova_ensemble", "stability_lasso", "stability_subsample", "subspace_stability", "tigress_stability", "decorrelated_stability", "cluster_stability"}.intersection(admitted_enabled_methods)
        if adapted_scoring:
            scoring_purpose = ("copula_lcd_cv" if "copula_knockoff" in adapted_scoring else
                               "nsc_proxy_cv" if "nearest_shrunken_centroid" in adapted_scoring else
                               "rfecv_tuning_cv" if "rfecv" in adapted_scoring else
                               "oaenet_tuning_cv" if "oaenet" in adapted_scoring else "joint_auc_tuning_cv" if "joint_auc_l1" in adapted_scoring else
                               "iterative_pruning_cv" if "iterative_redundancy_pruning" in adapted_scoring else "iterative_pruning_bounded_cv" if "iterative_redundancy_pruning_bounded" in adapted_scoring else "ova_calibration_cv" if "ova_ensemble" in adapted_scoring else "bootstrap_lasso_cv" if "stability_lasso" in adapted_scoring else "subsample_loss_holdout")
            fit_context = getattr(self, "_active_fit_resampling_context", None)
            if fs_context is not None and getattr(getattr(fs_context, "policy", None), "kind", None) != "iid":
                from tabnetics.feature_selection.scoring_plans import scoring_context
                scoring_context(fs_context, y_fs, getattr(getattr(fs_context, "policy", None), "kind", None), scoring_purpose)
            if ((fs_context is not None and not isinstance(fs_context, FitResamplingContext))
                    or (isinstance(fit_context, FitResamplingContext)
                        and fit_context.policy.kind != "iid"
                        and (fs_context is None or fs_context.policy.kind != fit_context.policy.kind))):
                from tabnetics.feature_selection.scoring_plans import (
                    scoring_contract_violation,
                    scoring_prefix,
                )
                raise scoring_contract_violation(
                    "Structured scoring caller requires its feature-selection row context.",
                    f"{scoring_prefix(scoring_purpose)}_fs_context_missing",
                    scoring_purpose,
                )
        raw_fold_provider = getattr(self, "_raw_fold_input_provider", None)
        if raw_fold_provider is not None and type(raw_fold_provider) is not RawNumericFoldInputProvider:
            from tabnetics.feature_selection.candidate_preparation import (
                FoldCandidateContractError,
            )
            raise FoldCandidateContractError("raw_fold_provider_type_invalid")
        if selector.oracle_fit_mode == "fold_local" and raw_fold_provider is None:
            unsupported = []
            if selector.correlation_mode != "grouped":
                unsupported.append("raw_numeric_input_provider_missing")
            if self.config.apply_cdf_transform and self._df_stage_position() == "before_fs":
                unsupported.append("prefitted_df_features")
            if self.config.use_rank_prefilter:
                unsupported.append("upstream_supervised_prefilter")
            if str(self.config.folding_method).lower() != "none":
                unsupported.append("upstream_folding")
            if self.config.enable_face_domain_projection:
                unsupported.append("upstream_face_projection")
            if unsupported:
                from tabnetics.feature_selection.candidate_preparation import (
                    FoldCandidateContractError,
                )
                raise FoldCandidateContractError(
                    "fold_candidate_upstream_factory_required:" + ",".join(unsupported)
                )
        split_plan_provider = None
        resampling_policy = "iid"
        if isinstance(fs_context, FitResamplingContext):
            resampling_policy = str(fs_context.policy.kind)
            if resampling_policy != "iid":
                if fs_context.n_rows != int(np.asarray(y_fs).ravel().size):
                    raise ResamplingContractError(
                        "Feature-selection context is not aligned with y_fs.",
                        code="context_row_mismatch",
                        diagnostics={
                            "context_rows": fs_context.n_rows,
                            "y_rows": int(np.asarray(y_fs).ravel().size),
                            "callsite": "feature_selector",
                        },
                    )

                rfecv_problem_type = selector.problem_type
                rfecv_inner_splits = selector.inner_cv_splits
                rfecv_inner_repeats = selector.inner_cv_repeats
                ova_calibration_cv = selector.ova_calibration_cv
                from tabnetics.feature_selection.scoring_plans import (
                    bootstrap_lasso_selector_options,
                )
                bootstrap_lasso_options = bootstrap_lasso_selector_options(selector)
                from tabnetics.feature_selection.scoring_plans import (
                    subsample_selector_options,
                )
                subsample_options = subsample_selector_options(selector)
                from tabnetics.feature_selection.scoring_plans import SUBSAMPLE_METHODS
                subsample_seeds = {name: selector._derive_method_seed(name) for name in SUBSAMPLE_METHODS}

                def split_plan_provider(**request):
                    source_rows = request.get("source_row_indices")
                    purpose = request.get("purpose")
                    scoring_request = purpose in {"copula_lcd_cv", "nsc_proxy_cv", "rfecv_tuning_cv", "oaenet_tuning_cv", "joint_auc_tuning_cv", "iterative_pruning_cv", "iterative_pruning_bounded_cv", "ova_calibration_cv", "bootstrap_lasso_cv", "subsample_loss_holdout"}
                    if scoring_request:
                        from tabnetics.feature_selection.scoring_plans import (
                            require_copula_request,
                            require_joint_auc_request,
                            require_matching_scoring_labels,
                            require_nsc_request,
                            require_oaenet_request,
                            require_rfecv_request,
                            scoring_child_context,
                            strict_scoring_rows,
                        )
                        if purpose == "copula_lcd_cv":
                            require_copula_request(request)
                        elif purpose == "subsample_loss_holdout":
                            from tabnetics.feature_selection.scoring_plans import (
                                require_subsample_request,
                            )
                            require_subsample_request(request, rfecv_problem_type, subsample_options)
                            if request["method_seed"] != subsample_seeds[request["origin_method"]]:
                                from tabnetics.feature_selection.scoring_plans import (
                                    scoring_contract_violation,
                                )
                                raise scoring_contract_violation("Subsample method seed differs from pipeline selector.", "subsample_method_seed_mismatch", purpose)
                        elif purpose == "bootstrap_lasso_cv":
                            from tabnetics.feature_selection.scoring_plans import (
                                require_bootstrap_lasso_request,
                            )
                            require_bootstrap_lasso_request(request, rfecv_problem_type, bootstrap_lasso_options)
                        elif purpose == "ova_calibration_cv":
                            from tabnetics.feature_selection.scoring_plans import (
                                require_ova_request,
                            )
                            _, ova_binary = require_ova_request(request, ova_calibration_cv)
                        elif purpose in {"iterative_pruning_cv", "iterative_pruning_bounded_cv"}:
                            from tabnetics.feature_selection.scoring_plans import (
                                require_iterative_request,
                            )
                            require_iterative_request(request, rfecv_problem_type, rfecv_inner_splits, rfecv_inner_repeats)
                        elif purpose == "joint_auc_tuning_cv":
                            require_joint_auc_request(request)
                        elif purpose == "oaenet_tuning_cv":
                            require_oaenet_request(request)
                        elif purpose == "rfecv_tuning_cv":
                            require_rfecv_request(request, rfecv_problem_type,
                                rfecv_inner_splits, rfecv_inner_repeats)
                        else:
                            require_nsc_request(request)
                        if source_rows is not None:
                            source_rows = strict_scoring_rows(source_rows, purpose)
                    request_context = fs_context
                    if source_rows is not None:
                        request_context = (scoring_child_context(fs_context, source_rows, purpose)
                                           if scoring_request else fs_context.take(source_rows))
                    if scoring_request:
                        source_y = y_fs if source_rows is None else np.asarray(y_fs)[list(source_rows)]
                        require_matching_scoring_labels(request["y"], source_y, purpose)
                    if purpose == "subsample_loss_holdout":
                        from tabnetics.pipeline.resampling import (
                            materialize_scoring_holdout,
                            resolve_holdout,
                        )
                        resolved = resolve_holdout(request_context, request["y"], seed=request["seed"],
                            test_size=request["requested_n_validation"] / len(request["y"]), purpose=purpose,
                            supplied_split_id=request["supplied_split_id"] if request_context.policy.kind == "supplied" else None)
                        return materialize_scoring_holdout(request_context, y=request["y"], purpose=purpose,
                            index_pairs=resolved.index_pairs())
                    scoring_y = ova_binary if purpose == "ova_calibration_cv" else request["y"]
                    plan = self._resolve_inner_split_plan(
                        request_context,
                        scoring_y,
                        purpose=str(request["purpose"]),
                        n_splits=int(request["n_splits"]),
                        n_repeats=int(request["n_repeats"]),
                        seed=int(request["seed"] if purpose in {"nsc_proxy_cv", "rfecv_tuning_cv", "oaenet_tuning_cv", "joint_auc_tuning_cv", "iterative_pruning_cv", "iterative_pruning_bounded_cv", "ova_calibration_cv", "bootstrap_lasso_cv", "subsample_loss_holdout"} else selector_seed),
                        stratified=bool(request["stratified"]),
                        shuffle=bool(request.get("shuffle", True)),
                    )
                    if scoring_request:
                        from tabnetics.pipeline.resampling import (
                            materialize_scoring_plan,
                        )
                        return materialize_scoring_plan(
                            request_context, y=scoring_y, purpose=purpose,
                            index_pairs=plan.index_pairs(), expected_n_splits=request["n_splits"] * request["n_repeats"],
                        )
                    return plan

                split_plan_provider.supports_source_row_indices = True

        selector_resampling_kwargs: Dict[str, Any] = {}
        if split_plan_provider is not None or resampling_policy != "iid":
            selector_resampling_kwargs = {
                "resampling_plan_provider": split_plan_provider,
                "resampling_policy": resampling_policy,
                "resampling_context": fs_context,
            }
        selector_start = self._timer()
        selected_fs, selection_result = selector.fit_transform(
            np.asarray(X_fs, dtype=float),
            y_fs,
            n_final_features=int(self.config.n_final_features),
            return_result_object=True,
            **selector_identity_kwargs,
            **selector_resampling_kwargs,
            **({"_fold_input_provider": raw_fold_provider} if raw_fold_provider is not None else {}),
        )

        selector_seconds = self._timer() - selector_start
        selection_config = getattr(selection_result, "config", {})
        if not isinstance(selection_config, Mapping):
            selection_config = {}
        selected_for_guard = np.asarray(
            getattr(selection_result, "selected_feature_indices", tuple())
        ).ravel()
        if bool(
            selection_config.get("selection_aggregation_fail_closed", False)
        ) and selected_for_guard.size == 0:
            candidate_statuses = selection_config.get(
                "selector_candidate_statuses", {}
            )
            if not isinstance(candidate_statuses, Mapping):
                candidate_statuses = {}
            raise IncompleteFeatureSelectionError(
                candidate_name=str(candidate_name),
                selection_aggregation_status=str(
                    selection_config.get(
                        "selection_aggregation_status",
                        "fail_closed_no_eligible_selector_evidence",
                    )
                ),
                selector_candidate_statuses=candidate_statuses,
                selected_feature_count=int(selected_for_guard.size),
            )

        X_train_sel = selector.transform(np.asarray(X_train_full, dtype=float), **selector_identity_kwargs)
        X_test_sel = selector.transform(np.asarray(X_test_full, dtype=float), **selector_identity_kwargs)

        # --- Post-FS feature count safety cap (VAL12_Suggestions) ---
        _fs_cap_applied = False
        _n_train = np.asarray(X_train_sel).shape[0]
        _n_sel = np.asarray(X_train_sel).shape[1]
        _fs_max = int(min(
            max(1, _n_train * self.config.fs_max_selected_features_ratio),
            max(1, self.config.fs_max_selected_features_cap),
        ))
        cap_details = {}
        if _n_sel > _fs_max:
            if self.config.fs_cap_ranking == "pair_coverage":
                from tabnetics.feature_selection import PairCoverageSelector

                # Stay inside the selector's training partition. Stage 2 can
                # have additional rows whose labels are unavailable here.
                cap_start = self._timer()
                ranker = PairCoverageSelector(_fs_max).fit(selected_fs, y_fs)
                _keep_cols = ranker.get_support(indices=True)
                selector_seconds += self._timer() - cap_start
                cap_details = {
                    "ranking": "pair_coverage",
                    "fit_rows": len(y_fs),
                    "greedy_positions_pre_cap": ranker.selection_order_.tolist(),
                    "pair_cap": ranker.pair_cap_,
                    "coverage": ranker.coverage_,
                    "coverage_upper_bound": ranker.coverage_upper_bound_,
                }
            else:
                # Rank features by importance and keep top-k.
                _imp: Dict[int, float] = {}
                if selection_result is not None:
                    _imp = dict(getattr(selection_result, "feature_importance_mean", {}) or {})
                if _imp:
                    # Importance keys are indices into original feature space;
                    # map them to column positions in X_train_sel via selected indices.
                    _sel_idx = selector.get_selected_features_indices()
                    if _sel_idx is not None:
                        _sel_idx = np.asarray(_sel_idx, dtype=int)
                        _scores = np.array(
                            [float(_imp.get(int(orig), 0.0)) for orig in _sel_idx],
                            dtype=float,
                        )
                    else:
                        _scores = np.zeros(_n_sel, dtype=float)
                else:
                    # No importance available — use variance as proxy.
                    _scores = np.var(np.asarray(X_train_sel, dtype=float), axis=0)
                _keep_cols = np.argsort(_scores)[::-1][:_fs_max]
            _keep_cols = np.sort(_keep_cols)  # preserve original order
            X_train_sel = np.asarray(X_train_sel, dtype=float)[:, _keep_cols]
            X_test_sel = np.asarray(X_test_sel, dtype=float)[:, _keep_cols]
            _fs_cap_applied = True
            logger.warning(
                "Post-FS cap truncation applied (candidate=%s, seed=%d): selected=%d -> kept=%d "
                "(n_train=%d, ratio=%.3f, cap=%d).",
                str(candidate_name),
                int(seed),
                int(_n_sel),
                int(_fs_max),
                int(_n_train),
                float(self.config.fs_max_selected_features_ratio),
                int(self.config.fs_max_selected_features_cap),
            )
        # --- end safety cap ---

        selector_selected_indices = selector.get_selected_features_indices()
        if selector_selected_indices is None:
            selector_selected_indices = np.arange(_n_sel, dtype=int)
        selector_selected_indices = np.asarray(selector_selected_indices, dtype=int).ravel()
        augmentation = dict(getattr(selector, "augmentation_diagnostics_", None) or {})
        n_added = int(augmentation.get("n_added", 0))
        augmentation_reason = augmentation.get("reason") or ("added" if n_added else "no_additions")
        if self.config.fs_correlation_mode == "grouped":
            augmentation_reason = "grouped_correlation"
        elif not augmentation:
            augmentation_reason = "selector_skipped_slot"
        core_count = _n_sel - n_added
        # The selector appends classical additions to the core. Slot diagnostics
        # use the correlation-filtered axis, so identify additions by output position.
        positions = _keep_cols if _fs_cap_applied else np.arange(_n_sel)
        addition_positions = np.flatnonzero(positions >= core_count)
        admitted_indices = selector_selected_indices[core_count:]
        selector_selected_indices = selector_selected_indices[positions]
        selected_indices = selector_selected_indices
        fitted_selector: Any = selector
        if _fs_cap_applied:
            # The cap is applied after the base selector.  Persist a selector
            # in the pre-selector coordinate system so inference replays the
            # retained columns rather than the uncapped selector output.
            fitted_selector = self._fixed_selector(
                selector_selected_indices,
                base_selector=selector,
            )

        native_stage2_route: Dict[str, Any] = {}
        if native_stage2_context is not None:
            X_train_stage2, X_test_stage2, selected_native_record = (
                native_stage2_context.selected_views(selected_indices)
            )
            selected_categorical_columns = tuple(
                str(value)
                for value in selected_native_record.get(
                    "selected_categorical_columns", tuple()
                )
            )
            model, model_name, cv_score, cv_std, cv_n, cv_meta = (
                fit_native_categorical_stage2_singleton(
                    adapter=native_stage2_context.adapter,
                    X_train=X_train_stage2,
                    y_train=y_train_full,
                    categorical_columns=selected_categorical_columns,
                    seed=int(model_seed),
                    fold_view_factory=native_stage2_context.fold_view_factory(
                        selected_numeric_positions=selected_native_record[
                            "selected_numeric_positions"
                        ],
                    ),
                    cv_splits=5,
                    max_train_test_gap=float(
                        getattr(
                            self._classification_cfg(),
                            "stage2_max_train_test_gap",
                            0.0,
                        )
                        or 0.0
                    ),
                    n_jobs=resolve_sklearn_n_jobs(
                        getattr(self.config, "n_jobs", 1)
                    ),
                )
            )
            post_df_summaries = []
            post_df_meta = {
                "transform_time_sec": 0.0,
                "n_fitted": 0,
                "n_transformed": 0,
                "n_rejected": 0,
                "n_skipped_unreliable": 0,
                "n_skipped_block_cv": 0,
                "n_downweighted": 0,
                "mean_stability_weight": float("nan"),
                "cdf_block_gating_time_sec": 0.0,
                "cdf_block_gating_budget_hit": False,
                "cdf_block_gating_blocks_evaluated": 0,
                "cdf_block_gating_blocks_applied": 0,
                "native_stage2_transform_bypass": "admitted_native_dataframe",
            }
            post_df_time_sec = 0.0
            folding_meta = {"folding_applied": False, "reason": "native_stage2_disabled"}
            folding_state = {}
            stage2_ratio_meta = {
                "stage2_ratio_augmentation_enabled": False,
                "stage2_ratio_features_applied": False,
                "stage2_ratio_features_reason": "native_stage2_disabled",
                "stage2_ratio_selection_method": "unavailable",
                "stage2_ratio_max_features": 0,
                "stage2_ratio_epsilon": float(
                    getattr(self._classification_cfg(), "stage2_ratio_epsilon", 1e-6)
                    or 1e-6
                ),
                "stage2_ratio_pool_size_effective": 0,
                "stage2_ratio_pairs_considered": 0,
                "stage2_ratio_features_added": 0,
                "stage2_ratio_feature_start_index": int(X_train_stage2.shape[1]),
                "stage2_ratio_pairs": [],
            }
            native_stage2_route = {
                "schema_version": "1.0",
                "enabled": True,
                "status": "cv_complete_final_fit_pending",
                "canonical_name": native_stage2_context.classifier_name,
                "adapter_identity": native_stage2_context.adapter.adapter_identity,
                "resolved_capabilities": dict(
                    native_stage2_context.resolved_capabilities
                ),
                **dict(selected_native_record),
                "cv_score": float(cv_score) if np.isfinite(cv_score) else float("nan"),
                "cv_score_std": float(cv_std) if np.isfinite(cv_std) else float("nan"),
                "cv_n_splits": int(cv_n),
                "cv_preprocessor_scope": str(
                    dict(cv_meta or {})
                    .get("native_categorical_stage2", {})
                    .get("cv_preprocessor_scope", "unavailable")
                ),
                "cv_fold_views": list(
                    dict(cv_meta or {})
                    .get("native_categorical_stage2", {})
                    .get("cv_fold_views", [])
                    or []
                ),
            }
        else:
            suffix = self._fit_numeric_suffix(
                selected_train=X_train_sel, selected_apply=X_test_sel,
                selected_indices=selected_indices, y_train=y_train_full,
                post_df_seed=post_df_seed, folding_seed=folding_seed, stage2_seed=stage2_seed,
                source_space=post_df_source_space,
                source_raw_train=post_df_source_raw_train,
                source_raw_apply=post_df_source_raw_test,
                source_base_train=post_df_source_base_train,
                source_base_apply=post_df_source_base_test,
            )
            if representation_only:
                return {"selected_indices": selected_indices, "numeric_suffix": suffix}
            X_train_stage2, X_test_stage2 = suffix.train, suffix.apply
            post_df_summaries, post_df_meta = suffix.summaries, suffix.metadata
            post_df_time_sec = suffix.distribution_seconds
            folding_meta, folding_state = suffix.folding_metadata, suffix.folding_state
            stage2_ratio_meta = suffix.ratio_metadata

            # T-R-268: when extreme multiclass gate fires, temporarily enable vote_ensemble.
            _restore_vote_ensemble: Optional[bool] = None
            if isinstance(selector_overrides, dict) and selector_overrides.get("include_vote_ensemble_model"):
                cls_cfg_ref = self._classification_cfg()
                _restore_vote_ensemble = cls_cfg_ref.include_vote_ensemble_model
                cls_cfg_ref.include_vote_ensemble_model = True

            model, model_name, cv_score, cv_std, cv_n, cv_meta = self._select_model_via_cv_scored(
                X_train_stage2, y_train_full, model_seed
            )

            # Restore the original vote_ensemble setting.
            if _restore_vote_ensemble is not None:
                try:
                    cls_cfg_ref.include_vote_ensemble_model = _restore_vote_ensemble
                except Exception:
                    pass

        uq_meta = {}
        unstable_indices: List[int] = []
        if selection_result is not None:
            try:
                uq_meta = dict(getattr(selection_result, "importance_uq", {}) or {})
            except Exception:
                uq_meta = {}
            try:
                unstable_indices = [
                    int(i) for i in (getattr(selection_result, "unstable_feature_indices", []) or [])
                ]
            except Exception:
                unstable_indices = []
        unstable_indices = sorted(set(unstable_indices))

        fs_selection_summary: Dict[str, Any] = {}
        fs_diagnostics: Dict[str, Any] = {}
        if selection_result is not None:
            try:
                fs_selection_summary = _json_safe(selection_result.to_summary_dict())
            except Exception:
                fs_selection_summary = {}
            if selector_feature_ids is not None:
                fs_selection_summary["correlation_prefilter"] = _json_safe(selection_result.config["correlation_prefilter"])
            try:
                fs_diagnostics = _json_safe(
                    {
                        "selected_feature_indices": [
                            int(i)
                            for i in np.asarray(
                                getattr(selection_result, "selected_feature_indices", np.array([], dtype=int)),
                                dtype=int,
                            ).ravel().tolist()
                        ],
                        "selected_feature_votes": dict(getattr(selection_result, "selected_feature_votes", {}) or {}),
                        "all_features_info": dict(getattr(selection_result, "all_features_info", {}) or {}),
                        "method_results": dict(getattr(selection_result, "method_results", {}) or {}),
                        "eliminated_features": dict(getattr(selection_result, "eliminated_features", {}) or {}),
                        "feature_importance_mean": dict(
                            getattr(selection_result, "feature_importance_mean", {}) or {}
                        ),
                        "feature_importance_variance": dict(
                            getattr(selection_result, "feature_importance_variance", {}) or {}
                        ),
                        "unstable_feature_indices": [
                            int(i)
                            for i in list(getattr(selection_result, "unstable_feature_indices", []) or [])
                        ],
                        "importance_uq": dict(getattr(selection_result, "importance_uq", {}) or {}),
                        "config": dict(getattr(selection_result, "config", {}) or {}),
                        "mnpo_diagnostics": dict(getattr(selector, "mnpo_diagnostics_", {}) or {}),
                    }
                )
            except Exception:
                fs_diagnostics = {}

        fs_resampling_diag = dict(
            getattr(selector, "resampling_diagnostics_", {}) or {}
        )
        effective_selector_methods = tuple(
            str(method)
            for method in (
                fs_resampling_diag.get("effective_methods")
                or (
                    sorted(getattr(selector, "enabled_methods", ()))
                    if getattr(selector, "enabled_methods", None) is not None
                    else admitted_enabled_methods
                )
            )
        )
        return {
            "candidate_name": str(candidate_name),
            "enabled_methods": effective_selector_methods,
            "requested_enabled_methods": tuple(str(m) for m in requested_enabled_methods),
            "feature_selection_resampling": fs_resampling_diag,
            "X_train_sel": X_train_stage2,
            "X_test_sel": X_test_stage2,
            "selected_indices": tuple(int(i) for i in np.asarray(selected_indices, dtype=int).tolist()),
            "model": model,
            "model_name": str(model_name),
            "model_cv_score": float(cv_score) if np.isfinite(cv_score) else float("nan"),
            "model_cv_score_std": float(cv_std) if np.isfinite(cv_std) else float("nan"),
            "model_cv_score_n_splits": int(cv_n) if int(cv_n) > 0 else 0,
            "model_cv_meta": dict(cv_meta or {}),
            "stage2_ratio_meta": dict(stage2_ratio_meta or {}),
            "seed_schedule": {
                "root_seed": int(seed),
                "selector_seed": int(selector_seed),
                "folding_seed": int(folding_seed),
                "stage2_seed": int(stage2_seed),
                "model_seed": int(model_seed),
                "post_df_seed": int(post_df_seed),
            },
            "selector_overrides_applied": dict(selector_overrides or {}),
            "importance_uq_enabled": bool(uq_meta.get("importance_uq_enabled", False)),
            "importance_uq_computed": bool(uq_meta.get("importance_uq_computed", False)),
            "importance_uq_reason": str(uq_meta.get("importance_uq_reason", "disabled")),
            "importance_uq_n_folds": int(uq_meta.get("importance_uq_n_folds", 0) or 0),
            "importance_uq_unstable_threshold": float(uq_meta.get("unstable_threshold", 0.0) or 0.0),
            "importance_uq_unstable_feature_count": int(len(unstable_indices)),
            "importance_uq_unstable_feature_indices": unstable_indices,
            "fs_selection_summary": dict(fs_selection_summary or {}),
            "fs_diagnostics": dict(fs_diagnostics or {}),
            "native_stage2_route": dict(native_stage2_route or {}),
            "feature_budget": {
                "requested_core": int(self.config.n_final_features),
                "realized_core": int(core_count),
                "augmentation_ranker": self.config.fs_augmentation_ranker,
                "augmentation_budget": int(self.config.fs_augmentation_budget),
                "augmentation_positive_only": self.config.fs_augmentation_positive_only,
                "augmentation_resampling_policy": resampling_policy,
                "augmentation_reason": augmentation_reason,
                "proposal_count": augmentation.get("n_proposals"),
                "admitted_indices_fs_input": admitted_indices.tolist(),
                "retained_addition_positions": addition_positions.tolist(),
                "post_cap_width": int(len(positions)),
                "classifier_input_width": int(X_train_stage2.shape[1]),
                "fs_rows": int(len(y_fs)),
                "train_rows": int(len(y_train_full)),
                "fs_class_counts": {str(k): int(v) for k, v in zip(*np.unique(y_fs, return_counts=True))},
                "train_class_counts": {str(k): int(v) for k, v in zip(*np.unique(y_train_full, return_counts=True))},
            },
            "selector_time_sec": float(selector_seconds),
            "fs_cap_applied": _fs_cap_applied,
            "fs_cap_meta": {
                "original_n_selected": int(_n_sel),
                "max_allowed": int(_fs_max),
                "n_train": int(_n_train),
                "ratio": float(self.config.fs_max_selected_features_ratio),
                "cap": int(self.config.fs_max_selected_features_cap),
                **cap_details,
            },
            "_fitted_selector": fitted_selector,
            "_selection_result": selection_result,
            "_post_df_summaries": list(post_df_summaries or []),
            "_post_df_meta": dict(post_df_meta or {}),
            "_post_df_time_sec": float(post_df_time_sec),
            "_folding_meta": dict(folding_meta or {}),
            "_folding_state": dict(folding_state or {}),
            "_native_stage2_adapter": (
                None
                if native_stage2_context is None
                else native_stage2_context.adapter
            ),
        }

    @staticmethod
    def _fast_univariate_filter(
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        max_k: int = 200,
    ) -> np.ndarray:
        """T-R-269: Fast univariate feature filter for low p/n regime.

        Uses one-way ANOVA F-statistics for each feature (binary and multiclass),
        keeps top min(max_k, p/2) features by F-statistic. O(p) runtime, no
        game-theoretic overhead.
        """
        from scipy import stats as _stats

        X_arr = np.asarray(X_train, dtype=float)
        y_arr = np.asarray(y_train).ravel()
        n_features = X_arr.shape[1] if X_arr.ndim == 2 else 0
        if n_features == 0:
            return np.array([], dtype=int)

        k = int(min(max_k, max(1, n_features // 2)))
        if n_features <= k:
            return np.arange(n_features, dtype=int)

        classes = np.unique(y_arr)
        n_classes = int(classes.size)

        if n_classes < 2:
            return np.arange(min(k, n_features), dtype=int)

        # Compute F-statistics (works for both binary and multiclass)
        try:
            groups = [X_arr[y_arr == c] for c in classes]
            f_stats = np.zeros(n_features, dtype=float)
            for j in range(n_features):
                col_groups = [g[:, j] for g in groups if g.shape[0] > 0]
                # Filter groups with zero variance to avoid NaN
                col_groups = [g for g in col_groups if g.size > 0]
                if len(col_groups) < 2:
                    f_stats[j] = 0.0
                    continue
                try:
                    f_val, _ = _stats.f_oneway(*col_groups)
                    f_stats[j] = float(f_val) if np.isfinite(f_val) else 0.0
                except Exception:
                    f_stats[j] = 0.0
            top_indices = np.argsort(f_stats)[::-1][:k]
            return np.sort(top_indices)
        except Exception:
            # Fallback: keep first k features
            return np.arange(min(k, n_features), dtype=int)

    def _evaluate_selector_bypass_candidate(
        self,
        X_train_full: np.ndarray,
        X_test_full: np.ndarray,
        y_train_full: np.ndarray,
        seed: int,
        enabled_methods: Sequence[str],
        candidate_name: str,
        bypass_mode: str,
        filter_max_k: int = 200,
        dataset_name: str = "",
        post_df_source_raw_train: Optional[np.ndarray] = None,
        post_df_source_raw_test: Optional[np.ndarray] = None,
        post_df_source_base_train: Optional[np.ndarray] = None,
        post_df_source_base_test: Optional[np.ndarray] = None,
        post_df_source_space: str = "prefilter_raw",
        representation_only: bool = False,
    ) -> Dict[str, Any]:
        seed_seq = np.random.SeedSequence(int(seed))
        child_streams = seed_seq.spawn(4)
        if self.config.fs_correlation_mode == "grouped":
            raise ValueError("grouped_selector_bypass_unsupported")
        folding_seed = int(child_streams[0].generate_state(1, dtype=np.uint32)[0])
        stage2_seed = int(child_streams[1].generate_state(1, dtype=np.uint32)[0])
        model_seed = int(child_streams[2].generate_state(1, dtype=np.uint32)[0])
        post_df_seed = int(child_streams[3].generate_state(1, dtype=np.uint32)[0])

        requested_enabled_methods = tuple(str(m) for m in enabled_methods)
        X_train_sel = np.asarray(X_train_full, dtype=float)
        X_test_sel = np.asarray(X_test_full, dtype=float)

        # T-R-269: fast_univariate_filter mode — one-way ANOVA F-statistics
        # to select informative features instead of keeping all features.
        actual_bypass_mode = str(bypass_mode).strip().lower()
        if actual_bypass_mode == "fast_univariate_filter":
            selected_indices = self._fast_univariate_filter(
                X_train_sel, y_train_full, max_k=int(max(1, filter_max_k)),
            )
            X_train_sel = X_train_sel[:, selected_indices]
            X_test_sel = X_test_sel[:, selected_indices]
        else:
            # Legacy all_features fallback
            selected_indices = np.arange(X_train_sel.shape[1], dtype=int)

        if actual_bypass_mode == "fast_univariate_filter":
            # The low-p/n bypass still selects a subset.  Persist those input
            # coordinates instead of using an identity transformer over the
            # already-sliced training matrix.
            fitted_selector: Any = self._fixed_selector(selected_indices)
        else:
            fitted_selector = self._identity_selector(int(X_train_sel.shape[1]))

        suffix = self._fit_numeric_suffix(
            selected_train=X_train_sel, selected_apply=X_test_sel,
            selected_indices=selected_indices, y_train=y_train_full,
            post_df_seed=post_df_seed, folding_seed=folding_seed, stage2_seed=stage2_seed,
            source_space=post_df_source_space,
            source_raw_train=post_df_source_raw_train,
            source_raw_apply=post_df_source_raw_test,
            source_base_train=post_df_source_base_train,
            source_base_apply=post_df_source_base_test,
        )
        if representation_only:
            return {"selected_indices": selected_indices, "numeric_suffix": suffix, "selector_mode": actual_bypass_mode}
        X_train_stage2, X_test_stage2 = suffix.train, suffix.apply
        post_df_summaries, post_df_meta = suffix.summaries, suffix.metadata
        post_df_time_sec = suffix.distribution_seconds
        folding_meta, folding_state = suffix.folding_metadata, suffix.folding_state
        stage2_ratio_meta = suffix.ratio_metadata
        model, model_name, cv_score, cv_std, cv_n, cv_meta = self._select_model_via_cv_scored(
            X_train_stage2, y_train_full, model_seed
        )

        fs_selection_summary = {
            "selection_strategy": "regime_bypass_all_features",
            "regime_policy_bypass_mode": str(bypass_mode),
            "selected_feature_count": int(selected_indices.size),
            "selected_feature_indices": [int(i) for i in selected_indices.tolist()],
            "reason": "low_p_over_n",
        }
        fs_diagnostics = {
            "regime_bypass": True,
            "regime_policy_bypass_mode": str(bypass_mode),
        }

        return {
            "candidate_name": str(candidate_name),
            "enabled_methods": tuple(str(m) for m in requested_enabled_methods),
            "requested_enabled_methods": tuple(str(m) for m in requested_enabled_methods),
            "X_train_sel": X_train_stage2,
            "X_test_sel": X_test_stage2,
            "selected_indices": tuple(int(i) for i in selected_indices.tolist()),
            "model": model,
            "model_name": str(model_name),
            "model_cv_score": float(cv_score) if np.isfinite(cv_score) else float("nan"),
            "model_cv_score_std": float(cv_std) if np.isfinite(cv_std) else float("nan"),
            "model_cv_score_n_splits": int(cv_n) if int(cv_n) > 0 else 0,
            "model_cv_meta": dict(cv_meta or {}),
            "stage2_ratio_meta": dict(stage2_ratio_meta or {}),
            "seed_schedule": {
                "root_seed": int(seed),
                "selector_seed": -1,
                "folding_seed": int(folding_seed),
                "stage2_seed": int(stage2_seed),
                "model_seed": int(model_seed),
                "post_df_seed": int(post_df_seed),
            },
            "selector_overrides_applied": {
                "selection_strategy": "regime_bypass_all_features",
            },
            "importance_uq_enabled": False,
            "importance_uq_computed": False,
            "importance_uq_reason": "selector_bypassed",
            "importance_uq_n_folds": 0,
            "importance_uq_unstable_threshold": 0.0,
            "importance_uq_unstable_feature_count": 0,
            "importance_uq_unstable_feature_indices": [],
            "feature_budget": {
                "requested_core": int(self.config.n_final_features),
                "realized_core": None,
                "augmentation_reason": "selector_bypassed:" + str(bypass_mode),
                "admitted_indices_fs_input": [],
                "retained_addition_positions": [],
                "post_cap_width": int(selected_indices.size),
                "classifier_input_width": int(X_train_stage2.shape[1]),
                "fs_rows": None,
                "train_rows": int(len(y_train_full)),
            },
            "fs_selection_summary": dict(fs_selection_summary),
            "fs_diagnostics": dict(fs_diagnostics),
            "_fitted_selector": fitted_selector,
            "_selection_result": None,
            "_post_df_summaries": list(post_df_summaries or []),
            "_post_df_meta": dict(post_df_meta or {}),
            "_post_df_time_sec": float(post_df_time_sec),
            "_folding_meta": dict(folding_meta or {}),
            "_folding_state": dict(folding_state or {}),
        }

    def _choose_selector_candidate(
        self,
        X_fs: np.ndarray,
        y_fs: np.ndarray,
        X_train_full: np.ndarray,
        X_test_full: np.ndarray,
        y_train_full: np.ndarray,
        seed: int,
        dataset_name: str = "dataset",
        fit_resampling_context: Optional[FitResamplingContext] = None,
        fs_resampling_context: Optional[FitResamplingContext] = None,
        post_df_source_raw_train: Optional[np.ndarray] = None,
        post_df_source_raw_test: Optional[np.ndarray] = None,
        post_df_source_base_train: Optional[np.ndarray] = None,
        post_df_source_base_test: Optional[np.ndarray] = None,
        post_df_source_space: str = "prefilter_raw",
        native_stage2_context: _NativeCategoricalStage2Context | None = None,
        nested_pairing_raw_context: _NestedPairingRawContext | None = None,
        selector_feature_ids: Optional[Sequence[str]] = None,
        representation_only: bool = False,
    ) -> Dict[str, Any]:
        """Choose the selector+classifier pairing candidate, defaulting to the configured selector."""
        self._active_fit_resampling_context = fit_resampling_context
        self._active_fs_resampling_context = fs_resampling_context
        policy = self._resolve_method_policy(
            dataset_name=dataset_name,
            X_ref=X_train_full,
            y_ref=y_train_full,
        )
        if self.config.fs_correlation_mode == "grouped" and bool(policy.get("regime_policy_bypass_fs", False)):
            raise ValueError("grouped_selector_bypass_unsupported")
        configured_methods = tuple(policy.get("enabled_methods", tuple(self.config.enabled_methods)))
        configured_source = str(policy.get("enabled_methods_source", "config"))
        configured_methods = self._admit_typed_selector_methods(
            configured_methods,
            source=configured_source,
        )
        selector_overrides = dict(policy.get("regime_policy_selector_overrides", {}) or {})
        if native_stage2_context is not None:
            if bool(policy.get("regime_policy_bypass_fs", False)) or bool(
                policy.get("tier_policy_applied", False)
            ):
                raise TypedInputCapabilityError(
                    "native_stage2_selector_policy_unsupported",
                    "Native categorical Stage-2 routing refuses selector-policy rewrites before candidate CV.",
                    diagnostics={
                        "regime_policy_bypass_fs": bool(
                            policy.get("regime_policy_bypass_fs", False)
                        ),
                        "tier_policy_applied": bool(
                            policy.get("tier_policy_applied", False)
                        ),
                    },
                )
            out = self._evaluate_selector_candidate(
                selector_feature_ids=selector_feature_ids,
                X_fs=X_fs,
                y_fs=y_fs,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=configured_methods,
                candidate_name="configured_enabled_methods",
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
                native_stage2_context=native_stage2_context,
            )
            out["enabled_methods_source"] = configured_source
            return out
        policy_keys = (
            "tier_policy_applied",
            "tier_policy_mode",
            "tier_policy_target_tier",
            "tier_policy_resolved_tier",
            "tier_policy_source",
            "tier_policy_enabled_methods_before",
            "tier_policy_enabled_methods_after",
            "tier_policy_meta_features",
            "regime_policy_applied",
            "regime_policy_mode",
            "regime_policy_reason",
            "regime_policy_enabled",
            "regime_policy_target_tier",
            "regime_policy_tier",
            "regime_policy_tier_source",
            "regime_policy_tier_meta_features",
            "regime_policy_n_samples",
            "regime_policy_n_features",
            "regime_policy_n_classes",
            "regime_policy_samples_per_class",
            "regime_policy_p_over_n",
            "regime_policy_min_samples_per_class_threshold",
            "regime_policy_low_p_over_n_threshold",
            "regime_policy_trigger_very_hard",
            "regime_policy_trigger_low_p_over_n",
            "regime_policy_enabled_methods_before",
            "regime_policy_enabled_methods_after",
            "regime_policy_enabled_methods_source",
            "regime_policy_bypass_fs",
            "regime_policy_bypass_mode",
            "regime_policy_selector_overrides",
        )

        if nested_pairing_raw_context is not None:
            out = self._choose_nested_selector_candidate(
                raw_context=nested_pairing_raw_context,
                configured_methods=configured_methods,
                X_fs=X_fs,
                y_fs=y_fs,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
            for key in policy_keys:
                if key in policy:
                    out[key] = policy[key]
            return out

        if bool(policy.get("regime_policy_bypass_fs", False)):
            out = self._evaluate_selector_bypass_candidate(
                representation_only=representation_only,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=configured_methods,
                candidate_name="configured_enabled_methods",
                dataset_name=dataset_name,
                bypass_mode=str(policy.get("regime_policy_bypass_mode", "fast_univariate_filter") or "fast_univariate_filter"),
                filter_max_k=int(policy.get("regime_policy_low_p_over_n_filter_max_k", 200) or 200),
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
            out["enabled_methods_source"] = configured_source
            for key in policy_keys:
                if key in policy:
                    out[key] = policy[key]
            return out

        # When tier lockout/routing is applied, force the routed stack directly.
        if bool(policy.get("tier_policy_applied", False)):
            out = self._evaluate_selector_candidate(
                selector_feature_ids=selector_feature_ids,
                X_fs=X_fs,
                y_fs=y_fs,
                representation_only=representation_only,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=configured_methods,
                candidate_name="configured_enabled_methods",
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
            out["enabled_methods_source"] = configured_source
            for key in policy_keys:
                if key in policy:
                    out[key] = policy[key]
            return out

        if not bool(self.config.enable_maqc_pairing):
            out = self._evaluate_selector_candidate(
                selector_feature_ids=selector_feature_ids,
                X_fs=X_fs,
                y_fs=y_fs,
                representation_only=representation_only,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=configured_methods,
                candidate_name="configured_enabled_methods",
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
            out["enabled_methods_source"] = configured_source
            for key in policy_keys:
                if key in policy:
                    out[key] = policy[key]
            return out

        classes, counts = np.unique(np.asarray(y_train_full), return_counts=True)
        if len(classes) < 2 or int(counts.min()) < 2:
            # MAQC pairing relies on downstream CV scores. If CV cannot run due
            # to tiny per-class counts, skip pairing to avoid wasted compute.
            out = self._evaluate_selector_candidate(
                selector_feature_ids=selector_feature_ids,
                X_fs=X_fs,
                y_fs=y_fs,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=configured_methods,
                candidate_name="configured_enabled_methods",
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
            out["enabled_methods_source"] = "maqc_pairing_skipped_no_cv"
            out["pairing_meta"] = {
                "maqc_pairing_enabled": False,
                "maqc_pairing_skipped": True,
                "maqc_pairing_skip_reason": "insufficient_class_counts",
                "maqc_pairing_candidate_count": 0,
                "maqc_pairing_evaluated_count": 0,
                "maqc_pairing_failed_count": 0,
            }
            for key in policy_keys:
                if key in policy:
                    out[key] = policy[key]
            return out

        # Build candidate list from config, but always include the configured
        # enabled_methods so pairing can't accidentally exclude the baseline.
        raw_sets = list(self.config.maqc_pairing_method_sets or ())
        raw_names = list(self.config.maqc_pairing_method_set_names or ())
        if len(raw_names) != len(raw_sets):
            raw_names = [f"candidate_{i}" for i in range(len(raw_sets))]

        raw_sets.append(configured_methods)
        raw_names.append("configured_enabled_methods")

        deduped: List[Tuple[str, Tuple[str, ...]]] = []
        seen: Set[Tuple[str, ...]] = set()
        for name, methods in zip(raw_names, raw_sets):
            methods_t = tuple(str(m) for m in methods)
            require_registered_methods(methods_t)
            if not methods_t or methods_t in seen:
                continue
            deduped.append((str(name), methods_t))
            seen.add(methods_t)

        best: Optional[Dict[str, Any]] = None
        configured_candidate: Optional[Dict[str, Any]] = None
        best_score = -np.inf
        evaluated = 0
        failed = 0

        for cand_name, methods in deduped:
            try:
                cand = self._evaluate_selector_candidate(
                    selector_feature_ids=selector_feature_ids,
                    X_fs=X_fs,
                    y_fs=y_fs,
                    X_train_full=X_train_full,
                    X_test_full=X_test_full,
                    y_train_full=y_train_full,
                    seed=seed,
                    enabled_methods=methods,
                    candidate_name=cand_name,
                    dataset_name=dataset_name,
                    selector_overrides=selector_overrides,
                    post_df_source_raw_train=post_df_source_raw_train,
                    post_df_source_raw_test=post_df_source_raw_test,
                    post_df_source_base_train=post_df_source_base_train,
                    post_df_source_base_test=post_df_source_base_test,
                    post_df_source_space=post_df_source_space,
                )
                evaluated += 1
            except Exception as exc:
                if (isinstance(exc, ResamplingContractError)
                        and exc.diagnostics.get("scoring_consumer") in {"copula_lcd_cv", "nsc_proxy_cv", "rfecv_tuning_cv", "oaenet_tuning_cv", "joint_auc_tuning_cv", "iterative_pruning_cv", "iterative_pruning_bounded_cv", "ova_calibration_cv", "bootstrap_lasso_cv", "subsample_loss_holdout"}):
                    raise
                if selector_feature_ids is not None:
                    raise
                failed += 1
                continue

            score = float(cand.get("model_cv_score", float("nan")))
            score_cmp = score if np.isfinite(score) else -np.inf
            if cand_name == "configured_enabled_methods":
                configured_candidate = cand
            if best is None:
                best = cand
                best_score = score_cmp
            elif score_cmp > best_score:
                best = cand
                best_score = score_cmp

        if best is None:
            # Should be rare: all candidates raised exceptions.
            best = self._evaluate_selector_candidate(
                selector_feature_ids=selector_feature_ids,
                X_fs=X_fs,
                y_fs=y_fs,
                X_train_full=X_train_full,
                X_test_full=X_test_full,
                y_train_full=y_train_full,
                seed=seed,
                enabled_methods=configured_methods,
                candidate_name="configured_enabled_methods",
                dataset_name=dataset_name,
                selector_overrides=selector_overrides,
                post_df_source_raw_train=post_df_source_raw_train,
                post_df_source_raw_test=post_df_source_raw_test,
                post_df_source_base_train=post_df_source_base_train,
                post_df_source_base_test=post_df_source_base_test,
                post_df_source_space=post_df_source_space,
            )
            configured_candidate = best
            best_score = float(best.get("model_cv_score", float("nan")))
        else:
            # If no candidate produced a finite CV score, default to the configured selector
            # to keep behavior predictable.
            has_finite = False
            if np.isfinite(best_score):
                has_finite = True
            if not has_finite and configured_candidate is not None:
                best = configured_candidate
                best_score = float(best.get("model_cv_score", float("nan")))

        raw_best = best

        selected = raw_best
        selected_source = "maqc_pairing"
        reverted = False
        revert_reason = ""

        base_mean = float("nan")
        base_std = float("nan")
        base_n = 0

        best_mean = float(raw_best.get("model_cv_score", float("nan")))
        best_std = float(raw_best.get("model_cv_score_std", float("nan")))
        best_n = int(raw_best.get("model_cv_score_n_splits", 0) or 0)

        improvement = float("nan")
        combined_se = float("nan")

        if configured_candidate is not None:
            base_mean = float(configured_candidate.get("model_cv_score", float("nan")))
            base_std = float(configured_candidate.get("model_cv_score_std", float("nan")))
            base_n = int(configured_candidate.get("model_cv_score_n_splits", 0) or 0)

        abs_thr = float(max(0.0, self.config.maqc_pairing_min_improvement))
        se_mult = float(max(0.0, self.config.maqc_pairing_min_improvement_se_mult))

        if (
            configured_candidate is not None
            and raw_best is not configured_candidate
            and (abs_thr > 0.0 or se_mult > 0.0)
            and np.isfinite(best_mean)
            and np.isfinite(base_mean)
        ):
            improvement = float(best_mean - base_mean)

            base_se = float("nan")
            best_se = float("nan")
            if np.isfinite(base_std) and base_n > 1:
                base_se = float(base_std / float(np.sqrt(float(base_n))))
            if np.isfinite(best_std) and best_n > 1:
                best_se = float(best_std / float(np.sqrt(float(best_n))))

            if np.isfinite(base_se) and np.isfinite(best_se):
                combined_se = float(np.sqrt(base_se * base_se + best_se * best_se))
            elif np.isfinite(base_se):
                combined_se = float(base_se)
            elif np.isfinite(best_se):
                combined_se = float(best_se)

            abs_ok = True
            se_ok = True

            if abs_thr > 0.0 and improvement < abs_thr:
                abs_ok = False
                revert_reason = "below_min_improvement"
            if se_mult > 0.0:
                required = float("inf")
                if np.isfinite(combined_se):
                    required = float(se_mult * combined_se)
                if improvement < required:
                    se_ok = False
                    revert_reason = f"{revert_reason}|below_min_improvement_se".strip("|")

            if not abs_ok or not se_ok:
                selected = configured_candidate
                selected_source = "maqc_pairing_reverted"
                reverted = True

        selected_score = float(selected.get("model_cv_score", float("nan")))
        pairing_meta = {
            "maqc_pairing_enabled": True,
            "maqc_pairing_selected_fs_name": str(selected.get("candidate_name", "")),
            "maqc_pairing_selected_cv_score": float(selected_score) if np.isfinite(selected_score) else float("nan"),
            "maqc_pairing_selected_cv_score_std": float(selected.get("model_cv_score_std", float("nan"))),
            "maqc_pairing_selected_cv_n_splits": int(selected.get("model_cv_score_n_splits", 0) or 0),
            "maqc_pairing_raw_best_fs_name": str(raw_best.get("candidate_name", "")),
            "maqc_pairing_raw_best_cv_score": float(best_mean) if np.isfinite(best_mean) else float("nan"),
            "maqc_pairing_raw_best_cv_score_std": float(best_std) if np.isfinite(best_std) else float("nan"),
            "maqc_pairing_configured_cv_score": float(base_mean) if np.isfinite(base_mean) else float("nan"),
            "maqc_pairing_configured_cv_score_std": float(base_std) if np.isfinite(base_std) else float("nan"),
            "maqc_pairing_improvement": float(improvement) if np.isfinite(improvement) else float("nan"),
            "maqc_pairing_improvement_se": float(combined_se) if np.isfinite(combined_se) else float("nan"),
            "maqc_pairing_min_improvement": float(abs_thr),
            "maqc_pairing_min_improvement_se_mult": float(se_mult),
            "maqc_pairing_reverted": bool(reverted),
            "maqc_pairing_revert_reason": str(revert_reason),
            "maqc_pairing_candidate_count": int(len(deduped)),
            "maqc_pairing_evaluated_count": int(evaluated),
            "maqc_pairing_failed_count": int(failed),
        }


        selected["enabled_methods_source"] = str(selected_source)
        selected["pairing_meta"] = pairing_meta
        for key in policy_keys:
            if key in policy:
                selected[key] = policy[key]
        return selected
