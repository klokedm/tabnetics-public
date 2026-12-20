"""Apply native categorical Stage-2 estimators and record their fitted response."""

from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.metrics import log_loss as sklearn_log_loss

from tabnetics.classification.backends import (
    NativeCategoricalStage2Adapter,
    NativeCategoricalStage2Error,
)
from tabnetics.classification.conformance import ProbabilityRequirement

from ..preprocessing import TypedInputCapabilityError
from .reporting import _json_safe


class NativeClassification:
    """Apply native categorical Stage-2 estimators and record their fitted response."""

    def _finalize_native_categorical_stage2(
        self,
        *,
        candidate: Mapping[str, Any],
        y_train_full: np.ndarray,
        y_test: np.ndarray,
        seed: int,
        variance_floor_meta: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Final-fit the admitted singleton without crossing the numeric bridge."""

        adapter = candidate.get("_native_stage2_adapter")
        if not isinstance(adapter, NativeCategoricalStage2Adapter):
            raise TypedInputCapabilityError(
                "native_stage2_adapter_missing",
                "Native categorical Stage-2 candidate lost its concrete adapter before final fit.",
            )
        route = dict(candidate.get("native_stage2_route") or {})
        if not bool(route.get("enabled", False)):
            raise TypedInputCapabilityError(
                "native_stage2_route_missing",
                "Native categorical Stage-2 finalization requires a persisted candidate route record.",
            )
        X_train_sel = candidate.get("X_train_sel")
        X_test_sel = candidate.get("X_test_sel")
        categorical_columns = tuple(
            str(value) for value in route.get("selected_categorical_columns", ())
        )
        if not categorical_columns:
            raise TypedInputCapabilityError(
                "native_stage2_no_selected_categorical_columns",
                "Native categorical Stage-2 finalization requires selected categorical columns.",
            )
        model = candidate.get("model")
        if model is None:
            raise TypedInputCapabilityError(
                "native_stage2_model_missing",
                "Native categorical Stage-2 candidate did not provide an admitted estimator instance.",
            )
        y_train_arr = np.asarray(y_train_full).ravel()
        y_test_arr = np.asarray(y_test).ravel()
        started = self._timer()
        try:
            adapter.fit(
                model,
                X_train_sel,
                y_train_arr,
                categorical_columns=categorical_columns,
            )
            y_pred = adapter.predict(
                model,
                X_test_sel,
                categorical_columns=categorical_columns,
            )
            proba = adapter.predict_proba(
                model,
                X_test_sel,
                categorical_columns=categorical_columns,
            )
        except NativeCategoricalStage2Error as exc:
            raise TypedInputCapabilityError(
                exc.code,
                str(exc),
                diagnostics=dict(exc.diagnostics),
            ) from exc
        if int(y_pred.size) != int(y_test_arr.size):
            raise TypedInputCapabilityError(
                "native_stage2_final_prediction_row_mismatch",
                "Native categorical Stage-2 final prediction row count is invalid.",
                diagnostics={"expected_rows": int(y_test_arr.size), "observed_rows": int(y_pred.size)},
            )
        classes = np.asarray(getattr(model, "classes_", np.unique(y_train_arr))).ravel()
        probability_reason = "ok"
        probability_available = True
        if (
            proba.ndim != 2
            or int(proba.shape[0]) != int(y_test_arr.size)
            or int(proba.shape[1]) != int(classes.size)
            or not np.all(np.isfinite(proba))
            or np.any(proba < 0.0)
        ):
            probability_available = False
            probability_reason = "native_predict_proba_invalid_shape_or_values"
        elif not np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-6, rtol=1e-6):
            probability_available = False
            probability_reason = "native_predict_proba_not_simplex"

        bal_acc = self._safe_balanced_accuracy(y_test_arr, y_pred)
        macro_f1 = self._safe_macro_f1(y_test_arr, y_pred)
        accuracy = float(accuracy_score(y_test_arr, y_pred))
        log_loss_value = float("nan")
        if probability_available:
            try:
                log_loss_value = float(
                    sklearn_log_loss(y_test_arr, proba, labels=classes)
                )
            except Exception as exc:
                probability_reason = f"log_loss:{type(exc).__name__}"

        roc_meta: Dict[str, Any] = {
            "roc_auc": float("nan"),
            "roc_curve_type": "unavailable",
            "roc_auc_source": "native_predict_proba",
            "roc_curve_points": tuple(),
            "roc_curve_ova": {},
            "roc_auc_macro_ovr": float("nan"),
            "roc_auc_micro_ovr": float("nan"),
            "roc_auc_weighted_ovr": float("nan"),
            "roc_metric_capabilities": {
                "has_predict_proba": True,
                "has_decision_function": False,
                "supports_hard_vote_fraction": False,
                "supports_predicted_label_fallback": False,
                "selected_source": "native_predict_proba",
            },
        }
        if probability_available:
            try:
                observed_classes = np.unique(y_test_arr)
                if observed_classes.size == 2:
                    positive = observed_classes[1]
                    matching = np.where(classes == positive)[0]
                    if matching.size == 1:
                        score_vec = np.asarray(proba[:, int(matching[0])], dtype=float)
                        y_positive = np.asarray(y_test_arr == positive, dtype=int)
                        auc = float(roc_auc_score(y_positive, score_vec))
                        fpr, tpr, _ = roc_curve(y_positive, score_vec)
                        points = self._downsample_roc_curve_points(fpr, tpr)
                        roc_meta.update(
                            {
                                "roc_auc": auc,
                                "roc_curve_type": "binary",
                                "roc_curve_points": points,
                                "roc_auc_macro_ovr": auc,
                                "roc_auc_micro_ovr": auc,
                                "roc_auc_weighted_ovr": auc,
                                "roc_curve_ova": {
                                    str(positive): {
                                        "roc_auc": auc,
                                        "roc_curve_points": [
                                            [float(point[0]), float(point[1])]
                                            for point in points
                                        ],
                                    }
                                },
                            }
                        )
                elif observed_classes.size > 2 and set(observed_classes.tolist()) == set(classes.tolist()):
                    auc = float(
                        roc_auc_score(
                            y_test_arr,
                            proba,
                            labels=classes,
                            average="macro",
                            multi_class="ovr",
                        )
                    )
                    roc_meta.update(
                        {
                            "roc_auc": auc,
                            "roc_curve_type": "ovr_macro",
                            "roc_auc_macro_ovr": auc,
                        }
                    )
            except Exception:
                pass

        model_cv_meta = dict(candidate.get("model_cv_meta") or {})
        model_cv_meta["classification_stage2_wall_seconds"] = float(
            max(0.0, self._timer() - started)
        )
        selection_identity = dict(
            model_cv_meta.get("classification_selected_identity") or {}
        )
        model_name = str(candidate.get("model_name") or adapter.canonical_name)
        base_descriptor = self._inspect_selected_classifier(
            model,
            None,
            model_cv_meta=model_cv_meta,
            effective_model_name=model_name,
            sample_weight_requested=False,
            sample_weight_routed_observation="native_dataframe_unweighted",
        )
        final_descriptor = self._inspect_selected_classifier(
            model,
            None,
            model_cv_meta=model_cv_meta,
            effective_model_name=model_name,
            requested_device=base_descriptor.requested_device,
            sample_weight_requested=False,
            sample_weight_routed_observation="native_dataframe_unweighted",
        )
        descriptor_meta = self._fitted_descriptor_metadata(
            base_descriptor=base_descriptor,
            final_descriptor=final_descriptor,
        )
        route.update(
            {
                "status": "final_fit_predict_proba_complete",
                "final_fit_rows": int(y_train_arr.size),
                "final_predict_rows": int(y_test_arr.size),
                "final_predict_proba_rows": int(proba.shape[0])
                if proba.ndim == 2
                else 0,
                "final_probability_validation": probability_reason,
                "final_model_name": model_name,
            }
        )

        log_loss_meta = {
            "log_loss_available": bool(
                probability_available and np.isfinite(log_loss_value)
            ),
            "log_loss_skip_reason": "ok"
            if probability_available and np.isfinite(log_loss_value)
            else probability_reason,
            "log_loss_reason": "native_predict_proba",
            "log_loss_requirement": ProbabilityRequirement.MATRIX.value,
            "log_loss_probability_kind": "native",
            "log_loss_probability_source": "native_dataframe_predict_proba",
            "log_loss_class_order": [str(value) for value in classes.tolist()],
            "log_loss_class_alignment": "native_adapter_checked",
        }
        calibration_meta = {
            "calibration_reporting_enabled": False,
            "calibration_metrics_available": False,
            "calibration_brier": float("nan"),
            "calibration_ece": float("nan"),
            "calibration_n_eval": 0,
            "calibration_n_classes": 0,
            "calibration_skip_reason": "native_stage2_disabled_by_contract",
            "calibration_probability_kind": "native",
            "calibration_probability_source": "native_dataframe_predict_proba",
            "calibration_class_order": [str(value) for value in classes.tolist()],
            "calibration_class_alignment": "native_adapter_checked",
            "calibration_sample_weight_consumed": False,
        }
        posthoc_meta = {
            "classifier_posthoc_calibration_enabled": False,
            "classifier_posthoc_calibration_applied": False,
            "classifier_posthoc_calibration_method": "disabled",
            "classifier_posthoc_calibration_fraction": 0.0,
            "classifier_posthoc_calibration_min_calibration": 0,
            "classifier_posthoc_calibration_refinement_stopping": False,
            "classifier_posthoc_calibration_skip_reason": "native_stage2_disabled_by_contract",
            "classifier_posthoc_calibration_size": 0,
            "classifier_posthoc_calibration_fit_size": int(y_train_arr.size),
            "classifier_posthoc_calibration_sample_weight_requested": False,
            "classifier_posthoc_calibration_sample_weight_consumed": False,
            "classifier_posthoc_calibration_sample_weight_route": "not_requested",
        }
        conformal_meta = {
            "classifier_conformal_enabled": False,
            "classifier_conformal_applied": False,
            "classifier_conformal_skip_reason": "native_stage2_disabled_by_contract",
            "classifier_conformal_method": "disabled",
            "classifier_conformal_alpha": float("nan"),
            "classifier_conformal_calibration_fraction": float("nan"),
            "classifier_conformal_min_calibration": 0,
            "classifier_conformal_calibration_size": 0,
            "classifier_conformal_fit_size": 0,
            "classifier_conformal_prediction_sets": [],
        }
        out: Dict[str, Any] = {
            "accuracy": accuracy,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "log_loss": log_loss_value,
            "hybrid_score": float(0.6 * bal_acc + 0.4 * macro_f1),
            "roc_auc": float(roc_meta["roc_auc"]),
            "roc_curve_type": str(roc_meta["roc_curve_type"]),
            "roc_auc_source": str(roc_meta["roc_auc_source"]),
            "roc_curve_points": tuple(roc_meta["roc_curve_points"]),
            "roc_curves_by_method": {
                model_name: self._serialize_roc_meta(roc_meta)
            },
            "selected_features": int(X_train_sel.shape[1]),
            "selected_indices": tuple(
                int(value)
                for value in np.asarray(
                    candidate.get("selected_indices", tuple()), dtype=int
                ).ravel().tolist()
            ),
            "model_name": model_name,
            "effective_enabled_methods": tuple(
                str(value)
                for value in candidate.get("enabled_methods")
                or tuple(self.config.enabled_methods)
            ),
            "requested_enabled_methods": tuple(
                str(value)
                for value in candidate.get("requested_enabled_methods")
                or candidate.get("enabled_methods")
                or tuple(self.config.enabled_methods)
            ),
            "enabled_methods_source": str(
                candidate.get("enabled_methods_source", "config")
            ),
            "feature_selection_resampling": dict(
                candidate.get("feature_selection_resampling") or {}
            ),
            "sample_weight_provenance": dict(
                getattr(self, "_sample_weight_provenance", {}) or {}
            ),
            "native_stage2_route": route,
            "_fitted_selector": candidate.get("_fitted_selector"),
            "_selection_result": candidate.get("_selection_result"),
            "_fitted_model": model,
            "_post_df_summaries": list(candidate.get("_post_df_summaries") or []),
            "_post_df_meta": dict(candidate.get("_post_df_meta") or {}),
            "_post_df_time_sec": float(candidate.get("_post_df_time_sec", 0.0) or 0.0),
            "_folding_meta": dict(candidate.get("_folding_meta") or {}),
            "_folding_state": dict(candidate.get("_folding_state") or {}),
        }
        out.update(dict(variance_floor_meta))
        out.update(model_cv_meta)
        out.update(dict(candidate.get("stage2_ratio_meta") or {}))
        out.update(descriptor_meta)
        out.update(log_loss_meta)
        out.update(calibration_meta)
        out.update(posthoc_meta)
        out.update(conformal_meta)
        typed_admission = dict(
            getattr(self, "_typed_feature_selector_admission", {}) or {}
        )
        if typed_admission:
            out["typed_feature_selector_admission"] = _json_safe(typed_admission)
        for key in (
            "importance_uq_enabled",
            "importance_uq_computed",
            "importance_uq_reason",
            "importance_uq_n_folds",
            "importance_uq_unstable_threshold",
            "importance_uq_unstable_feature_count",
            "importance_uq_unstable_feature_indices",
            "fs_selection_summary",
            "fs_diagnostics",
            "feature_budget",
            "selector_time_sec",
            "fs_cap_applied",
            "fs_cap_meta",
            "selector_overrides_applied",
        ):
            if key in candidate:
                out[key] = candidate[key]
        if selection_identity:
            out["classification_selected_identity"] = selection_identity
        return out
