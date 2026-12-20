"""Evaluate fitted classifier predictions, calibration and ROC diagnostics."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score, roc_curve
from sklearn.metrics import log_loss as sklearn_log_loss

from tabnetics.classification.backends import (
    SampleWeightRoutingError,
)
from tabnetics.classification.conformance import (
    FittedClassifierDescriptor,
    ProbabilityRequirement,
    extract_probability_matrix,
    inspect_fitted_classifier,
)

from ..resampling import FitResamplingContext, resolve_holdout

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None


class ClassifierMetrics:
    """Evaluate fitted classifier predictions, calibration and ROC diagnostics."""

    @staticmethod
    def _safe_balanced_accuracy(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> float:
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        weights = (
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).ravel()
        )
        labels = np.unique(y_true_arr)
        if labels.size == 0:
            return 0.0
        if labels.size == 1:
            if weights is None:
                return float(np.mean(y_pred_arr == labels[0]))
            return float(np.average(y_pred_arr == labels[0], weights=weights))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
            if weights is None:
                return float(
                    recall_score(
                        y_true_arr,
                        y_pred_arr,
                        labels=labels,
                        average="macro",
                        zero_division=0,
                    )
                )
            return float(
                recall_score(
                    y_true_arr,
                    y_pred_arr,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                    sample_weight=weights,
                )
            )

    @staticmethod
    def _safe_macro_f1(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> float:
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)
        weights = (
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).ravel()
        )
        labels = np.unique(y_true_arr)
        if labels.size == 0:
            return 0.0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
            if weights is None:
                return float(
                    f1_score(
                        y_true_arr,
                        y_pred_arr,
                        labels=labels,
                        average="macro",
                        zero_division=0,
                    )
                )
            return float(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    labels=labels,
                    average="macro",
                    zero_division=0,
                    sample_weight=weights,
                )
            )

    def _inspect_selected_classifier(
        self,
        model: Any,
        X_probe: Any | None,
        *,
        model_cv_meta: Dict[str, Any],
        effective_model_name: str,
        requested_device: Optional[str] = None,
        sample_weight_requested: bool = False,
        sample_weight_routed_observation: str = "not_requested",
    ) -> FittedClassifierDescriptor:
        identity = dict(model_cv_meta.get("classification_selected_identity") or {})
        if not identity:
            raise RuntimeError("classifier_selection_identity_missing")
        canonical_name = identity.get("canonical_name")
        if requested_device is None and canonical_name == "tabpfn":
            configured_device = getattr(
                model, "_tabnetics_requested_device", None
            )
            if configured_device is None:
                get_params = getattr(model, "get_params", None)
                if callable(get_params):
                    try:
                        configured_device = dict(
                            get_params(deep=False) or {}
                        ).get("device")
                    except Exception:
                        configured_device = None
            if configured_device is not None:
                requested_device = str(configured_device)
        probe_payload = (
            None
            if X_probe is None
            else np.asarray(X_probe, dtype=float)[: min(16, len(X_probe))]
        )
        return inspect_fitted_classifier(
            model,
            canonical_name=canonical_name,
            registry_anchor_name=identity.get("registry_anchor_name"),
            backend=str(
                model_cv_meta.get("classification_backend_used", "unknown")
            ),
            requested_name=identity.get("requested_name"),
            outward_name=identity.get("outward_name"),
            effective_model_name=str(effective_model_name),
            selection_identity=identity,
            config={
                "enable_svc_probability": bool(
                    getattr(
                        self._classification_cfg(),
                        "enable_svc_probability",
                        False,
                    )
                ),
            },
            probe_X=probe_payload,
            sample_weight_requested=bool(sample_weight_requested),
            sample_weight_routed_observation=str(
                sample_weight_routed_observation
            ),
            requested_device=requested_device,
        )

    @staticmethod
    def _fitted_descriptor_metadata(
        *,
        base_descriptor: FittedClassifierDescriptor,
        final_descriptor: FittedClassifierDescriptor,
    ) -> Dict[str, Any]:
        final = final_descriptor.to_dict()
        return {
            "classification_base_fitted_descriptor": base_descriptor.to_dict(),
            "classification_final_fitted_descriptor": final,
            "classification_fitted_probability_kind": str(
                final["fitted_probability_kind"]
            ),
            "classification_fitted_probability_source": str(
                final["probability_source"]
            ),
            "classification_fitted_class_order": list(final["class_order"]),
            "classification_fitted_matrix_observation": str(
                final["matrix_observation"]
            ),
            "classification_fitted_matrix_reason": str(final["matrix_reason"]),
            "classification_fitted_argmax_observation": str(
                final["argmax_observation"]
            ),
            "classification_fitted_serialization_observation": str(
                final["pickle_observation"]
            ),
        }

    @staticmethod
    def _safe_log_loss_with_meta(
        model: Any,
        X_eval: np.ndarray,
        y_true: np.ndarray,
        descriptor: Optional[FittedClassifierDescriptor],
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        meta: Dict[str, Any] = {
            "log_loss_available": False,
            "log_loss_skip_reason": "fitted_descriptor_required",
            "log_loss_probability_kind": "unknown",
            "log_loss_probability_source": "unavailable",
            "log_loss_class_order": [],
            "log_loss_class_alignment": "failed",
        }
        if descriptor is None:
            return float("nan"), meta
        classes = np.asarray(getattr(model, "classes_", ())).ravel()
        result = extract_probability_matrix(
            model,
            np.asarray(X_eval, dtype=float),
            descriptor,
            requirement=ProbabilityRequirement.MATRIX,
            target_classes=classes,
        )
        meta.update(result.metadata(prefix="log_loss"))
        meta["log_loss_skip_reason"] = str(result.reason)
        if not result.available or result.matrix is None:
            return float("nan"), meta
        try:
            if sample_weight is None:
                value = float(
                    sklearn_log_loss(
                        np.asarray(y_true),
                        np.asarray(result.matrix, dtype=float),
                        labels=classes,
                    )
                )
            else:
                value = float(
                    sklearn_log_loss(
                        np.asarray(y_true),
                        np.asarray(result.matrix, dtype=float),
                        labels=classes,
                        sample_weight=np.asarray(sample_weight, dtype=float).ravel(),
                    )
                )
        except Exception as exc:
            meta["log_loss_available"] = False
            meta["log_loss_skip_reason"] = f"metric:{type(exc).__name__}"
            return float("nan"), meta
        meta["log_loss_available"] = True
        meta["log_loss_skip_reason"] = "ok"
        return value, meta

    def _safe_probability_calibration_metrics(
        self,
        model: Any,
        X_eval: np.ndarray,
        y_true: np.ndarray,
        descriptor: Optional[FittedClassifierDescriptor] = None,
        *,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "calibration_metrics_available": False,
            "calibration_brier": float("nan"),
            "calibration_ece": float("nan"),
            "calibration_n_eval": 0,
            "calibration_n_classes": 0,
            "calibration_skip_reason": "unavailable",
            "calibration_probability_kind": "unknown",
            "calibration_probability_source": "unavailable",
            "calibration_class_order": [],
            "calibration_class_alignment": "failed",
            "calibration_sample_weight_consumed": bool(sample_weight is not None),
        }
        if descriptor is None:
            out["calibration_skip_reason"] = "fitted_descriptor_required"
            return out
        y_arr = np.asarray(y_true).ravel()
        weights = (
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).ravel()
        )
        if weights is not None:
            if int(weights.size) != int(y_arr.size):
                out["calibration_skip_reason"] = "sample_weight_length_mismatch"
                return out
            if (
                not np.all(np.isfinite(weights))
                or np.any(weights < 0.0)
                or not float(np.sum(weights)) > 0.0
            ):
                out["calibration_skip_reason"] = "sample_weight_invalid"
                return out
        classes = np.asarray(getattr(model, "classes_", ())).ravel()
        if y_arr.size == 0 or classes.size < 2:
            out["calibration_skip_reason"] = "degenerate_labels"
            return out
        matrix_result = extract_probability_matrix(
            model,
            np.asarray(X_eval, dtype=float),
            descriptor,
            requirement=ProbabilityRequirement.MATRIX,
            target_classes=classes,
        )
        matrix_meta = matrix_result.metadata(prefix="calibration")
        out["calibration_probability_kind"] = matrix_meta[
            "calibration_probability_kind"
        ]
        out["calibration_probability_source"] = matrix_meta[
            "calibration_probability_source"
        ]
        out["calibration_class_order"] = matrix_meta["calibration_class_order"]
        out["calibration_class_alignment"] = matrix_meta[
            "calibration_class_alignment"
        ]
        if not matrix_result.available or matrix_result.matrix is None:
            out["calibration_skip_reason"] = str(matrix_result.reason)
            return out
        aligned = np.asarray(matrix_result.matrix, dtype=float)
        if aligned.ndim != 2 or aligned.shape[0] != y_arr.size or aligned.shape[1] != classes.size:
            out["calibration_skip_reason"] = "invalid_probability_shape"
            return out
        finite_rows = np.all(np.isfinite(aligned), axis=1)
        if int(np.sum(finite_rows)) < 2:
            out["calibration_skip_reason"] = "insufficient_finite_probabilities"
            return out
        p = np.clip(aligned[finite_rows], 0.0, 1.0)
        row_sums = np.sum(p, axis=1, keepdims=True)
        row_sums[row_sums <= 1e-12] = 1.0
        p = p / row_sums
        y_valid = y_arr[finite_rows]
        weights_valid = None if weights is None else weights[finite_rows]
        if weights_valid is not None and not float(np.sum(weights_valid)) > 0.0:
            out["calibration_skip_reason"] = "sample_weight_zero_finite_mass"
            return out
        class_to_idx = {c: i for i, c in enumerate(classes.tolist())}
        true_idx = np.asarray([class_to_idx.get(c, -1) for c in y_valid], dtype=int)
        if np.any(true_idx < 0):
            out["calibration_skip_reason"] = "label_mapping_failed"
            return out
        one_hot = np.zeros_like(p, dtype=float)
        one_hot[np.arange(true_idx.size), true_idx] = 1.0
        if classes.size == 2:
            brier_values = (p[:, 1] - one_hot[:, 1]) ** 2
        else:
            brier_values = np.sum((p - one_hot) ** 2, axis=1)
        brier = (
            float(np.mean(brier_values))
            if weights_valid is None
            else float(np.average(brier_values, weights=weights_valid))
        )
        confidences = np.max(p, axis=1)
        correct = (np.argmax(p, axis=1) == true_idx).astype(float)
        ece = 0.0
        bins = np.linspace(0.0, 1.0, 16)
        for b in range(15):
            lo = float(bins[b])
            hi = float(bins[b + 1])
            if b == 14:
                mask = (confidences >= lo) & (confidences <= hi)
            else:
                mask = (confidences >= lo) & (confidences < hi)
            n_bin = int(np.sum(mask))
            if n_bin <= 0:
                continue
            if weights_valid is None:
                ece += (float(n_bin) / float(confidences.size)) * abs(
                    float(np.mean(correct[mask])) - float(np.mean(confidences[mask]))
                )
            else:
                bin_weight = float(np.sum(weights_valid[mask]))
                if bin_weight <= 0.0:
                    continue
                ece += (bin_weight / float(np.sum(weights_valid))) * abs(
                    float(np.average(correct[mask], weights=weights_valid[mask]))
                    - float(
                        np.average(
                            confidences[mask], weights=weights_valid[mask]
                        )
                    )
                )
        out.update(
            {
                "calibration_metrics_available": True,
                "calibration_brier": float(brier),
                "calibration_ece": float(ece),
                "calibration_n_eval": int(y_valid.size),
                "calibration_n_classes": int(classes.size),
                "calibration_skip_reason": "ok",
            }
        )
        return out

    def _apply_posthoc_calibration(
        self,
        model: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        base_descriptor: Optional[FittedClassifierDescriptor] = None,
        selection_identity: Optional[Dict[str, Any]] = None,
        backend: str = "unknown",
        fit_resampling_context: Optional[FitResamplingContext] = None,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        cls_cfg = self._classification_cfg()
        enabled = bool(getattr(cls_cfg, "posthoc_calibration_enabled", False))
        method = str(getattr(cls_cfg, "posthoc_calibration_method", "sigmoid") or "sigmoid").strip().lower()
        if method in {"platt", "temperature"}:
            method = "sigmoid"
        if method not in {"sigmoid", "isotonic"}:
            method = "sigmoid"
        fraction = float(np.clip(float(getattr(cls_cfg, "posthoc_calibration_fraction", 0.20) or 0.20), 0.05, 0.50))
        min_cal = int(max(2, int(getattr(cls_cfg, "posthoc_calibration_min_calibration", 20) or 20)))
        refine_stop = bool(getattr(cls_cfg, "posthoc_calibration_refinement_stopping", True))
        meta: Dict[str, Any] = {
            "classifier_posthoc_calibration_enabled": bool(enabled),
            "classifier_posthoc_calibration_applied": False,
            "classifier_posthoc_calibration_method": str(method),
            "classifier_posthoc_calibration_fraction": float(fraction),
            "classifier_posthoc_calibration_min_calibration": int(min_cal),
            "classifier_posthoc_calibration_refinement_stopping": bool(refine_stop),
            "classifier_posthoc_calibration_skip_reason": "disabled",
            "classifier_posthoc_calibration_size": 0,
            "classifier_posthoc_calibration_fit_size": int(np.asarray(y_train).ravel().size),
            "classifier_posthoc_calibration_base_brier": float("nan"),
            "classifier_posthoc_calibration_base_ece": float("nan"),
            "classifier_posthoc_calibration_calibrated_brier": float("nan"),
            "classifier_posthoc_calibration_calibrated_ece": float("nan"),
            "classifier_posthoc_calibration_probability_kind": "unknown",
            "classifier_posthoc_calibration_probability_source": "unavailable",
            "classifier_posthoc_calibration_sample_weight_requested": bool(
                sample_weight is not None
            ),
            "classifier_posthoc_calibration_sample_weight_consumed": False,
            "classifier_posthoc_calibration_sample_weight_route": "not_requested",
        }
        if not enabled:
            return model, meta
        x = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train).ravel()
        weights = (
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).ravel()
        )
        if weights is not None:
            if int(weights.size) != int(y.size):
                raise SampleWeightRoutingError(
                    "sample_weight_posthoc_calibration_length_mismatch"
                )
            if (
                not np.all(np.isfinite(weights))
                or np.any(weights < 0.0)
                or not float(np.sum(weights)) > 0.0
            ):
                raise SampleWeightRoutingError(
                    "sample_weight_posthoc_calibration_invalid"
                )
        if base_descriptor is None:
            meta["classifier_posthoc_calibration_skip_reason"] = (
                "fitted_descriptor_required"
            )
            return model, meta
        base_admission = extract_probability_matrix(
            model,
            x[: min(16, len(x))],
            base_descriptor,
            requirement=ProbabilityRequirement.MATRIX,
            target_classes=np.asarray(getattr(model, "classes_", ())).ravel(),
        )
        meta["classifier_posthoc_calibration_probability_kind"] = (
            base_descriptor.fitted_probability_kind.value
        )
        meta["classifier_posthoc_calibration_probability_source"] = str(
            base_descriptor.probability_source
        )
        if not base_admission.available:
            meta["classifier_posthoc_calibration_skip_reason"] = str(
                base_admission.reason
            )
            return model, meta
        classes, counts = np.unique(y, return_counts=True)
        if x.ndim != 2 or y.size != x.shape[0] or classes.size < 2:
            meta["classifier_posthoc_calibration_skip_reason"] = "degenerate_training_data"
            return model, meta
        if int(np.min(counts)) < 2:
            meta["classifier_posthoc_calibration_skip_reason"] = "insufficient_class_counts"
            return model, meta
        n_cal = int(round(float(y.size) * fraction))
        n_cal = int(max(min_cal, classes.size * 2, n_cal))
        if n_cal >= y.size:
            meta["classifier_posthoc_calibration_skip_reason"] = "insufficient_calibration_holdout"
            return model, meta
        if (
            isinstance(fit_resampling_context, FitResamplingContext)
            and fit_resampling_context.policy.kind != "iid"
        ):
            calibration_plan = resolve_holdout(
                fit_resampling_context,
                y,
                seed=int(seed),
                train_size=int(y.size - n_cal),
                purpose="posthoc_calibration",
            )
            fit_idx = np.asarray(
                calibration_plan.primary.train_indices, dtype=int
            )
            cal_idx = np.asarray(
                calibration_plan.primary.test_indices, dtype=int
            )
            meta["classifier_posthoc_calibration_resampling"] = (
                calibration_plan.to_metadata()
            )
            trace = getattr(self, "_active_resampling_plans", None)
            if isinstance(trace, dict):
                trace["posthoc_calibration"] = calibration_plan.to_metadata()
        else:
            try:
                splitter = self._stratified_shuffle(
                    n_splits=1,
                    test_size=n_cal,
                    random_state=int(seed),
                )
                fit_idx, cal_idx = next(splitter.split(x, y))
            except Exception as exc:
                meta["classifier_posthoc_calibration_skip_reason"] = str(
                    type(exc).__name__
                )
                return model, meta
        fit_counts = np.unique(y[fit_idx], return_counts=True)[1]
        cal_classes, cal_counts = np.unique(y[cal_idx], return_counts=True)
        if cal_classes.size != classes.size or int(np.min(fit_counts)) < 1 or int(np.min(cal_counts)) < 1:
            meta["classifier_posthoc_calibration_skip_reason"] = "split_missing_class"
            return model, meta
        try:
            base = clone(model)
            if weights is None:
                base.fit(x[fit_idx], y[fit_idx])
                base_weight_route = "not_requested"
            else:
                base_weight_route = self._fit_estimator(
                    base,
                    x[fit_idx],
                    y[fit_idx],
                    weights[fit_idx],
                )
        except SampleWeightRoutingError:
            raise
        except Exception as exc:
            meta["classifier_posthoc_calibration_skip_reason"] = f"base_fit_{type(exc).__name__}"
            return model, meta
        identity = dict(selection_identity or {})
        try:
            fitted_base_descriptor = inspect_fitted_classifier(
                base,
                canonical_name=identity.get("canonical_name"),
                registry_anchor_name=identity.get("registry_anchor_name"),
                backend=str(backend),
                requested_name=identity.get("requested_name"),
                outward_name=identity.get("outward_name"),
                effective_model_name=identity.get("effective_model_name"),
                selection_identity=identity,
                config={
                    "enable_svc_probability": bool(
                        getattr(self._classification_cfg(), "enable_svc_probability", False)
                    )
                },
                probe_X=x[fit_idx][: min(16, len(fit_idx))],
                sample_weight_requested=weights is not None,
                sample_weight_routed_observation=base_weight_route,
                requested_device=base_descriptor.requested_device,
            )
        except Exception as exc:
            meta["classifier_posthoc_calibration_skip_reason"] = (
                f"base_descriptor_{type(exc).__name__}"
            )
            return model, meta
        base_metrics = self._safe_probability_calibration_metrics(
            base,
            x[cal_idx],
            y[cal_idx],
            fitted_base_descriptor,
            sample_weight=(None if weights is None else weights[cal_idx]),
        )
        try:
            if FrozenEstimator is not None:
                calibrator = CalibratedClassifierCV(
                    estimator=FrozenEstimator(base),  # type: ignore[operator]
                    method=method,
                )
            else:
                calibrator = CalibratedClassifierCV(
                    estimator=base,
                    method=method,
                    cv="prefit",
                )
            if weights is None:
                calibrator.fit(x[cal_idx], y[cal_idx])
                calibration_weight_route = "not_requested"
            else:
                calibration_weight_route = self._fit_estimator(
                    calibrator,
                    x[cal_idx],
                    y[cal_idx],
                    weights[cal_idx],
                )
        except SampleWeightRoutingError:
            raise
        except Exception as exc:
            meta["classifier_posthoc_calibration_skip_reason"] = f"calibrator_{type(exc).__name__}"
            return model, meta
        try:
            calibrated_descriptor = inspect_fitted_classifier(
                calibrator,
                canonical_name=identity.get("canonical_name"),
                registry_anchor_name=identity.get("registry_anchor_name"),
                backend=str(backend),
                requested_name=identity.get("requested_name"),
                outward_name=identity.get("outward_name"),
                effective_model_name=identity.get("effective_model_name"),
                selection_identity=identity,
                config={
                    "enable_svc_probability": bool(
                        getattr(self._classification_cfg(), "enable_svc_probability", False)
                    )
                },
                probe_X=x[cal_idx][: min(16, len(cal_idx))],
                sample_weight_requested=weights is not None,
                sample_weight_routed_observation=(
                    f"{base_weight_route}+{calibration_weight_route}"
                ),
                requested_device=base_descriptor.requested_device,
            )
        except Exception as exc:
            meta["classifier_posthoc_calibration_skip_reason"] = (
                f"calibrated_descriptor_{type(exc).__name__}"
            )
            return model, meta
        cal_metrics = self._safe_probability_calibration_metrics(
            calibrator,
            x[cal_idx],
            y[cal_idx],
            calibrated_descriptor,
            sample_weight=(None if weights is None else weights[cal_idx]),
        )
        base_brier = float(base_metrics.get("calibration_brier", float("nan")))
        base_ece = float(base_metrics.get("calibration_ece", float("nan")))
        cal_brier = float(cal_metrics.get("calibration_brier", float("nan")))
        cal_ece = float(cal_metrics.get("calibration_ece", float("nan")))
        meta.update(
            {
                "classifier_posthoc_calibration_size": int(cal_idx.size),
                "classifier_posthoc_calibration_fit_size": int(fit_idx.size),
                "classifier_posthoc_calibration_base_brier": float(base_brier),
                "classifier_posthoc_calibration_base_ece": float(base_ece),
                "classifier_posthoc_calibration_calibrated_brier": float(cal_brier),
                "classifier_posthoc_calibration_calibrated_ece": float(cal_ece),
                "classifier_posthoc_calibration_sample_weight_consumed": bool(
                    weights is not None
                ),
                "classifier_posthoc_calibration_sample_weight_route": (
                    "not_requested"
                    if weights is None
                    else f"{base_weight_route}+{calibration_weight_route}"
                ),
            }
        )
        if refine_stop:
            if np.isfinite(base_brier) and np.isfinite(cal_brier) and cal_brier > base_brier + 1e-12:
                meta["classifier_posthoc_calibration_skip_reason"] = "refinement_stopping_brier_worse"
                return model, meta
            if (
                not np.isfinite(base_brier)
                and np.isfinite(base_ece)
                and np.isfinite(cal_ece)
                and cal_ece > base_ece + 1e-12
            ):
                meta["classifier_posthoc_calibration_skip_reason"] = "refinement_stopping_ece_worse"
                return model, meta
        meta["classifier_posthoc_calibration_applied"] = True
        meta["classifier_posthoc_calibration_skip_reason"] = "ok"
        meta["classifier_posthoc_calibration_probability_kind"] = (
            calibrated_descriptor.fitted_probability_kind.value
        )
        meta["classifier_posthoc_calibration_probability_source"] = str(
            calibrated_descriptor.probability_source
        )
        return calibrator, meta

    @staticmethod
    def _downsample_roc_curve_points(
        fpr: np.ndarray,
        tpr: np.ndarray,
        *,
        max_points: int = 256,
    ) -> Tuple[Tuple[float, float], ...]:
        x = np.asarray(fpr, dtype=float).ravel()
        y = np.asarray(tpr, dtype=float).ravel()
        n = int(min(x.size, y.size))
        if n <= 0:
            return tuple()
        x = x[:n]
        y = y[:n]
        if n > int(max_points):
            idx = np.linspace(0, n - 1, num=int(max_points), dtype=int)
            idx = np.unique(idx)
            x = x[idx]
            y = y[idx]
        pts: List[Tuple[float, float]] = []
        for xv, yv in zip(x, y):
            if not (np.isfinite(xv) and np.isfinite(yv)):
                continue
            pts.append(
                (
                    float(np.clip(xv, 0.0, 1.0)),
                    float(np.clip(yv, 0.0, 1.0)),
                )
            )
        if not pts:
            return tuple()
        if pts[0] != (0.0, 0.0):
            pts.insert(0, (0.0, 0.0))
        if pts[-1] != (1.0, 1.0):
            pts.append((1.0, 1.0))
        return tuple(pts)

    @staticmethod
    def _align_score_matrix_to_classes(
        scores: np.ndarray,
        *,
        target_classes: np.ndarray,
        score_classes: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        arr = np.asarray(scores, dtype=float)
        targets = np.asarray(target_classes).ravel()
        if arr.ndim != 2 or arr.shape[0] <= 0 or targets.size <= 0:
            return None
        if arr.shape[1] != int(targets.size):
            return None
        if score_classes is None:
            return arr
        cols = np.asarray(score_classes).ravel()
        if cols.size != arr.shape[1]:
            return arr
        order: List[int] = []
        for cls in targets:
            idx = np.where(cols == cls)[0]
            if idx.size <= 0:
                return None
            order.append(int(idx[0]))
        return arr[:, np.asarray(order, dtype=int)]

    @staticmethod
    def _hard_voting_vote_fraction_scores(
        model: VotingClassifier,
        X_eval: np.ndarray,
        *,
        target_classes: np.ndarray,
    ) -> Optional[np.ndarray]:
        if str(getattr(model, "voting", "")).strip().lower() != "hard":
            return None
        estimators = list(getattr(model, "estimators_", []) or [])
        if not estimators:
            return None
        x = np.asarray(X_eval, dtype=float)
        classes = np.asarray(target_classes).ravel()
        if x.ndim != 2 or classes.size < 2:
            return None
        class_to_col = {c: i for i, c in enumerate(classes.tolist())}
        votes = np.zeros((x.shape[0], classes.size), dtype=float)
        used = 0
        for est in estimators:
            try:
                pred = np.asarray(est.predict(x)).ravel()
            except Exception:
                continue
            if pred.size != x.shape[0]:
                continue
            used += 1
            for row_idx, label in enumerate(pred):
                col = class_to_col.get(label, None)
                if col is None:
                    continue
                votes[row_idx, int(col)] += 1.0
        if used <= 0:
            return None
        return votes / float(used)

    def _extract_roc_score_payload(
        self,
        *,
        model: Any,
        X_eval: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], str]:
        x = np.asarray(X_eval, dtype=float)
        y_arr = np.asarray(y_true).ravel()
        classes = np.unique(y_arr)
        if x.ndim != 2 or classes.size < 2:
            return None, "unavailable"

        if hasattr(model, "predict_proba"):
            try:
                proba = np.asarray(model.predict_proba(x), dtype=float)
                if proba.ndim == 1:
                    return proba.ravel(), "predict_proba"
                if proba.ndim == 2:
                    aligned = self._align_score_matrix_to_classes(
                        proba,
                        target_classes=classes,
                        score_classes=getattr(model, "classes_", None),
                    )
                    if aligned is not None:
                        if classes.size == 2:
                            return aligned[:, 1], "predict_proba"
                        return aligned, "predict_proba"
            except Exception:
                pass

        if hasattr(model, "decision_function"):
            try:
                decision = np.asarray(model.decision_function(x), dtype=float)
                if decision.ndim == 1:
                    return decision.ravel(), "decision_function"
                if decision.ndim == 2:
                    aligned = self._align_score_matrix_to_classes(
                        decision,
                        target_classes=classes,
                        score_classes=getattr(model, "classes_", None),
                    )
                    if aligned is not None:
                        if classes.size == 2:
                            return aligned[:, 1], "decision_function"
                        return aligned, "decision_function"
            except Exception:
                pass

        if isinstance(model, VotingClassifier):
            vote_scores = self._hard_voting_vote_fraction_scores(
                model,
                x,
                target_classes=classes,
            )
            if vote_scores is not None:
                if classes.size == 2:
                    return vote_scores[:, 1], "hard_vote_fraction"
                return vote_scores, "hard_vote_fraction"

        pred_arr = np.asarray(y_pred).ravel()
        if pred_arr.size != x.shape[0]:
            return None, "unavailable"
        if classes.size == 2:
            return np.asarray(pred_arr == classes[1], dtype=float), "predicted_label"
        one_hot = np.zeros((pred_arr.size, classes.size), dtype=float)
        class_to_col = {c: i for i, c in enumerate(classes.tolist())}
        for row_idx, label in enumerate(pred_arr):
            col = class_to_col.get(label, None)
            if col is None:
                continue
            one_hot[row_idx, int(col)] = 1.0
        return one_hot, "predicted_label"

    def _safe_roc_auc_bundle(
        self,
        *,
        model: Any,
        X_eval: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        has_predict_proba = callable(getattr(model, "predict_proba", None))
        has_decision_function = callable(getattr(model, "decision_function", None))
        supports_hard_vote_fraction = bool(
            isinstance(model, VotingClassifier)
            and str(getattr(model, "voting", "")).strip().lower() == "hard"
        )
        out: Dict[str, Any] = {
            "roc_auc": float("nan"),
            "roc_curve_type": "unavailable",
            "roc_auc_source": "unavailable",
            "roc_curve_points": tuple(),
            "roc_curve_ova": {},
            "roc_auc_macro_ovr": float("nan"),
            "roc_auc_micro_ovr": float("nan"),
            "roc_auc_weighted_ovr": float("nan"),
            "roc_metric_capabilities": {
                "has_predict_proba": bool(has_predict_proba),
                "has_decision_function": bool(has_decision_function),
                "supports_hard_vote_fraction": bool(supports_hard_vote_fraction),
                "supports_predicted_label_fallback": True,
            },
        }
        y_arr = np.asarray(y_true).ravel()
        weights = (
            None
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).ravel()
        )
        if weights is not None and (
            int(weights.size) != int(y_arr.size)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0.0)
            or not float(np.sum(weights)) > 0.0
        ):
            out["roc_auc_source"] = "sample_weight_invalid"
            out["roc_metric_capabilities"]["selected_source"] = "sample_weight_invalid"
            return out
        classes = np.unique(y_arr)
        if classes.size < 2:
            out["roc_auc_source"] = "single_class"
            out["roc_metric_capabilities"]["selected_source"] = "single_class"
            return out

        scores, source = self._extract_roc_score_payload(
            model=model,
            X_eval=X_eval,
            y_true=y_arr,
            y_pred=y_pred,
        )
        out["roc_auc_source"] = str(source)
        out["roc_metric_capabilities"]["selected_source"] = str(source)
        if scores is None:
            return out

        try:
            if classes.size == 2:
                score_vec = np.asarray(scores, dtype=float).ravel()
                if score_vec.size != y_arr.size:
                    return out
                y_pos = np.asarray(y_arr == classes[1], dtype=int)
                finite = np.isfinite(score_vec)
                if int(np.sum(finite)) < 2:
                    return out
                y_pos = y_pos[finite]
                score_vec = score_vec[finite]
                weight_vec = None if weights is None else weights[finite]
                if np.unique(y_pos).size < 2:
                    return out
                if weight_vec is None:
                    auc_val = float(roc_auc_score(y_pos, score_vec))
                    fpr, tpr, _ = roc_curve(y_pos, score_vec)
                else:
                    auc_val = float(
                        roc_auc_score(y_pos, score_vec, sample_weight=weight_vec)
                    )
                    fpr, tpr, _ = roc_curve(
                        y_pos, score_vec, sample_weight=weight_vec
                    )
                out["roc_auc"] = float(auc_val)
                out["roc_curve_type"] = "binary"
                out["roc_curve_points"] = self._downsample_roc_curve_points(fpr, tpr)
                out["roc_auc_macro_ovr"] = float(auc_val)
                out["roc_auc_micro_ovr"] = float(auc_val)
                out["roc_auc_weighted_ovr"] = float(auc_val)
                out["roc_curve_ova"] = {
                    str(classes[1]): {
                        "roc_auc": float(auc_val),
                        "roc_curve_points": [[float(pt[0]), float(pt[1])] for pt in out["roc_curve_points"]],
                    }
                }
                return out

            score_mat = np.asarray(scores, dtype=float)
            if score_mat.ndim != 2 or score_mat.shape[0] != y_arr.size:
                return out
            aligned = self._align_score_matrix_to_classes(
                score_mat,
                target_classes=classes,
                score_classes=None,
            )
            if aligned is None:
                return out
            finite_rows = np.all(np.isfinite(aligned), axis=1)
            if int(np.sum(finite_rows)) < 2:
                return out
            y_valid = y_arr[finite_rows]
            s_valid = aligned[finite_rows]
            weights_valid = None if weights is None else weights[finite_rows]
            y_bin = np.zeros((y_valid.size, classes.size), dtype=int)
            class_to_col = {c: i for i, c in enumerate(classes.tolist())}
            for row_idx, label in enumerate(y_valid):
                col = class_to_col.get(label, None)
                if col is not None:
                    y_bin[row_idx, int(col)] = 1
            if weights_valid is None:
                macro_auc = float(
                    roc_auc_score(
                        y_bin, s_valid, average="macro", multi_class="ovr"
                    )
                )
                weighted_auc = float(
                    roc_auc_score(
                        y_bin, s_valid, average="weighted", multi_class="ovr"
                    )
                )
                fpr, tpr, _ = roc_curve(y_bin.ravel(), s_valid.ravel())
                micro_auc = float(roc_auc_score(y_bin.ravel(), s_valid.ravel()))
            else:
                macro_auc = float(
                    roc_auc_score(
                        y_bin,
                        s_valid,
                        average="macro",
                        multi_class="ovr",
                        sample_weight=weights_valid,
                    )
                )
                weighted_auc = float(
                    roc_auc_score(
                        y_bin,
                        s_valid,
                        average="weighted",
                        multi_class="ovr",
                        sample_weight=weights_valid,
                    )
                )
                micro_weights = np.repeat(weights_valid, classes.size)
                fpr, tpr, _ = roc_curve(
                    y_bin.ravel(), s_valid.ravel(), sample_weight=micro_weights
                )
                micro_auc = float(
                    roc_auc_score(
                        y_bin.ravel(), s_valid.ravel(), sample_weight=micro_weights
                    )
                )
            ova_curves: Dict[str, Dict[str, Any]] = {}
            for class_idx, class_label in enumerate(classes):
                y_one = np.asarray(y_valid == class_label, dtype=int)
                if np.unique(y_one).size < 2:
                    continue
                class_scores = np.asarray(s_valid[:, class_idx], dtype=float).ravel()
                finite = np.isfinite(class_scores)
                if int(np.sum(finite)) < 2:
                    continue
                y_one = y_one[finite]
                class_scores = class_scores[finite]
                class_weights = (
                    None if weights_valid is None else weights_valid[finite]
                )
                if np.unique(y_one).size < 2:
                    continue
                if class_weights is None:
                    cfpr, ctpr, _ = roc_curve(y_one, class_scores)
                    c_auc = float(roc_auc_score(y_one, class_scores))
                else:
                    cfpr, ctpr, _ = roc_curve(
                        y_one, class_scores, sample_weight=class_weights
                    )
                    c_auc = float(
                        roc_auc_score(
                            y_one, class_scores, sample_weight=class_weights
                        )
                    )
                ova_curves[str(class_label)] = {
                    "roc_auc": float(c_auc),
                    "roc_curve_points": [
                        [float(pt[0]), float(pt[1])]
                        for pt in self._downsample_roc_curve_points(cfpr, ctpr)
                    ],
                }
            auc_val = float(macro_auc)
            out["roc_auc"] = float(auc_val)
            out["roc_curve_type"] = "ovr_micro"
            out["roc_curve_points"] = self._downsample_roc_curve_points(fpr, tpr)
            out["roc_auc_macro_ovr"] = float(macro_auc)
            out["roc_auc_micro_ovr"] = float(micro_auc)
            out["roc_auc_weighted_ovr"] = float(weighted_auc)
            out["roc_curve_ova"] = ova_curves
            return out
        except Exception:
            return out

    @staticmethod
    def _serialize_roc_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
        points = []
        for pt in (meta.get("roc_curve_points") or tuple()):
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                points.append([float(pt[0]), float(pt[1])])
            except Exception:
                continue
        ova_in = dict(meta.get("roc_curve_ova") or {})
        ova_out: Dict[str, Dict[str, Any]] = {}
        for key, val in ova_in.items():
            if not isinstance(val, dict):
                continue
            class_points = []
            for cpt in (val.get("roc_curve_points") or []):
                if not isinstance(cpt, (list, tuple)) or len(cpt) < 2:
                    continue
                try:
                    class_points.append([float(cpt[0]), float(cpt[1])])
                except Exception:
                    continue
            ova_out[str(key)] = {
                "roc_auc": float(val.get("roc_auc", float("nan"))),
                "roc_curve_points": class_points,
            }
        return {
            "roc_auc": float(meta.get("roc_auc", float("nan"))),
            "roc_curve_type": str(meta.get("roc_curve_type", "unavailable")),
            "roc_auc_source": str(meta.get("roc_auc_source", "unavailable")),
            "roc_curve_points": points,
            "roc_curve_ova": ova_out,
            "roc_auc_macro_ovr": float(meta.get("roc_auc_macro_ovr", float("nan"))),
            "roc_auc_micro_ovr": float(meta.get("roc_auc_micro_ovr", float("nan"))),
            "roc_auc_weighted_ovr": float(meta.get("roc_auc_weighted_ovr", float("nan"))),
            "roc_metric_capabilities": dict(meta.get("roc_metric_capabilities") or {}),
        }

    def _collect_roc_curves_by_method(
        self,
        *,
        model: Any,
        model_name: str,
        X_eval: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        root_meta: Optional[Dict[str, Any]] = None,
        sample_weight: Optional[Sequence[float]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        root = dict(root_meta or {})
        if not root:
            root = self._safe_roc_auc_bundle(
                model=model,
                X_eval=X_eval,
                y_true=y_true,
                y_pred=y_pred,
                sample_weight=sample_weight,
            )
        out[str(model_name)] = self._serialize_roc_meta(root)

        if not isinstance(model, VotingClassifier):
            return out
        fitted_estimators = list(getattr(model, "estimators_", []) or [])
        named_estimators = list(getattr(model, "estimators", []) or [])
        for idx, est in enumerate(fitted_estimators):
            if idx < len(named_estimators) and isinstance(named_estimators[idx], (list, tuple)) and len(named_estimators[idx]) >= 1:
                name = str(named_estimators[idx][0])
            else:
                name = f"member_{idx:02d}"
            try:
                member_pred = np.asarray(est.predict(np.asarray(X_eval, dtype=float))).ravel()
            except Exception:
                continue
            member_meta = self._safe_roc_auc_bundle(
                model=est,
                X_eval=X_eval,
                y_true=y_true,
                y_pred=member_pred,
                sample_weight=sample_weight,
            )
            out[str(name)] = self._serialize_roc_meta(member_meta)
        return out
