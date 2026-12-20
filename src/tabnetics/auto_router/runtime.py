"""Runtime auto-router for tabnetics pipeline configuration.

The packaged V25 router uses only dataset-computable descriptors plus candidate
action encodings. It does not consume validation tiers, hard-split labels, or
holdout outcomes at prediction time.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import joblib
import numpy as np
from scipy.stats import entropy as _shannon_entropy

from .dependence import (
    DEPENDENCE_DESCRIPTOR_KEYS,
    compute_dependence_descriptors,
    dependence_descriptor_model_input_enabled,
)
from .missingness import (
    MISSINGNESS_DESCRIPTOR_KEYS,
    compute_missingness_descriptors,
    missingness_descriptor_model_input_enabled,
)
from .uncertainty import (
    CrossFitRouterUncertaintyArtifact,
    RouterUncertaintyError,
    router_descriptor_schema_sha256,
)

try:
    from tabnetics.datasets.meta_features import extract_meta_features
except Exception:  # pragma: no cover - import fallback for editable edge cases
    from tabnetics.datasets.meta_features import extract_meta_features  # type: ignore


AUTO_ROUTER_ARTIFACT_VERSION = "v25_calibrated_score_router"
SCORE_ROUTER_ARTIFACT_TYPE = "score_expanded_router_v1"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _router_artifact_identity(
    artifact_dir: Path,
    *,
    manifest_bytes: bytes,
    score_models_bytes: bytes,
) -> Dict[str, Any]:
    """Return the exact router bytes bound to one runtime decision."""

    digest = hashlib.sha256()
    for label, payload in (
        ("manifest.json", manifest_bytes),
        ("score_models.joblib", score_models_bytes),
    ):
        encoded_label = label.encode("utf-8")
        digest.update(len(encoded_label).to_bytes(4, "big"))
        digest.update(encoded_label)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return {
        "schema_version": "tabnetics_router_artifact_identity_v1",
        "artifact_dir": str(artifact_dir.resolve()),
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "manifest_size_bytes": int(len(manifest_bytes)),
        "score_models_sha256": _sha256_bytes(score_models_bytes),
        "score_models_size_bytes": int(len(score_models_bytes)),
        "artifact_sha256": digest.hexdigest(),
    }


def router_base_sha256(manifest: Mapping[str, Any], score_models_bytes: bytes) -> str:
    """Bind the canonical base manifest and exact model bytes before embedding the guard."""
    base = {
        key: value for key, value in manifest.items()
        if key not in {"crossfit_uncertainty_artifact", "crossfit_uncertainty_artifact_sha256"}
    }
    encoded = json.dumps(base, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return _router_artifact_identity(
        Path("."), manifest_bytes=encoded, score_models_bytes=score_models_bytes
    )["artifact_sha256"]


_CHEAP_STAT_KEYS: tuple[str, ...] = (
    "log_n",
    "log_p",
    "log_p_over_n",
    "class_count",
    "class_balance_entropy",
    "correlation_spectrum_decay",
    "heaping_fraction",
    "mean_feature_std",
    "std_feature_std",
    "mean_feature_skew",
    "std_feature_skew",
    "mean_feature_kurtosis",
    "std_feature_kurtosis",
    "mean_missing_fraction",
    "missingness_column_concentration",
    "missingness_monotone_flag",
    "mean_univariate_auc",
    "std_univariate_auc",
    "mean_feature_range",
    "std_feature_range",
    "fraction_binary_features",
)

_CLASSIFICATION_ALIAS_MAP: Dict[str, str] = {
    "selection_mode": "classification_selection_mode",
    "backend": "classification_backend",
    "model_candidates": "model_candidates",
    "exclude_model_candidates": "exclude_model_candidates",
    "oracle_k": "classifier_oracle_k",
    "oracle_weighting_mode": "classifier_oracle_weighting_mode",
    "runtime_containment_enabled": "model_cv_runtime_containment_enabled",
    "runtime_max_candidates": "model_cv_runtime_max_candidates",
    "runtime_high_p_over_n_threshold": "model_cv_runtime_high_p_over_n_threshold",
    "runtime_high_class_threshold": "model_cv_runtime_high_class_threshold",
    "runtime_min_class_count_threshold": "model_cv_runtime_min_class_count_threshold",
    "lr_max_iter": "model_cv_lr_max_iter",
    "use_hybrid_score": "model_cv_use_hybrid_score",
    "hybrid_balanced_weight": "model_cv_balanced_weight",
    "hybrid_macro_f1_weight": "model_cv_macro_f1_weight",
    "conformal_enabled": "classifier_conformal_enabled",
    "conformal_alpha": "classifier_conformal_alpha",
    "conformal_calibration_fraction": "classifier_conformal_calibration_fraction",
    "conformal_min_calibration": "classifier_conformal_min_calibration",
    "conformal_output_sets": "classifier_conformal_output_sets",
    "conformal_method": "classifier_conformal_method",
    "flaml_time_budget": "flaml_time_budget",
    "optuna_time_budget": "optuna_time_budget",
    "optuna_n_trials": "optuna_n_trials",
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        out = float(value)
        if not np.isfinite(out):
            return float(default)
        return out
    except Exception:
        return float(default)


def _raw_float(value: Any) -> float:
    try:
        if value is None:
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def _metadata_float(value: Any, default: float = 0.0) -> float:
    out = _raw_float(value)
    if np.isfinite(out):
        return float(out)
    if np.isnan(out):
        return float(default)
    return float(np.sign(out) * 1e12)


def _parse_structured_text(text: str) -> Any:
    candidate = str(text or "").strip()
    if not candidate:
        return candidate
    if candidate.startswith("{") or candidate.startswith("[") or candidate.startswith("("):
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(candidate)
            except Exception:
                continue
    return candidate


def _clean_scalar(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        rounded = round(float(value))
        if abs(float(value) - rounded) < 1e-12:
            return int(rounded)
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        lower = text.lower()
        if lower in {"true", "false"}:
            return lower == "true"
        if lower in {"none", "null", "nan"}:
            return None
        parsed = _parse_structured_text(text)
        if parsed is not text:
            return _clean_scalar(parsed)
        return text
    if isinstance(value, (list, tuple)):
        return [_clean_scalar(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _clean_scalar(v) for k, v in value.items()}
    return value


def _sanitize_matrix(X: Any) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if X_arr.size == 0:
        return X_arr.astype(float, copy=False)
    finite = np.isfinite(X_arr)
    if finite.all():
        return X_arr.astype(float, copy=False)
    cleaned = X_arr.astype(float, copy=True)
    masked = np.where(finite, cleaned, np.nan)
    with np.errstate(all="ignore"):
        fill = np.nanmedian(masked, axis=0)
    fill = np.nan_to_num(fill, nan=0.0, posinf=0.0, neginf=0.0)
    rows, cols = np.where(~finite)
    cleaned[rows, cols] = fill[cols]
    return np.nan_to_num(cleaned, nan=0.0, posinf=0.0, neginf=0.0)


def _correlation_spectrum_decay(X: np.ndarray) -> float:
    n, p = X.shape
    if p < 3 or n < 2:
        return 0.0
    rng = np.random.default_rng(42)
    max_cols = 200
    X_sub = X[:, rng.choice(p, max_cols, replace=False)] if p > max_cols else X
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(X_sub, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    tri = np.triu_indices_from(corr, k=1)
    spectrum = np.sort(np.abs(corr[tri]))[::-1]
    if spectrum.size < 3:
        return 0.0
    xs = np.arange(1, spectrum.size + 1, dtype=np.float64)
    ys = np.log(np.clip(spectrum, 1e-8, None))
    coeffs = np.polyfit(xs, ys, 1)
    return float(max(-coeffs[0], 0.0))


def _univariate_auc_scores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    classes = np.unique(y)
    _n, p = X.shape
    if classes.size < 2:
        return np.full(p, 0.5, dtype=np.float64)
    if classes.size == 2:
        mask_pos = y == classes[1]
        mask_neg = ~mask_pos
        n_pos = int(mask_pos.sum())
        n_neg = int(mask_neg.sum())
        if n_pos == 0 or n_neg == 0:
            return np.full(p, 0.5, dtype=np.float64)
        aucs = np.empty(p, dtype=np.float64)
        for j in range(p):
            ranks = np.argsort(np.argsort(X[:, j])).astype(np.float64) + 1.0
            u_stat = float(ranks[mask_pos].sum()) - n_pos * (n_pos + 1.0) / 2.0
            auc = u_stat / float(n_pos * n_neg)
            aucs[j] = max(float(auc), float(1.0 - auc))
        return aucs
    all_aucs = np.zeros(p, dtype=np.float64)
    for class_id in classes:
        binary_y = (y == class_id).astype(np.int64)
        all_aucs += _univariate_auc_scores(X, binary_y)
    return all_aucs / float(classes.size)


def _feature_cardinality_fractions(X: np.ndarray) -> tuple[float, float]:
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[1] == 0:
        return 0.0, 0.0
    unique_counts = []
    for j in range(X.shape[1]):
        col = X[:, j]
        valid = col[np.isfinite(col)]
        unique_counts.append(int(np.unique(valid).size) if valid.size else 0)
    counts = np.asarray(unique_counts, dtype=float)
    return float(np.mean((counts > 2) & (counts <= 10))), float(np.mean(counts >= 50))


def _entropy_from_hist(values: np.ndarray, bins: int = 10) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return 0.0
    hist, _ = np.histogram(arr, bins=min(int(bins), max(int(arr.size // 2), 2)))
    probs = hist.astype(float)
    total = float(np.sum(probs))
    if total <= 0:
        return 0.0
    probs = probs / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs))) if probs.size else 0.0


def _feature_entropy_summary(X: np.ndarray) -> tuple[float, float]:
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[1] == 0:
        return 0.0, 0.0
    values = np.asarray([_entropy_from_hist(X[:, j]) for j in range(X.shape[1])], dtype=float)
    return float(np.mean(values)), float(np.std(values))


def _class_balance_stats(y: np.ndarray) -> tuple[float, float, float, float]:
    classes, counts = np.unique(np.asarray(y).ravel(), return_counts=True)
    if counts.size == 0:
        return 1.0, 0.0, 0.0, 0.0
    total = float(np.sum(counts))
    probs = counts.astype(float) / max(total, 1.0)
    class_balance_entropy = (
        float(_shannon_entropy(probs) / np.log(classes.size))
        if classes.size > 1
        else 0.0
    )
    balance_ratio = float(np.max(counts) / max(int(np.min(counts)), 1))
    gini = float(1.0 - np.sum(np.square(probs)))
    entropy_y = float(-np.sum(np.where(probs > 0, probs * np.log(probs), 0.0)))
    return balance_ratio, gini, entropy_y, class_balance_entropy


def _cheap_descriptor(
    X: np.ndarray,
    y: np.ndarray,
    *,
    missingness_source: np.ndarray | None = None,
) -> Dict[str, float]:
    n, p = X.shape
    y_arr = np.asarray(y).ravel()
    classes = np.unique(y_arr)
    _balance_ratio, _gini, _entropy_y, class_balance_entropy = _class_balance_stats(y_arr)
    X_filled = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    feature_stds = np.nan_to_num(np.nanstd(X, axis=0, ddof=1), nan=0.0)
    centered = X_filled - np.nanmean(X_filled, axis=0, keepdims=True)
    safe_std = np.maximum(feature_stds, 1e-8)
    z = centered / safe_std[None, :]
    feature_skew = np.nan_to_num(np.nanmean(z**3, axis=0), nan=0.0)
    feature_kurtosis = np.nan_to_num(np.nanmean(z**4, axis=0) - 3.0, nan=0.0)
    missingness = compute_missingness_descriptors(
        X if missingness_source is None else missingness_source
    )
    feature_range = np.nan_to_num(np.nanmax(X, axis=0) - np.nanmin(X, axis=0), nan=0.0) if n > 0 else np.zeros(p)
    log_range = np.log1p(np.clip(feature_range, 0.0, None))
    unique_counts = np.asarray([np.unique(X_filled[:, j]).size for j in range(p)], dtype=float) if p else np.zeros(0)
    fraction_binary = float(np.mean(unique_counts <= 2)) if unique_counts.size else 0.0
    heaping_fraction = 0.0
    if p > 0:
        heaped = []
        for j in range(p):
            valid = np.isfinite(X[:, j])
            heaped.append(bool(np.any(valid) and np.allclose(X_filled[valid, j], np.round(X_filled[valid, j]))))
        heaping_fraction = float(np.mean(heaped))
    aucs = _univariate_auc_scores(X_filled, y_arr)
    return {
        "log_n": float(np.log(max(n, 1))),
        "log_p": float(np.log(max(p, 1))),
        "log_p_over_n": float(np.log(max(p, 1) / max(n, 1))),
        "class_count": float(classes.size),
        "class_balance_entropy": float(class_balance_entropy),
        "correlation_spectrum_decay": _correlation_spectrum_decay(X_filled),
        "heaping_fraction": float(heaping_fraction),
        "mean_feature_std": float(np.mean(feature_stds)) if feature_stds.size else 0.0,
        "std_feature_std": float(np.std(feature_stds)) if feature_stds.size else 0.0,
        "mean_feature_skew": float(np.mean(feature_skew)) if feature_skew.size else 0.0,
        "std_feature_skew": float(np.std(feature_skew)) if feature_skew.size else 0.0,
        "mean_feature_kurtosis": float(np.clip(np.mean(feature_kurtosis), -100, 100)) if feature_kurtosis.size else 0.0,
        "std_feature_kurtosis": float(np.clip(np.std(feature_kurtosis), 0, 100)) if feature_kurtosis.size else 0.0,
        **missingness,
        "mean_univariate_auc": float(np.mean(aucs)) if aucs.size else 0.5,
        "std_univariate_auc": float(np.std(aucs)) if aucs.size else 0.0,
        "mean_feature_range": float(np.mean(log_range)) if log_range.size else 0.0,
        "std_feature_range": float(np.std(log_range)) if log_range.size else 0.0,
        "fraction_binary_features": fraction_binary,
    }


def _validate_dataset_descriptor_xy(X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)
    if X_arr.ndim != 2:
        raise ValueError(f"auto-router descriptor X must be 2D, got shape {tuple(X_arr.shape)}")
    if y_arr.ndim != 1:
        raise ValueError(f"auto-router descriptor labels must be 1D, got shape {tuple(y_arr.shape)}")
    if int(X_arr.shape[0]) != int(y_arr.shape[0]):
        raise ValueError(
            "auto-router descriptor X and labels must have the same number of rows; "
            f"got {int(X_arr.shape[0])} and {int(y_arr.shape[0])}"
        )
    return X_arr, y_arr


def compute_dataset_descriptor(
    X: Any,
    y: Any,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute the dataset-only descriptor used by the packaged auto-router."""

    meta = dict(metadata or {})
    X_raw, y_arr = _validate_dataset_descriptor_xy(X, y)
    X_arr = _sanitize_matrix(X_raw)
    n_samples, n_features = X_arr.shape
    cheap = _cheap_descriptor(X_arr, y_arr, missingness_source=X_raw)
    expanded = extract_meta_features(
        X_arr,
        y_arr,
        expanded=True,
        skip_distance_matrix=bool(n_features > 200 or n_samples > 2000),
    )
    balance_ratio, gini, entropy_y, _balance_entropy = _class_balance_stats(y_arr)
    lowcard, highcard = _feature_cardinality_fractions(X_arr)
    feat_ent_mean, feat_ent_std = _feature_entropy_summary(X_arr)
    variances = np.nan_to_num(np.nanvar(X_arr, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    signal_fraction = _safe_float(expanded.get("signal_eigenvalue_fraction", 0.0), 0.0)
    dependence = compute_dependence_descriptors(X_arr, y_arr)
    feature_vector = {
        **cheap,
        "n": float(n_samples),
        "p": float(n_features),
        "p_over_n": float(n_features / max(n_samples, 1)),
        "class_balance_ratio": float(balance_ratio),
        "class_gini_impurity": float(gini),
        "fraction_lowcard_features": float(lowcard),
        "fraction_highcard_features": float(highcard),
        "mutual_info_mean": float(dependence["mutual_info_mean"]),
        "mutual_info_std": float(dependence["mutual_info_std"]),
        "pairwise_redundancy_ratio": float(dependence["pairwise_redundancy_ratio"]),
        "feature_entropy_mean": float(feat_ent_mean),
        "feature_entropy_std": float(feat_ent_std),
        "joint_entropy_y": float(entropy_y),
        "noise_signal_ratio": float(max(0.0, 1.0 - signal_fraction)),
        "max_feature_variance": float(np.max(variances) if variances.size else 0.0),
        "fisher_f1": _safe_float(expanded.get("fisher_f1", 0.0)),
        "f2_overlap": _safe_float(expanded.get("f2_overlap", 0.0)),
        "n1_borderline": _safe_float(expanded.get("n1_borderline", 0.0)),
        "n2_nn_ratio": _safe_float(expanded.get("n2_nn_ratio", 0.0)),
        "lsc": _safe_float(expanded.get("lsc", 0.0)),
        "t4_pca_ratio": _safe_float(expanded.get("t4_pca_ratio", 0.0)),
        "intrinsic_dim": _safe_float(expanded.get("intrinsic_dim", 0.0)),
        "correlation_alpha": _safe_float(expanded.get("correlation_alpha", 0.0)),
        "signal_eigenvalue_fraction": float(signal_fraction),
        "indicator_n_below_50": float(n_samples < 50),
        "indicator_p_above_5000": float(n_features > 5000),
        "indicator_p_over_n_over_10": float((n_features / max(n_samples, 1)) > 10.0),
    }
    diakrino_dispersion = meta.get("diakrino_router_dispersion_descriptor")
    if isinstance(diakrino_dispersion, Mapping):
        summary = diakrino_dispersion.get("summary")
        if isinstance(summary, Mapping):
            for key, value in dict(summary).items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    feature_vector[f"diakrino_dispersion_{key}"] = _safe_float(value, 0.0)
    return {
        "dataset_id": str(meta.get("dataset_id", "") or ""),
        "dataset_name": str(meta.get("dataset_name", "") or ""),
        "feature_vector": {key: float(_safe_float(value, 0.0)) for key, value in feature_vector.items()},
    }


@dataclass
class DescriptorOODResult:
    """Descriptor-space OOD evaluation for one auto-router decision."""

    gate_available: bool = False
    gate_enabled: bool = False
    defaulted: bool = False
    score: float = 0.0
    normalized_excess: float = 0.0
    max_zscore: float = 0.0
    outside_feature_count: int = 0
    feature_count: int = 0
    outside_features: list[str] = field(default_factory=list)
    z_threshold: float = 0.0
    max_outside_features: int = 0

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "descriptor_ood_gate_available": bool(self.gate_available),
            "descriptor_ood_gate_enabled": bool(self.gate_enabled),
            "descriptor_ood_defaulted": bool(self.defaulted),
            "auto_router_ood_defaulted": bool(self.defaulted),
            "descriptor_ood_score": _metadata_float(self.score),
            "auto_router_ood_score": _metadata_float(self.score),
            "descriptor_ood_normalized_excess": _metadata_float(self.normalized_excess),
            "descriptor_ood_max_zscore": _metadata_float(self.max_zscore),
            "descriptor_ood_outside_feature_count": int(self.outside_feature_count),
            "descriptor_ood_feature_count": int(self.feature_count),
            "descriptor_ood_outside_features": list(self.outside_features),
            "descriptor_ood_z_threshold": _metadata_float(self.z_threshold),
            "descriptor_ood_max_outside_features": int(self.max_outside_features),
        }


@dataclass
class DescriptorOODGate:
    """Robust per-dimension descriptor envelope persisted with router artifacts."""

    feature_names: tuple[str, ...]
    feature_median: np.ndarray
    feature_scale: np.ndarray
    feature_low: np.ndarray
    feature_high: np.ndarray
    z_threshold: float = 4.0
    score_threshold: float = 0.0
    max_outside_features: int = 0
    enabled: bool = True
    schema_version: int = 1
    policy: str = "cheap_stat_robust_envelope_zscore_v1"

    @classmethod
    def from_manifest(cls, payload: Optional[Mapping[str, Any]]) -> Optional["DescriptorOODGate"]:
        if not isinstance(payload, Mapping) or not payload:
            return None
        raw_names = payload.get("feature_names", [])
        names = tuple(str(name) for name in (raw_names if raw_names is not None else []) if str(name))
        if not names:
            return None
        median = np.asarray(payload.get("feature_median", []), dtype=float).reshape(-1)
        scale = np.asarray(payload.get("feature_scale", []), dtype=float).reshape(-1)
        low = np.asarray(payload.get("feature_low", []), dtype=float).reshape(-1)
        high = np.asarray(payload.get("feature_high", []), dtype=float).reshape(-1)
        n = min(len(names), median.size, scale.size, low.size, high.size)
        if n <= 0:
            return None
        median = np.nan_to_num(median[:n], nan=0.0, posinf=0.0, neginf=0.0)
        scale = np.nan_to_num(np.abs(scale[:n]), nan=1.0, posinf=1.0, neginf=1.0)
        scale = np.maximum(scale, 1e-9)
        low = low[:n]
        high = high[:n]
        low = np.where(np.isfinite(low), low, median)
        high = np.where(np.isfinite(high), high, median)
        high = np.maximum(high, low)
        return cls(
            feature_names=names[:n],
            feature_median=median,
            feature_scale=scale,
            feature_low=low,
            feature_high=high,
            z_threshold=float(payload.get("z_threshold", 4.0) or 4.0),
            score_threshold=float(payload.get("score_threshold", 0.0) or 0.0),
            max_outside_features=int(payload.get("max_outside_features", 0) or 0),
            enabled=bool(payload.get("enabled", True)),
            schema_version=int(payload.get("schema_version", 1) or 1),
            policy=str(payload.get("policy", "cheap_stat_robust_envelope_zscore_v1") or ""),
        )

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "policy": str(self.policy),
            "enabled": bool(self.enabled),
            "feature_names": list(self.feature_names),
            "feature_median": self.feature_median.astype(float).tolist(),
            "feature_scale": self.feature_scale.astype(float).tolist(),
            "feature_low": self.feature_low.astype(float).tolist(),
            "feature_high": self.feature_high.astype(float).tolist(),
            "z_threshold": float(self.z_threshold),
            "score_threshold": float(self.score_threshold),
            "max_outside_features": int(self.max_outside_features),
        }

    def evaluate(self, descriptor: Mapping[str, Any], *, enabled: bool) -> DescriptorOODResult:
        active = bool(enabled and self.enabled)
        result = DescriptorOODResult(
            gate_available=True,
            gate_enabled=active,
            feature_count=len(self.feature_names),
            z_threshold=float(self.z_threshold),
            max_outside_features=int(self.max_outside_features),
        )
        if not active:
            return result
        payload = dict(descriptor.get("feature_vector", descriptor))
        raw = np.asarray([_raw_float(payload.get(name)) for name in self.feature_names], dtype=float)
        finite = np.isfinite(raw)
        values = np.where(finite, raw, self.feature_median)
        below = finite & (raw < self.feature_low)
        above = finite & (raw > self.feature_high)
        nonfinite = ~finite
        outside = below | above | nonfinite
        zscores = np.abs(values - self.feature_median) / np.maximum(self.feature_scale, 1e-9)
        zscores = np.where(finite, zscores, 1e12)
        low_excess = (self.feature_low - values) / np.maximum(self.feature_scale, 1e-9)
        high_excess = (values - self.feature_high) / np.maximum(self.feature_scale, 1e-9)
        excess = np.maximum.reduce([low_excess, high_excess, np.zeros_like(values)])
        excess = np.where(finite, excess, 1e12)
        outside_count = int(np.sum(outside))
        max_zscore = float(np.max(zscores)) if zscores.size else 0.0
        max_excess = float(np.max(excess)) if excess.size else 0.0
        z_component = max_zscore / max(float(self.z_threshold), 1e-9)
        score = float(max(max_excess, z_component if outside_count else 0.0))
        outside_names = [
            str(name)
            for name, is_outside in zip(self.feature_names, outside.tolist())
            if bool(is_outside)
        ][:12]
        result.outside_feature_count = outside_count
        result.outside_features = outside_names
        result.normalized_excess = max_excess
        result.max_zscore = max_zscore
        result.score = score
        result.defaulted = bool(
            outside_count > int(self.max_outside_features)
            and score > float(self.score_threshold)
        )
        return result


@dataclass
class AutoRouterOutput:
    """Auto-router decision emitted by the packaged V25 score model."""

    enabled_methods: list[str]
    config_overrides: Dict[str, Any]
    classification_overrides: Dict[str, Any]
    confidence: float
    head_confidences: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_snapshot(self) -> Dict[str, Any]:
        artifact_identity = dict(self.metadata.get("artifact_identity", {}) or {})
        return {
            "auto_router_enabled": True,
            "auto_router_used": True,
            "auto_router_version": str(AUTO_ROUTER_ARTIFACT_VERSION),
            "auto_router_artifact_identity": artifact_identity,
            "auto_router_artifact_sha256": str(artifact_identity.get("artifact_sha256", "")),
            "auto_router_artifact_manifest_sha256": str(
                artifact_identity.get("manifest_sha256", "")
            ),
            "auto_router_artifact_score_models_sha256": str(
                artifact_identity.get("score_models_sha256", "")
            ),
            "auto_router_selected_candidate_id": str(self.metadata.get("selected_candidate_id", "")),
            "auto_router_raw_selected_candidate_id": str(self.metadata.get("raw_selected_candidate_id", "")),
            "auto_router_default_candidate_id": str(self.metadata.get("default_candidate_id", "")),
            "auto_router_default_candidate_available": bool(
                self.metadata.get("default_candidate_available", True)
            ),
            "auto_router_confidence": float(self.confidence),
            "auto_router_predicted_balanced_accuracy": float(
                self.metadata.get("predicted_balanced_accuracy", self.head_confidences.get("balanced_accuracy", 0.0))
            ),
            "auto_router_predicted_macro_f1": float(
                self.metadata.get("predicted_macro_f1", self.head_confidences.get("macro_f1", 0.0))
            ),
            "auto_router_predicted_utility": float(self.metadata.get("predicted_utility", 0.0)),
            "auto_router_calibrated_utility": float(self.metadata.get("calibrated_utility", 0.0)),
            "auto_router_utility_margin": float(self.metadata.get("utility_margin", 0.0)),
            "auto_router_default_utility_margin": float(self.metadata.get("default_utility_margin", 0.0)),
            "auto_router_beats_default_probability": float(
                self.metadata.get("beats_default_probability", 0.0)
            ),
            "auto_router_policy_defaulted": bool(self.metadata.get("policy_defaulted", False)),
            "auto_router_cost_tie_break_margin": float(self.metadata.get("cost_tie_break_margin", 0.0)),
            "auto_router_cost_tie_break_applied": bool(
                self.metadata.get("cost_tie_break_applied", False)
            ),
            "auto_router_cost_tie_break_raw_candidate_id": str(
                self.metadata.get("cost_tie_break_raw_candidate_id", "")
            ),
            "auto_router_cost_tie_break_selected_candidate_id": str(
                self.metadata.get("cost_tie_break_selected_candidate_id", "")
            ),
            "auto_router_cost_tie_break_eligible_candidate_ids": list(
                self.metadata.get("cost_tie_break_eligible_candidate_ids", []) or []
            ),
            "auto_router_dependence_descriptor_policy": str(
                self.metadata.get("dependence_descriptor_policy", "") or ""
            ),
            "auto_router_dependence_descriptor_model_input_enabled": bool(
                self.metadata.get("dependence_descriptor_model_input_enabled", False)
            ),
            "auto_router_missingness_descriptor_policy": str(
                self.metadata.get("missingness_descriptor_policy", "") or ""
            ),
            "auto_router_missingness_descriptor_model_input_enabled": bool(
                self.metadata.get("missingness_descriptor_model_input_enabled", False)
            ),
            "auto_router_ood_defaulted": bool(self.metadata.get("auto_router_ood_defaulted", False)),
            "auto_router_ood_score": float(self.metadata.get("auto_router_ood_score", 0.0)),
            "auto_router_descriptor_ood_gate_available": bool(
                self.metadata.get("descriptor_ood_gate_available", False)
            ),
            "auto_router_descriptor_ood_gate_enabled": bool(
                self.metadata.get("descriptor_ood_gate_enabled", False)
            ),
            "auto_router_descriptor_ood_score": float(self.metadata.get("descriptor_ood_score", 0.0)),
            "auto_router_descriptor_ood_normalized_excess": float(
                self.metadata.get("descriptor_ood_normalized_excess", 0.0)
            ),
            "auto_router_descriptor_ood_max_zscore": float(
                self.metadata.get("descriptor_ood_max_zscore", 0.0)
            ),
            "auto_router_descriptor_ood_feature_count": int(
                self.metadata.get("descriptor_ood_outside_feature_count", 0)
            ),
            "auto_router_descriptor_ood_features": list(
                self.metadata.get("descriptor_ood_outside_features", []) or []
            ),
            "auto_router_method_count": int(len(self.enabled_methods or [])),
            "auto_router_enabled_methods": list(self.enabled_methods or []),
            "auto_router_config_overrides": dict(self.config_overrides or {}),
            "auto_router_classification_overrides": dict(self.classification_overrides or {}),
            "auto_router_ranked_candidates": list(self.metadata.get("ranked_candidates", []) or []),
            **({"auto_router_crossfit_candidates": self.metadata["crossfit_candidates"]}
               if "crossfit_candidates" in self.metadata else {}),
            "auto_router_crossfit_uncertainty_enabled": bool(
                self.metadata.get("crossfit_uncertainty_enabled", False)
            ),
            "auto_router_crossfit_uncertainty_applied": bool(
                self.metadata.get("crossfit_uncertainty_applied", False)
            ),
            "auto_router_crossfit_uncertainty_fallback_reason": str(
                self.metadata.get("crossfit_uncertainty_fallback_reason", "")
            ),
            "auto_router_crossfit_uncertainty_artifact_sha256": str(
                self.metadata.get("crossfit_uncertainty_artifact_sha256", "")
            ),
        }


@dataclass
class ScoreRouterConfig:
    balanced_accuracy_weight: float = 0.70
    macro_f1_weight: float = 0.30
    confidence_margin_scale: float = 0.02
    min_utility_gain: float = 0.0
    balanced_accuracy_lcb_offset: float = 0.0
    macro_f1_lcb_offset: float = 0.0
    decision_threshold: float = 0.0
    beats_default_probability_threshold: float = 0.0
    support_penalty_scale: float = 0.0
    descriptor_ood_gate_enabled: bool = False
    crossfit_uncertainty_enabled: bool = False
    cost_tie_break_margin: float = 0.0


@dataclass
class ScoreExpandedRouter:
    """Predict candidate BA/F1 scores and select a runnable tabnetics profile."""

    config: ScoreRouterConfig = field(default_factory=ScoreRouterConfig)
    feature_names_: tuple[str, ...] = field(default_factory=tuple, init=False)
    action_feature_names_: tuple[str, ...] = field(default_factory=tuple, init=False)
    candidates_: list[dict[str, Any]] = field(default_factory=list, init=False)
    default_candidate_id_: str = field(default="", init=False)
    feature_median_: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float), init=False, repr=False)
    feature_low_: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float), init=False, repr=False)
    feature_high_: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=float), init=False, repr=False)
    descriptor_ood_gate_: Optional[DescriptorOODGate] = field(default=None, init=False, repr=False)
    score_models_: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    training_metadata_: dict[str, Any] = field(default_factory=dict, init=False)
    artifact_identity_: dict[str, Any] = field(default_factory=dict, init=False)
    crossfit_uncertainty_artifact_: Optional[CrossFitRouterUncertaintyArtifact] = field(
        default=None, init=False, repr=False
    )
    fitted_: bool = field(default=False, init=False)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self.feature_names_

    def _dependence_descriptor_inputs_enabled(self) -> bool:
        return dependence_descriptor_model_input_enabled(
            self.training_metadata_,
            self.feature_names_,
        )

    def _missingness_descriptor_inputs_enabled(self) -> bool:
        return missingness_descriptor_model_input_enabled(
            self.training_metadata_,
            self.feature_names_,
        )

    def _descriptor_vector(self, descriptor: Mapping[str, Any]) -> np.ndarray:
        payload = dict(descriptor.get("feature_vector", descriptor))
        raw = np.asarray([_safe_float(payload.get(name, 0.0), 0.0) for name in self.feature_names_], dtype=float)
        if not self._dependence_descriptor_inputs_enabled():
            dependence_keys = set(DEPENDENCE_DESCRIPTOR_KEYS)
            for idx, name in enumerate(self.feature_names_):
                if str(name) in dependence_keys:
                    raw[int(idx)] = 0.0
        if not self._missingness_descriptor_inputs_enabled():
            missingness_keys = set(MISSINGNESS_DESCRIPTOR_KEYS)
            for idx, name in enumerate(self.feature_names_):
                if str(name) in missingness_keys:
                    raw[int(idx)] = 0.0
        if self.feature_median_.size == 0:
            return raw.reshape(1, -1)
        arr = raw.reshape(1, -1)
        finite_mask = np.isfinite(arr)
        if not np.all(finite_mask):
            arr = np.where(finite_mask, arr, self.feature_median_[None, :])
        return np.clip(arr, self.feature_low_[None, :], self.feature_high_[None, :])

    def _candidate_action_vector(self, candidate: Mapping[str, Any]) -> np.ndarray:
        values = dict(candidate.get("action_features", {}) or {})
        return np.asarray(
            [_safe_float(values.get(name, 0.0), 0.0) for name in self.action_feature_names_],
            dtype=float,
        ).reshape(1, -1)

    def _candidate_matrix(self, descriptor: Mapping[str, Any]) -> np.ndarray:
        x_desc = self._descriptor_vector(descriptor)
        rows = [
            np.concatenate([x_desc, self._candidate_action_vector(candidate)], axis=1)[0]
            for candidate in self.candidates_
        ]
        if not rows:
            raise RuntimeError("ScoreExpandedRouter has no candidates.")
        return np.asarray(rows, dtype=float)

    def _beats_default_probabilities(self, X: np.ndarray, *, strict: bool = False) -> np.ndarray:
        model = self.score_models_.get("beats_default")
        if model is None:
            return np.ones(X.shape[0], dtype=float)
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(X), dtype=float)
            classes = [int(label) for label in getattr(model, "classes_", [0, 1])]
            return probs[:, classes.index(1)] if 1 in classes else np.zeros(X.shape[0], dtype=float)
        raw = np.asarray(model.predict(X), dtype=float)
        if strict:
            return raw
        return np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    def _support_penalties(self) -> np.ndarray:
        values = []
        for candidate in self.candidates_:
            support = max(float(candidate.get("support_dataset_seed_groups", 0) or 0), 1.0)
            values.append(float(self.config.support_penalty_scale) / float(np.sqrt(support)))
        return np.asarray(values, dtype=float)

    def _candidate_method_count(self, idx: int) -> int:
        candidate = self.candidates_[int(idx)]
        raw = candidate.get("method_count")
        try:
            count = int(raw)
        except Exception:
            count = 0
        if count <= 0:
            count = len(candidate.get("enabled_methods", []) or [])
        return int(max(count, 0))

    def _descriptor_with_legacy_inputs_zeroed(self, descriptor: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._dependence_descriptor_inputs_enabled() and self._missingness_descriptor_inputs_enabled():
            return descriptor
        payload = dict(descriptor.get("feature_vector", descriptor))
        zero_keys: set[str] = set()
        if not self._dependence_descriptor_inputs_enabled():
            zero_keys.update(DEPENDENCE_DESCRIPTOR_KEYS)
        if not self._missingness_descriptor_inputs_enabled():
            zero_keys.update(MISSINGNESS_DESCRIPTOR_KEYS)
        if not any(str(name) in zero_keys for name in payload):
            return descriptor
        sanitized = dict(payload)
        for key in zero_keys:
            sanitized[key] = 0.0
        return {"feature_vector": sanitized}

    def _descriptor_ood_result(
        self,
        descriptor: Mapping[str, Any],
        *,
        descriptor_ood_gate_enabled: Optional[bool] = None,
    ) -> DescriptorOODResult:
        enabled = (
            bool(self.config.descriptor_ood_gate_enabled)
            if descriptor_ood_gate_enabled is None
            else bool(descriptor_ood_gate_enabled)
        )
        if self.descriptor_ood_gate_ is None:
            return DescriptorOODResult(gate_available=False, gate_enabled=False)
        return self.descriptor_ood_gate_.evaluate(
            self._descriptor_with_legacy_inputs_zeroed(descriptor),
            enabled=enabled,
        )

    def _guard_default(self, reason: str) -> AutoRouterOutput:
        """Return no overrides when the model cannot safely be scored."""
        guard = self.crossfit_uncertainty_artifact_
        return AutoRouterOutput(
            enabled_methods=[],
            config_overrides={},
            classification_overrides={},
            confidence=0.0,
            metadata={
                "router_type": SCORE_ROUTER_ARTIFACT_TYPE,
                "artifact_identity": dict(self.artifact_identity_),
                "default_candidate_id": self.default_candidate_id_,
                "default_candidate_available": any(
                    str(a.get("id")) == self.default_candidate_id_ for a in self.candidates_
                ),
                "selected_candidate_id": self.default_candidate_id_,
                "policy_defaulted": True,
                "crossfit_uncertainty_enabled": True,
                "crossfit_uncertainty_applied": False,
                "crossfit_uncertainty_fallback_reason": reason,
                "crossfit_uncertainty_artifact_sha256": guard.artifact_sha256 if guard else "",
                "crossfit_candidates": [],
            },
        )

    def predict(
        self,
        descriptor: Mapping[str, Any],
        *,
        descriptor_ood_gate_enabled: Optional[bool] = None,
        crossfit_uncertainty_enabled: Optional[bool] = None,
    ) -> AutoRouterOutput:
        if not self.fitted_:
            raise RuntimeError("ScoreExpandedRouter is not fitted.")
        uncertainty_enabled = (
            bool(self.config.crossfit_uncertainty_enabled)
            if crossfit_uncertainty_enabled is None
            else bool(crossfit_uncertainty_enabled)
        )
        artifact = self.crossfit_uncertainty_artifact_
        if uncertainty_enabled:
            # Check binding before building a matrix. A stale base model can
            # expect a different width or lack one of the fitted score heads.
            if artifact is None:
                return self._guard_default(self.artifact_identity_.get(
                    "guard_error", "uncertainty_artifact_unavailable"
                ))
            try:
                artifact.validate_runtime(
                    base_router_sha256=str(self.artifact_identity_.get(
                        "base_router_sha256", self.artifact_identity_.get("artifact_sha256", "")
                    )),
                    candidate_ids=[str(item.get("id", "")) for item in self.candidates_],
                    descriptor_schema_sha256=router_descriptor_schema_sha256(self.feature_names_),
                )
            except RouterUncertaintyError as exc:
                return self._guard_default(str(exc))
            if not any(str(a.get("id")) == self.default_candidate_id_ for a in self.candidates_):
                return self._guard_default("default_candidate_unavailable")
            if any(self.score_models_.get(k) is None for k in ("balanced_accuracy", "macro_f1")):
                return self._guard_default("score_model_unavailable")
            width = len(self.feature_names_) + len(self.action_feature_names_)
            if any(
                getattr(model, "n_features_in_", width) != width
                for model in self.score_models_.values()
            ):
                return self._guard_default("router_model_width_mismatch")
        ood_result = self._descriptor_ood_result(
            descriptor,
            descriptor_ood_gate_enabled=(
                bool(descriptor_ood_gate_enabled) or uncertainty_enabled
            ),
        )
        X = self._candidate_matrix(descriptor)
        ba = np.asarray(self.score_models_["balanced_accuracy"].predict(X), dtype=float)
        f1 = np.asarray(self.score_models_["macro_f1"].predict(X), dtype=float)
        beats_default_probability = self._beats_default_probabilities(X, strict=uncertainty_enabled)
        invalid_scores = uncertainty_enabled and (
            any(a.shape != (len(X),) or not np.isfinite(a).all() for a in (ba, f1, beats_default_probability))
            or np.any((beats_default_probability < 0) | (beats_default_probability > 1))
        )
        if invalid_scores:
            return self._guard_default("invalid_router_scores")
        ba = np.clip(np.nan_to_num(ba, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        f1 = np.clip(np.nan_to_num(f1, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        ba_lcb = np.clip(ba - float(self.config.balanced_accuracy_lcb_offset), 0.0, 1.0)
        f1_lcb = np.clip(f1 - float(self.config.macro_f1_lcb_offset), 0.0, 1.0)
        raw_utility = float(self.config.balanced_accuracy_weight) * ba + float(self.config.macro_f1_weight) * f1
        utility = (
            float(self.config.balanced_accuracy_weight) * ba_lcb
            + float(self.config.macro_f1_weight) * f1_lcb
            - self._support_penalties()
        )
        order = np.argsort(utility)[::-1]
        top_idx = int(order[0])
        second_utility = float(utility[int(order[1])]) if len(order) > 1 else float(utility[top_idx])
        margin = float(utility[top_idx] - second_utility)
        default_idx_raw = next(
            (idx for idx, candidate in enumerate(self.candidates_) if str(candidate.get("id")) == self.default_candidate_id_),
            None,
        )
        default_candidate_available = default_idx_raw is not None
        default_idx = int(default_idx_raw) if default_idx_raw is not None else top_idx
        default_margin = float(utility[top_idx] - utility[int(default_idx)])
        raw_top_idx = int(top_idx)
        cost_tie_break_applied = False
        cost_tie_break_raw_idx = int(top_idx)
        cost_tie_break_eligible: set[int] = set()
        guard_floor = max(float(self.config.min_utility_gain), float(self.config.decision_threshold))
        margin_policy_defaulted = bool(
            top_idx != int(default_idx)
            and (
                default_margin < guard_floor
                or float(beats_default_probability[top_idx]) < float(self.config.beats_default_probability_threshold)
            )
        )
        if ood_result.defaulted and not default_candidate_available:
            ood_result.defaulted = False
        ood_defaulted = bool(ood_result.defaulted)
        if margin_policy_defaulted or default_margin < float(self.config.min_utility_gain) or ood_defaulted:
            top_idx = int(default_idx)
            margin = max(0.0, float(utility[top_idx] - second_utility))
        else:
            cost_margin = float(max(0.0, self.config.cost_tie_break_margin))
            if cost_margin > 0.0 and len(self.candidates_) > 1:
                band_floor = float(utility[top_idx] - cost_margin)
                eligible = []
                for idx in range(len(self.candidates_)):
                    if float(utility[int(idx)]) < band_floor:
                        continue
                    candidate_default_margin = float(utility[int(idx)] - utility[int(default_idx)])
                    if int(idx) != int(default_idx) and candidate_default_margin < guard_floor:
                        continue
                    if (
                        int(idx) != int(default_idx)
                        and float(beats_default_probability[int(idx)])
                        < float(self.config.beats_default_probability_threshold)
                    ):
                        continue
                    eligible.append(int(idx))
                cost_tie_break_eligible = set(eligible)
                if eligible:
                    chosen_idx = min(
                        eligible,
                        key=lambda idx: (
                            self._candidate_method_count(int(idx)),
                            -float(utility[int(idx)]),
                            str(self.candidates_[int(idx)].get("id", "")),
                        ),
                    )
                    if int(chosen_idx) != int(top_idx):
                        cost_tie_break_applied = True
                        cost_tie_break_raw_idx = int(top_idx)
                        top_idx = int(chosen_idx)
                        remaining = [float(utility[int(i)]) for i in range(len(utility)) if int(i) != int(top_idx)]
                        next_best = max(remaining) if remaining else float(utility[top_idx])
                        margin = max(0.0, float(utility[top_idx] - next_best))
        uncertainty_reason = ""
        uncertainty_applied = False
        uncertainty_lcb: dict[int, float] = {}
        uncertainty_rows = []
        if uncertainty_enabled:
            if not (ood_result.gate_available and ood_result.gate_enabled):
                uncertainty_reason = "descriptor_ood_gate_unavailable_or_disabled"
            elif ood_result.defaulted:
                uncertainty_reason = "descriptor_ood"
            elif self.score_models_.get("beats_default") is None:
                # The legacy implicit win probability of one is uncalibrated.
                uncertainty_reason = "win_probability_model_unavailable"
            else:
                try:
                    eligible: list[int] = []
                    for index, item in sorted(
                        enumerate(self.candidates_), key=lambda pair: str(pair[1].get("id", ""))
                    ):
                        if index == default_idx:
                            continue
                        permitted, reason, lower = artifact.decide(
                            candidate_id=str(item.get("id", "")),
                            predicted_delta_utility=float(raw_utility[index] - raw_utility[default_idx]),
                            beats_default_probability=float(beats_default_probability[index]),
                        )
                        uncertainty_lcb[index] = lower
                        if permitted:
                            eligible.append(index)
                        elif not uncertainty_reason:
                            uncertainty_reason = reason
                    if eligible:
                        top_idx = min(
                            eligible,
                            key=lambda index: (-float(uncertainty_lcb[index]), str(self.candidates_[index].get("id", ""))),
                        )
                        uncertainty_applied = True
                        uncertainty_reason = ""
                    else:
                        top_idx = default_idx
                        uncertainty_reason = uncertainty_reason or "no_candidate_passed_uncertainty"
                except RouterUncertaintyError as exc:
                    top_idx = default_idx
                    uncertainty_reason = str(exc)
            if uncertainty_reason:
                top_idx = default_idx
            policies = {policy.candidate_id: policy for policy in artifact.policies}
            for index, item in enumerate(self.candidates_):
                if index == default_idx:
                    continue
                key = str(item.get("id", ""))
                policy = policies.get(key)
                delta = float(raw_utility[index] - raw_utility[default_idx])
                uncertainty_rows.append({
                    "candidate_id": key,
                    "predicted_delta_utility": delta,
                    "delta_utility_lower_bound": delta - policy.residual_quantile if policy else None,
                    "residual_quantile_level": artifact.residual_quantile_level,
                    "support_count": policy.support_count if policy else 0,
                    "minimum_support": artifact.minimum_support,
                    "beats_default_probability": (
                        float(beats_default_probability[index])
                        if self.score_models_.get("beats_default") is not None else None
                    ),
                    "beats_default_probability_threshold": (
                        policy.beats_default_probability_threshold
                        if policy and policy.calibration_supported else None
                    ),
                    "selected": bool(uncertainty_applied and index == top_idx),
                })
            uncertainty_rows.sort(key=lambda row: row["candidate_id"])
            margin = float(uncertainty_lcb.get(top_idx, 0.0)) if uncertainty_applied else 0.0
        policy_defaulted = (
            bool(not uncertainty_applied)
            if uncertainty_enabled
            else bool(margin_policy_defaulted or ood_defaulted)
        )
        if ood_defaulted:
            confidence = 0.0
        elif margin_policy_defaulted:
            confidence = 1.0
        else:
            confidence = float(
                np.clip(margin / max(float(self.config.confidence_margin_scale), 1e-9), 0.0, 1.0)
            )
        candidate = dict(self.candidates_[top_idx])
        if uncertainty_enabled and not uncertainty_applied:
            # Even a legacy router's declared default can carry overrides.
            # A failed guard must leave the caller's pipeline settings intact.
            candidate = {"id": self.default_candidate_id_}
            confidence = 0.0
        topk_indices = [int(idx) for idx in order[: min(5, len(order))]]
        if int(top_idx) not in topk_indices:
            topk_indices.append(int(top_idx))
        topk = []
        for idx in topk_indices:
            item = dict(self.candidates_[int(idx)])
            topk.append(
                {
                    "candidate_id": str(item.get("id", "")),
                    "predicted_balanced_accuracy": float(ba[int(idx)]),
                    "predicted_macro_f1": float(f1[int(idx)]),
                    "predicted_utility": float(raw_utility[int(idx)]),
                    "calibrated_utility": float(utility[int(idx)]),
                    "beats_default_probability": float(beats_default_probability[int(idx)]),
                    "method_count": int(item.get("method_count", 0) or 0),
                    "cost_tie_break_eligible": bool(int(idx) in cost_tie_break_eligible),
                    "cost_tie_break_selected": bool(cost_tie_break_applied and int(idx) == int(top_idx)),
                    "df_stage_position": item.get("df_stage_position"),
                }
            )
        return AutoRouterOutput(
            enabled_methods=list(candidate.get("enabled_methods", []) or []),
            config_overrides=dict(candidate.get("config_overrides", {}) or {}),
            classification_overrides=dict(candidate.get("classification_overrides", {}) or {}),
            confidence=confidence,
            head_confidences={
                "score_margin": confidence,
                "balanced_accuracy": float(ba[top_idx]),
                "macro_f1": float(f1[top_idx]),
            },
            metadata={
                "router_type": SCORE_ROUTER_ARTIFACT_TYPE,
                "artifact_identity": dict(self.artifact_identity_),
                "selected_candidate_id": str(candidate.get("id", "")),
                "raw_selected_candidate_id": str(self.candidates_[raw_top_idx].get("id", "")),
                "default_candidate_id": str(self.default_candidate_id_),
                "default_candidate_available": bool(default_candidate_available),
                "predicted_balanced_accuracy": float(ba[top_idx]),
                "predicted_macro_f1": float(f1[top_idx]),
                "predicted_balanced_accuracy_lcb": float(ba_lcb[top_idx]),
                "predicted_macro_f1_lcb": float(f1_lcb[top_idx]),
                "predicted_utility": float(raw_utility[top_idx]),
                "calibrated_utility": float(utility[top_idx]),
                "utility_margin": float(margin),
                "default_utility_margin": float(default_margin),
                "beats_default_probability": float(beats_default_probability[top_idx]),
                "policy_defaulted": bool(policy_defaulted),
                "policy_margin_defaulted": bool(margin_policy_defaulted),
                "decision_threshold": float(self.config.decision_threshold),
                "cost_tie_break_margin": float(max(0.0, self.config.cost_tie_break_margin)),
                "cost_tie_break_applied": bool(cost_tie_break_applied),
                "cost_tie_break_raw_candidate_id": str(self.candidates_[cost_tie_break_raw_idx].get("id", ""))
                if cost_tie_break_applied
                else "",
                "cost_tie_break_selected_candidate_id": str(candidate.get("id", ""))
                if cost_tie_break_applied
                else "",
                "cost_tie_break_eligible_candidate_ids": [
                    str(self.candidates_[int(idx)].get("id", "")) for idx in sorted(cost_tie_break_eligible)
                ],
                "dependence_descriptor_policy": str(
                    self.training_metadata_.get("dependence_descriptor_policy", "") or ""
                ),
                "dependence_descriptor_model_input_enabled": bool(
                    self._dependence_descriptor_inputs_enabled()
                ),
                "missingness_descriptor_policy": str(
                    self.training_metadata_.get("missingness_descriptor_policy", "") or ""
                ),
                "missingness_descriptor_model_input_enabled": bool(
                    self._missingness_descriptor_inputs_enabled()
                ),
                "ranked_candidates": topk,
                **({"crossfit_candidates": uncertainty_rows} if uncertainty_enabled else {}),
                "crossfit_uncertainty_enabled": bool(uncertainty_enabled),
                "crossfit_uncertainty_applied": bool(uncertainty_applied),
                "crossfit_uncertainty_fallback_reason": str(uncertainty_reason),
                "crossfit_uncertainty_artifact_sha256": (
                    self.crossfit_uncertainty_artifact_.artifact_sha256
                    if self.crossfit_uncertainty_artifact_ is not None else ""
                ),
                **ood_result.to_metadata(),
            },
        )

    @classmethod
    def from_components(
        cls,
        *,
        feature_names: Sequence[str],
        action_feature_names: Sequence[str],
        candidates: Sequence[Mapping[str, Any]],
        default_candidate_id: str,
        feature_median: Sequence[float],
        feature_low: Sequence[float],
        feature_high: Sequence[float],
        score_models: Mapping[str, Any],
        descriptor_ood_gate: Optional[Mapping[str, Any] | DescriptorOODGate] = None,
        config: Optional[ScoreRouterConfig] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        artifact_identity: Optional[Mapping[str, Any]] = None,
        crossfit_uncertainty_artifact: Optional[
            Mapping[str, Any] | CrossFitRouterUncertaintyArtifact
        ] = None,
    ) -> "ScoreExpandedRouter":
        router = cls(config=config or ScoreRouterConfig())
        router.feature_names_ = tuple(str(name) for name in feature_names)
        router.action_feature_names_ = tuple(str(name) for name in action_feature_names)
        router.candidates_ = [dict(candidate) for candidate in candidates]
        router.default_candidate_id_ = str(default_candidate_id)
        router.feature_median_ = np.asarray(feature_median, dtype=float)
        router.feature_low_ = np.asarray(feature_low, dtype=float)
        router.feature_high_ = np.asarray(feature_high, dtype=float)
        if isinstance(descriptor_ood_gate, DescriptorOODGate):
            router.descriptor_ood_gate_ = descriptor_ood_gate
        else:
            router.descriptor_ood_gate_ = DescriptorOODGate.from_manifest(descriptor_ood_gate)
        router.score_models_ = dict(score_models)
        router.training_metadata_ = dict(metadata or {})
        router.artifact_identity_ = dict(artifact_identity or {})
        if isinstance(crossfit_uncertainty_artifact, CrossFitRouterUncertaintyArtifact):
            router.crossfit_uncertainty_artifact_ = crossfit_uncertainty_artifact
        elif crossfit_uncertainty_artifact is not None:
            router.crossfit_uncertainty_artifact_ = CrossFitRouterUncertaintyArtifact.from_dict(
                crossfit_uncertainty_artifact
            )
        router.fitted_ = True
        return router

    @classmethod
    def load(cls, model_dir: Path | str) -> "ScoreExpandedRouter":
        path = Path(model_dir)
        manifest_bytes = (path / "manifest.json").read_bytes()
        score_models_bytes = (path / "score_models.joblib").read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if str(manifest.get("artifact_type", "")) != SCORE_ROUTER_ARTIFACT_TYPE:
            raise ValueError(f"Not a {SCORE_ROUTER_ARTIFACT_TYPE} artifact: {path}")
        identity = _router_artifact_identity(
            path, manifest_bytes=manifest_bytes, score_models_bytes=score_models_bytes
        )
        guard = None
        if "crossfit_uncertainty_artifact" in manifest:
            # Preserve the exact full-artifact digest for audit. The policy
            # itself binds the separately reproducible, non-recursive base.
            try:
                identity["base_router_sha256"] = router_base_sha256(manifest, score_models_bytes)
                parsed = CrossFitRouterUncertaintyArtifact.from_dict(manifest["crossfit_uncertainty_artifact"])
                if parsed.artifact_sha256 != manifest.get("crossfit_uncertainty_artifact_sha256"):
                    raise RouterUncertaintyError("guard digest mismatch")
                guard = parsed
            except (TypeError, ValueError, OverflowError, AttributeError):
                identity["guard_error"] = "uncertainty_artifact_invalid"
        return cls.from_components(
            feature_names=manifest.get("feature_names", []) or [],
            action_feature_names=manifest.get("action_feature_names", []) or [],
            candidates=manifest.get("candidates", []) or [],
            default_candidate_id=str(manifest.get("default_candidate_id", "") or ""),
            feature_median=manifest.get("feature_median", []) or [],
            feature_low=manifest.get("feature_low", []) or [],
            feature_high=manifest.get("feature_high", []) or [],
            descriptor_ood_gate=manifest.get("descriptor_ood_gate"),
            score_models=joblib.load(io.BytesIO(score_models_bytes)),
            config=ScoreRouterConfig(**dict(manifest.get("config", {}) or {})),
            metadata=dict(manifest.get("training_metadata", {}) or {}),
            artifact_identity=identity,
            crossfit_uncertainty_artifact=guard,
        )


def default_artifact_path() -> Path:
    """Return the bundled V25 router artifact directory."""

    return Path(
        resources.files("tabnetics.auto_router").joinpath(
            "artifacts", AUTO_ROUTER_ARTIFACT_VERSION
        )
    )


def load_default_auto_router(model_dir: Optional[Path | str] = None) -> ScoreExpandedRouter:
    """Construct a fresh router from the exact artifact bytes for each call."""

    path = Path(model_dir) if model_dir is not None else default_artifact_path()
    return ScoreExpandedRouter.load(path)


def predict_auto_router(
    X: Any,
    y: Any,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    model_dir: Optional[Path | str] = None,
    descriptor_ood_gate_enabled: bool = False,
    crossfit_uncertainty_enabled: bool = False,
) -> AutoRouterOutput:
    """Compute a dataset descriptor and emit the V25 auto-router decision."""

    descriptor = compute_dataset_descriptor(X, y, metadata=metadata)
    return load_default_auto_router(model_dir).predict(
        descriptor,
        descriptor_ood_gate_enabled=bool(descriptor_ood_gate_enabled),
        crossfit_uncertainty_enabled=bool(crossfit_uncertainty_enabled),
    )


def _set_nested_distribution_attr(config: Any, key: str, value: Any) -> bool:
    dist_cfg = getattr(config, "dist_config", None)
    if dist_cfg is None:
        return False
    if str(key) == "df_family_set":
        setattr(dist_cfg, "family_set", str(value))
        return True
    return False


def _set_classification_attr(config: Any, key: str, value: Any) -> None:
    cls_cfg = getattr(config, "classification", None)
    if cls_cfg is not None:
        try:
            setattr(cls_cfg, key, value)
        except Exception:
            pass
    flat_key = _CLASSIFICATION_ALIAS_MAP.get(str(key))
    setattr(config, flat_key or str(key), value)


def _set_config_attr(config: Any, key: str, value: Any) -> None:
    key_s = str(key)
    if key_s == "max_train_samples" and (value is None or int(value) <= 0):
        setattr(config, key_s, None)
        return
    inverse_toggles = {
        "disable_cdf_transform": "apply_cdf_transform",
        "disable_cdf_reliability_gate": "cdf_reliability_gate",
        "disable_rank_prefilter": "use_rank_prefilter",
    }
    positive_aliases = {
        "enable_cdf_block_gating_cv": "cdf_block_gating_cv",
        "enable_df_fastpath": "df_fastpath_enabled",
        "enable_fs_adaptive_portfolio_sizing": "fs_adaptive_portfolio_sizing_enabled",
        "enable_fs_ipss_eats_threshold": "fs_ipss_use_eats_threshold",
    }
    if _set_nested_distribution_attr(config, key_s, value):
        setattr(config, key_s, value)
        return
    if key_s in inverse_toggles:
        setattr(config, inverse_toggles[key_s], not bool(value))
        setattr(config, key_s, bool(value))
        return
    if key_s in positive_aliases:
        setattr(config, positive_aliases[key_s], bool(value))
        setattr(config, key_s, bool(value))
        return
    if isinstance(value, list):
        value = tuple(value)
    setattr(config, key_s, value)


def apply_router_output(config: Any, output: AutoRouterOutput) -> Any:
    """Apply an auto-router decision onto a DFFSConfig-like object."""

    enabled_methods = list(output.enabled_methods or [])
    if enabled_methods:
        setattr(config, "enabled_methods", tuple(str(m) for m in enabled_methods if str(m).strip()))
    for key, raw_value in dict(output.config_overrides or {}).items():
        _set_config_attr(config, str(key), _clean_scalar(raw_value))
    for key, raw_value in dict(output.classification_overrides or {}).items():
        _set_classification_attr(config, str(key), _clean_scalar(raw_value))
    setattr(config, "auto_router_enabled", False)
    setattr(config, "auto_router_last_decision", output.to_snapshot())
    return config
