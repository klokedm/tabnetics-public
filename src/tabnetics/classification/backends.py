"""Classifier backend abstraction for Stage-2 final model selection.

This module is intentionally scoped to the final classifier step after feature
selection. It does not participate in Stage-1 feature-selection oracle scoring.
"""

from __future__ import annotations

import concurrent.futures
import logging
import os
from importlib import metadata
from pathlib import Path
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.covariance import LedoitWolf, OAS
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.feature_selection import f_classif
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.random_projection import GaussianRandomProjection
from sklearn.svm import SVC

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None  # type: ignore[assignment]

from tabnetics.classification._svc import calibrate_svc as _calibrate_svc
from tabnetics.classification.conformance import (
    ProbabilityRequirement,
    extract_probability_matrix,
    inspect_fitted_classifier,
)
from tabnetics.classification.elastic_net_path import ElasticNetPathClassifier
from tabnetics.classification.regularized import DiagonalShrinkageClassifier, RBFKernelRidgeClassifier
from tabnetics.classification.selection import allocate_candidates, paired_fold_choice
from tabnetics.classification.registry import (
    CLASSIFIER_COMPLEXITY_PRIORS,
    CLASSIFIER_SPECS,
    DEFAULT_CLASSIFIER_REGISTRY,
    FLAML_NATIVE_TUNING_KEYS,
    REGIME_CLASSIFIER_POOLS,
    REGIME_HDLSS_EXTREME,
    REGIME_HDLSS_MODERATE,
    REGIME_STANDARD,
    BuilderKind,
    ClassifierRuntimeFacts,
    ClassifierSpec,
    ProbabilityKind,
    ResolvedClassifierCapabilities,
    SupportLevel,
    TuningKind,
    UnknownClassifierError,
    resolve_classifier_capabilities,
)
from tabnetics.datasets.tier_classifier import (
    classifier_oracle_shrinkage_factor as _classifier_oracle_shrinkage_factor,
)
try:
    from tabnetics.core.compat import make_logistic_regression
except Exception:
    from tabnetics.core.compat import make_logistic_regression  # type: ignore

try:  # Optional dependency.
    from catboost import CatBoostClassifier  # type: ignore
except Exception:  # pragma: no cover
    CatBoostClassifier = None  # type: ignore

try:  # Optional dependency.
    from lightgbm import LGBMClassifier  # type: ignore
except Exception:  # pragma: no cover
    LGBMClassifier = None  # type: ignore

try:  # Optional CPU generalized additive model, installed with tabnetics[ebm].
    from interpret.glassbox import ExplainableBoostingClassifier
except ImportError:  # pragma: no cover - optional dependency absent
    ExplainableBoostingClassifier = None  # type: ignore[assignment]

def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _pytabkit_classifier(name: str):
    try:
        if name == "tabm_official":
            from pytabkit import TabM_D_Classifier
            return TabM_D_Classifier
        from pytabkit import RealMLP_TD_Classifier
        return RealMLP_TD_Classifier
    except ImportError:
        return None

try:
    from tabnetics.core.mnpo import (
        aggregate_payoff_matrix,
        compute_banzhaf_values,
        fit_shapley_weights,
        fit_tritrust_weights,
        james_stein_shrinkage,
        lower_tail_cvar,
        matrix_from_scalar_scores,
        mirror_descent_reference_regularized,
        pairwise_pref_from_fold_scores,
    )
except Exception:
    from tabnetics.core.mnpo import (  # type: ignore
        aggregate_payoff_matrix,
        compute_banzhaf_values,
        fit_shapley_weights,
        fit_tritrust_weights,
        james_stein_shrinkage,
        lower_tail_cvar,
        matrix_from_scalar_scores,
        mirror_descent_reference_regularized,
        pairwise_pref_from_fold_scores,
    )


logger = logging.getLogger(__name__)

OptionalModelBuildResult = Tuple[Optional[BaseEstimator], Optional[str]]
OptionalModelBuildReturn = Union[Optional[BaseEstimator], OptionalModelBuildResult]


class ClassifierCandidateAdmissionError(RuntimeError):
    """Raised when an explicit candidate request leaves no constructible model."""

    def __init__(self, backend: str, diagnostics: Sequence[Mapping[str, Any]]):
        self.backend = str(backend)
        self.diagnostics = [dict(value) for value in diagnostics]
        requested = [str(value.get("requested_name", "")) for value in diagnostics]
        super().__init__(
            f"{self.backend} classifier request produced no constructible candidates; "
            f"requested={requested!r}"
        )


class SampleWeightRoutingError(ValueError):
    """Raised when requested weights cannot be safely routed to an estimator."""


class NativeCategoricalStage2Error(RuntimeError):
    """Fail-closed error for the narrow native categorical Stage-2 adapter."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        diagnostics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.diagnostics = dict(diagnostics or {})


@dataclass(frozen=True, slots=True)
class NativeCategoricalStage2Adapter:
    """Concrete DataFrame adapter for one admitted native categorical family."""

    canonical_name: str
    dependency_name: str
    adapter_identity: str
    estimator_class: Any

    @property
    def dependency_facts(self) -> Mapping[str, bool]:
        return {str(self.dependency_name): True}

    def _validate_frame(
        self,
        X: Any,
        *,
        categorical_columns: Sequence[str],
    ) -> None:
        if pd is None or not isinstance(X, pd.DataFrame):
            raise NativeCategoricalStage2Error(
                "native_stage2_view_not_dataframe",
                "Native categorical Stage-2 adapters require a pandas DataFrame.",
                diagnostics={"observed_type": type(X).__name__},
            )
        actual_columns = tuple(str(value) for value in X.columns)
        if len(set(actual_columns)) != len(actual_columns):
            raise NativeCategoricalStage2Error(
                "native_stage2_view_duplicate_columns",
                "Native categorical Stage-2 DataFrames must have unique columns.",
                diagnostics={"columns": list(actual_columns)},
            )
        requested_categories = tuple(str(value) for value in categorical_columns)
        if not requested_categories:
            raise NativeCategoricalStage2Error(
                "native_stage2_no_selected_categorical_columns",
                "The explicit native route requires at least one selected categorical column.",
            )
        if len(set(requested_categories)) != len(requested_categories):
            raise NativeCategoricalStage2Error(
                "native_stage2_duplicate_categorical_columns",
                "Native categorical Stage-2 category columns must be unique.",
                diagnostics={"categorical_columns": list(requested_categories)},
            )
        missing = [name for name in requested_categories if name not in actual_columns]
        if missing:
            raise NativeCategoricalStage2Error(
                "native_stage2_categorical_column_missing",
                "Native categorical Stage-2 category columns are absent from the DataFrame.",
                diagnostics={"missing_columns": missing, "columns": list(actual_columns)},
            )
        for name in requested_categories:
            if not isinstance(X[name].dtype, pd.CategoricalDtype):
                raise NativeCategoricalStage2Error(
                    "native_stage2_categorical_dtype_mismatch",
                    "Native categorical Stage-2 category columns must retain CategoricalDtype.",
                    diagnostics={"feature": name, "dtype": str(X[name].dtype)},
                )

    def build(self, *, seed: int, n_classes: int, n_jobs: int = 1) -> BaseEstimator:
        if self.canonical_name == "catboost":
            return self.estimator_class(
                depth=6,
                learning_rate=0.05,
                n_estimators=250,
                loss_function="MultiClass" if int(n_classes) > 2 else "Logloss",
                verbose=False,
                random_seed=int(seed),
                allow_writing_files=False,
            )
        if self.canonical_name == "lgbm":
            return self.estimator_class(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                random_state=int(seed),
                n_jobs=int(max(1, n_jobs)),
                verbosity=-1,
            )
        raise NativeCategoricalStage2Error(
            "native_stage2_adapter_unknown",
            "No native categorical Stage-2 adapter is registered for this classifier.",
            diagnostics={"canonical_name": self.canonical_name},
        )

    def fit(
        self,
        model: BaseEstimator,
        X: Any,
        y: Sequence[Any],
        *,
        categorical_columns: Sequence[str],
    ) -> BaseEstimator:
        self._validate_frame(X, categorical_columns=categorical_columns)
        y_arr = np.asarray(y).ravel()
        if int(X.shape[0]) != int(y_arr.size):
            raise NativeCategoricalStage2Error(
                "native_stage2_fit_row_mismatch",
                "Native categorical Stage-2 fit rows do not match labels.",
                diagnostics={"x_rows": int(X.shape[0]), "y_rows": int(y_arr.size)},
            )
        try:
            if self.canonical_name == "catboost":
                # Names bind the feature declaration to the checked DataFrame
                # order; positions could silently drift after a selected view is
                # rebuilt.
                model.fit(X, y_arr, cat_features=list(categorical_columns))
            else:
                # LightGBM consumes pandas categorical dtypes directly.  Do not
                # cast this view to ndarray or hand it a category index list.
                model.fit(X, y_arr)
        except NativeCategoricalStage2Error:
            raise
        except Exception as exc:
            raise NativeCategoricalStage2Error(
                "native_stage2_fit_failed",
                "The admitted native categorical estimator rejected the checked DataFrame view.",
                diagnostics={
                    "canonical_name": self.canonical_name,
                    "adapter_identity": self.adapter_identity,
                    "error_type": type(exc).__name__,
                },
            ) from exc
        return model

    def predict(self, model: BaseEstimator, X: Any, *, categorical_columns: Sequence[str]) -> np.ndarray:
        self._validate_frame(X, categorical_columns=categorical_columns)
        try:
            return np.asarray(model.predict(X)).ravel()
        except Exception as exc:
            raise NativeCategoricalStage2Error(
                "native_stage2_predict_failed",
                "The native categorical estimator rejected the checked DataFrame at predict time.",
                diagnostics={
                    "canonical_name": self.canonical_name,
                    "error_type": type(exc).__name__,
                },
            ) from exc

    def predict_proba(
        self,
        model: BaseEstimator,
        X: Any,
        *,
        categorical_columns: Sequence[str],
    ) -> np.ndarray:
        self._validate_frame(X, categorical_columns=categorical_columns)
        method = getattr(model, "predict_proba", None)
        if not callable(method):
            raise NativeCategoricalStage2Error(
                "native_stage2_predict_proba_unavailable",
                "The admitted native categorical estimator does not expose predict_proba.",
                diagnostics={"canonical_name": self.canonical_name},
            )
        try:
            return np.asarray(method(X), dtype=float)
        except Exception as exc:
            raise NativeCategoricalStage2Error(
                "native_stage2_predict_proba_failed",
                "The native categorical estimator rejected the checked DataFrame at predict_proba time.",
                diagnostics={
                    "canonical_name": self.canonical_name,
                    "error_type": type(exc).__name__,
                },
            ) from exc


def resolve_native_categorical_stage2_adapter(
    classifier_name: str,
) -> NativeCategoricalStage2Adapter:
    """Resolve an actually importable singleton native categorical adapter."""

    try:
        spec = DEFAULT_CLASSIFIER_REGISTRY.get(str(classifier_name))
    except Exception as exc:
        raise NativeCategoricalStage2Error(
            "native_stage2_classifier_unknown",
            "Native categorical Stage-2 routing requires a registered CatBoost or LightGBM classifier.",
            diagnostics={"classifier_name": str(classifier_name)},
        ) from exc
    canonical_name = str(spec.name)
    if canonical_name == "catboost":
        if CatBoostClassifier is None:
            raise NativeCategoricalStage2Error(
                "native_stage2_dependency_unavailable",
                "CatBoost is not importable for the explicit native categorical Stage-2 route.",
                diagnostics={"classifier_name": str(classifier_name), "dependency": "catboost"},
            )
        return NativeCategoricalStage2Adapter(
            canonical_name="catboost",
            dependency_name="catboost",
            adapter_identity="catboost_dataframe_named_cat_features_v1",
            estimator_class=CatBoostClassifier,
        )
    if canonical_name == "lgbm":
        if LGBMClassifier is None:
            raise NativeCategoricalStage2Error(
                "native_stage2_dependency_unavailable",
                "LightGBM is not importable for the explicit native categorical Stage-2 route.",
                diagnostics={"classifier_name": str(classifier_name), "dependency": "lightgbm"},
            )
        return NativeCategoricalStage2Adapter(
            canonical_name="lgbm",
            dependency_name="lightgbm",
            adapter_identity="lightgbm_pandas_categorical_dtype_v1",
            estimator_class=LGBMClassifier,
        )
    raise NativeCategoricalStage2Error(
        "native_stage2_classifier_unsupported",
        "Native categorical Stage-2 routing is limited to CatBoost or LightGBM.",
        diagnostics={
            "classifier_name": str(classifier_name),
            "canonical_name": canonical_name,
        },
    )


def fit_native_categorical_stage2_singleton(
    *,
    adapter: NativeCategoricalStage2Adapter,
    X_train: Any,
    y_train: Sequence[Any],
    categorical_columns: Sequence[str],
    seed: int,
    fold_view_factory: Callable[
        [np.ndarray, np.ndarray],
        tuple[Any, Any, Sequence[str], Mapping[str, Any]],
    ],
    cv_splits: int = 5,
    max_train_test_gap: float = 0.0,
    n_jobs: int = 1,
) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
    """Cross-validate one explicit native categorical estimator without fallback.

    Every fold is independently constructed and receives a fold-local typed
    DataFrame from ``fold_view_factory``.  This deliberately avoids sklearn's
    generic CV helpers because their numeric coercion would erase the
    categorical dtype contract and reuse outer-fold category vocabularies.
    """

    adapter._validate_frame(X_train, categorical_columns=categorical_columns)
    y_arr = np.asarray(y_train).ravel()
    if int(X_train.shape[0]) != int(y_arr.size):
        raise NativeCategoricalStage2Error(
            "native_stage2_cv_row_mismatch",
            "Native categorical Stage-2 CV rows do not match labels.",
            diagnostics={"x_rows": int(X_train.shape[0]), "y_rows": int(y_arr.size)},
        )
    classes, counts = np.unique(y_arr, return_counts=True)
    n_classes = int(classes.size)
    if n_classes < 2:
        raise NativeCategoricalStage2Error(
            "native_stage2_cv_single_class",
            "Native categorical Stage-2 routing requires at least two classes.",
        )
    effective_n_jobs = int(max(1, n_jobs))
    fallback = adapter.build(
        seed=int(seed), n_classes=n_classes, n_jobs=effective_n_jobs
    )
    min_class_count = int(np.min(counts)) if counts.size else 0
    effective_splits = int(min(max(2, int(cv_splits)), min_class_count))
    if effective_splits < 2:
        meta: Dict[str, Any] = {
            "classification_backend_used": "sklearn_native_categorical_singleton",
            "model_cv_resampling_source": "insufficient_class_counts",
            "model_cv_constructed_candidates": (adapter.canonical_name,),
            "model_cv_evaluated_candidates": tuple(),
            "model_cv_candidate_scores": {},
            "model_cv_failed_candidates": tuple(),
            "model_cv_candidate_failure_reasons": {},
            "native_categorical_stage2": {
                "enabled": True,
                "adapter_identity": adapter.adapter_identity,
                "canonical_name": adapter.canonical_name,
                "categorical_columns": list(categorical_columns),
                "cv_fit_count": 0,
                "cv_skip_reason": "insufficient_class_counts",
            },
        }
        meta.update(
            _selection_identity_metadata(
                backend="sklearn_native_categorical_singleton",
                requested_name=adapter.canonical_name,
                outward_name=adapter.canonical_name,
                effective_model_name=adapter.canonical_name,
                canonical_name=adapter.canonical_name,
                fallback_reason="insufficient_class_counts",
            )
        )
        return fallback, adapter.canonical_name, float("nan"), float("nan"), 0, meta

    cv = StratifiedKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=int(seed),
    )
    scores: list[float] = []
    gaps: list[float] = []
    fold_view_records: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(cv.split(X_train, y_arr)):
        train_positions = np.asarray(train_idx, dtype=int)
        test_positions = np.asarray(test_idx, dtype=int)
        (
            train_view,
            test_view,
            fold_categorical_columns,
            fold_view_record,
        ) = fold_view_factory(train_positions, test_positions)
        fold_categories = tuple(str(value) for value in fold_categorical_columns)
        fold_model = adapter.build(
            seed=int(seed) + int(fold_index) + 1,
            n_classes=n_classes,
            n_jobs=effective_n_jobs,
        )
        adapter.fit(
            fold_model,
            train_view,
            y_arr[train_positions],
            categorical_columns=fold_categories,
        )
        test_pred = adapter.predict(
            fold_model,
            test_view,
            categorical_columns=fold_categories,
        )
        if int(test_pred.size) != int(test_positions.size):
            raise NativeCategoricalStage2Error(
                "native_stage2_cv_prediction_row_mismatch",
                "Native categorical Stage-2 CV prediction row count is invalid.",
                diagnostics={
                    "fold": int(fold_index),
                    "expected_rows": int(test_positions.size),
                    "observed_rows": int(test_pred.size),
                },
            )
        score = float(balanced_accuracy_score(y_arr[test_positions], test_pred))
        scores.append(score)
        record = dict(fold_view_record or {})
        record.update(
            {
                "fold": int(fold_index),
                "fold_train_rows": int(train_positions.size),
                "fold_validation_rows": int(test_positions.size),
                "fold_categorical_columns": list(fold_categories),
            }
        )
        fold_view_records.append(record)
        if float(max_train_test_gap) > 0.0:
            train_pred = adapter.predict(
                fold_model,
                train_view,
                categorical_columns=fold_categories,
            )
            train_score = float(
                balanced_accuracy_score(y_arr[train_positions], train_pred)
            )
            gaps.append(float(train_score - score))
    mean_gap = float(np.mean(gaps)) if gaps else 0.0
    if float(max_train_test_gap) > 0.0 and mean_gap > float(max_train_test_gap):
        raise NativeCategoricalStage2Error(
            "native_stage2_cv_gap_rejected",
            "The explicit native categorical singleton exceeded the configured Stage-2 train/test gap limit.",
            diagnostics={"mean_train_test_gap": mean_gap, "max_train_test_gap": float(max_train_test_gap)},
        )
    score_arr = np.asarray(scores, dtype=float)
    score = float(np.mean(score_arr))
    std = float(np.std(score_arr, ddof=1)) if score_arr.size > 1 else 0.0
    meta = {
        "classification_backend_used": "sklearn_native_categorical_singleton",
        "model_cv_resampling_source": "native_stratified_kfold",
        "model_cv_constructed_candidates": (adapter.canonical_name,),
        "model_cv_evaluated_candidates": (adapter.canonical_name,),
        "model_cv_candidate_scores": {adapter.canonical_name: score},
        "model_cv_failed_candidates": tuple(),
        "model_cv_candidate_failure_reasons": {},
        "model_cv_train_test_gaps": {adapter.canonical_name: mean_gap},
        "native_categorical_stage2": {
            "enabled": True,
            "adapter_identity": adapter.adapter_identity,
            "canonical_name": adapter.canonical_name,
            "categorical_columns": [str(value) for value in categorical_columns],
            "cv_fit_count": int(effective_splits),
            "cv_skip_reason": None,
            "cv_train_test_gap": mean_gap,
            "cv_preprocessor_scope": "fold_local",
            "cv_fold_views": fold_view_records,
        },
    }
    meta.update(
        _selection_identity_metadata(
            backend="sklearn_native_categorical_singleton",
            requested_name=adapter.canonical_name,
            outward_name=adapter.canonical_name,
            effective_model_name=adapter.canonical_name,
            canonical_name=adapter.canonical_name,
        )
    )
    return fallback, adapter.canonical_name, score, std, int(effective_splits), meta


def _sample_weight_mass(weights: np.ndarray) -> float:
    """Return finite-precision total mass without allowing silent overflow."""

    try:
        return float(math.fsum(float(value) for value in np.asarray(weights).ravel()))
    except OverflowError:
        return float("inf")


def _coerce_backend_sample_weight(
    sample_weight: Optional[Sequence[float]],
    *,
    n_rows: int,
) -> Optional[np.ndarray]:
    if sample_weight is None:
        return None
    try:
        weights = np.asarray(sample_weight, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise SampleWeightRoutingError(
            "sample_weight_invalid_numeric_values"
        ) from exc
    if int(weights.size) != int(n_rows):
        raise SampleWeightRoutingError(
            "sample_weight_length_mismatch:"
            f"expected={int(n_rows)}:observed={int(weights.size)}"
        )
    if not np.all(np.isfinite(weights)):
        raise SampleWeightRoutingError("sample_weight_nonfinite")
    if np.any(weights < 0.0):
        raise SampleWeightRoutingError("sample_weight_negative")
    total_mass = _sample_weight_mass(weights)
    if not math.isfinite(total_mass):
        raise SampleWeightRoutingError("sample_weight_nonfinite_mass")
    if not total_mass > 0.0:
        raise SampleWeightRoutingError("sample_weight_zero_mass")
    return weights


def fit_estimator_with_sample_weight(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: Optional[Sequence[float]] = None,
) -> str:
    """Fit an estimator with an explicit, fail-closed weight route.

    A plain sklearn estimator receives ``sample_weight`` directly.  A sklearn
    ``Pipeline`` receives it only through its terminal estimator.  The helper
    never retries an unweighted fit after a routing failure.
    """

    x = np.asarray(X)
    y_arr = np.asarray(y).ravel()
    if x.ndim != 2 or int(x.shape[0]) != int(y_arr.size):
        raise SampleWeightRoutingError("sample_weight_fit_input_row_mismatch")
    weights = _coerce_backend_sample_weight(sample_weight, n_rows=int(y_arr.size))
    if weights is None:
        model.fit(x, y_arr)
        return "not_requested"
    try:
        if isinstance(model, Pipeline):
            if not model.steps:
                raise SampleWeightRoutingError("sample_weight_pipeline_missing_terminal")
            final_name = str(model.steps[-1][0])
            model.fit(x, y_arr, **{f"{final_name}__sample_weight": weights})
            return f"pipeline:{final_name}__sample_weight"
        model.fit(x, y_arr, sample_weight=weights)
        return "direct:sample_weight"
    except SampleWeightRoutingError:
        raise
    except Exception as exc:
        raise SampleWeightRoutingError(
            "sample_weight_route_failed:"
            f"{type(model).__module__}.{type(model).__qualname__}:"
            f"{type(exc).__name__}"
        ) from exc


# Legacy public names remain available as immutable registry-backed views.
REGIME_POOLS = REGIME_CLASSIFIER_POOLS
CLASSIFIER_COMPLEXITY_PRIOR = CLASSIFIER_COMPLEXITY_PRIORS

# Tree-based model families subject to train/test gap gating and complexity penalty.
_TREE_MODEL_NAMES: frozenset[str] = frozenset(
    spec.name for spec in CLASSIFIER_SPECS.values() if spec.tree_model
)
__tabnetics_execution_isolated_state__ = {
    "CLASSIFIER_COMPLEXITY_PRIOR": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "FLAML_NATIVE_BY_FAMILY": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "REGIME_POOLS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "_TREE_MODEL_NAMES": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}

_MULTICLASS_COMPLEXITY_PRIOR_THRESHOLD = 5


def _adjust_complexity_priors(
    n_classes: int,
    *,
    threshold: int = _MULTICLASS_COMPLEXITY_PRIOR_THRESHOLD,
) -> Dict[str, float]:
    """Flatten complexity priors for multiclass tasks (K >= *threshold*).

    When K is large, global safe-model bias (LR dominance) hurts more than
    model complexity.  Compress the prior gap so that performance evidence
    dominates the complexity oracle matrix.
    """
    if int(n_classes) < int(threshold):
        return dict(CLASSIFIER_COMPLEXITY_PRIOR)
    # Linear compression: gap between best (1.0) and worst (0.34) shrinks
    # from 0.66 to ~0.20, keeping relative ordering intact.
    return {k: 0.7 + 0.3 * v for k, v in CLASSIFIER_COMPLEXITY_PRIOR.items()}


def _canonicalize_regime_name(name: str) -> Optional[str]:
    key = str(name or "").strip().lower()
    aliases = {
        "extreme": REGIME_HDLSS_EXTREME,
        "hdlss_extreme": REGIME_HDLSS_EXTREME,
        "moderate": REGIME_HDLSS_MODERATE,
        "hdlss_moderate": REGIME_HDLSS_MODERATE,
        "standard": REGIME_STANDARD,
        "std": REGIME_STANDARD,
    }
    return aliases.get(key)


def _parse_regime_candidate_exclusions(entries: Sequence[str]) -> Dict[str, Set[str]]:
    parsed: Dict[str, Set[str]] = {}
    for raw in entries:
        text = str(raw or "").strip()
        if not text:
            continue
        sep = ":" if ":" in text else "=" if "=" in text else ""
        if not sep:
            continue
        regime_raw, models_raw = text.split(sep, 1)
        regime = _canonicalize_regime_name(regime_raw)
        if regime is None:
            continue
        model_names = {
            str(token).strip()
            for token in str(models_raw).replace("|", ",").split(",")
            if str(token).strip()
        }
        if not model_names:
            continue
        parsed.setdefault(str(regime), set()).update(model_names)
    return parsed


def _parse_complexity_prior_overrides(entries: Sequence[str]) -> Dict[str, float]:
    parsed: Dict[str, float] = {}
    for raw in entries:
        text = str(raw or "").strip()
        if not text:
            continue
        for chunk in str(text).split(","):
            item = str(chunk).strip()
            if not item or "=" not in item:
                continue
            name, value_raw = item.split("=", 1)
            candidate_name = str(name).strip()
            if not candidate_name:
                continue
            try:
                value = float(value_raw)
            except Exception:
                continue
            parsed[candidate_name] = float(np.clip(value, 0.0, 1.0))
    return parsed


FLAML_NATIVE_BY_FAMILY = FLAML_NATIVE_TUNING_KEYS


# ---------------------------------------------------------------------------
# FLAML custom learner infrastructure
# ---------------------------------------------------------------------------
# Each entry maps a tabnetics family name to a specification dict:
#   "estimator_cls": callable(seed, **hp) -> sklearn estimator
#   "search_space": dict  (FLAML-compatible HP domain)
#   "cost": float  (relative cost vs lgbm; 1.0 = same)
#
# Parameter-free classifiers (dbda, gqda, spatial_median_da, near_subspace)
# and zero-shot classifiers (tabpfn) are excluded — no HPs to optimise.
# Third-party-controlled classifiers (tabm_official, realmlp_td) are excluded.

def _get_flaml_custom_specs() -> Dict[str, Dict[str, Any]]:
    """Build the spec table lazily to avoid import-time side effects."""
    # Import is deferred; FLAML may not be installed.
    try:
        from flaml import tune  # type: ignore
    except Exception:  # pragma: no cover
        return {}

    specs: Dict[str, Dict[str, Any]] = {
        "elastic_net_lr": {
            "search_space": {
                "C": {"domain": tune.loguniform(0.01, 100.0), "init_value": 1.0},
                "l1_ratio": {"domain": tune.uniform(0.0, 1.0), "init_value": 0.5},
            },
            "cost": 0.5,
            "build": lambda seed, **hp: make_logistic_regression(
                random_state=seed, max_iter=10000, solver="saga",
                penalty="elasticnet",
                l1_ratio=float(hp.get("l1_ratio", 0.5)),
                C=float(hp.get("C", 1.0)),
                class_weight="balanced",
            ),
        },
        "svm_linear": {
            "search_space": {
                "C": {"domain": tune.loguniform(0.01, 100.0), "init_value": 1.0},
            },
            "cost": 0.3,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                SVC(kernel="linear", C=float(hp.get("C", 1.0)),
                    class_weight="balanced", random_state=seed),
            ),
        },
        "svm_rbf": {
            "search_space": {
                "C": {"domain": tune.loguniform(0.1, 100.0), "init_value": 10.0},
                "gamma": {"domain": tune.choice(["scale", "auto"]), "init_value": "scale"},
            },
            "cost": 0.5,
            "build": lambda seed, **hp: SVC(
                kernel="rbf", C=float(hp.get("C", 10.0)),
                gamma=str(hp.get("gamma", "scale")),
                class_weight="balanced", random_state=seed,
            ),
        },
        "knn": {
            "search_space": {
                "n_neighbors": {"domain": tune.randint(3, 21), "init_value": 5},
                "weights": {"domain": tune.choice(["uniform", "distance"]),
                            "init_value": "distance"},
            },
            "cost": 0.2,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(
                    n_neighbors=int(hp.get("n_neighbors", 5)),
                    weights=str(hp.get("weights", "distance")),
                ),
            ),
        },
        "nb": {
            "search_space": {
                "var_smoothing": {"domain": tune.loguniform(1e-12, 1e-1),
                                  "init_value": 1e-9},
            },
            "cost": 0.1,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                GaussianNB(var_smoothing=float(hp.get("var_smoothing", 1e-9))),
            ),
        },
        "dlda": {
            "search_space": {
                "shrinkage": {"domain": tune.uniform(0.0, 1.0), "init_value": 0.5},
            },
            "cost": 0.3,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(
                    solver="lsqr",
                    shrinkage=float(hp.get("shrinkage", 0.5)),
                ),
            ),
        },
        "nsc": {
            "search_space": {
                "shrink_threshold": {"domain": tune.uniform(0.01, 2.0),
                                     "init_value": 0.2},
            },
            "cost": 0.1,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                NearestCentroid(
                    shrink_threshold=float(hp.get("shrink_threshold", 0.2)),
                ),
            ),
        },
        "pls_da_classifier": {
            "search_space": {
                "n_components": {"domain": tune.randint(1, 10), "init_value": 4},
            },
            "cost": 0.2,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                PLSDAClassifier(
                    n_components=int(hp.get("n_components", 4)), scale=True,
                ),
            ),
        },
        "bc_svm_linear": {
            "search_space": {
                "C": {"domain": tune.loguniform(0.01, 100.0), "init_value": 1.0},
            },
            "cost": 0.4,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                BiasCorrectedLinearSVM(
                    C=float(hp.get("C", 1.0)), random_state=seed,
                ),
            ),
        },
        "sglnn": {
            "search_space": {
                "lambda_sgl": {"domain": tune.loguniform(1e-4, 1.0),
                               "init_value": 0.01},
                "alpha_mix": {"domain": tune.uniform(0.1, 0.9),
                              "init_value": 0.5},
            },
            "cost": 1.5,
            "build": lambda seed, **hp: make_pipeline(
                StandardScaler(),
                SparseGroupLassoNNClassifier(
                    lambda_sgl=float(hp.get("lambda_sgl", 0.01)),
                    alpha_mix=float(hp.get("alpha_mix", 0.5)),
                    random_state=seed,
                ),
            ),
        },
        "rff_lr": {
            "search_space": {
                "n_features_rff": {"domain": tune.randint(16, 256),
                                   "init_value": 64},
                "gamma": {"domain": tune.loguniform(1e-4, 10.0),
                          "init_value": 1.0},
            },
            "cost": 0.4,
            "build": lambda seed, **hp: RandomFourierFeaturesClassifier(
                n_features_rff=int(hp.get("n_features_rff", 64)),
                gamma=float(hp.get("gamma", 1.0)),
                random_state=seed, lr_max_iter=5000,
            ),
        },
        "copula_da": {
            "search_space": {
                "shrinkage": {"domain": tune.choice(["ledoit_wolf", "oas"]),
                              "init_value": "ledoit_wolf"},
            },
            "cost": 0.3,
            "build": lambda seed, **hp: CopulaDiscriminantAnalysis(
                shrinkage=str(hp.get("shrinkage", "ledoit_wolf")),
            ),
        },
        "cpda": {
            "search_space": {
                "max_rounds": {"domain": tune.randint(1, 5), "init_value": 4},
                "elim_frac": {"domain": tune.uniform(0.03, 0.30),
                              "init_value": 0.10},
                "blend_alpha": {"domain": tune.uniform(0.20, 0.85),
                                "init_value": 0.55},
            },
            "cost": 0.8,
            "build": lambda seed, **hp: CPDAClassifier(
                max_rounds=int(hp.get("max_rounds", 4)),
                elim_frac=float(hp.get("elim_frac", 0.10)),
                blend_alpha=float(hp.get("blend_alpha", 0.55)),
                random_state=seed,
            ),
        },
        "hdrda": {
            "search_space": {
                "alpha": {"domain": tune.uniform(0.0, 1.0), "init_value": 0.5},
                "noise_floor_quantile": {"domain": tune.uniform(0.25, 0.75),
                                         "init_value": 0.5},
            },
            "cost": 0.3,
            "build": lambda seed, **hp: HDRDAClassifier(
                alpha=float(hp.get("alpha", 0.5)),
                noise_floor_quantile=float(hp.get("noise_floor_quantile", 0.5)),
            ),
        },
        "dwd_classifier": {
            "search_space": {
                "C": {"domain": tune.loguniform(0.01, 100.0), "init_value": 1.0},
                "q": {"domain": tune.uniform(0.5, 2.0), "init_value": 1.0},
            },
            "cost": 0.6,
            "build": lambda seed, **hp: DWDClassifier(
                C=float(hp.get("C", 1.0)),
                q=float(hp.get("q", 1.0)),
                random_state=seed,
            ),
        },
        "spls_da_classifier": {
            "search_space": {
                "max_components": {"domain": tune.randint(2, 10), "init_value": 5},
                "loading_sparsity": {"domain": tune.uniform(0.1, 0.9),
                                     "init_value": 0.5},
            },
            "cost": 0.5,
            "build": lambda seed, **hp: SparsePLSDAClassifier(
                max_components=int(hp.get("max_components", 5)),
                loading_sparsity=float(hp.get("loading_sparsity", 0.5)),
            ),
        },
        "tabm": {
            "search_space": {
                "n_heads": {"domain": tune.randint(2, 10), "init_value": 4},
                "n_hidden": {"domain": tune.randint(8, 64), "init_value": 32},
                "weight_decay": {"domain": tune.loguniform(1e-5, 1e-1),
                                 "init_value": 1e-3},
                "lr": {"domain": tune.loguniform(1e-3, 0.1),
                       "init_value": 0.01},
            },
            "cost": 2.0,
            "build": lambda seed, **hp: TabMClassifier(
                n_heads=int(hp.get("n_heads", 4)),
                n_hidden=int(hp.get("n_hidden", 32)),
                weight_decay=float(hp.get("weight_decay", 1e-3)),
                lr=float(hp.get("lr", 0.01)),
                random_state=seed,
            ),
        },
        "realmlp": {
            "search_space": {
                "depth": {"domain": tune.randint(1, 4), "init_value": 2},
                "n_hidden": {"domain": tune.randint(8, 64), "init_value": 32},
                "dropout": {"domain": tune.uniform(0.0, 0.5),
                            "init_value": 0.3},
                "weight_decay": {"domain": tune.loguniform(1e-5, 1e-1),
                                 "init_value": 1e-3},
                "lr": {"domain": tune.loguniform(1e-3, 0.1),
                       "init_value": 0.01},
            },
            "cost": 2.0,
            "build": lambda seed, **hp: RealMLPClassifier(
                depth=int(hp.get("depth", 2)),
                n_hidden=int(hp.get("n_hidden", 32)),
                dropout=float(hp.get("dropout", 0.3)),
                weight_decay=float(hp.get("weight_decay", 1e-3)),
                lr=float(hp.get("lr", 0.01)),
                random_state=seed,
            ),
        },
        "rp_ensemble": {
            "search_space": {
                "n_estimators": {"domain": tune.randint(3, 15),
                                 "init_value": 9},
                "max_components": {"domain": tune.randint(16, 128),
                                   "init_value": 64},
            },
            "cost": 0.8,
            "build": lambda seed, **hp: RandomProjectionEnsembleClassifier(
                n_estimators=int(hp.get("n_estimators", 9)),
                max_components=int(hp.get("max_components", 64)),
                random_state=seed, lr_max_iter=5000,
            ),
        },
        "near_subspace": {
            "search_space": {
                "n_components": {"domain": tune.randint(1, 15),
                                 "init_value": 5},
            },
            "cost": 0.2,
            "build": lambda seed, **hp: NearestSubspaceClassifier(
                n_components=int(hp.get("n_components", 5)),
            ),
        },
    }
    return specs


def _make_flaml_custom_learner_class(
    family_name: str,
    spec: Dict[str, Any],
    seed: int,
) -> type:
    """Dynamically create a FLAML SKLearnEstimator subclass for *family_name*.

    The returned class wraps the tabnetics classifier so that FLAML's AutoML
    engine can run its cost-aware Bayesian HP search on it.
    """
    from flaml.automl.model import SKLearnEstimator  # type: ignore

    _search_space = dict(spec["search_space"])
    _cost = float(spec.get("cost", 1.0))
    _build_fn = spec["build"]
    _seed = int(seed)

    class _CustomLearner(SKLearnEstimator):
        @classmethod
        def search_space(cls, data_size, task):  # type: ignore[override]
            return dict(_search_space)

        @classmethod
        def cost_relative2lgbm(cls):  # type: ignore[override]
            return _cost

        def __init__(self, task="classification", **config):
            super().__init__(task, **config)
            self.estimator_class = None  # we override model creation

        def fit(self, X_train, y_train, budget=None, **kwargs):
            start = time.perf_counter()
            self._model = _build_fn(_seed, **self.params)
            self._model.fit(X_train, y_train)
            return time.perf_counter() - start

        def predict(self, X):
            return self.estimator.predict(X)

        def predict_proba(self, X):
            if callable(getattr(self.estimator, "predict_proba", None)):
                return self.estimator.predict_proba(X)
            raise AttributeError("FLAML custom estimator does not expose predict_proba")

        def tabnetics_probability_protocol(self):
            return {"mode": "delegate", "estimator_attr": "estimator"}

    _CustomLearner.__name__ = f"FLAML_{family_name}"
    _CustomLearner.__qualname__ = f"FLAML_{family_name}"
    return _CustomLearner


def _coerce_prediction_output_to_labels(
    pred: Any,
    *,
    classes: Sequence[Any],
    n_samples: int,
    source: str,
) -> np.ndarray:
    """Normalize non-sklearn-ish classifier outputs into a label vector.

    Some third-party estimators emit class labels as ``(n, 1)`` arrays or even
    class-score matrices from ``predict``. Hard-voting ensembles expect a flat
    ``(n,)`` label vector from every member, so coerce those outputs into a
    consistent shape before the ensemble stacks them.
    """
    arr = np.asarray(pred)
    cls = np.asarray(list(classes)).ravel()
    n = int(max(0, n_samples))

    if arr.ndim == 0:
        if n != 1:
            raise ValueError(
                f"{source} predict output shape {arr.shape} is incompatible with n_samples={n}."
            )
        return arr.reshape(1)

    if arr.ndim == 1:
        if int(arr.size) != n:
            raise ValueError(
                f"{source} predict output length {int(arr.size)} does not match n_samples={n}."
            )
        return arr.ravel()

    if arr.ndim == 2:
        if arr.shape == (n, 1):
            return np.asarray(arr[:, 0]).ravel()
        if arr.shape == (1, n):
            return np.asarray(arr.ravel())
        if cls.size > 0 and arr.shape == (n, int(cls.size)):
            best = np.argmax(np.asarray(arr, dtype=float), axis=1)
            return np.asarray(cls[np.asarray(best, dtype=int)])
        if cls.size > 0 and arr.shape == (int(cls.size), n):
            best = np.argmax(np.asarray(arr, dtype=float).T, axis=1)
            return np.asarray(cls[np.asarray(best, dtype=int)])

    flat = np.asarray(arr).ravel()
    if int(flat.size) == n:
        return flat

    raise ValueError(
        f"{source} predict output shape {tuple(arr.shape)} is incompatible with n_samples={n}."
    )


class _LabelEncodedEstimator(ClassifierMixin, BaseEstimator):
    """Wrap an estimator so it can train on encoded labels and predict originals."""

    def __init__(self, estimator: BaseEstimator):
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray):
        y_arr = np.asarray(y).ravel()
        self._label_encoder = LabelEncoder()
        y_enc = self._label_encoder.fit_transform(y_arr)
        self.estimator.fit(np.asarray(X, dtype=float), y_enc)
        self.classes_ = np.asarray(self._label_encoder.classes_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        encoded_classes = (
            np.arange(int(len(self._label_encoder.classes_)), dtype=int)
            if hasattr(self, "_label_encoder")
            else ()
        )
        pred = _coerce_prediction_output_to_labels(
            self.estimator.predict(x),
            classes=encoded_classes,
            n_samples=int(x.shape[0]),
            source=type(self.estimator).__name__,
        )
        if not hasattr(self, "_label_encoder"):
            return pred
        pred_i = np.asarray(np.rint(pred), dtype=int)
        pred_i = np.clip(pred_i, 0, int(len(self._label_encoder.classes_) - 1))
        return self._label_encoder.inverse_transform(pred_i)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not callable(getattr(self.estimator, "predict_proba", None)):
            raise AttributeError("Wrapped estimator does not expose predict_proba")
        return np.asarray(self.estimator.predict_proba(np.asarray(X, dtype=float)), dtype=float)

    def tabnetics_probability_protocol(self) -> Dict[str, Any]:
        return {
            "mode": "delegate",
            "estimator_attr": "estimator",
            "argmax_contract": "required",
        }


class _HardVotingPredictAdapter(ClassifierMixin, BaseEstimator):
    """Adapter that normalizes member predict output for hard-voting ensembles."""

    def __init__(self, estimator: BaseEstimator):
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray):
        x = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        self.estimator.fit(x, y_arr)
        self.classes_ = np.asarray(getattr(self.estimator, "classes_", np.unique(y_arr))).ravel()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        pred = self.estimator.predict(x)
        return _coerce_prediction_output_to_labels(
            pred,
            classes=getattr(self, "classes_", ()),
            n_samples=int(x.shape[0]),
            source=type(self.estimator).__name__,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not callable(getattr(self.estimator, "predict_proba", None)):
            raise AttributeError("Wrapped estimator does not expose predict_proba")
        return np.asarray(self.estimator.predict_proba(np.asarray(X, dtype=float)), dtype=float)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if not callable(getattr(self.estimator, "decision_function", None)):
            raise AttributeError("Wrapped estimator does not expose decision_function")
        return np.asarray(self.estimator.decision_function(np.asarray(X, dtype=float)))

    def tabnetics_probability_protocol(self) -> Dict[str, Any]:
        return {"mode": "delegate", "estimator_attr": "estimator"}


class _SoftVotingPredictAdapter(ClassifierMixin, BaseEstimator):
    """Adapter that preserves a member's genuine probability surface."""

    def __init__(self, estimator: BaseEstimator):
        self.estimator = estimator

    def fit(self, X: np.ndarray, y: np.ndarray):
        x = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        self.estimator.fit(x, y_arr)
        self.classes_ = np.asarray(getattr(self.estimator, "classes_", np.unique(y_arr))).ravel()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        pred = self.estimator.predict(x)
        return _coerce_prediction_output_to_labels(
            pred,
            classes=getattr(self, "classes_", ()),
            n_samples=int(x.shape[0]),
            source=type(self.estimator).__name__,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        if callable(getattr(self.estimator, "predict_proba", None)):
            proba = np.asarray(self.estimator.predict_proba(x), dtype=float)
            if proba.ndim == 2 and proba.shape[1] == len(self.classes_):
                return proba
            raise ValueError("Soft-voting member returned an invalid probability matrix")
        raise AttributeError("Soft-voting member does not expose predict_proba")

    def tabnetics_probability_protocol(self) -> Dict[str, Any]:
        return {"mode": "delegate", "estimator_attr": "estimator"}


def classify_regime(n_samples: int, n_features: int) -> str:
    """Classify dataset regime used for classifier-family gating."""
    n = int(max(1, n_samples))
    p = int(max(0, n_features))
    p_over_n = float(p) / float(max(1, n))
    if n < 50 or p_over_n > 500.0:
        return REGIME_HDLSS_EXTREME
    if n < 200 and p_over_n > 50.0:
        return REGIME_HDLSS_MODERATE
    return REGIME_STANDARD


def _pairwise_pref_from_fold_scores(scores_i: np.ndarray, scores_j: np.ndarray, *, pairwise_delta: float = 0.01) -> float:
    """Empirical pairwise preference used by MNPO performance oracles."""
    return float(
        pairwise_pref_from_fold_scores(
            scores_i,
            scores_j,
            pairwise_delta=float(pairwise_delta),
        )
    )


def _unique_with_alias_handling(names: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Deduplicate candidates by strict canonical registry identity."""
    out: List[str] = []
    dropped: List[str] = []
    seen_canonical: Set[str] = set()
    for raw in names:
        name = str(raw)
        if not name:
            continue
        try:
            canonical = DEFAULT_CLASSIFIER_REGISTRY.canonical_name(name)
        except (TypeError, UnknownClassifierError):
            canonical = name
        if canonical in seen_canonical:
            dropped.append(name)
            continue
        out.append(name)
        seen_canonical.add(canonical)
    return out, dropped


def _format_exception_summary(exc: BaseException) -> str:
    detail = str(exc).strip()
    name = type(exc).__name__
    return name if not detail else f"{name}: {detail}"


def _normalize_optional_model_build_result(result: OptionalModelBuildReturn) -> OptionalModelBuildResult:
    if isinstance(result, tuple) and len(result) == 2:
        model, reason = result
        return (
            model if isinstance(model, BaseEstimator) or model is None else None,
            None if reason is None else str(reason),
        )
    model = result if isinstance(result, BaseEstimator) or result is None else None
    return model, None


def _classifier_spec_diagnostic(spec: ClassifierSpec) -> Dict[str, Any]:
    """Return immutable registry identity as JSON-safe metadata."""

    return {
        "name": str(spec.name),
        "aliases": [str(value) for value in spec.aliases],
        "equivalence_group": (
            None if spec.equivalence_group is None else str(spec.equivalence_group)
        ),
        "regimes": sorted(str(value) for value in spec.regimes),
        "task": str(spec.task.value),
        "builder_kind": str(spec.builder_kind.value),
        "builder_key": str(spec.builder_key),
        "tuning_kind": str(spec.tuning_kind.value),
        "tuning_key": None if spec.tuning_key is None else str(spec.tuning_key),
        "resource_class": str(spec.resource_class.value),
        "tree_model": bool(spec.tree_model),
        "dependencies": [str(value) for value in spec.dependencies],
        "required_builders": [str(value) for value in spec.required_builders],
        "complexity_prior": float(spec.complexity_prior),
        "relative_cost": float(spec.relative_cost),
        "probability_kind": str(spec.probability_kind.value),
        "probability_config_key": spec.probability_config_key,
        "probability_when_enabled": (
            None
            if spec.probability_when_enabled is None
            else str(spec.probability_when_enabled.value)
        ),
        "calibration_config_key": spec.calibration_config_key,
        "calibration_requested_by_default": spec.calibration_requested_by_default,
        "multiclass": str(spec.multiclass.value),
        "estimator_sample_weight": str(spec.estimator_sample_weight.value),
        "effective_sample_weight": str(spec.effective_sample_weight.value),
        "estimator_sparse_input": str(spec.estimator_sparse_input.value),
        "effective_sparse_input": str(spec.effective_sparse_input.value),
        "nan_input": str(spec.nan_input.value),
        "categorical_input": str(spec.categorical_input.value),
        "deterministic": str(spec.deterministic.value),
        "structured_resampling": str(spec.structured_resampling.value),
        "serialization": str(spec.serialization.value),
    }


def _classifier_resolution_diagnostic(
    resolved: ResolvedClassifierCapabilities,
) -> Dict[str, Any]:
    """Return configured/runtime resolution without claiming fitted facts."""

    return {
        "requested_name": str(resolved.requested_name),
        "canonical_name": str(resolved.canonical_name),
        "availability": str(resolved.availability.value),
        "availability_reasons": [str(value) for value in resolved.availability_reasons],
        "dependency_status": str(resolved.dependency_status.value),
        "builder_status": str(resolved.builder_status.value),
        "gpu_status": str(resolved.gpu_status.value),
        "resource_class": str(resolved.resource_class.value),
        "probability_kind": str(resolved.probability_kind.value),
        "calibration_requested": resolved.calibration_requested,
        "calibration_observation": str(resolved.calibration_observation.value),
        "multiclass": str(resolved.multiclass.value),
        "estimator_sample_weight": str(resolved.estimator_sample_weight.value),
        "effective_sample_weight": str(resolved.effective_sample_weight.value),
        "estimator_sparse_input": str(resolved.estimator_sparse_input.value),
        "effective_sparse_input": str(resolved.effective_sparse_input.value),
        "nan_input": str(resolved.nan_input.value),
        "categorical_input": str(resolved.categorical_input.value),
        "deterministic": str(resolved.deterministic.value),
        "structured_resampling": str(resolved.structured_resampling.value),
        "serialization": str(resolved.serialization.value),
    }


def _selection_identity_metadata(
    *,
    backend: str,
    requested_name: Optional[str],
    outward_name: str,
    effective_model_name: str,
    canonical_name: Optional[str],
    fallback_reason: Optional[str] = None,
    selected_flaml_family: Optional[str] = None,
    executed_tuning_identity: Optional[str] = None,
    composite_identity: Optional[str] = None,
    members: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Build explicit selected-family provenance without parsing display names."""

    spec: Optional[ClassifierSpec] = None
    if canonical_name is not None:
        spec = DEFAULT_CLASSIFIER_REGISTRY.get(str(canonical_name))
    identity = {
        "schema_version": "1.0",
        "backend": str(backend),
        "requested_name": (
            str(requested_name) if requested_name is not None else str(outward_name)
        ),
        "outward_name": str(outward_name),
        "canonical_name": None if spec is None else str(spec.name),
        "registry_anchor_name": None if spec is None else str(spec.name),
        "effective_model_name": str(effective_model_name),
        "composite_identity": (
            None if composite_identity is None else str(composite_identity)
        ),
        "registry_tuning_key": (
            None if spec is None or spec.tuning_key is None else str(spec.tuning_key)
        ),
        "executed_tuning_identity": (
            None
            if executed_tuning_identity is None
            else str(executed_tuning_identity)
        ),
        # Compatibility alias: this now means executed tuning, never the
        # registry's static routing key.
        "tuning_identity": (
            None
            if executed_tuning_identity is None
            else str(executed_tuning_identity)
        ),
        "selected_flaml_family": (
            None if selected_flaml_family is None else str(selected_flaml_family)
        ),
        "fallback_reason": (
            None if fallback_reason is None else str(fallback_reason)
        ),
        "members": [dict(value) for value in members],
    }
    return {
        "classification_selected_identity": identity,
        "classification_selected_requested_name": identity["requested_name"],
        "classification_selected_outward_name": identity["outward_name"],
        "classification_selected_canonical_name": identity["canonical_name"],
        "classification_selected_effective_model_name": identity[
            "effective_model_name"
        ],
        "classification_selected_composite_identity": identity[
            "composite_identity"
        ],
        "classification_selected_registry_tuning_key": identity[
            "registry_tuning_key"
        ],
        "classification_selected_executed_tuning_identity": identity[
            "executed_tuning_identity"
        ],
        "classification_selected_tuning_identity": identity["tuning_identity"],
        "classification_selected_fallback_reason": identity["fallback_reason"],
    }


def _executed_flaml_identity(meta: Mapping[str, Any]) -> Optional[str]:
    """Return the exact FLAML learner identity only after successful execution."""

    backend = str(meta.get("classification_backend_used") or "")
    if "flaml" not in backend:
        return None
    value = meta.get("flaml_best_estimator") or meta.get("flaml_custom_learner")
    return None if value is None else str(value)


def _selection_from_diagnostics(
    diagnostics: Sequence[Mapping[str, Any]],
    *,
    requested_name: Optional[str] = None,
    canonical_name: Optional[str] = None,
    effective_tuning_name: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the exact requested/canonical pair already resolved by admission."""

    for value in diagnostics:
        if value.get("admission_outcome") != "admitted":
            continue
        if requested_name is not None and value.get("requested_name") != requested_name:
            continue
        if canonical_name is not None and value.get("canonical_name") != canonical_name:
            continue
        if (
            effective_tuning_name is not None
            and value.get("effective_tuning_name") != effective_tuning_name
        ):
            continue
        requested = value.get("requested_name")
        canonical = value.get("canonical_name")
        return (
            None if requested is None else str(requested),
            None if canonical is None else str(canonical),
        )
    return requested_name, canonical_name


def _ensemble_member_identity_records(
    selected: Sequence[str],
    *,
    tuned_names: Mapping[str, str],
    tuning_meta_by_family: Optional[Mapping[str, Mapping[str, Any]]] = None,
    weights: Optional[Sequence[float]] = None,
    enable_svc_probability: bool = False,
) -> List[Dict[str, Any]]:
    """Return ordered registry identities for a possibly repeated ensemble."""

    records: List[Dict[str, Any]] = []
    duplicate_counts: Dict[str, int] = {}
    for position, raw_name in enumerate(selected):
        spec = DEFAULT_CLASSIFIER_REGISTRY.get(str(raw_name))
        duplicate_position = int(duplicate_counts.get(spec.name, 0))
        duplicate_counts[spec.name] = duplicate_position + 1
        resolved = resolve_classifier_capabilities(
            spec.name,
            config={"enable_svc_probability": bool(enable_svc_probability)},
            dependency_facts={name: None for name in spec.dependencies},
            builder_facts={name: None for name in spec.required_builders},
        )
        family_meta = dict(
            (tuning_meta_by_family or {}).get(str(raw_name))
            or (tuning_meta_by_family or {}).get(str(spec.name))
            or {}
        )
        executed_tuning = _executed_flaml_identity(family_meta)
        records.append(
            {
                "outward_name": str(raw_name),
                "canonical_name": str(spec.name),
                "tuned_family": (
                    str(spec.name) if executed_tuning is not None else None
                ),
                "tuned_model": (
                    str(tuned_names.get(str(raw_name), str(raw_name)))
                    if executed_tuning is not None
                    else None
                ),
                "registry_tuning_key": spec.tuning_key,
                "executed_tuning_identity": executed_tuning,
                "selected_flaml_family": (
                    str(spec.name) if executed_tuning is not None else None
                ),
                "duplicate_position": duplicate_position,
                "weight": (
                    float(weights[position])
                    if weights is not None and position < len(weights)
                    else None
                ),
                "configured_probability_kind": resolved.probability_kind.value,
            }
        )
    return records


def _primary_availability_reason(
    resolved: ResolvedClassifierCapabilities,
) -> str:
    reasons = [str(value) for value in resolved.availability_reasons]
    for reason in reasons:
        if reason.endswith(":unavailable") or reason.endswith(":unsupported"):
            return reason
    return reasons[0] if reasons else "registry:unsupported"


def _registry_candidate_admissions(
    requested_names: Sequence[str],
    *,
    runtime: ClassifierRuntimeFacts,
    config: Mapping[str, Any],
    dependency_facts: Callable[[ClassifierSpec], Mapping[str, bool | None]],
    builder_facts: Callable[[ClassifierSpec], Mapping[str, bool | None]],
) -> Tuple[
    List[Tuple[str, ClassifierSpec, ResolvedClassifierCapabilities]],
    List[Dict[str, Any]],
]:
    """Resolve ordered requests, retaining first spelling per canonical family."""

    admitted: List[Tuple[str, ClassifierSpec, ResolvedClassifierCapabilities]] = []
    diagnostics: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for raw_name in requested_names:
        requested_name = str(raw_name)
        try:
            spec = DEFAULT_CLASSIFIER_REGISTRY.get(requested_name)
        except (TypeError, UnknownClassifierError):
            diagnostics.append(
                {
                    "requested_name": requested_name,
                    "canonical_name": None,
                    "static": None,
                    "resolved": None,
                    "admission_outcome": "rejected",
                    "rejection_reason": "registry:unknown_classifier",
                    "build_outcome": "not_attempted",
                    "build_reason": None,
                    "evaluation_outcome": "not_attempted",
                    "evaluation_reason": None,
                    "fit_outcome": "not_observed",
                }
            )
            continue

        canonical_name = str(spec.name)
        resolved = resolve_classifier_capabilities(
            requested_name,
            runtime=runtime,
            config=config,
            dependency_facts=dependency_facts(spec),
            builder_facts=builder_facts(spec),
        )
        diagnostic = {
            "requested_name": requested_name,
            "canonical_name": canonical_name,
            "static": _classifier_spec_diagnostic(spec),
            "resolved": _classifier_resolution_diagnostic(resolved),
            "admission_outcome": "admitted",
            "rejection_reason": None,
            "build_outcome": "not_attempted",
            "build_reason": None,
            "evaluation_outcome": "not_attempted",
            "evaluation_reason": None,
            "fit_outcome": "not_observed",
        }
        if canonical_name in seen:
            diagnostic["admission_outcome"] = "rejected"
            diagnostic["rejection_reason"] = (
                f"registry:duplicate_canonical_request:{canonical_name}"
            )
        elif resolved.availability is SupportLevel.UNSUPPORTED:
            diagnostic["admission_outcome"] = "rejected"
            diagnostic["rejection_reason"] = _primary_availability_reason(resolved)
        else:
            seen.add(canonical_name)
            admitted.append((requested_name, spec, resolved))
        diagnostics.append(diagnostic)
    return admitted, diagnostics


def _flaml_registry_admissions(
    requested_estimators: Sequence[str],
    *,
    n_classes: int,
) -> Tuple[List[Tuple[str, ClassifierSpec]], List[Dict[str, Any]]]:
    """Resolve classifier names and legacy native FLAML keys through the registry."""

    native_family_by_key = {
        str(tuning_key): str(family)
        for family, tuning_key in FLAML_NATIVE_BY_FAMILY.items()
    }
    admitted: List[Tuple[str, ClassifierSpec]] = []
    diagnostics: List[Dict[str, Any]] = []
    seen_canonical: Set[str] = set()
    for raw_name in requested_estimators:
        requested_name = str(raw_name)
        registry_name = native_family_by_key.get(requested_name, requested_name)
        try:
            spec = DEFAULT_CLASSIFIER_REGISTRY.get(registry_name)
        except (TypeError, UnknownClassifierError):
            diagnostics.append(
                {
                    "requested_name": requested_name,
                    "canonical_name": None,
                    "static": None,
                    "resolved": None,
                    "admission_outcome": "rejected",
                    "rejection_reason": "registry:unknown_classifier_or_tuning_key",
                    "build_outcome": "not_attempted",
                    "build_reason": None,
                    "evaluation_outcome": "not_attempted",
                    "evaluation_reason": None,
                    "fit_outcome": "not_observed",
                    "effective_tuning_name": None,
                }
            )
            continue

        resolved = resolve_classifier_capabilities(
            spec.name,
            runtime=ClassifierRuntimeFacts(n_classes=int(n_classes)),
            dependency_facts={name: None for name in spec.dependencies},
            builder_facts={name: None for name in spec.required_builders},
        )
        diagnostic = {
            "requested_name": requested_name,
            "canonical_name": str(spec.name),
            "static": _classifier_spec_diagnostic(spec),
            "resolved": _classifier_resolution_diagnostic(resolved),
            "admission_outcome": "admitted",
            "rejection_reason": None,
            "build_outcome": "not_attempted",
            "build_reason": None,
            "evaluation_outcome": "not_attempted",
            "evaluation_reason": None,
            "fit_outcome": "not_observed",
            "effective_tuning_name": (
                None if spec.tuning_key is None else str(spec.tuning_key)
            ),
        }
        if spec.name in seen_canonical:
            diagnostic["admission_outcome"] = "rejected"
            diagnostic["rejection_reason"] = (
                f"registry:duplicate_canonical_request:{spec.name}"
            )
        elif resolved.availability is SupportLevel.UNSUPPORTED:
            diagnostic["admission_outcome"] = "rejected"
            diagnostic["rejection_reason"] = _primary_availability_reason(resolved)
        elif spec.tuning_kind is TuningKind.NO_TUNING:
            diagnostic["admission_outcome"] = "rejected"
            diagnostic["rejection_reason"] = "registry:tuning_not_supported"
        else:
            seen_canonical.add(str(spec.name))
            admitted.append((requested_name, spec))
        diagnostics.append(diagnostic)
    return admitted, diagnostics


def _set_registry_build_outcome(
    diagnostics: List[Dict[str, Any]],
    *,
    canonical_name: str,
    outcome: str,
    reason: Optional[str] = None,
) -> None:
    for diagnostic in diagnostics:
        if (
            diagnostic.get("canonical_name") == canonical_name
            and diagnostic.get("admission_outcome") == "admitted"
        ):
            diagnostic["build_outcome"] = str(outcome)
            diagnostic["build_reason"] = None if reason is None else str(reason)
            return


def _set_registry_evaluation_outcome(
    diagnostics: List[Dict[str, Any]],
    *,
    candidate_name: str,
    outcome: str,
    reason: Optional[str] = None,
) -> None:
    for diagnostic in diagnostics:
        if (
            diagnostic.get("requested_name") == candidate_name
            and diagnostic.get("admission_outcome") == "admitted"
        ):
            diagnostic["evaluation_outcome"] = str(outcome)
            diagnostic["evaluation_reason"] = None if reason is None else str(reason)
            return


def _merge_registry_diagnostics(
    requested_diagnostics: Sequence[Mapping[str, Any]],
    delegated_diagnostics: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge delegated build observations into ordered request diagnostics."""

    merged = [dict(value) for value in requested_diagnostics]
    delegated_by_name = {
        str(value.get("requested_name", "")): value
        for value in delegated_diagnostics
    }
    for diagnostic in merged:
        if diagnostic.get("admission_outcome") != "admitted":
            continue
        delegated = delegated_by_name.get(str(diagnostic.get("requested_name", "")))
        if delegated is None:
            continue
        for key in (
            "resolved",
            "admission_outcome",
            "rejection_reason",
            "build_outcome",
            "build_reason",
            "evaluation_outcome",
            "evaluation_reason",
            "fit_outcome",
        ):
            diagnostic[key] = delegated.get(key)
    return merged


def _diagnostics_require_fail_closed(
    diagnostics: Sequence[Mapping[str, Any]],
) -> bool:
    """Separate identity/runtime rejection from optional build nonconstruction."""

    known = [value for value in diagnostics if value.get("canonical_name") is not None]
    if not known:
        return True
    semantic_prefixes = (
        "multiclass:",
        "sample_weight:",
        "sparse_input:",
        "nan_input:",
        "categorical_input:",
        "gpu:",
    )
    return any(
        str(value.get("rejection_reason") or "").startswith(semantic_prefixes)
        for value in known
        if value.get("admission_outcome") == "rejected"
    )


def _james_stein_shrinkage(
    weights: Dict[str, float],
    *,
    effective_n: Optional[float] = None,
) -> Dict[str, float]:
    """James-Stein shrinkage for oracle weights (T-R-224)."""
    return james_stein_shrinkage(weights, effective_n=effective_n)


@dataclass(frozen=True)
class OracleCandidateStats:
    name: str
    scores: np.ndarray
    mean_score: float
    std_score: float
    min_mean_ratio: float
    worst_class_recall_score: float
    complexity_score: float
    calibration_score: float
    cvar_score: float
    ece_score: float  # Expected Calibration Error (VAL12_Suggestions §2.1)
    bbc_corrected_score: float
    bbc_ci_low: float
    bbc_ci_high: float
    calibration_available: bool = False
    calibration_probability_kind: str = ProbabilityKind.UNKNOWN.value
    calibration_probability_source: str = "unavailable"
    calibration_skip_reason: str = "unavailable"


class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    """Minimal PLS-DA classifier wrapper using one-vs-rest targets."""

    def __init__(self, n_components: int = 2, scale: bool = True):
        self.n_components = int(max(1, n_components))
        self.scale = bool(scale)

    def fit(self, X: np.ndarray, y: np.ndarray):
        x = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        self.classes_ = np.unique(y_arr)
        if self.classes_.size < 2:
            raise ValueError("PLSDAClassifier requires at least two classes.")

        y_one_hot = np.zeros((y_arr.size, self.classes_.size), dtype=float)
        for idx, cls in enumerate(self.classes_):
            y_one_hot[:, idx] = (y_arr == cls).astype(float)

        max_components = int(max(1, min(x.shape[1], x.shape[0] - 1, self.classes_.size)))
        n_comp = int(max(1, min(self.n_components, max_components)))
        self._model = PLSRegression(n_components=n_comp, scale=self.scale)
        self._model.fit(x, y_one_hot)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        y_score = np.asarray(self._model.predict(np.asarray(X, dtype=float)), dtype=float)
        if y_score.ndim == 1:
            y_score = y_score[:, None]
        if y_score.shape[1] == 1:
            return np.where(y_score.ravel() >= 0.5, self.classes_[1], self.classes_[0])
        best = np.argmax(y_score, axis=1)
        return np.asarray([self.classes_[i] for i in best])


class DistanceBasedDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """DBDA — Aoshima & Yata (2014). Bias-corrected distance classifier for HDLSS.

    Assigns each sample to the class minimising
    ``||x - mean_i||^2 - tr(S_i) / n_i``, where the second term corrects
    the systematic bias of the squared distance in high-dimensional settings.

    Reference: M. Aoshima and K. Yata, "A distance-based, misclassification
    rate adjusted classifier for multiclass, high-dimensional data",
    Ann. Inst. Stat. Math. (2014).
    """

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.class_stats_: List[Tuple[np.ndarray, float, int]] = []
        for c in self.classes_:
            Xc = X[y == c]
            mean = Xc.mean(axis=0)
            tr_cov = float(np.sum((Xc - mean) ** 2) / max(1, Xc.shape[0] - 1))
            self.class_stats_.append((mean, tr_cov, int(Xc.shape[0])))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        scores = np.column_stack([
            np.sum((X - mu) ** 2, axis=1) - tr_s / max(1, n)
            for mu, tr_s, n in self.class_stats_
        ])
        return self.classes_[np.argmin(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        scores = np.column_stack([
            np.sum((X - mu) ** 2, axis=1) - tr_s / max(1, n)
            for mu, tr_s, n in self.class_stats_
        ])
        # Convert negative scores to probabilities via softmax on negated scores.
        neg = -scores
        neg -= neg.max(axis=1, keepdims=True)
        exp = np.exp(neg)
        return exp / exp.sum(axis=1, keepdims=True)


class GeometricalQuadraticDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """GQDA — Aoshima & Yata (2015). Bias-corrected geometric QDA for HDLSS.

    Assigns each sample to the class minimising
    ``d * ||x - mean_i||^2 / tr(S_i) + d * log(tr(S_i)) - d / n_i``.
    Extends DBDA to heteroscedastic class covariances.

    Reference: M. Aoshima and K. Yata, "Geometric Classifier for Multiclass,
    High-Dimensional Data", Sequential Anal. 34, 279-294 (2015).
    """

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_ = int(X.shape[1])
        self.class_stats_: List[Tuple[np.ndarray, float, int]] = []
        for c in self.classes_:
            Xc = X[y == c]
            mean = Xc.mean(axis=0)
            tr_cov = float(np.sum((Xc - mean) ** 2) / max(1, Xc.shape[0] - 1))
            self.class_stats_.append((mean, tr_cov, int(Xc.shape[0])))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        d = self.n_features_
        scores = np.column_stack([
            d * np.sum((X - mu) ** 2, axis=1) / max(tr_s, 1e-12)
            + d * np.log(max(tr_s, 1e-12)) - d / max(1, n)
            for mu, tr_s, n in self.class_stats_
        ])
        return self.classes_[np.argmin(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        d = self.n_features_
        scores = np.column_stack([
            d * np.sum((X - mu) ** 2, axis=1) / max(tr_s, 1e-12)
            + d * np.log(max(tr_s, 1e-12)) - d / max(1, n)
            for mu, tr_s, n in self.class_stats_
        ])
        neg = -scores
        neg -= neg.max(axis=1, keepdims=True)
        exp = np.exp(neg)
        return exp / exp.sum(axis=1, keepdims=True)


class HDRDAClassifier(ClassifierMixin, BaseEstimator):
    """High-Dimensional Regularized DA via CDM eigendecomposition.

    Works in Gram-matrix space (n×n) per class, eigendecomposes to recover
    spiked population eigenvalues, applies noise-reduction thresholding
    (Yata & Aoshima 2012, JMVA), and reconstructs a regularized within-class
    covariance for discriminant scoring.

    Cost: O(n³) per class — trivial for n ∈ [30, 606].

    References:
        M. Yata and M. Aoshima, "Effective PCA for high-dimension,
        low-sample-size data with noise reduction via geometric
        representations", J. Multivariate Anal. 105 (2012) 193–215.
        M. Aoshima and K. Yata, "Two-stage procedures for high-dimensional
        data", Sequential Analysis 30 (2011) 356–399.
    """

    def __init__(self, alpha: float = 0.5, noise_floor_quantile: float = 0.5):
        self.alpha = alpha
        self.noise_floor_quantile = noise_floor_quantile

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_ = int(X.shape[1])

        alpha = float(np.clip(self.alpha, 0.0, 1.0))
        noise_floor_q = float(np.clip(self.noise_floor_quantile, 0.0, 1.0))

        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X)

        self.class_params_: List[dict] = []
        for c in self.classes_:
            Xc = X[y == c]
            nc = Xc.shape[0]
            mean_c = Xc.mean(axis=0)
            Xc_centered = Xc - mean_c

            if nc < 2:
                # Degenerate class: diagonal-only.
                self.class_params_.append({
                    "mean": mean_c,
                    "inv_cov_type": "diagonal",
                    "diag_precision": np.ones(self.n_features_, dtype=float),
                    "log_det": 0.0,
                    "n": nc,
                })
                continue

            # Gram-matrix eigendecomposition (n×n), CDM approach.
            G = Xc_centered @ Xc_centered.T / max(1, nc - 1)
            eigvals, eigvecs = np.linalg.eigh(G)
            eigvals = eigvals[::-1]
            eigvecs = eigvecs[:, ::-1]

            positive = eigvals[eigvals > 1e-12]
            if positive.size > 1:
                noise_floor = float(np.quantile(positive, noise_floor_q))
            else:
                noise_floor = float(np.mean(np.abs(eigvals)) + 1e-12)

            # Spiked eigenvalues (above noise floor).
            signal_mask = eigvals > noise_floor
            n_signal = int(np.sum(signal_mask))

            # Regularized trace of within-class covariance.
            tr_cov = float(np.sum(positive))
            avg_eig = tr_cov / max(1.0, float(self.n_features_))

            # Regularized inverse: blend between full inverse (via Gram)
            # and diagonal (ridge) inverse.
            if n_signal > 0 and n_signal < nc:
                # Project Gram eigenvectors back to feature space.
                U_signal = Xc_centered.T @ eigvecs[:, :n_signal]
                norms = np.linalg.norm(U_signal, axis=0, keepdims=True)
                norms = np.where(norms < 1e-12, 1.0, norms)
                U_signal = U_signal / norms  # (p, n_signal)

                signal_eig = eigvals[:n_signal].copy()
                signal_eig = np.maximum(signal_eig, 1e-12)

                # Regularised eigenvalues: blend signal with noise floor.
                reg_eig = (1.0 - alpha) * signal_eig + alpha * noise_floor
                reg_eig_inv = 1.0 / reg_eig

                # Ridge component for remaining dimensions.
                ridge_precision = 1.0 / max(noise_floor, 1e-12)

                self.class_params_.append({
                    "mean": mean_c,
                    "inv_cov_type": "low_rank_plus_ridge",
                    "U_signal": U_signal,
                    "reg_eig_inv": reg_eig_inv,
                    "ridge_precision": ridge_precision,
                    "log_det": float(np.sum(np.log(reg_eig))) + (self.n_features_ - n_signal) * np.log(max(noise_floor, 1e-12)),
                    "n": nc,
                })
            else:
                # All eigenvalues are noise → use isotropic (ridge) model.
                ridge_val = max(avg_eig, 1e-12)
                self.class_params_.append({
                    "mean": mean_c,
                    "inv_cov_type": "diagonal",
                    "diag_precision": np.full(self.n_features_, 1.0 / ridge_val, dtype=float),
                    "log_det": float(self.n_features_ * np.log(ridge_val)),
                    "n": nc,
                })
        return self

    def _mahalanobis_sq(self, X: np.ndarray, params: dict) -> np.ndarray:
        diff = X - params["mean"]
        if params["inv_cov_type"] == "diagonal":
            return np.sum(diff ** 2 * params["diag_precision"], axis=1)
        # low_rank_plus_ridge: Woodbury-style.
        U = params["U_signal"]
        lam_inv = params["reg_eig_inv"]
        ridge_p = params["ridge_precision"]
        # Ridge part.
        ridge_term = ridge_p * np.sum(diff ** 2, axis=1)
        # Low-rank correction: (lam_inv - ridge_p) * (diff @ U)^2.
        proj = diff @ U  # (n_samples, n_signal)
        correction = np.sum(proj ** 2 * (lam_inv - ridge_p), axis=1)
        return ridge_term + correction

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._scaler.transform(np.asarray(X, dtype=float))
        scores = np.column_stack([
            self._mahalanobis_sq(X, p) + p["log_det"]
            for p in self.class_params_
        ])
        return self.classes_[np.argmin(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._scaler.transform(np.asarray(X, dtype=float))
        scores = np.column_stack([
            self._mahalanobis_sq(X, p) + p["log_det"]
            for p in self.class_params_
        ])
        neg = -0.5 * scores
        neg -= neg.max(axis=1, keepdims=True)
        exp = np.exp(neg)
        return exp / exp.sum(axis=1, keepdims=True)


class DWDClassifier(ClassifierMixin, BaseEstimator):
    """Distance-Weighted Discrimination — generalized mean distance formulation.

    Implements the gmd_dwd reformulation (Huang et al. 2013) that avoids the
    SOCP of Marron et al. (2007).  The objective minimises the mean of
    inverse perpendicular distances to the separating hyperplane, which
    spreads the margin across all training points instead of concentrating
    it on a few support vectors.

    Binary classifier; wraps with OVA for multiclass.

    References:
        J.S. Marron et al., "Distance-Weighted Discrimination", JASA 102
        (2007) 1267–1271.
        H. Huang et al., "A novel approach to the DWD problem via SOCP
        relaxation and the generalized mean distance formulation", Stat.
        Anal. Data Min. 6 (2013) 485–500.
        B. Wang and H. Zou, "Another look at DWD: thrifty algorithm and
        Fisher consistency in the multicategory case", Technometrics 61
        (2019) 41–53.
    """

    def __init__(
        self,
        C: float = 1.0,
        q: float = 1.0,
        max_iter: int = 500,
        tol: float = 1e-6,
        random_state: Optional[int] = None,
    ):
        self.C = C
        self.q = q
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _fit_binary(self, X: np.ndarray, positive_mask: np.ndarray) -> dict:
        """Fit binary DWD with positive scores aligned to ``positive_mask``."""
        n, p = X.shape
        positive_mask = np.asarray(positive_mask, dtype=bool).ravel()
        if positive_mask.shape[0] != n:
            raise ValueError("positive_mask must contain one value per sample")
        if np.all(positive_mask) or not np.any(positive_mask):
            raise ValueError("binary DWD requires both positive and negative samples")
        labels = np.where(positive_mask, 1.0, -1.0)

        rng = np.random.RandomState(self.random_state)
        # Initialise w with small random values, beta=0.
        w = rng.randn(p) * 0.01
        beta = 0.0

        C = float(max(1e-8, self.C))
        q = float(max(0.1, self.q))
        max_iter = int(max(10, self.max_iter))
        tol = float(max(1e-12, self.tol))

        for _ in range(max_iter):
            margins = labels * (X @ w + beta)
            # Penalised residuals: for correctly classified points, distance
            # is margin; for misclassified, we use a hinge-like ramp.
            pos_mask = margins > 1e-8
            inv_dist = np.zeros(n, dtype=float)
            inv_dist[pos_mask] = 1.0 / (margins[pos_mask] ** q)
            # Misclassified: large penalty gradient.
            inv_dist[~pos_mask] = C * (1.0 - margins[~pos_mask])

            # Gradient: for correctly classified, d/dw(-1/margin^q) ∝ q/margin^{q+1}.
            grad_w = np.zeros(p, dtype=float)
            grad_beta = 0.0
            for i in range(n):
                if pos_mask[i]:
                    g = -q / (margins[i] ** (q + 1.0)) * labels[i]
                else:
                    g = -C * labels[i]
                grad_w += g * X[i]
                grad_beta += g
            grad_w /= n
            grad_beta /= n
            # L2 regularisation on w.
            grad_w += w / (n * max(C, 1e-8))

            # Simple gradient descent with adaptive step size.
            step = 1.0 / (1.0 + np.linalg.norm(grad_w) + 1e-12)
            w_new = w - step * grad_w
            beta_new = beta - step * grad_beta

            if np.linalg.norm(w_new - w) < tol:
                w, beta = w_new, beta_new
                break
            w, beta = w_new, beta_new

        return {"w": w, "beta": beta}

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        n_classes = self.classes_.size
        if n_classes < 2:
            raise ValueError("DWDClassifier requires at least two classes")

        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X)

        if n_classes == 2:
            # Follow sklearn's binary decision-function convention: a positive
            # score corresponds to classes_[1].
            self._binary_models = [self._fit_binary(X, y == self.classes_[1])]
            self._multiclass = False
        else:
            # OVA decomposition.
            self._binary_models = []
            self._multiclass = True
            for c in self.classes_:
                self._binary_models.append(self._fit_binary(X, y == c))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if any("class_neg" in model for model in self._binary_models):
            raise RuntimeError(
                "This DWDClassifier was fitted with the legacy ambiguous score "
                "orientation; refit it before prediction."
            )
        X = self._scaler.transform(np.asarray(X, dtype=float))
        if not self._multiclass:
            m = self._binary_models[0]
            raw = X @ m["w"] + m["beta"]
            return raw
        # OVA: one score per class.
        scores = np.column_stack([
            X @ m["w"] + m["beta"] for m in self._binary_models
        ])
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        if not self._multiclass:
            # A zero score gives equal probabilities; numpy's argmax selects
            # classes_[0], so prediction uses the same deterministic tie rule.
            return np.where(scores > 0, self.classes_[1], self.classes_[0])
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        if not self._multiclass:
            prob1 = np.empty_like(scores, dtype=float)
            nonnegative = scores >= 0
            prob1[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
            exp_score = np.exp(scores[~nonnegative])
            prob1[~nonnegative] = exp_score / (1.0 + exp_score)
            return np.column_stack([1.0 - prob1, prob1])
        # OVA softmax.
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)


class SparsePLSDAClassifier(ClassifierMixin, BaseEstimator):
    """Sparse PLS-DA with L1-penalized loadings and BER-driven component selection.

    Extends the PLSDAClassifier concept with soft-thresholding (L1 proximal
    operator) on PLS weight vectors per component.  Component count is chosen
    by internal cross-validation using balanced error rate (BER), not
    explained variance.

    References:
        K.-A. Lê Cao, S. Boitard, and P. Besse, "Sparse PLS discriminant
        analysis: biologically relevant feature selection and graphical
        displays for multiclass problems", BMC Bioinformatics 12 (2011) 253.
        G. Durif et al., "High-dimensional classification with combined
        adaptive sparse PLS and logistic regression", Bioinformatics 34
        (2018) 485–493.
    """

    def __init__(
        self,
        max_components: int = 10,
        loading_sparsity: float = 0.5,
        n_cv_folds: int = 5,
        scale: bool = True,
    ):
        self.max_components = max_components
        self.loading_sparsity = loading_sparsity
        self.n_cv_folds = n_cv_folds
        self.scale = scale

    @staticmethod
    def _soft_threshold(w: np.ndarray, lam: float) -> np.ndarray:
        return np.sign(w) * np.maximum(np.abs(w) - lam, 0.0)

    def _sparse_pls_fit(
        self, X: np.ndarray, Y: np.ndarray, n_components: int, sparsity: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit sparse PLS via NIPALS with L1-penalized loadings."""
        n, p = X.shape
        _, q = Y.shape
        T_scores = np.empty((n, n_components), dtype=float)
        W_weights = np.empty((p, n_components), dtype=float)
        P_loadings = np.empty((p, n_components), dtype=float)
        Q_loadings = np.empty((q, n_components), dtype=float)
        Xr = X.copy()
        Yr = Y.copy()

        # Sparsity → lambda: penalise so that approximately (1-sparsity)*p
        # features survive per component.
        for comp in range(n_components):
            # NIPALS initialisation: first column of Y residual.
            u = Yr[:, 0].copy()
            for _inner in range(50):
                # X weight.
                w = Xr.T @ u
                w_norm = np.linalg.norm(w)
                if w_norm < 1e-12:
                    break
                w /= w_norm
                # L1 soft-thresholding on w.
                lam = sparsity * np.max(np.abs(w))
                w = self._soft_threshold(w, lam)
                w_norm2 = np.linalg.norm(w)
                if w_norm2 < 1e-12:
                    break
                w /= w_norm2
                # Score.
                t = Xr @ w
                t_norm = np.linalg.norm(t)
                if t_norm < 1e-12:
                    break
                # Y loading.
                c = Yr.T @ t / (t_norm ** 2)
                u_new = Yr @ c
                u_norm = np.linalg.norm(u_new)
                if u_norm < 1e-12:
                    break
                u_new /= u_norm
                if np.linalg.norm(u_new - u) < 1e-8:
                    u = u_new
                    break
                u = u_new

            t = Xr @ w
            t_sq = float(np.dot(t, t))
            if t_sq < 1e-12:
                T_scores[:, comp] = 0.0
                W_weights[:, comp] = 0.0
                P_loadings[:, comp] = 0.0
                Q_loadings[:, comp] = 0.0
            else:
                T_scores[:, comp] = t
                W_weights[:, comp] = w
                p_load = Xr.T @ t / t_sq
                P_loadings[:, comp] = p_load
                q_load = Yr.T @ t / t_sq
                Q_loadings[:, comp] = q_load
                # Deflate.
                Xr = Xr - np.outer(t, p_load)
                Yr = Yr - np.outer(t, q_load)

        return T_scores, W_weights, P_loadings, Q_loadings

    def _ber_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Balanced Error Rate = 1 - balanced_accuracy."""
        return 1.0 - float(balanced_accuracy_score(y_true, y_pred))

    def _predict_from_model(
        self, X: np.ndarray, W: np.ndarray, P: np.ndarray, Q: np.ndarray, n_comp: int,
    ) -> np.ndarray:
        T = X @ W[:, :n_comp]
        Y_hat = T @ Q[:, :n_comp].T
        return np.argmax(Y_hat, axis=1)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        self.classes_ = np.unique(y_arr)
        n_classes = self.classes_.size
        if n_classes < 2:
            raise ValueError("SparsePLSDAClassifier requires at least two classes.")
        self.n_features_in_ = int(X_arr.shape[1])

        # One-hot encode Y.
        Y_oh = np.zeros((y_arr.size, n_classes), dtype=float)
        for idx, cls in enumerate(self.classes_):
            Y_oh[:, idx] = (y_arr == cls).astype(float)

        # Standardise.
        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X_arr) if self.scale else X_arr.copy()

        max_comp = int(min(self.max_components, X_sc.shape[1], X_sc.shape[0] - 1, n_classes * 3))
        max_comp = max(1, max_comp)

        # BER-driven component selection via internal CV.
        best_n_comp = 1
        best_ber = 1.0
        counts = np.bincount(np.searchsorted(self.classes_, y_arr))
        min_count = int(np.min(counts[counts > 0])) if np.any(counts > 0) else 1
        n_splits = int(min(self.n_cv_folds, max(2, min_count)))

        if n_splits >= 2 and X_sc.shape[0] >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            for n_comp in range(1, max_comp + 1):
                ber_folds = []
                for train_idx, val_idx in cv.split(X_sc, y_arr):
                    X_tr, X_val = X_sc[train_idx], X_sc[val_idx]
                    Y_tr = Y_oh[train_idx]
                    _, W_cv, P_cv, Q_cv = self._sparse_pls_fit(
                        X_tr, Y_tr, n_comp, self.loading_sparsity,
                    )
                    preds = self._predict_from_model(X_val, W_cv, P_cv, Q_cv, n_comp)
                    y_val_enc = np.searchsorted(self.classes_, y_arr[val_idx])
                    ber_folds.append(self._ber_score(y_val_enc, preds))
                mean_ber = float(np.mean(ber_folds))
                if mean_ber < best_ber:
                    best_ber = mean_ber
                    best_n_comp = n_comp
        else:
            best_n_comp = min(2, max_comp)

        self.n_components_ = best_n_comp
        self._T, self._W, self._P, self._Q = self._sparse_pls_fit(
            X_sc, Y_oh, best_n_comp, self.loading_sparsity,
        )
        # Record feature selection: which features have non-zero weights.
        active = np.any(np.abs(self._W[:, :best_n_comp]) > 1e-12, axis=1)
        self.selected_features_ = np.flatnonzero(active)
        self.n_selected_features_ = int(self.selected_features_.size)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float)) if self.scale else np.asarray(X, dtype=float)
        preds = self._predict_from_model(X_sc, self._W, self._P, self._Q, self.n_components_)
        return self.classes_[preds]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float)) if self.scale else np.asarray(X, dtype=float)
        T = X_sc @ self._W[:, :self.n_components_]
        Y_hat = T @ self._Q[:, :self.n_components_].T
        # Softmax for probabilities.
        Y_hat = Y_hat - Y_hat.max(axis=1, keepdims=True)
        exp = np.exp(Y_hat)
        return exp / exp.sum(axis=1, keepdims=True)


class ECOCClassifier(ClassifierMixin, BaseEstimator):
    """Error-Correcting Output Codes wrapper with soft Hamming decoding.

    Wraps binary-capable base estimators using a random ECOC code matrix
    and provides soft Hamming-distance-based predict_proba via distance
    inversion.

    References:
        T.G. Dietterich and G. Bakiri, "Solving Multiclass Learning Problems
        via Error-Correcting Output Codes", JAIR 2 (1995) 263–286.
    """

    def __init__(
        self,
        base_estimator: Optional[BaseEstimator] = None,
        code_size: float = 1.5,
        random_state: Optional[int] = None,
    ):
        self.base_estimator = base_estimator
        self.code_size = code_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        from sklearn.multiclass import OutputCodeClassifier
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        n_classes = self.classes_.size

        if n_classes <= 2:
            # For binary, just use the base estimator directly.
            base = self._resolve_base()
            self._binary_mode = True
            self._base = clone(base)
            self._base.fit(X, y)
            return self

        self._binary_mode = False
        base = self._resolve_base()
        self._occ = OutputCodeClassifier(
            estimator=base,
            code_size=self.code_size,
            random_state=self.random_state,
        )
        self._occ.fit(X, y)
        self._code_book = np.array(self._occ.code_book_)
        return self

    def _resolve_base(self) -> BaseEstimator:
        if self.base_estimator is not None:
            return clone(self.base_estimator)
        return SVC(kernel="linear", C=1.0, class_weight="balanced")

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self._binary_mode:
            return self._base.predict(X)
        return self._occ.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self._binary_mode:
            if hasattr(self._base, "predict_proba"):
                return self._base.predict_proba(X)
            if hasattr(self._base, "decision_function"):
                scores = self._base.decision_function(X)
                if scores.ndim == 1:
                    p1 = 1.0 / (1.0 + np.exp(-scores))
                    return np.column_stack([1.0 - p1, p1])
                scores = scores - scores.max(axis=1, keepdims=True)
                exp = np.exp(scores)
                return exp / exp.sum(axis=1, keepdims=True)
            # Fallback: one-hot predictions.
            preds = self._base.predict(X)
            proba = np.zeros((X.shape[0], self.classes_.size), dtype=float)
            for i, p in enumerate(preds):
                idx = np.searchsorted(self.classes_, p)
                if 0 <= idx < self.classes_.size:
                    proba[i, idx] = 1.0
            return proba

        # Soft Hamming decoding for multiclass ECOC.
        # Get binary predictions from each estimator.
        n_estimators = len(self._occ.estimators_)
        n_samples = X.shape[0]
        n_classes = self.classes_.size

        # Get raw predictions from binary classifiers.
        binary_preds = np.zeros((n_samples, n_estimators), dtype=float)
        for j, est in enumerate(self._occ.estimators_):
            if hasattr(est, "decision_function"):
                binary_preds[:, j] = est.decision_function(X)
            elif hasattr(est, "predict_proba"):
                pp = est.predict_proba(X)
                binary_preds[:, j] = pp[:, 1] if pp.shape[1] > 1 else pp[:, 0]
            else:
                binary_preds[:, j] = (est.predict(X) * 2.0 - 1.0)

        # Soft Hamming distance: continuous distance from codeword.
        code = self._code_book  # (n_classes, n_estimators)
        distances = np.zeros((n_samples, n_classes), dtype=float)
        for k in range(n_classes):
            # Distance = sum of |pred - code| for each estimator.
            # Using sigmoid-transformed distances for soft decoding.
            diff = binary_preds - code[k]
            distances[:, k] = np.sum(diff ** 2, axis=1)

        # Convert distances to probabilities via softmin.
        neg_dist = -distances
        neg_dist -= neg_dist.max(axis=1, keepdims=True)
        exp = np.exp(neg_dist)
        proba = exp / exp.sum(axis=1, keepdims=True)
        return proba


class BiasCorrectedLinearSVM(ClassifierMixin, BaseEstimator):
    """BC-SVM (linear kernel) — Nakayama, Yata & Aoshima (2017).

    Wraps a standard linear SVM and shifts the decision function by a
    bias-correction term derived from the kernel Gram matrices of each
    class.  The correction compensates for the systematic decision-
    boundary shift caused by the curse of dimensionality in p >> n.

    Binary only; use with OVA/ECOC wrapping for multiclass.

    Reference: Y. Nakayama, K. Yata, M. Aoshima, "Support vector machine
    and its bias correction in high-dimension, low-sample-size settings",
    J. Statist. Plann. Inference 191 (2017) 88–100.
    """

    def __init__(self, *, C: float = 1.0, random_state: Optional[int] = None):
        self.C = C
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size != 2:
            raise ValueError("BiasCorrectedLinearSVM supports binary classification only.")
        self._svc = SVC(
            kernel="linear", C=float(self.C),
            class_weight="balanced", random_state=self.random_state,
        )
        self._svc.fit(X, y)
        # Compute bias-correction term from linear kernel Gram matrices.
        X1 = X[y == self.classes_[0]]
        X2 = X[y == self.classes_[1]]
        n1, n2 = X1.shape[0], X2.shape[0]
        G1 = X1 @ X1.T  # (n1, n1)
        G2 = X2 @ X2.T  # (n2, n2)
        G12 = X1 @ X2.T  # (n1, n2)
        eta1 = (np.trace(G1) / max(1, n1 - 1)
                - np.sum(G1) / max(1, n1 * (n1 - 1))) if n1 > 1 else 0.0
        eta2 = (np.trace(G2) / max(1, n2 - 1)
                - np.sum(G2) / max(1, n2 * (n2 - 1))) if n2 > 1 else 0.0
        delta_num = eta1 / max(1, n1) - eta2 / max(1, n2)
        capital_delta = (
            np.sum(G1) / max(1, n1 ** 2)
            + np.sum(G2) / max(1, n2 ** 2)
            - 2.0 * np.sum(G12) / max(1, n1 * n2)
        )
        self.bc_term_ = float(delta_num / capital_delta) if abs(capital_delta) > 1e-10 else 0.0
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._svc.decision_function(np.asarray(X, dtype=float))) - self.bc_term_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores <= 0, self.classes_[0], self.classes_[1])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        # Platt-style sigmoid calibration.
        prob_class1 = 1.0 / (1.0 + np.exp(-scores))
        return np.column_stack([1.0 - prob_class1, prob_class1])


class RandomProjectionEnsembleClassifier(ClassifierMixin, BaseEstimator):
    """Random-projection soft-voting ensemble for HDLSS stabilization."""

    def __init__(
        self,
        n_estimators: int = 9,
        n_components: Optional[int] = None,
        max_components: int = 64,
        random_state: Optional[int] = None,
        lr_max_iter: int = 5000,
    ):
        self.n_estimators = int(max(1, n_estimators))
        self.n_components = None if n_components is None else int(max(2, n_components))
        self.max_components = int(max(2, max_components))
        self.random_state = None if random_state is None else int(random_state)
        self.lr_max_iter = int(max(500, lr_max_iter))

    def _resolve_n_components(self, X: np.ndarray) -> int:
        n_samples, n_features = np.asarray(X, dtype=float).shape
        if self.n_components is not None:
            return int(max(2, min(self.n_components, n_features)))
        auto = int(math.ceil(math.sqrt(max(2, n_features))))
        auto = int(min(auto, self.max_components, n_features))
        if n_samples > 2:
            auto = int(min(auto, max(2, n_samples - 1)))
        return int(max(2, auto))

    def fit(self, X: np.ndarray, y: np.ndarray):
        x = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        if hasattr(self, "_fallback_estimator"):
            delattr(self, "_fallback_estimator")
        self.classes_ = np.unique(y_arr)
        if self.classes_.size < 2:
            raise ValueError("RandomProjectionEnsembleClassifier requires at least two classes.")

        n_components = self._resolve_n_components(x)
        self.n_features_in_ = int(x.shape[1])
        self.members_: List[Tuple[GaussianRandomProjection, BaseEstimator]] = []
        self.member_projection_dim_ = int(n_components)
        rng_seed = 0 if self.random_state is None else int(self.random_state)

        for est_idx in range(int(self.n_estimators)):
            projector = GaussianRandomProjection(
                n_components=int(n_components),
                random_state=int(rng_seed + est_idx),
            )
            estimator = make_pipeline(
                StandardScaler(),
                make_logistic_regression(
                    random_state=int(rng_seed + est_idx),
                    max_iter=int(self.lr_max_iter),
                    solver="lbfgs",
                    penalty="l2",
                    class_weight="balanced",
                ),
            )
            try:
                x_proj = projector.fit_transform(x)
                estimator.fit(x_proj, y_arr)
                self.members_.append((projector, estimator))
            except Exception:
                continue

        if not self.members_:
            fallback = make_pipeline(
                StandardScaler(),
                make_logistic_regression(
                    random_state=int(rng_seed),
                    max_iter=int(self.lr_max_iter),
                    solver="lbfgs",
                    penalty="l2",
                    class_weight="balanced",
                ),
            )
            fallback.fit(x, y_arr)
            self._fallback_estimator = fallback
            self.members_ = []
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        if hasattr(self, "_fallback_estimator"):
            return np.asarray(self._fallback_estimator.predict_proba(x), dtype=float)
        if not getattr(self, "members_", None):
            raise AttributeError("Model is not fitted.")

        probs_accum: Optional[np.ndarray] = None
        for projector, estimator in self.members_:
            x_proj = projector.transform(x)
            member_probs = np.asarray(estimator.predict_proba(x_proj), dtype=float)
            if probs_accum is None:
                probs_accum = np.zeros_like(member_probs, dtype=float)
            probs_accum += member_probs
        assert probs_accum is not None
        probs_accum /= float(max(1, len(self.members_)))
        row_sums = np.sum(probs_accum, axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0.0, 1.0, row_sums)
        return probs_accum / row_sums

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        best = np.argmax(probs, axis=1)
        return np.asarray([self.classes_[int(i)] for i in best])


class SparseGroupLassoNNClassifier(ClassifierMixin, BaseEstimator):
    """Sparse Group Lasso Neural Network (SGLNN) — Yang (2020).

    Single-hidden-layer neural network with a sparse group lasso (L1 + L2,1)
    penalty on the input weight matrix, producing true feature-level sparsity.
    Designed for HDLSS classification where p >> n.

    Reference: Yang, K. (2020). *Statistical Machine Learning Theory and
    Methods for High-Dimensional, Low-Sample-Size Problems*.  PhD dissertation,
    Michigan State University, Ch. 3.  Theorem 3.1 guarantees classification
    risk converges to the Bayes risk under HDLSS sparsity assumptions.

    Parameters
    ----------
    n_hidden : int or None
        Number of hidden units.  ``None`` → ``min(50, max(5, n_samples // 3))``.
    lambda_sgl : float
        Sparse group lasso penalty strength.  Cross-validated when ``cv_lambda``
        is True.
    alpha_mix : float in (0, 1)
        Mixing ratio between L1 (``alpha_mix``) and group L2 (``1 - alpha_mix``)
        penalty components.
    max_iter : int
        Maximum coordinate-descent iterations over the input weight matrix.
    tol : float
        Convergence tolerance on the relative change of the loss.
    cv_lambda : bool
        If True, choose ``lambda_sgl`` via internal 3-fold stratified CV from a
        logarithmic grid.
    random_state : int or None
        Seed for weight initialisation and CV splitting.
    """

    def __init__(
        self,
        n_hidden: Optional[int] = None,
        lambda_sgl: float = 0.01,
        alpha_mix: float = 0.5,
        max_iter: int = 200,
        tol: float = 1e-4,
        cv_lambda: bool = True,
        random_state: Optional[int] = None,
    ):
        self.n_hidden = n_hidden
        self.lambda_sgl = float(max(0.0, lambda_sgl))
        self.alpha_mix = float(min(1.0, max(0.0, alpha_mix)))
        self.max_iter = int(max(1, max_iter))
        self.tol = float(max(1e-12, tol))
        self.cv_lambda = cv_lambda
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        """Row-wise softmax with numerical stability."""
        z_shift = z - z.max(axis=1, keepdims=True)
        e = np.exp(z_shift)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def _soft_threshold(v: np.ndarray, lam: float) -> np.ndarray:
        """Element-wise soft-thresholding operator."""
        return np.sign(v) * np.maximum(np.abs(v) - lam, 0.0)

    def _resolve_n_hidden(self, n_samples: int) -> int:
        if self.n_hidden is not None:
            return int(max(2, self.n_hidden))
        return int(min(50, max(5, n_samples // 3)))

    def _init_weights(self, p: int, m: int, k: int, rng: np.random.RandomState):
        """Xavier-style initialisation for input (theta) and output (beta)."""
        scale_theta = float(np.sqrt(2.0 / (p + m)))
        theta = rng.randn(p, m).astype(float) * scale_theta
        scale_beta = float(np.sqrt(2.0 / (m + k)))
        beta = rng.randn(m, k).astype(float) * scale_beta
        b_hidden = np.zeros(m, dtype=float)
        b_out = np.zeros(k, dtype=float)
        return theta, beta, b_hidden, b_out

    def _forward(
        self,
        X: np.ndarray,
        theta: np.ndarray,
        beta: np.ndarray,
        b_hidden: np.ndarray,
        b_out: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass returning (hidden_pre, hidden_act, logits)."""
        h_pre = X @ theta + b_hidden  # (n, m)
        h_act = np.maximum(h_pre, 0.0)  # ReLU
        logits = h_act @ beta + b_out  # (n, k)
        return h_pre, h_act, logits

    def _cross_entropy_loss(
        self,
        probs: np.ndarray,
        Y_onehot: np.ndarray,
        theta: np.ndarray,
        lam: float,
    ) -> float:
        """Cross-entropy + sparse group lasso on theta."""
        n = float(probs.shape[0])
        ce = -float(np.sum(Y_onehot * np.log(np.clip(probs, 1e-12, 1.0)))) / n
        # L1 term
        l1 = float(np.sum(np.abs(theta)))
        # Group L2 term: column-wise L2 norms (each column = one hidden unit group)
        col_norms = np.sqrt(np.sum(theta ** 2, axis=0))
        group_l2 = float(np.sum(col_norms))
        penalty = lam * (self.alpha_mix * l1 + (1.0 - self.alpha_mix) * group_l2)
        return ce + penalty

    def _fit_one(
        self,
        X: np.ndarray,
        Y_onehot: np.ndarray,
        lam: float,
        rng: np.random.RandomState,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Train a single SGLNN with fixed lambda via coordinate descent on theta."""
        n_samples, p = X.shape
        k = Y_onehot.shape[1]
        m = self._resolve_n_hidden(n_samples)

        theta, beta, b_hidden, b_out = self._init_weights(p, m, k, rng)
        lr_beta = 0.01
        prev_loss = float("inf")

        for iteration in range(self.max_iter):
            # -- Forward --
            h_pre, h_act, logits = self._forward(X, theta, beta, b_hidden, b_out)
            probs = self._softmax(logits)

            # -- Output layer gradient (standard gradient descent) --
            d_logits = (probs - Y_onehot) / float(n_samples)  # (n, k)
            grad_beta = h_act.T @ d_logits  # (m, k)
            grad_b_out = d_logits.sum(axis=0)  # (k,)
            beta -= lr_beta * grad_beta
            b_out -= lr_beta * grad_b_out

            # -- Hidden layer backprop --
            d_hidden = d_logits @ beta.T  # (n, m)
            d_hidden[h_pre <= 0.0] = 0.0  # ReLU derivative

            grad_theta = X.T @ d_hidden  # (p, m)
            grad_b_hidden = d_hidden.sum(axis=0)  # (m,)
            b_hidden -= lr_beta * grad_b_hidden

            # -- Proximal step on theta (sparse group lasso) --
            # Step 1: gradient step
            theta_tilde = theta - lr_beta * grad_theta
            # Step 2: L1 soft-threshold
            l1_threshold = lam * self.alpha_mix * lr_beta
            theta_tilde = self._soft_threshold(theta_tilde, l1_threshold)
            # Step 3: group (column-wise) L2 proximal
            group_threshold = lam * (1.0 - self.alpha_mix) * lr_beta
            for j in range(m):
                col_norm = float(np.linalg.norm(theta_tilde[:, j]))
                if col_norm > group_threshold:
                    theta_tilde[:, j] *= (1.0 - group_threshold / col_norm)
                else:
                    theta_tilde[:, j] = 0.0
            theta = theta_tilde

            # -- Convergence check --
            loss = self._cross_entropy_loss(self._softmax(self._forward(X, theta, beta, b_hidden, b_out)[2]),
                                            Y_onehot, theta, lam)
            if abs(prev_loss - loss) / max(abs(prev_loss), 1e-12) < self.tol:
                break
            prev_loss = loss

        return theta, beta, b_hidden, b_out, loss

    def _cv_select_lambda(
        self,
        X: np.ndarray,
        y: np.ndarray,
        Y_onehot: np.ndarray,
        rng: np.random.RandomState,
    ) -> float:
        """3-fold stratified CV over a log-spaced lambda grid."""
        lambdas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
        best_lam = float(self.lambda_sgl)
        best_score = -1.0

        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(rng.randint(0, 2**31)))
        for lam in lambdas:
            fold_scores: List[float] = []
            for train_idx, val_idx in skf.split(X, y):
                X_tr, X_val = X[train_idx], X[val_idx]
                Y_tr = Y_onehot[train_idx]
                theta, beta, b_h, b_o, _ = self._fit_one(X_tr, Y_tr, lam, rng)
                _, _, logits_val = self._forward(X_val, theta, beta, b_h, b_o)
                preds = np.argmax(logits_val, axis=1)
                fold_scores.append(float(balanced_accuracy_score(y[val_idx], preds)))
            mean_score = float(np.mean(fold_scores))
            if mean_score > best_score:
                best_score = mean_score
                best_lam = lam
        return best_lam

    # ------------------------------------------------------------------
    # Sklearn interface
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(X.shape[1])
        if self.classes_.size < 2:
            raise ValueError("SparseGroupLassoNNClassifier requires at least two classes.")

        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        k = int(self.classes_.size)
        Y_onehot = np.zeros((len(y_enc), k), dtype=float)
        Y_onehot[np.arange(len(y_enc)), y_enc] = 1.0

        rng = np.random.RandomState(self.random_state if self.random_state is not None else 0)

        # Optional CV for lambda selection
        lam = self.lambda_sgl
        if self.cv_lambda and X.shape[0] >= 9:
            lam = self._cv_select_lambda(X, y_enc, Y_onehot, rng)
        self.lambda_sgl_ = float(lam)

        self.theta_, self.beta_, self.b_hidden_, self.b_out_, self.train_loss_ = (
            self._fit_one(X, Y_onehot, lam, rng)
        )

        # Record selected feature mask (rows of theta with nonzero norm)
        row_norms = np.sqrt(np.sum(self.theta_ ** 2, axis=1))
        self.selected_features_ = np.where(row_norms > 1e-10)[0]
        self.n_selected_features_ = int(self.selected_features_.size)

        self._label_encoder = le
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        _, _, logits = self._forward(X, self.theta_, self.beta_, self.b_hidden_, self.b_out_)
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        best = np.argmax(probs, axis=1)
        return np.asarray([self.classes_[int(i)] for i in best])


class RandomFourierFeaturesClassifier(ClassifierMixin, BaseEstimator):
    """Approximate kernel classifier via Random Fourier Features (RFF) + LR.

    Maps inputs to a randomised feature space that approximates a Gaussian RBF
    kernel, then trains logistic regression in the lifted space.  This yields
    **nonlinear decision boundaries** while keeping the effective dimension
    controllable — critical for HDLSS safety.

    The only nonlinear classifier in the HDLSS-EXTREME pool besides SGLNN,
    adding a genuinely different inductive bias (kernel approximation vs
    sparse neural-network).

    Reference: A. Rahimi and B. Recht, "Random Features for Large-Scale
    Kernel Machines", NIPS 2007.  See also Cannings & Samworth (2017, JRSSB)
    for theoretical analysis of random-projection ensembles in high dimensions.

    Parameters
    ----------
    n_features_rff : int or None
        Number of random Fourier features.  ``None`` → ``min(2 * sqrt(p), 256, 2n)``.
    gamma : str or float
        Kernel bandwidth.  ``'auto'`` → ``1 / (p * Var(X))``, same as sklearn
        ``gamma='scale'``.
    random_state : int or None
        Seed for reproducibility.
    lr_max_iter : int
        Maximum iterations for the downstream logistic regression.
    """

    def __init__(
        self,
        n_features_rff: Optional[int] = None,
        gamma: Union[str, float] = "auto",
        random_state: Optional[int] = None,
        lr_max_iter: int = 5000,
    ):
        self.n_features_rff = n_features_rff
        self.gamma = gamma
        self.random_state = random_state
        self.lr_max_iter = int(max(500, lr_max_iter))

    def _resolve_rff_dim(self, n_samples: int, n_features: int) -> int:
        if self.n_features_rff is not None:
            return int(max(4, self.n_features_rff))
        auto = int(min(2 * math.ceil(math.sqrt(max(2, n_features))), 256))
        auto = int(min(auto, max(4, 2 * n_samples)))
        return int(max(4, auto))

    def _resolve_gamma(self, X: np.ndarray) -> float:
        if isinstance(self.gamma, (int, float)):
            return float(max(1e-12, self.gamma))
        # 'auto' / 'scale' → 1 / (p * var)
        var = float(np.var(X))
        p = float(X.shape[1])
        return 1.0 / max(p * var, 1e-12)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if self.classes_.size < 2:
            raise ValueError("RandomFourierFeaturesClassifier requires >= 2 classes.")

        n_samples, n_features = X.shape
        self.n_features_in_ = int(n_features)

        # Standardise input
        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X)

        gamma = self._resolve_gamma(X_sc)
        D = self._resolve_rff_dim(n_samples, n_features)

        rng = np.random.RandomState(
            self.random_state if self.random_state is not None else 0
        )
        # Sample RFF weights from N(0, 2*gamma * I) and biases from U[0, 2*pi]
        self.omega_ = rng.randn(n_features, D).astype(float) * math.sqrt(2.0 * gamma)
        self.bias_ = rng.uniform(0.0, 2.0 * math.pi, size=D).astype(float)
        self.rff_scale_ = math.sqrt(2.0 / D)

        Z = self.rff_scale_ * np.cos(X_sc @ self.omega_ + self.bias_)

        self._lr = make_logistic_regression(
            random_state=self.random_state if self.random_state is not None else 0,
            max_iter=self.lr_max_iter,
            solver="lbfgs",
            penalty="l2",
            class_weight="balanced",
        )
        self._lr.fit(Z, y)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float))
        return self.rff_scale_ * np.cos(X_sc @ self.omega_ + self.bias_)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._lr.predict_proba(self._transform(X)), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._lr.predict(self._transform(X))


class NearestSubspaceClassifier(ClassifierMixin, BaseEstimator):
    """Classify by minimal reconstruction error from per-class principal subspaces.

    For each class, compute the top-*k* principal components of the centred
    within-class data.  A query is classified by projecting onto every class
    subspace and choosing the class whose subspace gives the smallest residual
    (reconstruction error).

    This produces a fundamentally different decision boundary from
    centroid-based classifiers (LDA, NSC):  a sample near the *manifold* of
    class A but far from its centroid is assigned to A — the opposite of what
    LDA would do.

    Reference: E. Oja, "Subspace Methods of Pattern Recognition", 1983.
    Also related to CRC (Zhang et al., 2012, arXiv:1204.2358) and Roy et al.
    (2019, arXiv:1902.03295) on distance-based generalisations for HDLSS.

    Parameters
    ----------
    n_components : int or None
        Number of principal components per class subspace.
        ``None`` → ``min(n_class - 1, 10)``.
    """

    def __init__(self, n_components: Optional[int] = None):
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(X.shape[1])

        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X)

        self.subspaces_: List[Tuple[np.ndarray, np.ndarray]] = []  # (mean, basis)
        for c in self.classes_:
            Xc = X_sc[y == c]
            mean_c = Xc.mean(axis=0)
            Xc_centred = Xc - mean_c
            n_c = Xc_centred.shape[0]

            # Resolve rank
            if self.n_components is not None:
                k = int(max(1, min(self.n_components, n_c - 1, Xc_centred.shape[1])))
            else:
                k = int(max(1, min(n_c - 1, 10, Xc_centred.shape[1])))

            if k >= min(n_c, Xc_centred.shape[1]):
                # Full rank — orthonormalise for a valid projector
                Q, _ = np.linalg.qr(Xc_centred.T, mode="reduced")
                self.subspaces_.append((mean_c, Q))  # (p, min(n_c, p))
            else:
                # Truncated SVD via economy SVD
                # In HDLSS (p >> n), X^T X is (n_c, n_c) — cheaper to eigendecompose.
                if n_c <= Xc_centred.shape[1]:
                    G = Xc_centred @ Xc_centred.T  # (n_c, n_c)
                    eigvals, eigvecs = np.linalg.eigh(G)
                    # Take top-k (eigenvalues sorted ascending)
                    idx = np.argsort(eigvals)[::-1][:k]
                    # Compute principal directions in feature space
                    V = Xc_centred.T @ eigvecs[:, idx]  # (p, k)
                    # Normalise
                    norms = np.linalg.norm(V, axis=0, keepdims=True)
                    norms = np.where(norms < 1e-12, 1.0, norms)
                    V = V / norms
                else:
                    cov = Xc_centred.T @ Xc_centred / max(1, n_c - 1)
                    eigvals, V = np.linalg.eigh(cov)
                    idx = np.argsort(eigvals)[::-1][:k]
                    V = V[:, idx]
                self.subspaces_.append((mean_c, V))  # (p, k)
        return self

    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, n_classes) residual norms."""
        X_sc = self._scaler.transform(np.asarray(X, dtype=float))
        errors = np.empty((X_sc.shape[0], len(self.classes_)), dtype=float)
        for i, (mean_c, basis) in enumerate(self.subspaces_):
            centred = X_sc - mean_c
            proj = centred @ basis @ basis.T  # project onto subspace
            residual = centred - proj
            errors[:, i] = np.sum(residual ** 2, axis=1)
        return errors

    def predict(self, X: np.ndarray) -> np.ndarray:
        errors = self._reconstruction_errors(X)
        return self.classes_[np.argmin(errors, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        errors = self._reconstruction_errors(X)
        # Convert errors to probabilities via softmax on negated errors.
        neg = -errors
        neg -= neg.max(axis=1, keepdims=True)
        exp = np.exp(neg)
        proba = exp / exp.sum(axis=1, keepdims=True)

        # At full rank, distinct residuals can differ below the resolution of
        # exp(), producing an exactly uniform row. Repair only rows whose
        # probability argmax no longer matches the minimum-error decision.
        expected = np.argmin(errors, axis=1)
        collapsed = np.argmax(proba, axis=1) != expected
        for row_idx in np.flatnonzero(collapsed):
            row = np.asarray(errors[row_idx], dtype=float)
            unique = np.unique(row)
            if unique.size <= 1:
                continue
            dense_rank = np.searchsorted(unique, row)
            rank_logits = -np.asarray(dense_rank, dtype=float)
            rank_logits -= float(np.max(rank_logits))
            repaired = np.exp(rank_logits)
            proba[row_idx] = repaired / float(np.sum(repaired))
        return proba


class SpatialMedianDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """Robust distance classifier using spatial medians instead of sample means.

    The spatial median (also called the *L1-median* or *geometric median*) is
    the point minimising the sum of Euclidean distances to all observations.
    It has a breakdown point of 0.5, compared to 0 for the sample mean, making
    it resistant to outliers and high-leverage points.

    In HDLSS settings the "distance concentration" phenomenon affects means
    and medians differently. This implementation is a lightweight robust
    distance classifier inspired by existing spatial-/median-based
    high-dimensional classification work, rather than a claim of a new
    literature-standard method family.

    Classification rule:
        ``argmin_c  ||x - median_c||^2 - bias_c``
    where ``bias_c`` corrects for heteroscedastic class scatter, analogous
    to the GQDA bias term.

    References: P. Hall et al., "Median-Based Classifiers for High-Dimensional
    Data", JASA 104(488), 2009; S. Minsker, "Geometric median and robust
    estimation in Banach spaces", Bernoulli 21(4), 2015; Y. Vardi and
    C.-H. Zhang, "The multivariate L1-median and associated data depth",
    PNAS 97(4), 2000.
    """

    def __init__(self, max_iter: int = 200, tol: float = 1e-6):
        self.max_iter = int(max(10, max_iter))
        self.tol = float(max(1e-12, tol))

    @staticmethod
    def _spatial_median(X: np.ndarray, max_iter: int, tol: float) -> np.ndarray:
        """Weiszfeld's algorithm for the geometric (spatial) median."""
        n = X.shape[0]
        if n == 1:
            return X[0].copy()
        median = np.mean(X, axis=0).copy()
        for _ in range(max_iter):
            diffs = X - median
            dists = np.linalg.norm(diffs, axis=1, keepdims=True)
            dists = np.where(dists < 1e-12, 1e-12, dists)
            weights = 1.0 / dists
            new_median = np.sum(X * weights, axis=0) / np.sum(weights)
            if np.linalg.norm(new_median - median) < tol:
                median = new_median
                break
            median = new_median
        return median

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(X.shape[1])

        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X)

        self.class_stats_: List[Tuple[np.ndarray, float, int]] = []
        for c in self.classes_:
            Xc = X_sc[y == c]
            med = self._spatial_median(Xc, self.max_iter, self.tol)
            # Mean squared radial scatter around the spatial median.
            dists_to_med = np.sqrt(np.sum((Xc - med) ** 2, axis=1))
            scatter = float(np.mean(dists_to_med ** 2)) if Xc.shape[0] > 1 else 1.0
            self.class_stats_.append((med, scatter, int(Xc.shape[0])))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float))
        scores = np.column_stack([
            np.sum((X_sc - med) ** 2, axis=1) - scatter / max(1, n)
            for med, scatter, n in self.class_stats_
        ])
        return self.classes_[np.argmin(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float))
        scores = np.column_stack([
            np.sum((X_sc - med) ** 2, axis=1) - scatter / max(1, n)
            for med, scatter, n in self.class_stats_
        ])
        neg = -scores
        neg -= neg.max(axis=1, keepdims=True)
        exp = np.exp(neg)
        return exp / exp.sum(axis=1, keepdims=True)


class CopulaDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    """Discriminant analysis exploiting Gaussian-copula-style structure.

    The DF pipeline transforms each feature via ``Phi^{-1}(F_hat(x))``,
    mapping arbitrary marginals to standard Gaussian.  This is exactly a
    Gaussian copula transform.  CopulaDA fits a class-specific Gaussian model
    on these CDF-transformed features,
    which is equivalent to fitting a **Gaussian copula** per class on the
    original data.

    This backend is intended for the DF-transformed feature space.  When the
    upstream CDF-to-Gaussian transform is disabled, the classifier reduces to a
    shrinkage-Gaussian discriminant model on the raw stage-2 inputs.

    Unlike standard LDA which assumes Gaussian features, CopulaDA allows
    **arbitrary marginal distributions** (exponential, Weibull, etc.) while
    only requiring the *dependence structure* to be Gaussian.  This is a
    much weaker (and more realistic) assumption for biological/tabular data.

    The classifier uses Bayes' rule with the copula log-likelihoods.

    This backend is a simplified Gaussian-copula discriminant classifier in the
    style of CODA and related semiparametric copula-DA work. It uses a direct
    classwise Gaussian fit after the upstream marginal Gaussianization step,
    rather than reproducing the full estimation machinery from those papers.

    References: F. Han, T. Zhao, and H. Liu, "CODA: High Dimensional Copula
    Discriminant Analysis", JMLR 14, 2013; F. Tekle and R. de Leon,
    "Gaussian copula distributions for mixed data, with application in
    discrimination", J. Stat. Comput. Simul. 86(9), 2016; L. Wang et al.,
    "High-dimensional integrative copula discriminant analysis for multiomics
    data", Stat. Med. 39(30), 2020.

    Parameters
    ----------
    shrinkage : str
        Covariance shrinkage method.  ``'ledoit_wolf'`` (default) or ``'oas'``.
    """

    def __init__(self, shrinkage: str = "ledoit_wolf"):
        self.shrinkage = shrinkage

    def _shrink_covariance(self, X: np.ndarray) -> np.ndarray:
        """Compute shrinkage covariance matrix."""
        n, p = X.shape
        if n <= 1:
            return np.eye(p, dtype=float)
        sample_cov = np.cov(X, rowvar=False, ddof=1)
        if sample_cov.ndim == 0:
            return np.array([[float(sample_cov)]], dtype=float)
        shrinkage = str(self.shrinkage or "ledoit_wolf").strip().lower()
        if shrinkage == "ledoit_wolf":
            self.shrinkage_ = "ledoit_wolf"
            return np.asarray(LedoitWolf().fit(X).covariance_, dtype=float)
        if shrinkage == "oas":
            self.shrinkage_ = "oas"
            return np.asarray(OAS().fit(X).covariance_, dtype=float)
        raise ValueError(
            "CopulaDiscriminantAnalysis shrinkage must be 'ledoit_wolf' or 'oas'."
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        n_total = len(y)
        self.n_features_in_ = int(X.shape[1])

        self.class_params_: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
        for c in self.classes_:
            Xc = X[y == c]
            mean_c = Xc.mean(axis=0)
            cov_c = self._shrink_covariance(Xc)
            # Precompute inverse and log-determinant for scoring
            try:
                cov_inv = np.linalg.inv(cov_c)
            except np.linalg.LinAlgError:
                cov_inv = np.linalg.pinv(cov_c)
            sign, logdet = np.linalg.slogdet(cov_c)
            logdet_val = float(logdet) if sign > 0 else 0.0
            prior = float(Xc.shape[0]) / max(1, n_total)
            self.class_params_.append((mean_c, cov_inv, logdet_val, prior))
        return self

    def _log_likelihoods(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, n_classes) log-likelihood scores."""
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        p = X.shape[1]
        ll = np.empty((n, len(self.classes_)), dtype=float)
        for i, (mean_c, cov_inv, logdet_val, prior) in enumerate(self.class_params_):
            diff = X - mean_c
            mahal = np.sum(diff @ cov_inv * diff, axis=1)
            ll[:, i] = -0.5 * (mahal + logdet_val + p * np.log(2.0 * np.pi)) + np.log(max(prior, 1e-12))
        return ll

    def predict(self, X: np.ndarray) -> np.ndarray:
        ll = self._log_likelihoods(X)
        return self.classes_[np.argmax(ll, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ll = self._log_likelihoods(X)
        ll -= ll.max(axis=1, keepdims=True)
        exp = np.exp(ll)
        return exp / exp.sum(axis=1, keepdims=True)


class AblatableCADAClassifier(ClassifierMixin, BaseEstimator):
    """Narrowed, ablatable CADA v1.

    This implementation intentionally scales back the original CADA proposal.
    It keeps the original standardized features, adds a small deterministic
    basis expansion on an empirical-CDF-bounded view, screens only the
    augmented coordinates, and fits a shrinkage-LDA backend.

    The `basis="tent"` variants are the chaos arms:
    - `cada_tent1`: original + one tent-map iterate
    - `cada_tent2`: original + two tent-map iterates

    The `basis="hinge"` variant is the non-chaotic control arm:
    - `cada_hinge2`: original + two piecewise-linear hinge bases

    This keeps the implementation scientifically falsifiable:
    if the chaos arms do not outperform the hinge control, the "chaos"
    component is likely not the important ingredient.
    """

    def __init__(
        self,
        basis: str = "tent",
        n_steps: int = 1,
        control_knots: Tuple[float, ...] = (1.0 / 3.0, 2.0 / 3.0),
        max_aug_features: Optional[int] = None,
        aug_feature_cap: int = 128,
        empirical_cdf_clip: float = 1e-4,
    ):
        self.basis = basis
        self.n_steps = n_steps
        self.control_knots = control_knots
        self.max_aug_features = max_aug_features
        self.aug_feature_cap = aug_feature_cap
        self.empirical_cdf_clip = empirical_cdf_clip

    @staticmethod
    def _tent_map(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        return np.where(arr < 0.5, 2.0 * arr, 2.0 * (1.0 - arr))

    def _fit_empirical_cdf(self, X: np.ndarray) -> np.ndarray:
        sorted_cols = np.sort(np.asarray(X, dtype=float), axis=0)
        self._cdf_sorted_ = np.asarray(sorted_cols, dtype=float)
        self._cdf_n_ = int(sorted_cols.shape[0])
        return self._transform_empirical_cdf(X)

    def _transform_empirical_cdf(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        n_samples, n_features = X_arr.shape
        out = np.empty((n_samples, n_features), dtype=float)
        sorted_cols = np.asarray(self._cdf_sorted_, dtype=float)
        denom = float(max(1, int(self._cdf_n_)) + 1)
        clip = float(np.clip(self.empirical_cdf_clip, 1e-8, 0.25))
        for j in range(n_features):
            ref = sorted_cols[:, j]
            if ref.size == 0 or float(ref[-1] - ref[0]) < 1e-12:
                out[:, j] = 0.5
                continue
            ranks = np.searchsorted(ref, X_arr[:, j], side="right").astype(float)
            out[:, j] = np.clip(ranks / denom, clip, 1.0 - clip)
        return out

    def _build_augmented_view(self, U: np.ndarray) -> np.ndarray:
        basis = str(self.basis or "tent").strip().lower()
        blocks: List[np.ndarray] = []
        if basis == "tent":
            state = np.asarray(U, dtype=float)
            clip = float(np.clip(self.empirical_cdf_clip, 1e-8, 0.25))
            for _ in range(int(max(1, self.n_steps))):
                state = np.clip(self._tent_map(state), clip, 1.0 - clip)
                blocks.append(np.asarray(state, dtype=float).copy())
        elif basis == "hinge":
            for knot in tuple(self.control_knots or (1.0 / 3.0, 2.0 / 3.0)):
                clipped_knot = float(np.clip(knot, 0.0, 1.0))
                blocks.append(np.maximum(np.asarray(U, dtype=float) - clipped_knot, 0.0))
        else:
            raise ValueError("AblatableCADAClassifier basis must be 'tent' or 'hinge'.")
        if not blocks:
            return np.zeros((np.asarray(U).shape[0], 0), dtype=float)
        return np.column_stack(blocks)

    def _resolve_aug_feature_budget(self, *, n_samples: int, total_aug_features: int) -> int:
        if total_aug_features <= 0:
            return 0
        if self.max_aug_features is not None:
            return int(max(0, min(int(self.max_aug_features), int(total_aug_features))))
        auto_budget = max(16, min(int(max(1, self.aug_feature_cap)), 2 * max(1, int(n_samples))))
        return int(min(int(total_aug_features), int(auto_budget)))

    def _screen_augmented_features(self, Z_aug: np.ndarray, y: np.ndarray) -> np.ndarray:
        Z_arr = np.asarray(Z_aug, dtype=float)
        budget = self._resolve_aug_feature_budget(
            n_samples=int(Z_arr.shape[0]),
            total_aug_features=int(Z_arr.shape[1]),
        )
        if budget <= 0 or Z_arr.shape[1] <= 0:
            self.aug_feature_scores_ = np.zeros(Z_arr.shape[1], dtype=float)
            return np.zeros(0, dtype=int)
        try:
            scores, _ = f_classif(Z_arr, np.asarray(y).ravel())
        except Exception:
            scores = np.zeros(Z_arr.shape[1], dtype=float)
        scores = np.asarray(scores, dtype=float)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        self.aug_feature_scores_ = scores
        order = np.argsort(scores)[::-1][:budget]
        order = np.sort(np.asarray(order, dtype=int))
        return order

    def _transform_final_features(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        X_orig = np.asarray(self._orig_scaler.transform(X_arr), dtype=float)
        U = self._transform_empirical_cdf(X_arr)
        Z_aug = self._build_augmented_view(U)
        if int(getattr(self, "selected_aug_indices_", np.zeros(0, dtype=int)).size) > 0:
            Z_sel = np.asarray(Z_aug[:, self.selected_aug_indices_], dtype=float)
            Z_sel = np.asarray(self._aug_scaler.transform(Z_sel), dtype=float)
            return np.column_stack([X_orig, Z_sel])
        return X_orig

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        self.classes_ = np.unique(y_arr)
        if self.classes_.size < 2:
            raise ValueError("AblatableCADAClassifier requires at least two classes.")
        self.n_features_in_ = int(X_arr.shape[1])

        self._orig_scaler = StandardScaler()
        X_orig = np.asarray(self._orig_scaler.fit_transform(X_arr), dtype=float)

        U = self._fit_empirical_cdf(X_arr)
        Z_aug = self._build_augmented_view(U)
        self.n_augmented_features_ = int(Z_aug.shape[1])
        self.selected_aug_indices_ = self._screen_augmented_features(Z_aug, y_arr)
        self.n_selected_augmented_features_ = int(self.selected_aug_indices_.size)

        if self.n_selected_augmented_features_ > 0:
            self._aug_scaler = StandardScaler()
            Z_sel = np.asarray(Z_aug[:, self.selected_aug_indices_], dtype=float)
            Z_sel = np.asarray(self._aug_scaler.fit_transform(Z_sel), dtype=float)
            X_final = np.column_stack([X_orig, Z_sel])
        else:
            self._aug_scaler = None
            X_final = X_orig

        self._lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self._lda.fit(X_final, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "_lda"):
            raise AttributeError("AblatableCADAClassifier is not fitted.")
        return np.asarray(self._lda.predict_proba(self._transform_final_features(X)), dtype=float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "_lda"):
            raise AttributeError("AblatableCADAClassifier is not fitted.")
        return self._lda.predict(self._transform_final_features(X))


class TabMClassifier(ClassifierMixin, BaseEstimator):
    """Lightweight multi-head MLP inspired by TabM.

    The official TabM line uses efficient ensembling with multiple predictions
    per object and, by default, heavy parameter sharing across the implicit
    ensemble members. This numpy backend borrows the central idea of
    per-head multiplicative feature modulation plus averaged multi-head
    predictions, but it is intentionally a simplified, resource-bounded
    approximation rather than a faithful reimplementation of the official
    architecture.

    Each head sees ``x * scale_m`` where ``scale_m`` is a learned per-head
    per-feature scaling vector, passes the modulated inputs through a small
    MLP, and contributes logits that are averaged across heads.

    Reference: Y. Gorishniy et al., "TabM: Advancing Tabular Deep Learning
    With Parameter-Efficient Ensembling", arXiv:2410.24210, 2024.

    Parameters
    ----------
    n_heads : int or None
        Number of ensemble heads.  ``None`` → ``min(8, max(2, n // 5))``.
    n_hidden : int or None
        Hidden layer width per head.  ``None`` → ``min(64, max(8, n // 2))``.
    weight_decay : float
        L2 regularisation strength on all weight matrices.
    max_iter : int
        Maximum training epochs.
    lr : float
        Learning rate for SGD.
    random_state : int or None
        Seed for reproducibility.
    """

    def __init__(
        self,
        n_heads: Optional[int] = None,
        n_hidden: Optional[int] = None,
        weight_decay: float = 1e-3,
        max_iter: int = 300,
        lr: float = 0.01,
        random_state: Optional[int] = None,
    ):
        self.n_heads = n_heads
        self.n_hidden = n_hidden
        self.weight_decay = float(max(0.0, weight_decay))
        self.max_iter = int(max(1, max_iter))
        self.lr = float(max(1e-8, lr))
        self.random_state = random_state

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - z.max(axis=1, keepdims=True)
        e = np.exp(z_shift)
        return e / e.sum(axis=1, keepdims=True)

    def _resolve_dims(self, n: int, p: int):
        heads = self.n_heads if self.n_heads is not None else int(min(8, max(2, n // 5)))
        hidden = self.n_hidden if self.n_hidden is not None else int(min(64, max(8, n // 2)))
        return int(max(2, heads)), int(max(4, hidden))

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(X.shape[1])
        n, p = X.shape
        k = int(self.classes_.size)
        if k < 2:
            raise ValueError("TabMClassifier requires >= 2 classes.")

        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y_enc] = 1.0

        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X)

        M, H = self._resolve_dims(n, p)
        rng = np.random.RandomState(
            self.random_state if self.random_state is not None else 0
        )

        # Per-head multiplicative feature scales: shape (M, p)
        self.scales_ = rng.uniform(0.5, 1.5, size=(M, p)).astype(float)

        # Shared architecture init per head: W1 (p,H), b1 (H,), W2 (H,k), b2 (k,)
        sc1 = float(np.sqrt(2.0 / (p + H)))
        sc2 = float(np.sqrt(2.0 / (H + k)))
        self.heads_: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for m in range(M):
            W1 = rng.randn(p, H).astype(float) * sc1
            b1 = np.zeros(H, dtype=float)
            W2 = rng.randn(H, k).astype(float) * sc2
            b2 = np.zeros(k, dtype=float)
            self.heads_.append((self.scales_[m], W1, b1, W2, b2))

        # Train each head
        for epoch in range(self.max_iter):
            for m_idx in range(M):
                scl, W1, b1, W2, b2 = self.heads_[m_idx]
                X_m = X_sc * scl  # per-head feature scaling
                h = np.maximum(X_m @ W1 + b1, 0.0)  # ReLU
                logits = h @ W2 + b2
                probs = self._softmax(logits)

                # Backprop
                dl = (probs - Y) / float(n)
                gW2 = h.T @ dl + self.weight_decay * W2
                gb2 = dl.sum(axis=0)
                dh = dl @ W2.T
                dh[h <= 0.0] = 0.0
                gW1 = X_m.T @ dh + self.weight_decay * W1
                gb1 = dh.sum(axis=0)
                # Scale gradient: d(loss)/d(scale_j) = sum_i x_ij * dh_ij @ W1[j,:]
                g_scl = np.sum(X_sc * (dh @ W1.T), axis=0)

                W1 -= self.lr * gW1
                b1 -= self.lr * gb1
                W2 -= self.lr * gW2
                b2 -= self.lr * gb2
                scl_new = scl - self.lr * g_scl
                # Clamp scales to (0.01, 5.0) for stability
                scl_new = np.clip(scl_new, 0.01, 5.0)
                self.heads_[m_idx] = (scl_new, W1, b1, W2, b2)

        self.scales_ = np.vstack([head[0] for head in self.heads_])
        self._label_encoder = le
        return self

    def _predict_logits(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float))
        logits_sum = np.zeros((X_sc.shape[0], int(self.classes_.size)), dtype=float)
        for scl, W1, b1, W2, b2 in self.heads_:
            X_m = X_sc * scl
            h = np.maximum(X_m @ W1 + b1, 0.0)
            logits_sum += h @ W2 + b2
        return logits_sum / float(len(self.heads_))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._predict_logits(X)
        return self._softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class RealMLPClassifier(ClassifierMixin, BaseEstimator):
    """Lightweight regularised deep MLP inspired by RealMLP.

    This backend is a small numpy-only approximation of the RealMLP /
    "Better by Default" family rather than a full reproduction of the official
    recipe. It keeps the main HDLSS-relevant ingredients we can support
    cheaply here: deep MLP blocks, per-sample layer normalisation, dropout,
    and L2 regularisation.

    Architecture (numpy-only, no PyTorch dependency):
      Input → [LayerNorm → Linear → ReLU → Dropout] × depth → Linear → Softmax

    HDLSS safety:
    - Hidden widths auto-scale to ``min(n, max(16, ceil(sqrt(p))))``
    - Aggressive dropout (0.3–0.5) prevents overfitting on small samples
    - Layer normalisation stabilises optimisation with small batches
    - L2 weight decay on all weight matrices

    Gradient handling is also intentionally simplified for robustness and low
    dependency surface: dropout backprop uses the expected-value scaling and
    the layer-normalisation derivative is approximated.

    This classifier adds **deep supervised representation learning** to the
    HDLSS pool with a simpler implementation than the official RealMLP stack.

    References: Y. Gorishniy et al., "Revisiting Deep Learning Models for
    Tabular Data", NeurIPS 2021; D. Holzmuller et al., "Better by Default:
    Strong Pre-Tuned MLP Baseline for Tabular Prediction", 2024.

    Parameters
    ----------
    depth : int
        Number of hidden layers (default 2).
    n_hidden : int or None
        Hidden layer width.  ``None`` → ``min(n, max(16, ceil(sqrt(p))))``.
    dropout : float
        Dropout rate applied after each hidden layer during training.
    weight_decay : float
        L2 regularisation strength.
    max_iter : int
        Maximum training epochs.
    lr : float
        Learning rate for SGD.
    random_state : int or None
        Seed for reproducibility.
    """

    def __init__(
        self,
        depth: int = 2,
        n_hidden: Optional[int] = None,
        dropout: float = 0.3,
        weight_decay: float = 1e-3,
        max_iter: int = 400,
        lr: float = 0.01,
        random_state: Optional[int] = None,
    ):
        self.depth = int(max(1, depth))
        self.n_hidden = n_hidden
        self.dropout = float(min(0.9, max(0.0, dropout)))
        self.weight_decay = float(max(0.0, weight_decay))
        self.max_iter = int(max(1, max_iter))
        self.lr = float(max(1e-8, lr))
        self.random_state = random_state

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - z.max(axis=1, keepdims=True)
        e = np.exp(z_shift)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def _layer_norm(X: np.ndarray, eps: float = 1e-5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-sample layer normalisation (not per-batch)."""
        mu = X.mean(axis=1, keepdims=True)
        var = X.var(axis=1, keepdims=True)
        X_norm = (X - mu) / np.sqrt(var + eps)
        return X_norm, mu, var

    def _resolve_hidden(self, n: int, p: int) -> int:
        if self.n_hidden is not None:
            return int(max(4, self.n_hidden))
        return int(min(n, max(16, math.ceil(math.sqrt(p)))))

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.n_features_in_ = int(X.shape[1])
        n, p = X.shape
        k = int(self.classes_.size)
        if k < 2:
            raise ValueError("RealMLPClassifier requires >= 2 classes.")

        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        Y = np.zeros((n, k), dtype=float)
        Y[np.arange(n), y_enc] = 1.0

        self._scaler = StandardScaler()
        X_sc = self._scaler.fit_transform(X)

        H = self._resolve_hidden(n, p)
        rng = np.random.RandomState(
            self.random_state if self.random_state is not None else 0
        )

        # Build layer stack: (W, b) per layer
        # Layer 0: p -> H, Layers 1..(depth-1): H -> H, Output: H -> k
        layers: List[Tuple[np.ndarray, np.ndarray]] = []
        dims = [p] + [H] * self.depth + [k]
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            sc = float(np.sqrt(2.0 / (fan_in + fan_out)))
            W = rng.randn(fan_in, fan_out).astype(float) * sc
            b = np.zeros(fan_out, dtype=float)
            layers.append((W, b))

        # Training loop
        for epoch in range(self.max_iter):
            # Forward pass
            activations = [X_sc]
            pre_norms = []
            for i in range(len(layers) - 1):
                W, b = layers[i]
                z = activations[-1] @ W + b
                # Layer normalisation
                z_norm, _, _ = self._layer_norm(z)
                pre_norms.append(z_norm)
                # ReLU
                h = np.maximum(z_norm, 0.0)
                # Dropout (training mode: mask + scale)
                if self.dropout > 0:
                    mask = (rng.rand(*h.shape) > self.dropout).astype(float)
                    h = h * mask / max(1.0 - self.dropout, 1e-12)
                activations.append(h)
            # Output layer (no norm, no activation)
            W_out, b_out = layers[-1]
            logits = activations[-1] @ W_out + b_out
            probs = self._softmax(logits)

            # Backprop
            dl = (probs - Y) / float(n)  # (n, k)
            # Output layer gradients
            gW = activations[-1].T @ dl + self.weight_decay * W_out
            gb = dl.sum(axis=0)

            # Buffer pre-update weights for correct chain-rule propagation,
            # then apply the output-layer update.
            pre_update_weights = [layers[j][0] for j in range(len(layers))]
            layers[-1] = (W_out - self.lr * gW, b_out - self.lr * gb)

            # Hidden layers (reverse order)
            d_next = dl
            for i in range(len(layers) - 2, -1, -1):
                W, b = layers[i]
                W_above = pre_update_weights[i + 1]
                d_next = d_next @ W_above.T
                # Dropout derivative (same mask concept — approximate with scale)
                if self.dropout > 0:
                    d_next = d_next / max(1.0 - self.dropout, 1e-12)
                # ReLU derivative
                z_norm = pre_norms[i]
                d_next = d_next * (z_norm > 0).astype(float)
                # LayerNorm derivative (simplified — treat as identity for gradient)
                gW_i = activations[i].T @ d_next + self.weight_decay * W
                gb_i = d_next.sum(axis=0)
                layers[i] = (W - self.lr * gW_i, b - self.lr * gb_i)

        self.layers_ = layers
        self._label_encoder = le
        return self

    def _predict_logits(self, X: np.ndarray) -> np.ndarray:
        X_sc = self._scaler.transform(np.asarray(X, dtype=float))
        h = X_sc
        for i in range(len(self.layers_) - 1):
            W, b = self.layers_[i]
            z = h @ W + b
            z_norm, _, _ = self._layer_norm(z)
            h = np.maximum(z_norm, 0.0)
            # No dropout at inference
        W_out, b_out = self.layers_[-1]
        return h @ W_out + b_out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(self._predict_logits(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class CPDAClassifier(ClassifierMixin, BaseEstimator):
    """Confusion-Pursuit Discriminant Analysis.

    CPDA is an experimental error-conditioned refinement of shrinkage LDA.
    Each round fits a scaled shrinkage-LDA, measures out-of-fold errors when
    feasible, removes a small slice of features that repeatedly place
    misclassified samples closer to the predicted wrong class than the true
    class, then blends the round-wise probabilities at inference time.

    This implementation intentionally avoids stronger claims such as exact
    Sherman-Morrison leave-one-out updates. It uses ordinary out-of-fold
    predictions when class counts allow and falls back gracefully on the fitted
    round model for ultra-small folds.
    """

    def __init__(
        self,
        max_rounds: int = 4,
        elim_frac: float = 0.10,
        blend_alpha: float = 0.55,
        internal_cv: int = 5,
        min_misclassified: int = 3,
        min_features: Optional[int] = None,
        random_state: Optional[int] = None,
    ):
        self.max_rounds = int(max(1, max_rounds))
        self.elim_frac = float(min(0.50, max(0.01, elim_frac)))
        self.blend_alpha = float(min(0.95, max(0.05, blend_alpha)))
        self.internal_cv = int(max(2, internal_cv))
        self.min_misclassified = int(max(1, min_misclassified))
        self.min_features = min_features
        self.random_state = random_state

    @staticmethod
    def _normalize_proba(proba: np.ndarray) -> np.ndarray:
        arr = np.asarray(proba, dtype=float)
        arr = np.clip(arr, 0.0, None)
        denom = np.sum(arr, axis=1, keepdims=True)
        denom[denom <= 0.0] = 1.0
        return arr / denom

    @staticmethod
    def _make_lda() -> LinearDiscriminantAnalysis:
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def _resolve_min_features(self, *, n_features: int, n_classes: int) -> int:
        if self.min_features is not None:
            return int(max(n_classes, min(int(self.min_features), int(n_features))))
        return int(max(n_classes, min(int(n_features), max(n_classes + 1, 2 * n_classes))))

    def _fit_round_model(
        self,
        X_sub: np.ndarray,
        y_enc: np.ndarray,
    ) -> Tuple[StandardScaler, LinearDiscriminantAnalysis, np.ndarray]:
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(np.asarray(X_sub, dtype=float))
        model = self._make_lda()
        model.fit(X_sc, y_enc)
        return scaler, model, X_sc

    def _oof_predict_proba(
        self,
        X_sub: np.ndarray,
        y_enc: np.ndarray,
        *,
        full_scaler: StandardScaler,
        full_model: LinearDiscriminantAnalysis,
    ) -> Tuple[np.ndarray, str, int]:
        X_arr = np.asarray(X_sub, dtype=float)
        y_arr = np.asarray(y_enc, dtype=int).ravel()
        n = int(X_arr.shape[0])
        counts = np.bincount(y_arr, minlength=int(self.classes_.size))
        positive_counts = counts[counts > 0]
        min_count = int(np.min(positive_counts)) if positive_counts.size else 0
        n_splits = int(min(self.internal_cv, max(0, min_count)))
        if n_splits >= 2 and n >= n_splits:
            try:
                cv = StratifiedKFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=self.random_state,
                )
                proba = np.zeros((n, int(self.classes_.size)), dtype=float)
                seen = np.zeros(n, dtype=bool)
                for train_idx, test_idx in cv.split(X_arr, y_arr):
                    scaler = StandardScaler()
                    X_train_sc = scaler.fit_transform(X_arr[train_idx])
                    X_test_sc = scaler.transform(X_arr[test_idx])
                    model = self._make_lda()
                    model.fit(X_train_sc, y_arr[train_idx])
                    proba[test_idx] = self._normalize_proba(model.predict_proba(X_test_sc))
                    seen[test_idx] = True
                if bool(np.all(seen)):
                    return proba, "stratified_oof", int(n_splits)
            except Exception:
                pass
        fitted = self._normalize_proba(full_model.predict_proba(full_scaler.transform(X_arr)))
        return fitted, "resubstitution_fallback", 0

    def _feature_confusion_scores(
        self,
        X_sc: np.ndarray,
        y_enc: np.ndarray,
        oof_proba: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        preds = np.argmax(np.asarray(oof_proba, dtype=float), axis=1)
        mis_idx = np.flatnonzero(preds != y_enc)
        n_features = int(X_sc.shape[1])
        scores = np.zeros(n_features, dtype=float)
        if mis_idx.size == 0:
            return scores, mis_idx

        class_means = np.zeros((int(self.classes_.size), n_features), dtype=float)
        for cls_idx in range(int(self.classes_.size)):
            cls_mask = y_enc == cls_idx
            if bool(np.any(cls_mask)):
                class_means[cls_idx] = np.mean(X_sc[cls_mask], axis=0)

        total_weight = 0.0
        for idx in mis_idx:
            true_cls = int(y_enc[idx])
            pred_cls = int(preds[idx])
            margin = float(oof_proba[idx, pred_cls] - oof_proba[idx, true_cls])
            weight = max(1e-6, margin)
            true_dist = np.abs(X_sc[idx] - class_means[true_cls])
            pred_dist = np.abs(X_sc[idx] - class_means[pred_cls])
            scores += weight * np.clip(true_dist - pred_dist, 0.0, None)
            total_weight += weight
        if total_weight > 0.0:
            scores /= float(total_weight)
        return scores, mis_idx

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y).ravel()
        if X_arr.ndim != 2:
            raise ValueError("CPDAClassifier expects a 2D feature matrix.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must contain the same number of rows.")

        self._label_encoder = LabelEncoder()
        y_enc = self._label_encoder.fit_transform(y_arr)
        self.classes_ = np.asarray(self._label_encoder.classes_)
        n_samples, n_features = X_arr.shape
        n_classes = int(self.classes_.size)
        if n_classes < 2:
            raise ValueError("CPDAClassifier requires at least two classes.")

        active = np.arange(n_features, dtype=int)
        min_features = self._resolve_min_features(n_features=n_features, n_classes=n_classes)

        round_states: List[Dict[str, Any]] = []
        round_scores: List[float] = []
        stop_reason = "max_rounds"

        for round_idx in range(self.max_rounds):
            X_sub = X_arr[:, active]
            scaler, model, X_sc = self._fit_round_model(X_sub, y_enc)
            oof_proba, diagnostic_mode, diagnostic_splits = self._oof_predict_proba(
                X_sub,
                y_enc,
                full_scaler=scaler,
                full_model=model,
            )
            preds = np.argmax(oof_proba, axis=1)
            round_bal_acc = float(balanced_accuracy_score(y_enc, preds))
            scores, mis_idx = self._feature_confusion_scores(X_sc, y_enc, oof_proba)

            round_states.append(
                {
                    "features": active.copy(),
                    "scaler": scaler,
                    "model": model,
                    "oof_balanced_accuracy": round_bal_acc,
                    "diagnostic_mode": str(diagnostic_mode),
                    "diagnostic_splits": int(diagnostic_splits),
                    "misclassified_count": int(mis_idx.size),
                    "confusion_scores": scores.copy(),
                }
            )
            round_scores.append(round_bal_acc)

            max_remove = int(max(0, active.size - min_features))
            positive = np.flatnonzero(scores > 1e-10)
            if mis_idx.size < int(self.min_misclassified):
                stop_reason = "too_few_misclassified"
                break
            if max_remove <= 0:
                stop_reason = "min_features_reached"
                break
            if positive.size == 0:
                stop_reason = "no_positive_confusion_scores"
                break

            remove_count = int(max(1, math.floor(self.elim_frac * active.size)))
            remove_count = int(min(remove_count, max_remove, positive.size))
            if remove_count <= 0:
                stop_reason = "no_removal_budget"
                break

            ranked = positive[np.argsort(scores[positive])]
            remove_local = np.sort(ranked[-remove_count:])
            active = np.delete(active, remove_local)
            stop_reason = "continue"

        n_rounds = int(len(round_states))
        self.rounds_ = list(round_states)
        self.n_rounds_ = int(n_rounds)
        self.round_feature_counts_ = [int(len(state["features"])) for state in round_states]
        self.round_oof_balanced_accuracy_ = [float(s) for s in round_scores]
        self.round_diagnostic_modes_ = [str(state["diagnostic_mode"]) for state in round_states]
        self.stop_reason_ = str(stop_reason)
        self.final_active_features_ = np.asarray(
            round_states[-1]["features"] if round_states else np.arange(n_features, dtype=int),
            dtype=int,
        )
        self.n_features_in_ = int(n_features)

        if n_rounds <= 0:
            raise RuntimeError("CPDAClassifier failed to fit any round.")

        geom = np.asarray(
            [
                (1.0 - self.blend_alpha) * (self.blend_alpha ** (n_rounds - idx - 1))
                for idx in range(n_rounds)
            ],
            dtype=float,
        )
        quality = np.asarray([max(1e-3, 0.25 + s) for s in round_scores], dtype=float)
        weights = geom * quality
        weights /= float(np.sum(weights))
        self.round_weights_ = weights
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if not hasattr(self, "rounds_") or not self.rounds_:
            raise AttributeError("CPDAClassifier is not fitted.")
        blended = np.zeros((X_arr.shape[0], int(self.classes_.size)), dtype=float)
        for weight, state in zip(np.asarray(self.round_weights_, dtype=float), self.rounds_):
            feats = np.asarray(state["features"], dtype=int)
            scaler = state["scaler"]
            model = state["model"]
            X_sc = scaler.transform(X_arr[:, feats])
            proba = self._normalize_proba(model.predict_proba(X_sc))
            blended += float(weight) * proba
        return self._normalize_proba(blended)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        pred_enc = np.argmax(proba, axis=1)
        return self._label_encoder.inverse_transform(np.asarray(pred_enc, dtype=int))


class ClassifierBackend(ABC):
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def fit_and_select(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int = 5,
        scoring: str = "balanced_accuracy",
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        """Return (model, name, score_mean, score_std, n_splits, meta)."""

    def supports_dataset(
        self,
        *,
        n_samples: int,
        n_features: int,
        n_classes: int,
        class_counts: Optional[np.ndarray] = None,
    ) -> bool:
        return bool(n_samples >= 2 and n_features >= 1 and n_classes >= 2)

    def get_candidates(self) -> Optional[Dict[str, BaseEstimator]]:
        return None


STAGE2_SCORERS = ("balanced_accuracy", "roc_auc", "neg_brier_score", "neg_log_loss")


def _stage2_probability_score(
    scoring: str,
    model: BaseEstimator,
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    classes: np.ndarray,
    sample_weight: Optional[np.ndarray],
) -> float:
    """Score genuine probabilities ordered by the full training class labels."""
    descriptor = inspect_fitted_classifier(
        model,
        canonical_name=DEFAULT_CLASSIFIER_REGISTRY.canonical_name(name),
        backend="sklearn",
    )
    response = extract_probability_matrix(
        model, X, descriptor, requirement=ProbabilityRequirement.GENUINE,
        target_classes=classes,
    )
    if not response.available or response.matrix is None:
        raise ValueError(f"{scoring}: {response.reason}")
    probabilities = response.matrix
    if scoring == "neg_log_loss":
        return -float(log_loss(y, probabilities, labels=classes, sample_weight=sample_weight))
    if scoring == "neg_brier_score":
        squared_error = np.sum((probabilities - (y[:, None] == classes)) ** 2, axis=1)
        # Binary Brier uses the positive class. Multiclass uses the unscaled
        # sum over all classes, in [0, 2].
        scale = 0.5 if classes.size == 2 else 1.0
        return -float(scale * np.average(squared_error, weights=sample_weight))
    if classes.size == 2:
        value = roc_auc_score(y, probabilities[:, 1], sample_weight=sample_weight)
    else:
        value = roc_auc_score(
            y, probabilities, labels=classes, multi_class="ovr", average="macro",
            sample_weight=sample_weight,
        )
    if not np.isfinite(value):
        raise ValueError("roc_auc: undefined for this validation fold")
    return float(value)


@dataclass(frozen=True)
class NumericClassifierFold:
    train: np.ndarray
    validation: np.ndarray
    metadata: dict[str, Any]


class SklearnBackend(ClassifierBackend):
    """Backwards-compatible sklearn classifier search backend."""

    def __init__(
        self,
        *,
        candidate_names: Sequence[str],
        lr_max_iter: int = 10000,
        use_hybrid_score: bool = False,
        hybrid_balanced_weight: float = 0.6,
        hybrid_macro_f1_weight: float = 0.4,
        allow_tree_models: bool = True,
        max_train_test_gap: float = 0.0,
        tree_complexity_penalty_enabled: bool = False,
        tree_complexity_penalty_strength: float = 0.1,
        n_jobs: int = 1,
        enable_svc_probability: bool = False,
        selection_rule: str = "mean",
        paired_margin: float = 0.0,
        build_xgb_model_fn: Optional[Callable[[np.ndarray, int], OptionalModelBuildReturn]] = None,
        build_tabpfn_model_fn: Optional[Callable[[int], OptionalModelBuildReturn]] = None,
        warn_missing_backend_fn: Optional[Callable[[str, str, Optional[str]], None]] = None,
    ):
        self._candidate_names = tuple(str(c) for c in candidate_names)
        self.lr_max_iter = int(max(500, lr_max_iter))
        self.use_hybrid_score = bool(use_hybrid_score)
        self.hybrid_balanced_weight = float(max(0.0, hybrid_balanced_weight))
        self.hybrid_macro_f1_weight = float(max(0.0, hybrid_macro_f1_weight))
        self.allow_tree_models = bool(allow_tree_models)
        self.max_train_test_gap = float(max(0.0, max_train_test_gap))
        self.tree_complexity_penalty_enabled = bool(tree_complexity_penalty_enabled)
        self.tree_complexity_penalty_strength = float(max(0.0, tree_complexity_penalty_strength))
        self.n_jobs = int(max(1, n_jobs))
        self.enable_svc_probability = bool(enable_svc_probability)
        if selection_rule not in {"mean", "paired"}:
            raise ValueError("selection_rule must be mean or paired")
        if not np.isfinite(paired_margin) or paired_margin < 0:
            raise ValueError("paired_margin must be finite and nonnegative")
        self.selection_rule = selection_rule
        self.paired_margin = float(paired_margin)
        self._build_xgb_model_fn = build_xgb_model_fn
        self._build_tabpfn_model_fn = build_tabpfn_model_fn
        self._warn_missing_backend_fn = warn_missing_backend_fn
        self._last_candidates: Dict[str, BaseEstimator] = {}
        self._last_candidate_build_failures: Dict[str, str] = {}
        self._last_candidate_registry_diagnostics: List[Dict[str, Any]] = []

    def name(self) -> str:
        return "sklearn"

    def get_candidates(self) -> Optional[Dict[str, BaseEstimator]]:
        return dict(self._last_candidates)

    def get_candidate_registry_diagnostics(self) -> List[Dict[str, Any]]:
        return [dict(value) for value in self._last_candidate_registry_diagnostics]

    def _warn_missing(self, model_name: str, package_name: str, reason: Optional[str] = None) -> None:
        if self._warn_missing_backend_fn is not None:
            self._warn_missing_backend_fn(model_name, package_name, reason)

    def _tree_allowed(self, X_train: np.ndarray) -> bool:
        if not self.allow_tree_models:
            return False
        n = int(max(1, X_train.shape[0]))
        p = int(max(1, X_train.shape[1]))
        return bool(n >= 200 and (float(p) / float(n)) <= 50.0)

    def _dependency_facts(self, spec: ClassifierSpec) -> Mapping[str, bool | None]:
        facts: Dict[str, bool | None] = {}
        for dependency in spec.dependencies:
            if dependency == "lightgbm":
                facts[dependency] = LGBMClassifier is not None
            elif dependency == "catboost":
                facts[dependency] = CatBoostClassifier is not None
            elif dependency == "mitra_runtime":
                runtime = os.environ.get("TABNETICS_MITRA_PYTHON")
                facts[dependency] = bool(runtime and Path(runtime).is_file() and os.access(runtime, os.X_OK))
            elif dependency == "tabicl":
                try:
                    facts[dependency] = metadata.version("tabicl") == "2.1.1"
                except metadata.PackageNotFoundError:
                    facts[dependency] = False
            elif dependency == "tabdpt":
                try:
                    facts[dependency] = metadata.version("tabdpt") == "1.3.1"
                except metadata.PackageNotFoundError:
                    facts[dependency] = False
            elif dependency == "interpret_core":
                facts[dependency] = ExplainableBoostingClassifier is not None
            elif dependency == "pytabkit":
                facts[dependency] = _pytabkit_classifier(spec.name) is not None
            else:
                # Callback-owned imports stay unresolved until the callback runs.
                facts[dependency] = None
        return facts

    def _builder_facts(self, spec: ClassifierSpec) -> Mapping[str, bool | None]:
        callbacks = {
            "xgb": self._build_xgb_model_fn,
            "tabpfn": self._build_tabpfn_model_fn,
        }
        return {
            builder: callbacks.get(builder) is not None
            for builder in spec.required_builders
        }

    def _build_candidates(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        seed: int,
        sample_weight_requested: bool = False,
        structured_resampling_requested: bool = False,
    ) -> Dict[str, BaseEstimator]:
        gpu_available = None
        if {"tabiclv2", "tabiclv2_small_n"}.intersection(self._candidate_names):
            gpu_available = _cuda_available()
        admitted, diagnostics = _registry_candidate_admissions(
            self._candidate_names,
            runtime=ClassifierRuntimeFacts(
                n_classes=int(np.unique(y_train).size),
                gpu_available=gpu_available,
                sample_weight_requested=bool(sample_weight_requested),
                structured_resampling_requested=bool(
                    structured_resampling_requested
                ),
            ),
            config={"enable_svc_probability": bool(self.enable_svc_probability)},
            dependency_facts=self._dependency_facts,
            builder_facts=self._builder_facts,
        )
        outward_by_builder = {
            str(spec.builder_key): str(requested_name)
            for requested_name, spec, _ in admitted
        }
        direct_requested = {
            str(spec.builder_key)
            for _, spec, _ in admitted
            if spec.builder_kind is BuilderKind.DIRECT
        }
        callback_requested = {
            str(spec.builder_key)
            for _, spec, _ in admitted
            if spec.builder_kind is BuilderKind.CALLBACK
        }
        build_failures: Dict[str, str] = {}
        for diagnostic in diagnostics:
            canonical = diagnostic.get("canonical_name")
            reason = str(diagnostic.get("rejection_reason") or "")
            if canonical is None or not reason.startswith("dependency:"):
                continue
            spec = DEFAULT_CLASSIFIER_REGISTRY.get(str(canonical))
            if spec.builder_kind is BuilderKind.DIRECT:
                # Preserve legacy package checks and warning order in the
                # implementation dispatch, while admission remains fail closed.
                direct_requested.add(str(spec.builder_key))

        models: Dict[str, BaseEstimator] = {}

        if "lr" in direct_requested:
            models["lr"] = make_logistic_regression(
                random_state=seed,
                max_iter=self.lr_max_iter,
                solver="lbfgs",
                penalty="l2",
                class_weight="balanced",
            )

        def svc_candidate(kernel: str) -> BaseEstimator:
            model = SVC(
                kernel=kernel,
                C=10 if kernel == "rbf" else 1.0,
                gamma="scale",
                class_weight="balanced",
                random_state=seed,
            )
            # The linear scaler must be fit separately inside each calibration fold.
            base = make_pipeline(StandardScaler(), model) if kernel == "linear" else model
            return _calibrate_svc(base, seed=seed) if self.enable_svc_probability else base

        if "svm_rbf" in direct_requested:
            models["svm_rbf"] = svc_candidate("rbf")

        if "elastic_net_lr" in direct_requested:
            models["elastic_net_lr"] = make_logistic_regression(
                random_state=seed,
                max_iter=max(5000, self.lr_max_iter),
                solver="saga",
                penalty="elasticnet",
                l1_ratio=0.5,
                class_weight="balanced",
            )

        if "elastic_net_path_lr" in direct_requested:
            models["elastic_net_path_lr"] = ElasticNetPathClassifier(
                class_weight="balanced",
                max_iter=max(5000, self.lr_max_iter),
                random_state=seed,
                n_jobs=self.n_jobs,
            )

        if "diagonal_shrinkage" in direct_requested:
            models["diagonal_shrinkage"] = DiagonalShrinkageClassifier()

        if "rbf_kernel_ridge" in direct_requested:
            if len(X_train) <= RBFKernelRidgeClassifier.MAX_TRAIN_ROWS:
                models["rbf_kernel_ridge"] = RBFKernelRidgeClassifier()
            else:
                build_failures["rbf_kernel_ridge"] = "containment:dense_gram_row_limit"

        if "ridge" in direct_requested:
            models["ridge"] = make_pipeline(
                StandardScaler(),
                RidgeClassifier(alpha=1.0, class_weight="balanced", solver="lsqr"),
            )

        if "ktsp_classifier" in direct_requested:
            from tabnetics.classification.ktsp import KTSPClassifier

            models["ktsp_classifier"] = KTSPClassifier()

        if "golub_weighted_vote" in direct_requested:
            from tabnetics.classification.golub import GolubWeightedVoteClassifier

            models["golub_weighted_vote"] = GolubWeightedVoteClassifier()

        if "mitra_v2" in direct_requested:
            from .mitra import IsolatedMitraV2Classifier

            checkpoint = os.environ.get("TABNETICS_MITRA_CHECKPOINT")
            if checkpoint and Path(checkpoint).expanduser().is_dir():
                models["mitra_v2"] = IsolatedMitraV2Classifier(
                    checkpoint_path=checkpoint, python=os.environ["TABNETICS_MITRA_PYTHON"],
                    device=os.environ.get("TABNETICS_MITRA_DEVICE", "cuda"), random_state=seed,
                )
            else:
                build_failures["mitra_v2"] = "Mitra-v2 checkpoint directory unavailable"

        if "tabiclv2" in direct_requested:
            from .tabiclv2 import TabICLv2Classifier

            checkpoint = os.environ.get("TABNETICS_TABICLV2_CHECKPOINT")
            if checkpoint and Path(checkpoint).expanduser().is_file():
                models["tabiclv2"] = TabICLv2Classifier(checkpoint, random_state=seed)
            else:
                build_failures["tabiclv2"] = "TabICLv2 checkpoint unavailable"

        if "tabiclv2_small_n" in direct_requested:
            from .tabiclv2 import SmallSampleTabICLv2Classifier

            checkpoint = os.environ.get("TABNETICS_TABICLV2_CHECKPOINT")
            if checkpoint and Path(checkpoint).expanduser().is_file():
                models["tabiclv2_small_n"] = SmallSampleTabICLv2Classifier(
                    checkpoint, random_state=seed,
                )
            else:
                build_failures["tabiclv2_small_n"] = "TabICLv2 checkpoint unavailable"

        if "tabdpt" in direct_requested:
            from tabnetics.classification.tabdpt import TabDPTClassifier

            checkpoint = os.environ.get("TABNETICS_TABDPT_CHECKPOINT")
            if not checkpoint or not Path(checkpoint).expanduser().is_file():
                build_failures["tabdpt"] = "tabdpt checkpoint not configured or unavailable"
            else:
                models["tabdpt"] = TabDPTClassifier(
                    checkpoint_path=checkpoint, random_state=seed,
                )

        if "ebm" in direct_requested:
            if ExplainableBoostingClassifier is None:
                build_failures["ebm"] = "interpret-core not installed"
                self._warn_missing("ebm", "interpret-core", "Install tabnetics[ebm]")
            else:
                # A generalized additive model, not an unconstrained tree ensemble.
                # Keep upstream bagging/early stopping; registry rejects structured
                # resampling rather than silently supplying an IID inner holdout.
                models["ebm"] = ExplainableBoostingClassifier(
                    random_state=seed,
                    n_jobs=self.n_jobs,
                )

        tree_allowed = self._tree_allowed(np.asarray(X_train, dtype=float))

        if "hist_gradient_boosting" in direct_requested and tree_allowed:
            models["hist_gradient_boosting"] = HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                class_weight="balanced",
                # Respect caller-supplied resampling; no hidden IID holdout.
                early_stopping=False,
                random_state=seed,
            )

        if "rf" in direct_requested and tree_allowed:
            models["rf"] = RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=self.n_jobs,
            )

        if "extra_tree" in direct_requested and tree_allowed:
            models["extra_tree"] = ExtraTreesClassifier(
                n_estimators=250,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=seed,
                n_jobs=self.n_jobs,
            )

        if "lgbm" in direct_requested and tree_allowed:
            if LGBMClassifier is None:
                self._warn_missing("lgbm", "lightgbm")
            else:
                models["lgbm"] = LGBMClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    num_leaves=31,
                    random_state=seed,
                    n_jobs=self.n_jobs,
                )

        if "catboost" in direct_requested and tree_allowed:
            if CatBoostClassifier is None:
                self._warn_missing("catboost", "catboost")
            else:
                models["catboost"] = CatBoostClassifier(
                    depth=6,
                    learning_rate=0.05,
                    n_estimators=250,
                    loss_function="MultiClass" if int(np.unique(y_train).size) > 2 else "Logloss",
                    verbose=False,
                    random_seed=seed,
                    allow_writing_files=False,
                )

        if "knn" in direct_requested:
            n_neighbors = int(max(3, min(11, X_train.shape[0] // 5)))
            if n_neighbors % 2 == 0:
                n_neighbors += 1
            max_valid = int(max(1, X_train.shape[0] - 1))
            n_neighbors = int(max(1, min(n_neighbors, max_valid)))
            models["knn"] = make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance"),
            )

        if "svm_linear" in direct_requested:
            models["svm_linear"] = svc_candidate("linear")

        if "rp_ensemble" in direct_requested:
            models["rp_ensemble"] = RandomProjectionEnsembleClassifier(
                n_estimators=9,
                n_components=None,
                max_components=64,
                random_state=seed,
                lr_max_iter=max(3000, self.lr_max_iter),
            )

        # The registry owns the shared builder; preserve the first outward spelling.
        if "dlda" in direct_requested:
            lda = make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
            )
            models[outward_by_builder["dlda"]] = lda

        if "nb" in direct_requested:
            models["nb"] = make_pipeline(StandardScaler(), GaussianNB())

        if "vote_ensemble" in direct_requested:
            vote_estimators = [
                (
                    "lr",
                    make_logistic_regression(
                        random_state=seed,
                        max_iter=self.lr_max_iter,
                        solver="lbfgs",
                        penalty="l2",
                        class_weight="balanced",
                    ),
                ),
                ("svm_linear", svc_candidate("linear")),
                ("nb", make_pipeline(StandardScaler(), GaussianNB())),
            ]
            models["vote_ensemble"] = VotingClassifier(
                estimators=vote_estimators,
                voting="soft" if bool(self.enable_svc_probability) else "hard",
                n_jobs=self.n_jobs,
            )

        if "xgb" in callback_requested and tree_allowed and self._build_xgb_model_fn is not None:
            xgb_model, failure_reason = _normalize_optional_model_build_result(
                self._build_xgb_model_fn(y_train, seed)
            )
            if xgb_model is None:
                build_failures["xgb"] = str(failure_reason or "unavailable")
                self._warn_missing("xgb", "xgboost", failure_reason)
            else:
                models["xgb"] = xgb_model

        if "tabpfn" in callback_requested and self._build_tabpfn_model_fn is not None:
            tabpfn_model, failure_reason = _normalize_optional_model_build_result(
                self._build_tabpfn_model_fn(seed)
            )
            if tabpfn_model is None:
                build_failures["tabpfn"] = str(failure_reason or "unavailable")
                self._warn_missing("tabpfn", "tabpfn", failure_reason)
            else:
                models["tabpfn"] = tabpfn_model


        if "dbda" in direct_requested:
            models["dbda"] = make_pipeline(
                StandardScaler(),
                DistanceBasedDiscriminantAnalysis(),
            )
        if "gqda" in direct_requested:
            models["gqda"] = make_pipeline(
                StandardScaler(),
                GeometricalQuadraticDiscriminantAnalysis(),
            )
        if "bc_svm_linear" in direct_requested:
            models["bc_svm_linear"] = make_pipeline(
                StandardScaler(),
                BiasCorrectedLinearSVM(C=1.0, random_state=seed),
            )
        if "sglnn" in direct_requested:
            models["sglnn"] = make_pipeline(
                StandardScaler(),
                SparseGroupLassoNNClassifier(random_state=seed),
            )
        if "nsc" in direct_requested:
            models["nsc"] = make_pipeline(
                StandardScaler(),
                NearestCentroid(shrink_threshold=0.2),
            )
        if "pls_da_classifier" in direct_requested:
            models["pls_da_classifier"] = make_pipeline(
                StandardScaler(),
                PLSDAClassifier(n_components=4, scale=True),
            )
        if "rff_lr" in direct_requested:
            models["rff_lr"] = RandomFourierFeaturesClassifier(
                random_state=seed,
                lr_max_iter=max(3000, self.lr_max_iter),
            )
        if "near_subspace" in direct_requested:
            models["near_subspace"] = NearestSubspaceClassifier()
        if "spatial_median_da" in direct_requested:
            models["spatial_median_da"] = SpatialMedianDiscriminantAnalysis()
        if "copula_da" in direct_requested:
            models["copula_da"] = CopulaDiscriminantAnalysis()
        if "cpda" in direct_requested:
            models["cpda"] = CPDAClassifier(random_state=seed)
        if "cada_tent1" in direct_requested:
            models["cada_tent1"] = AblatableCADAClassifier(
                basis="tent",
                n_steps=1,
            )
        if "cada_tent2" in direct_requested:
            models["cada_tent2"] = AblatableCADAClassifier(
                basis="tent",
                n_steps=2,
            )
        if "cada_hinge2" in direct_requested:
            models["cada_hinge2"] = AblatableCADAClassifier(
                basis="hinge",
                control_knots=(1.0 / 3.0, 2.0 / 3.0),
            )
        if "tabm" in direct_requested:
            models["tabm"] = TabMClassifier(random_state=seed)
        if "realmlp" in direct_requested:
            models["realmlp"] = RealMLPClassifier(random_state=seed)
        if "tabm_official" in direct_requested:
            classifier = _pytabkit_classifier("tabm_official")
            if classifier is not None:
                models["tabm_official"] = classifier(
                    random_state=seed, device="cpu", verbosity=0,
                )
            else:
                build_failures["tabm_official"] = "pytabkit not installed"
                self._warn_missing("tabm_official", "pytabkit", "pytabkit not installed")
        if "realmlp_td" in direct_requested:
            classifier = _pytabkit_classifier("realmlp_td")
            if classifier is not None:
                models["realmlp_td"] = classifier(
                    random_state=seed, device="cpu", verbosity=0,
                    n_cv=1, n_refit=0,
                )
            else:
                build_failures["realmlp_td"] = "pytabkit not installed"
                self._warn_missing("realmlp_td", "pytabkit", "pytabkit not installed")
        if "hdrda" in direct_requested:
            models["hdrda"] = HDRDAClassifier()
        if "dwd_classifier" in direct_requested:
            models["dwd_classifier"] = DWDClassifier(random_state=seed)
        if "spls_da_classifier" in direct_requested:
            models["spls_da_classifier"] = SparsePLSDAClassifier()
        if "ecoc_hdrda" in direct_requested:
            models["ecoc_hdrda"] = ECOCClassifier(
                base_estimator=HDRDAClassifier(),
                random_state=seed,
            )
        if "ecoc_dwd" in direct_requested:
            models["ecoc_dwd"] = ECOCClassifier(
                base_estimator=DWDClassifier(random_state=seed),
                random_state=seed,
            )
        if "ecoc_svm_linear" in direct_requested:
            models["ecoc_svm_linear"] = ECOCClassifier(
                base_estimator=BiasCorrectedLinearSVM(random_state=seed),
                random_state=seed,
            )
        if "gpc" in direct_requested and int(X_train.shape[0]) <= 200:
            models["gpc"] = make_pipeline(
                StandardScaler(),
                GaussianProcessClassifier(random_state=seed),
            )

        for diagnostic in diagnostics:
            canonical = diagnostic.get("canonical_name")
            reason = str(diagnostic.get("rejection_reason") or "")
            if canonical is None or not reason.startswith("dependency:"):
                continue
            spec = DEFAULT_CLASSIFIER_REGISTRY.get(str(canonical))
            if spec.tree_model and not tree_allowed:
                diagnostic["build_outcome"] = "not_attempted"
                diagnostic["build_reason"] = (
                    "tree_gate:dataset_or_config_disallowed"
                )
            else:
                diagnostic["build_outcome"] = "failed"
                diagnostic["build_reason"] = str(
                    build_failures.get(str(canonical), reason)
                )

        for requested_name, spec, _ in admitted:
            outward_name = outward_by_builder[str(spec.builder_key)]
            failure_reason = build_failures.get(outward_name) or build_failures.get(
                str(spec.name)
            )
            if outward_name in models:
                _set_registry_build_outcome(
                    diagnostics,
                    canonical_name=str(spec.name),
                    outcome="constructed",
                )
            elif failure_reason:
                _set_registry_build_outcome(
                    diagnostics,
                    canonical_name=str(spec.name),
                    outcome="failed",
                    reason=str(failure_reason),
                )
            elif spec.tree_model and not tree_allowed:
                _set_registry_build_outcome(
                    diagnostics,
                    canonical_name=str(spec.name),
                    outcome="not_attempted",
                    reason="tree_gate:dataset_or_config_disallowed",
                )
            elif spec.name == "gpc" and int(X_train.shape[0]) > 200:
                _set_registry_build_outcome(
                    diagnostics,
                    canonical_name=str(spec.name),
                    outcome="not_attempted",
                    reason="containment:gpc_n_samples_gt_200",
                )
            else:
                _set_registry_build_outcome(
                    diagnostics,
                    canonical_name=str(spec.name),
                    outcome="failed",
                    reason="builder:returned_no_model",
                )

        self._last_candidate_build_failures = dict(build_failures)
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in diagnostics
        ]
        return models

    def fit_and_select(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int = 5,
        scoring: str = "balanced_accuracy",
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
        sample_weight: Optional[Sequence[float]] = None,
        training_balance: Any = None,
        balance_context: Any = None,
        fold_factory: Callable[[np.ndarray, np.ndarray], NumericClassifierFold] | None = None,
        eligible_limit: int | None = None,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        if scoring not in STAGE2_SCORERS:
            raise ValueError(f"Unsupported sklearn Stage-2 scorer {scoring!r}. Choose from {STAGE2_SCORERS}.")
        if self.use_hybrid_score and scoring != "balanced_accuracy":
            raise ValueError("Hybrid BA/macro-F1 scoring requires scoring='balanced_accuracy'.")
        score_name = "balanced_accuracy_macro_f1" if self.use_hybrid_score else scoring
        strict = self.selection_rule == "paired" or eligible_limit is not None
        if strict and sample_weight is not None and (
            np.ma.isMaskedArray(sample_weight) or np.ndim(sample_weight) != 1
        ):
            raise SampleWeightRoutingError("sample_weight_expected_unmasked_vector")
        x_arr = np.asarray(X_train)
        y_arr = np.asarray(y_train).ravel()
        sample_weight_arr = _coerce_backend_sample_weight(
            sample_weight,
            n_rows=int(y_arr.size),
        )
        balance_enabled = bool(
            training_balance is not None
            and str(getattr(training_balance, "method", "none") or "none") != "none"
        )
        models = self._build_candidates(
            X_train=x_arr,
            y_train=y_arr,
            seed=int(seed),
            sample_weight_requested=sample_weight_arr is not None,
            structured_resampling_requested=cv_plan is not None,
        )
        self._last_candidates = dict(models)
        build_failures = dict(self._last_candidate_build_failures)
        registry_diagnostics = [
            dict(value) for value in self._last_candidate_registry_diagnostics
        ]

        candidate_names_raw = [name for name in self._candidate_names if name in models]
        candidate_names, alias_dropped = _unique_with_alias_handling(candidate_names_raw)
        constructed_candidates = tuple(candidate_names)
        if strict and scoring != "balanced_accuracy":
            # A score-derived simplex is not sufficient for a probability objective.
            for name in tuple(candidate_names):
                capabilities = resolve_classifier_capabilities(
                    name, config={"enable_svc_probability": self.enable_svc_probability}
                )
                if not capabilities.genuine_probability_eligible:
                    candidate_names.remove(name)
                    _set_registry_evaluation_outcome(
                        registry_diagnostics, candidate_name=name, outcome="rejected",
                        reason="scoring:genuine_probability_required",
                    )
        if strict and not candidate_names:
            self._last_candidate_registry_diagnostics = registry_diagnostics
            raise ClassifierCandidateAdmissionError(self.name(), registry_diagnostics)
        svc_probability_candidates = tuple(
            name for name in constructed_candidates
            if self.enable_svc_probability and name in {"svm_rbf", "svm_linear", "vote_ensemble"}
        )
        if not candidate_names:
            candidate_names = ["lr"] if "lr" in models else list(models)[:1]
        fallback_pool = candidate_names if strict else models
        fallback_name = "lr" if "lr" in fallback_pool else (candidate_names[0] if candidate_names else "")
        if not fallback_name:
            raise ClassifierCandidateAdmissionError(self.name(), registry_diagnostics)

        counts = np.asarray(class_counts, dtype=int).ravel()
        if balance_enabled and (counts.size == 0 or np.min(counts) < 2):
            from tabnetics.pipeline.balancing import TrainingBalanceContractError

            raise TrainingBalanceContractError(
                "Enabled training balancing cannot bypass classifier CV for undersized classes.",
                code="training_balance_cv_class_too_small",
                diagnostics={
                    "minimum_class_count": (
                        0 if counts.size == 0 else int(np.min(counts))
                    )
                },
            )
        if counts.size == 0 or np.min(counts) < 2:
            if strict:
                raise ValueError("Complete classifier CV requires at least two rows per class")
            if fold_factory is not None:
                raise ValueError("Fold-local classifier selection requires at least two rows per class.")
            if fallback_name in svc_probability_candidates:
                fallback_name = next(
                    (name for name in candidate_names if name not in svc_probability_candidates), ""
                )
                if not fallback_name:
                    raise ValueError("SVC probability calibration requires at least two rows per class")
            if fallback_name in {"mitra_v2", "tabiclv2", "tabiclv2_small_n"}:
                raise ValueError("Frozen classifier selection requires at least two rows per class.")
            if scoring != "balanced_accuracy":
                raise ValueError(f"Cannot evaluate {scoring}: classifier CV requires at least two rows per class.")
            requested, canonical = _selection_from_diagnostics(
                registry_diagnostics, requested_name=fallback_name
            )
            meta = {
                "model_cv_runtime_containment_reason": "insufficient_class_counts",
                "model_cv_constructed_candidates": tuple(constructed_candidates),
                "model_cv_candidate_build_failures": dict(build_failures),
                "model_cv_candidate_registry_diagnostics": registry_diagnostics,
                "model_cv_failed_candidates": tuple(),
                "model_cv_candidate_failure_reasons": {},
                "model_cv_evaluated_candidates": tuple(),
                "model_cv_scoring": score_name,
                "model_cv_representation_scope": "conditional",
                "model_cv_candidate_scores": {},
                "model_cv_candidate_raw_scores": {},
                "model_cv_alias_dropped": tuple(alias_dropped),
                "classification_backend_used": self.name(),
                "model_cv_sample_weight_requested": bool(
                    sample_weight_arr is not None
                ),
                "model_cv_sample_weight_cv_routed": False,
            }
            meta.update(
                _selection_identity_metadata(
                    backend=self.name(),
                    requested_name=requested,
                    outward_name=fallback_name,
                    effective_model_name=fallback_name,
                    canonical_name=canonical,
                    fallback_reason="insufficient_class_counts",
                    members=(
                        _ensemble_member_identity_records(
                            ("lr", "svm_linear", "nb"),
                            tuned_names={
                                "lr": "lr",
                                "svm_linear": "svm_linear",
                                "nb": "nb",
                            },
                            enable_svc_probability=bool(
                                self.enable_svc_probability
                            ),
                        )
                        if canonical == "vote_ensemble"
                        else ()
                    ),
                )
            )
            return models[fallback_name], fallback_name, float("nan"), float("nan"), 0, meta

        if cv_plan is None:
            n_splits = int(max(2, min(int(cv_splits), int(np.min(counts)))))
            cv: Any = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=int(seed),
            )
        else:
            if strict:
                cv_plan = list(cv_plan)
                seen_splits = set()
                for train, valid in cv_plan:
                    for part in (train, valid):
                        idx = np.asarray(part)
                        if np.ma.isMaskedArray(part) or idx.ndim != 1 or idx.dtype.kind not in "iu" or len(idx) != np.unique(idx).size:
                            raise ValueError("Invalid or duplicate classifier fold index")
                    if np.intersect1d(train, valid).size:
                        raise ValueError("Classifier training and validation rows overlap")
                    identity = (frozenset(train), frozenset(valid))
                    if identity in seen_splits:
                        raise ValueError("Repeated classifier fold assignment")
                    seen_splits.add(identity)
            cv = [
                (
                    np.asarray(train, dtype=int),
                    np.asarray(test, dtype=int),
                )
                for train, test in cv_plan
            ]
            n_splits = len(cv)
            if n_splits < 2:
                raise RuntimeError(
                    "resolved classifier CV plan must contain at least two folds"
                )

        explicit_cv_pairs: Optional[list[tuple[np.ndarray, np.ndarray]]] = None
        frozen_names = set(candidate_names).intersection({"mitra_v2", "tabiclv2", "tabiclv2_small_n"})
        explicit_scoring = (
            strict or bool(frozen_names) or fold_factory is not None or sample_weight_arr is not None or balance_enabled
            or scoring != "balanced_accuracy"
        )
        classes = np.unique(y_arr)
        if explicit_scoring:
            if hasattr(cv, "split") and callable(cv.split):
                explicit_cv_pairs = [
                    (
                        np.asarray(train, dtype=int),
                        np.asarray(test, dtype=int),
                    )
                    for train, test in cv.split(x_arr, y_arr)
                ]
            else:
                explicit_cv_pairs = [
                    (
                        np.asarray(train, dtype=int),
                        np.asarray(test, dtype=int),
                    )
                    for train, test in cv
                ]
            if len(explicit_cv_pairs) < 2:
                raise SampleWeightRoutingError(
                    "explicit_classifier_cv_requires_at_least_two_folds"
                )
            for fold_index, (train_idx, test_idx) in enumerate(explicit_cv_pairs):
                if train_idx.size == 0 or test_idx.size == 0:
                    raise SampleWeightRoutingError(
                        f"sample_weight_cv_empty_partition:fold={fold_index}"
                    )
                if (
                    np.any(train_idx < 0)
                    or np.any(test_idx < 0)
                    or np.any(train_idx >= y_arr.size)
                    or np.any(test_idx >= y_arr.size)
                ):
                    raise SampleWeightRoutingError(
                        f"sample_weight_cv_index_out_of_bounds:fold={fold_index}"
                    )
                if sample_weight_arr is not None:
                    train_mass = _sample_weight_mass(sample_weight_arr[train_idx])
                    if not math.isfinite(train_mass):
                        raise SampleWeightRoutingError(
                            f"sample_weight_nonfinite_train_mass:fold={fold_index}"
                        )
                    if not train_mass > 0.0:
                        raise SampleWeightRoutingError(
                            f"sample_weight_zero_train_mass:fold={fold_index}"
                        )
                    test_mass = _sample_weight_mass(sample_weight_arr[test_idx])
                    if not math.isfinite(test_mass):
                        raise SampleWeightRoutingError(
                            f"sample_weight_nonfinite_test_mass:fold={fold_index}"
                        )
                    if not test_mass > 0.0:
                        raise SampleWeightRoutingError(
                            f"sample_weight_zero_test_mass:fold={fold_index}"
                        )
                    if strict:
                        for label, rows in (("train", train_idx), ("validation", test_idx)):
                            positive = rows[sample_weight_arr[rows] > 0]
                            if np.unique(y_arr[positive]).size != np.unique(y_arr[rows]).size:
                                raise SampleWeightRoutingError(
                                    f"sample_weight_zero_{label}_class_mass:fold={fold_index}"
                                )
                if strict and np.unique(y_arr[train_idx]).size != classes.size:
                    raise ValueError(f"Classifier training fold {fold_index} is missing a class")

        fold_views = []
        if fold_factory is not None:
            assert explicit_cv_pairs is not None
            # Fit once per split, before the parallel candidate loop.
            fold_views = [fold_factory(train, valid) for train, valid in explicit_cv_pairs]

        balanced_cv_folds: Optional[list[tuple[Any, np.ndarray, np.ndarray]]] = None
        balance_cv_provenance: list[dict[str, Any]] = []
        if balance_enabled:
            assert explicit_cv_pairs is not None
            # Lazy import avoids making classification own the pipeline contract.
            from tabnetics.pipeline.balancing import apply_training_balance

            balanced_cv_folds = []
            for fold_index, (train_idx, test_idx) in enumerate(explicit_cv_pairs):
                fold_context = (
                    None
                    if balance_context is None
                    else balance_context.take(
                        train_idx,
                        parent_split_fingerprint=balance_context.fingerprint,
                    )
                )
                balanced = apply_training_balance(
                    fold_views[fold_index].train if fold_views else x_arr[train_idx],
                    y_arr[train_idx],
                    config=training_balance,
                    pipeline_seed=int(seed),
                    context=fold_context,
                    sample_weight=(
                        None
                        if sample_weight_arr is None
                        else sample_weight_arr[train_idx]
                    ),
                )
                balanced_cv_folds.append((balanced, train_idx, test_idx))
                fold_record = balanced.provenance.to_dict()
                fold_record["fold_index"] = int(fold_index)
                fold_record["validation_rows"] = int(test_idx.size)
                balance_cv_provenance.append(fold_record)

        frozen_eligibility = {}
        if frozen_names:
            from .subspace_tfm import eligibility

            for name in sorted(frozen_names):
                records = []
                for i, (train, _) in enumerate(explicit_cv_pairs):
                    if balanced_cv_folds is None:
                        labels = y_arr[train]
                        width = fold_views[i].train.shape[1] if fold_views else x_arr.shape[1]
                    else:
                        balanced = balanced_cv_folds[i][0]
                        labels, width = balanced.y, balanced.X.shape[1]
                    n_classes_fit = len(np.unique(labels))
                    reason = eligibility(name, len(labels), n_classes_fit, width)
                    if n_classes_fit != len(classes):
                        reason = "inner_train_missing_class"
                    records.append(dict(fold=i, rows=len(labels), classes=n_classes_fit, width=width, reason=reason))
                records.append(dict(fold="final", rows=len(y_arr), classes=len(classes), width=x_arr.shape[1],
                                    reason=eligibility(name, len(y_arr), len(classes), x_arr.shape[1])))
                frozen_eligibility[name] = records

        allocation_meta = {}
        if eligible_limit is not None:
            admissible = []
            fold_labels = (
                [fold[0].y for fold in balanced_cv_folds] if balanced_cv_folds is not None
                else [y_arr[tr] for tr, _ in explicit_cv_pairs]
            )
            for name in candidate_names:
                reason = next(
                    (row["reason"] for row in frozen_eligibility.get(name, ()) if row["reason"]),
                    None,
                )
                if name in svc_probability_candidates and any(
                    np.bincount(np.searchsorted(classes, labels), minlength=len(classes)).min() < 2
                    for labels in fold_labels
                ):
                    reason = "calibration:too_few_rows_in_fold"
                if name == "knn" and min(map(len, fold_labels)) < models[name][-1].n_neighbors:
                    reason = "knn:too_few_rows_in_fold"
                if reason:
                    _set_registry_evaluation_outcome(
                        registry_diagnostics, candidate_name=name, outcome="rejected", reason=reason,
                    )
                else:
                    admissible.append(name)
            candidate_names = allocate_candidates(admissible, eligible_limit)
            if not candidate_names:
                self._last_candidate_registry_diagnostics = registry_diagnostics
                raise ClassifierCandidateAdmissionError(self.name(), registry_diagnostics)
            omitted = tuple(name for name in admissible if name not in candidate_names)
            for name in omitted:
                _set_registry_evaluation_outcome(
                    registry_diagnostics, candidate_name=name, outcome="not_attempted",
                    reason="budget:eligible_cap",
                )
            fallback_name = "lr" if "lr" in candidate_names else candidate_names[0]
            svc_probability_candidates = tuple(n for n in svc_probability_candidates if n in candidate_names)
            allocation_meta = {
                "model_cv_allocation": "eligible",
                "model_cv_eligible_candidates": tuple(admissible),
                "model_cv_effective_candidates": tuple(candidate_names),
                "model_cv_budget_excluded": omitted,
                "model_cv_runtime_containment_applied": bool(omitted),
                "model_cv_runtime_containment_reason": "eligible_cap" if omitted else "not_needed",
            }
        best_name = candidate_names[0]
        best_score = -np.inf
        best_std = float("nan")
        best_n = 0
        score_map: Dict[str, float] = {}
        raw_score_map: Dict[str, float] = {}
        gap_map: Dict[str, float] = {}
        gap_rejected: List[str] = []
        failed_reasons: Dict[str, str] = {}
        evaluated = []
        wall_seconds_map: Dict[str, float] = {}
        sample_weight_cv_routes: Dict[str, str] = {}

        # Whether train/test gap gating is active.
        _gap_active = bool(self.max_train_test_gap > 0)
        _penalty_active = bool(self.tree_complexity_penalty_enabled and self.tree_complexity_penalty_strength > 0)
        _need_train_score = bool(_gap_active or _penalty_active)

        def hybrid_score(ba, macro_f1):
            denom = max(1e-12, self.hybrid_balanced_weight + self.hybrid_macro_f1_weight)
            return (self.hybrid_balanced_weight * ba + self.hybrid_macro_f1_weight * macro_f1) / denom

        def _eval_one_candidate(name: str) -> Dict[str, Any]:
            """Evaluate a single candidate model and return structured telemetry."""
            model = models[name]
            started = time.perf_counter()
            try:
                ineligible = next((row for row in frozen_eligibility.get(name, []) if row["reason"]), None)
                if ineligible:
                    raise ValueError(f"frozen_classifier_ineligible:{ineligible}")
                routes: set[str] = set()
                if explicit_scoring:
                    assert explicit_cv_pairs is not None
                    validation_ba: list[float] = []
                    train_ba: list[float] = []
                    fold_scores: list[float] = []
                    for fold_index, (train_idx, test_idx) in enumerate(explicit_cv_pairs):
                        fold_model = clone(model)
                        view = fold_views[fold_index] if fold_views else None
                        validation_X = x_arr[test_idx] if view is None else view.validation
                        if balanced_cv_folds is None:
                            fold_X = x_arr[train_idx] if view is None else view.train
                            fold_y = y_arr[train_idx]
                            fold_weight = (
                                None
                                if sample_weight_arr is None
                                else sample_weight_arr[train_idx]
                            )
                        else:
                            balanced = balanced_cv_folds[fold_index][0]
                            fold_X = balanced.X
                            fold_y = balanced.y
                            fold_weight = balanced.sample_weight
                        if fold_weight is None:
                            fold_model.fit(fold_X, fold_y)
                            route = "unweighted"
                        else:
                            route = fit_estimator_with_sample_weight(
                                fold_model,
                                fold_X,
                                fold_y,
                                fold_weight,
                            )
                        routes.add(str(route))
                        test_pred = np.asarray(fold_model.predict(validation_X)).ravel()
                        test_weight = None if sample_weight_arr is None else sample_weight_arr[test_idx]
                        test_y = y_arr[test_idx]
                        ba = balanced_accuracy_score(test_y, test_pred, sample_weight=test_weight)
                        validation_ba.append(ba)
                        if _need_train_score:
                            train_ba.append(balanced_accuracy_score(
                                fold_y, fold_model.predict(fold_X), sample_weight=fold_weight,
                            ))
                        if scoring != "balanced_accuracy":
                            value = _stage2_probability_score(
                                scoring, fold_model, name, validation_X, test_y, classes, test_weight,
                            )
                        elif self.use_hybrid_score:
                            macro_f1 = f1_score(test_y, test_pred, average="macro", zero_division=0,
                                                sample_weight=test_weight)
                            value = hybrid_score(ba, macro_f1)
                        else:
                            value = ba
                        fold_scores.append(value)
                    scores = np.asarray(fold_scores)
                    test_scores = np.asarray(validation_ba)
                    train_scores = np.asarray(train_ba)
                else:
                    # Fit once per fold, including when both BA and macro-F1 are requested.
                    metrics = {"ba": "balanced_accuracy", "f1": "f1_macro"} if self.use_hybrid_score else scoring
                    cv_result = cross_validate(
                        model, X_train, y_train, cv=cv, scoring=metrics, n_jobs=1,
                        return_train_score=_need_train_score,
                        # Do not let a failed calibration disappear from a partial fold average.
                        error_score="raise" if name in svc_probability_candidates else np.nan,
                    )
                    ba_key = "ba" if self.use_hybrid_score else "score"
                    test_scores = np.asarray(cv_result[f"test_{ba_key}"], dtype=float)
                    train_scores = np.asarray(cv_result.get(f"train_{ba_key}", []), dtype=float)
                    scores = (hybrid_score(test_scores, np.asarray(cv_result["test_f1"]))
                              if self.use_hybrid_score else test_scores)

                finite = np.isfinite(scores) & np.isfinite(test_scores)
                if strict and (len(scores) != n_splits or not finite.all() or (
                    _need_train_score and not np.isfinite(train_scores).all()
                )):
                    raise ValueError("incomplete_classifier_fold_scores")
                if not finite.any():
                    raise ValueError("no_finite_test_score")
                raw_score = float(np.mean(scores[finite]))
                score = raw_score
                result = {"name": name, "raw_score": raw_score}
                gap = 0.0
                if _need_train_score:
                    paired = finite & np.isfinite(train_scores)
                    if not paired.any():
                        raise ValueError("no_finite_train_test_gap")
                    gap = float(np.mean(train_scores[paired] - test_scores[paired]))
                    result["gap"] = gap
                    if _penalty_active and name in _TREE_MODEL_NAMES and gap > 0:
                        score -= self.tree_complexity_penalty_strength * gap
                if routes:
                    result["sample_weight_route"] = "+".join(sorted(routes))
                if strict:
                    # Preserve the existing mean-level complexity adjustment.
                    result["fold_scores"] = (scores - (raw_score - score)).tolist()
                result.update(
                    status="gap_rejected" if _gap_active and gap > self.max_train_test_gap else "ok",
                    score=score,
                    std=float(np.std(scores[finite], ddof=1)) if finite.sum() > 1 else 0.0,
                    n=int(finite.sum()),
                    wall_seconds=time.perf_counter() - started,
                )
                return result
            except Exception as exc:
                return {
                    "name": str(name),
                    "status": "failed",
                    "reason": _format_exception_summary(exc),
                    "wall_seconds": float(max(0.0, time.perf_counter() - started)),
                }

        # executor.map returns in configured order, so exact ties have the
        # same winner and provenance with serial and parallel evaluation.
        if self.n_jobs > 1 and len(candidate_names) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                results = list(pool.map(_eval_one_candidate, candidate_names))
        else:
            results = [_eval_one_candidate(name) for name in candidate_names]

        for result in results:
            name = result["name"]
            wall_seconds_map[name] = result["wall_seconds"]
            if "raw_score" in result:
                raw_score_map[name] = result["raw_score"]
            if "gap" in result:
                gap_map[name] = result["gap"]
            if "sample_weight_route" in result:
                sample_weight_cv_routes[name] = result["sample_weight_route"]
            if result["status"] == "gap_rejected":
                gap_rejected.append(name)
            elif result["status"] == "failed":
                failed_reasons[name] = result["reason"]
            else:
                score = result["score"]
                score_map[name] = score
                evaluated.append(name)
                if score > best_score:
                    best_name = name
                    best_score = score
                    best_std = result["std"]
                    best_n = result["n"]

        policy_meta = {}
        if strict:
            fold_scores = {
                r["name"]: r["fold_scores"] for r in results if r["status"] == "ok"
            }
            policy_meta = {
                "model_cv_selection_rule": self.selection_rule,
                "model_cv_fold_scores": fold_scores,
                "model_cv_rejected_fold_scores": {
                    r["name"]: r["fold_scores"] for r in results if r["status"] == "gap_rejected"
                },
                "model_cv_candidate_wall_seconds": dict(wall_seconds_map),
            }
            if self.selection_rule == "paired" and fold_scores:
                costs = {n: DEFAULT_CLASSIFIER_REGISTRY.get(n).relative_cost for n in fold_scores}
                best_name, report = paired_fold_choice(fold_scores, costs=costs, margin=self.paired_margin)
                best_score = score_map[best_name]
                best_std = report["candidates"][best_name]["sd"]
                best_n = n_splits
                policy_meta["model_cv_paired_choice"] = report
        for candidate_name in candidate_names:
            if candidate_name in evaluated:
                _set_registry_evaluation_outcome(
                    registry_diagnostics,
                    candidate_name=str(candidate_name),
                    outcome="evaluated",
                )
            elif candidate_name in gap_rejected:
                _set_registry_evaluation_outcome(
                    registry_diagnostics,
                    candidate_name=str(candidate_name),
                    outcome="rejected",
                    reason="train_test_gap",
                )
            elif candidate_name in failed_reasons:
                _set_registry_evaluation_outcome(
                    registry_diagnostics,
                    candidate_name=str(candidate_name),
                    outcome="failed",
                    reason=str(failed_reasons[candidate_name]),
                )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in registry_diagnostics
        ]

        meta = {
            **allocation_meta,
            **policy_meta,
            "model_cv_constructed_candidates": tuple(constructed_candidates),
            "model_cv_candidate_build_failures": dict(build_failures),
            "model_cv_candidate_registry_diagnostics": registry_diagnostics,
            "model_cv_failed_candidates": tuple(sorted(failed_reasons)),
            "model_cv_candidate_failure_reasons": dict(failed_reasons),
            "model_cv_evaluated_candidates": tuple(evaluated),
            "model_cv_scoring": score_name,
            "model_cv_representation_scope": "fold_local" if fold_factory is not None else "conditional",
            "model_cv_candidate_raw_scores": dict(raw_score_map),
            "model_cv_candidate_scores": dict(score_map),
            "model_cv_alias_dropped": tuple(alias_dropped),
            "model_cv_train_test_gaps": dict(gap_map),
            "model_cv_gap_rejected": tuple(gap_rejected),
            "classification_backend_used": self.name(),
            "model_cv_resampling_source": (
                "resolved_plan" if cv_plan is not None else "legacy_stratified_kfold"
            ),
            "model_cv_sample_weight_requested": bool(
                sample_weight_arr is not None
            ),
            "model_cv_sample_weight_cv_routed": bool(
                sample_weight_arr is not None and sample_weight_cv_routes
            ),
            "model_cv_sample_weight_routes": dict(sample_weight_cv_routes),
        }
        if frozen_eligibility:
            meta["model_cv_frozen_eligibility"] = frozen_eligibility
            if not np.isfinite(best_score) and fallback_name in frozen_names and fallback_name not in raw_score_map:
                fallback_name = next(iter(raw_score_map), "")
                if not fallback_name:
                    raise ValueError(f"No eligible frozen classifier or scored fallback: {failed_reasons}")
        if fold_views:
            meta["model_cv_fold_representations"] = [view.metadata for view in fold_views]
        if balance_enabled:
            meta.update(
                {
                    "training_balance_enabled": True,
                    "training_balance_cv_provenance": balance_cv_provenance,
                }
            )
        if bool(self.enable_svc_probability):
            meta.update(
                {
                    "model_cv_svc_probability_enabled": True,
                    "model_cv_svc_probability_candidates": svc_probability_candidates,
                    "model_cv_candidate_wall_seconds": dict(wall_seconds_map),
                    "model_cv_svc_probability_runtime_note": (
                        "CalibratedClassifierCV fits a sigmoid on out-of-fold SVC margins "
                        "using up to five stratified folds per fit and one full training refit."
                    ),
                }
            )
        if not np.isfinite(best_score) and (strict or scoring != "balanced_accuracy" or svc_probability_candidates):
            # A gap-only fallback must still have produced the requested response.
            if not raw_score_map:
                raise ValueError(f"No candidate could be scored with {scoring}: {failed_reasons}")
            if fallback_name not in raw_score_map:
                fallback_name = next(iter(raw_score_map))
        selected_name = best_name if np.isfinite(best_score) else fallback_name
        requested, canonical = _selection_from_diagnostics(
            registry_diagnostics, requested_name=selected_name
        )
        meta.update(
            _selection_identity_metadata(
                backend=self.name(),
                requested_name=requested,
                outward_name=selected_name,
                effective_model_name=selected_name,
                canonical_name=canonical,
                fallback_reason=(None if np.isfinite(best_score) else "no_finite_cv_score"),
                members=(
                    _ensemble_member_identity_records(
                        ("lr", "svm_linear", "nb"),
                        tuned_names={
                            "lr": "lr",
                            "svm_linear": "svm_linear",
                            "nb": "nb",
                        },
                        enable_svc_probability=bool(self.enable_svc_probability),
                    )
                    if canonical == "vote_ensemble"
                    else ()
                ),
            )
        )
        if not np.isfinite(best_score):
            return models[fallback_name], fallback_name, float("nan"), float("nan"), 0, meta
        return models[best_name], best_name, float(best_score), float(best_std), int(best_n), meta


class FLAMLBackend(ClassifierBackend):
    """FLAML-powered AutoML backend for the final classifier stage."""

    def __init__(
        self,
        *,
        time_budget: int = 60,
        estimator_list: Tuple[str, ...] = ("lgbm", "xgboost", "rf", "extra_tree", "lrl2"),
        metric: str = "macro_f1",
        n_jobs: int = 1,
        min_n_for_automl: int = 50,
        min_n_per_class_for_automl: int = 10,
        min_n_per_class_for_cv: int = 5,
        max_p_over_n_for_automl: int = 200,
    ):
        self.time_budget = int(max(1, time_budget))
        self.estimator_list = tuple(str(e) for e in estimator_list)
        self.metric = self._normalize_metric_key(metric, default="macro_f1")
        self.n_jobs = int(max(1, n_jobs))
        self.min_n_for_automl = int(max(2, min_n_for_automl))
        self.min_n_per_class_for_automl = int(max(2, min_n_per_class_for_automl))
        self.min_n_per_class_for_cv = int(max(2, min_n_per_class_for_cv))
        self.max_p_over_n_for_automl = int(max(1, max_p_over_n_for_automl))
        self._last_candidate_registry_diagnostics: List[Dict[str, Any]] = []

    def name(self) -> str:
        return "flaml"

    def get_candidate_registry_diagnostics(self) -> List[Dict[str, Any]]:
        return [dict(value) for value in self._last_candidate_registry_diagnostics]

    def supports_dataset(
        self,
        *,
        n_samples: int,
        n_features: int,
        n_classes: int,
        class_counts: Optional[np.ndarray] = None,
    ) -> bool:
        if not super().supports_dataset(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            class_counts=class_counts,
        ):
            return False
        if int(n_samples) < int(self.min_n_for_automl):
            return False
        if float(n_features) / float(max(1, n_samples)) > float(self.max_p_over_n_for_automl):
            return False
        if class_counts is not None:
            counts = np.asarray(class_counts, dtype=int).ravel()
            if counts.size == 0 or int(np.min(counts)) < int(self.min_n_per_class_for_automl):
                return False
        return True

    @staticmethod
    def _normalize_metric_key(metric: str, *, default: str = "macro_f1") -> str:
        s = str(metric or "").strip().lower()
        if s in {"balanced_accuracy", "balanced-accuracy", "bal_acc", "accuracy"}:
            return "accuracy"
        if s in {"f1_macro", "macro_f1"}:
            return "macro_f1"
        if s in {"f1_micro", "micro_f1"}:
            return "micro_f1"
        if s in {"f1"}:
            return "f1"
        if s in {"roc_auc", "roc_auc_ovr", "roc_auc_ovo", "log_loss", "ap"}:
            return s

        d = str(default or "macro_f1").strip().lower()
        if d in {"balanced_accuracy", "balanced-accuracy", "bal_acc", "accuracy"}:
            return "accuracy"
        if d in {"f1_macro", "macro_f1"}:
            return "macro_f1"
        if d in {"f1_micro", "micro_f1"}:
            return "micro_f1"
        if d in {"f1"}:
            return "f1"
        if d in {"roc_auc", "roc_auc_ovr", "roc_auc_ovo", "log_loss", "ap"}:
            return d
        return "macro_f1"

    @staticmethod
    def _map_scoring(scoring: str, fallback_metric: str) -> str:
        """Map sklearn-style metric to FLAML metric key.

        FLAML on this stack does not accept ``balanced_accuracy`` as metric key.
        """
        s = str(scoring or "").strip().lower()
        if s in {"balanced_accuracy", "balanced-accuracy", "bal_acc"}:
            return "accuracy"
        if s in {"accuracy"}:
            return "accuracy"
        if s in {"f1_macro", "macro_f1"}:
            return "macro_f1"
        if s in {"f1_micro", "micro_f1"}:
            return "micro_f1"
        if s in {"f1"}:
            return "f1"
        return FLAMLBackend._normalize_metric_key(fallback_metric, default="macro_f1")

    def fit_and_select(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int = 5,
        scoring: str = "balanced_accuracy",
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        requested_estimators = [str(e) for e in self.estimator_list]
        if cv_plan is not None:
            raise RuntimeError(
                "non_iid_internal_resampling_unsupported:classification_flaml"
            )
        admitted, diagnostics = _flaml_registry_admissions(
            requested_estimators,
            n_classes=int(n_classes),
        )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in diagnostics
        ]
        if requested_estimators and not admitted:
            raise ClassifierCandidateAdmissionError(self.name(), diagnostics)

        counts = np.asarray(class_counts, dtype=int).ravel()
        if counts.size == 0 or int(np.min(counts)) < int(self.min_n_per_class_for_cv):
            lr = make_logistic_regression(
                random_state=int(seed),
                max_iter=10000,
                solver="lbfgs",
                penalty="l2",
                class_weight="balanced",
            )
            meta = {
                "classification_backend_used": "sklearn_fallback",
                "classification_guard_reason": "min_n_per_class_for_cv",
                "flaml_candidate_registry_diagnostics": [
                    dict(value) for value in diagnostics
                ],
            }
            meta.update(
                _selection_identity_metadata(
                    backend="sklearn_fallback",
                    requested_name="lr",
                    outward_name="lr",
                    effective_model_name="lr",
                    canonical_name="lr",
                    fallback_reason="min_n_per_class_for_cv",
                )
            )
            return lr, "lr", float("nan"), float("nan"), 0, meta

        try:
            from flaml import AutoML
        except Exception as exc:  # pragma: no cover
            raise ImportError("FLAML is not installed.") from exc

        x = np.asarray(X_train, dtype=float)
        y_raw = np.asarray(y_train).ravel()
        # T-CS-002: use explicit encoding to avoid non-zero-based label edge cases.
        label_enc = LabelEncoder()
        y = label_enc.fit_transform(y_raw)

        if not self.supports_dataset(
            n_samples=int(x.shape[0]),
            n_features=int(x.shape[1]) if x.ndim == 2 else 0,
            n_classes=int(n_classes),
            class_counts=counts,
        ):
            raise RuntimeError("FLAMLBackend does not support this dataset regime.")

        n_splits = int(max(2, min(int(cv_splits), int(np.min(counts)))))
        metric = self._map_scoring(scoring, self.metric)

        automl = AutoML()
        custom_specs: Optional[Dict[str, Dict[str, Any]]] = None
        effective_estimators: List[str] = []
        unsupported_estimators: List[str] = [
            str(value["requested_name"])
            for value in diagnostics
            if value.get("admission_outcome") == "rejected"
        ]
        custom_name_map: Dict[str, str] = {}
        admitted_diagnostics = [
            value
            for value in diagnostics
            if value.get("admission_outcome") == "admitted"
        ]
        for (raw_name, spec), diagnostic in zip(admitted, admitted_diagnostics):
            estimator_name: str
            if spec.tuning_kind is TuningKind.FLAML_NATIVE:
                estimator_name = str(spec.tuning_key)
            else:
                tuning_key = str(spec.tuning_key)
                if custom_specs is None:
                    custom_specs = _get_flaml_custom_specs()
                custom_spec = custom_specs.get(tuning_key)
                if custom_spec is None:
                    diagnostic["admission_outcome"] = "rejected"
                    diagnostic["rejection_reason"] = (
                        f"implementation:missing_flaml_custom:{tuning_key}"
                    )
                    unsupported_estimators.append(str(raw_name))
                    continue
                estimator_name = f"tabnetics_{tuning_key}"
                automl.add_learner(
                    estimator_name,
                    _make_flaml_custom_learner_class(
                        tuning_key, custom_spec, int(seed)
                    ),
                )
                custom_name_map[estimator_name] = str(raw_name)
            diagnostic["build_outcome"] = "delegated_to_flaml"
            diagnostic["effective_tuning_name"] = str(estimator_name)
            if estimator_name and estimator_name not in effective_estimators:
                effective_estimators.append(estimator_name)

        self._last_candidate_registry_diagnostics = [
            dict(value) for value in diagnostics
        ]
        if not effective_estimators:
            raise ClassifierCandidateAdmissionError(self.name(), diagnostics)

        started = time.perf_counter()
        automl.fit(
            x,
            y,
            task="classification",
            time_budget=int(self.time_budget),
            estimator_list=list(effective_estimators),
            metric=metric,
            n_jobs=int(self.n_jobs),
            seed=int(seed),
            eval_method="cv",
            n_splits=int(n_splits),
            verbose=0,
        )
        tuning_time = float(max(0.0, time.perf_counter() - started))
        best_loss = float(getattr(automl, "best_loss", float("nan")))
        best_estimator = str(getattr(automl, "best_estimator", "unknown"))
        best_estimator_family = str(custom_name_map.get(best_estimator, best_estimator))
        best_val = float(1.0 - best_loss) if np.isfinite(best_loss) else float("nan")
        for diagnostic in diagnostics:
            if diagnostic.get("admission_outcome") != "admitted":
                continue
            diagnostic["evaluation_outcome"] = "delegated_to_flaml"
            if diagnostic.get("effective_tuning_name") == best_estimator:
                diagnostic["fit_outcome"] = "fitted_by_flaml"
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in diagnostics
        ]
        meta = {
            "classification_backend_used": self.name(),
            "flaml_best_estimator": best_estimator,
            "flaml_best_estimator_family": best_estimator_family,
            "flaml_best_loss": best_loss,
            "flaml_best_config": getattr(automl, "best_config", {}),
            "flaml_time_budget": int(self.time_budget),
            "flaml_tuning_time_sec": float(tuning_time),
            "flaml_n_trials": int(ClassifierOracle._infer_trial_count({
                "best_iter": getattr(automl, "best_iter", None),
                "_track_iter": getattr(automl, "_track_iter", None),
                "config_history": getattr(automl, "config_history", None),
            }) or 0),
            "flaml_metric": str(metric),
            "flaml_requested_estimators": list(requested_estimators),
            "flaml_effective_estimators": list(effective_estimators),
            "flaml_unsupported_estimators": list(unsupported_estimators),
            "flaml_custom_estimators": dict(custom_name_map),
            "flaml_candidate_registry_diagnostics": [
                dict(value) for value in diagnostics
            ],
            "label_encoder_classes": [str(c) for c in np.asarray(label_enc.classes_).ravel()],
        }
        model = getattr(automl, "model", None)
        if model is None:
            raise RuntimeError("FLAML fit completed without a model.")
        wrapped = _LabelEncodedEstimator(model)
        # Prime wrapper with observed classes for metadata/predict compatibility.
        wrapped._label_encoder = label_enc
        wrapped.classes_ = np.asarray(label_enc.classes_)
        selected_requested, selected_canonical = _selection_from_diagnostics(
            diagnostics, effective_tuning_name=best_estimator
        )
        if selected_canonical is None:
            raise RuntimeError("FLAML selected estimator lacks registry provenance.")
        effective_name = f"flaml_{best_estimator_family}"
        meta.update(
            _selection_identity_metadata(
                backend=self.name(),
                requested_name=selected_requested,
                outward_name=(selected_requested or selected_canonical),
                effective_model_name=effective_name,
                canonical_name=selected_canonical,
                selected_flaml_family=selected_canonical,
                executed_tuning_identity=best_estimator,
            )
        )
        return wrapped, effective_name, best_val, float("nan"), int(n_splits), meta


class OptunaBackend(ClassifierBackend):
    """Optuna-powered HPO backend for Stage-2 classifier selection (T-R-211)."""

    def __init__(
        self,
        *,
        candidate_names: Sequence[str],
        time_budget: int = 120,
        n_trials: int = 25,
        min_n_for_automl: int = 50,
        min_n_per_class_for_automl: int = 10,
        min_n_per_class_for_cv: int = 5,
        max_p_over_n_for_automl: int = 200,
        lr_max_iter: int = 10000,
        use_hybrid_score: bool = False,
        hybrid_balanced_weight: float = 0.6,
        hybrid_macro_f1_weight: float = 0.4,
        allow_tree_models: bool = True,
        n_jobs: int = 1,
        build_xgb_model_fn: Optional[Callable[[np.ndarray, int], OptionalModelBuildReturn]] = None,
        build_tabpfn_model_fn: Optional[Callable[[int], OptionalModelBuildReturn]] = None,
        warn_missing_backend_fn: Optional[Callable[[str, str, Optional[str]], None]] = None,
    ):
        self._candidate_names = tuple(str(c) for c in candidate_names)
        self.time_budget = int(max(1, time_budget))
        self.n_trials = int(max(1, n_trials))
        self.min_n_for_automl = int(max(2, min_n_for_automl))
        self.min_n_per_class_for_automl = int(max(2, min_n_per_class_for_automl))
        self.min_n_per_class_for_cv = int(max(2, min_n_per_class_for_cv))
        self.max_p_over_n_for_automl = int(max(1, max_p_over_n_for_automl))
        self.lr_max_iter = int(max(500, lr_max_iter))
        self.use_hybrid_score = bool(use_hybrid_score)
        self.hybrid_balanced_weight = float(max(0.0, hybrid_balanced_weight))
        self.hybrid_macro_f1_weight = float(max(0.0, hybrid_macro_f1_weight))
        self.allow_tree_models = bool(allow_tree_models)
        self.n_jobs = int(max(1, n_jobs))
        self._build_xgb_model_fn = build_xgb_model_fn
        self._build_tabpfn_model_fn = build_tabpfn_model_fn
        self._warn_missing_backend_fn = warn_missing_backend_fn
        self._last_candidates: Dict[str, BaseEstimator] = {}
        self._last_candidate_build_failures: Dict[str, str] = {}
        self._last_candidate_registry_diagnostics: List[Dict[str, Any]] = []

    def name(self) -> str:
        return "optuna"

    def get_candidates(self) -> Optional[Dict[str, BaseEstimator]]:
        return dict(self._last_candidates)

    def get_candidate_registry_diagnostics(self) -> List[Dict[str, Any]]:
        return [dict(value) for value in self._last_candidate_registry_diagnostics]

    @staticmethod
    def _requires_fail_closed(
        diagnostics: Sequence[Mapping[str, Any]],
    ) -> bool:
        return _diagnostics_require_fail_closed(diagnostics)

    def supports_dataset(
        self,
        *,
        n_samples: int,
        n_features: int,
        n_classes: int,
        class_counts: Optional[np.ndarray] = None,
    ) -> bool:
        if not super().supports_dataset(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            class_counts=class_counts,
        ):
            return False
        if int(n_samples) < int(self.min_n_for_automl):
            return False
        if float(n_features) / float(max(1, n_samples)) > float(self.max_p_over_n_for_automl):
            return False
        if class_counts is not None:
            counts = np.asarray(class_counts, dtype=int).ravel()
            if counts.size == 0 or int(np.min(counts)) < int(self.min_n_per_class_for_automl):
                return False
        return True

    def _make_sklearn_backend(self) -> SklearnBackend:
        return SklearnBackend(
            candidate_names=tuple(self._candidate_names),
            lr_max_iter=int(self.lr_max_iter),
            use_hybrid_score=bool(self.use_hybrid_score),
            hybrid_balanced_weight=float(self.hybrid_balanced_weight),
            hybrid_macro_f1_weight=float(self.hybrid_macro_f1_weight),
            allow_tree_models=bool(self.allow_tree_models),
            build_xgb_model_fn=self._build_xgb_model_fn,
            build_tabpfn_model_fn=self._build_tabpfn_model_fn,
            warn_missing_backend_fn=self._warn_missing_backend_fn,
        )

    def _admission_diagnostics(
        self, *, n_classes: int
    ) -> Tuple[
        List[Tuple[str, ClassifierSpec, ResolvedClassifierCapabilities]],
        List[Dict[str, Any]],
    ]:
        sk_backend = self._make_sklearn_backend()
        return _registry_candidate_admissions(
            self._candidate_names,
            runtime=ClassifierRuntimeFacts(n_classes=int(n_classes)),
            config={"enable_svc_probability": False},
            dependency_facts=sk_backend._dependency_facts,
            builder_facts=sk_backend._builder_facts,
        )

    def _build_candidates(
        self,
        *,
        X_train: np.ndarray,
        y_train: np.ndarray,
        seed: int,
    ) -> Dict[str, BaseEstimator]:
        sk_backend = self._make_sklearn_backend()
        models = sk_backend._build_candidates(
            X_train=np.asarray(X_train, dtype=float),
            y_train=np.asarray(y_train).ravel(),
            seed=int(seed),
        )
        self._last_candidates = dict(models)
        self._last_candidate_build_failures = dict(
            sk_backend._last_candidate_build_failures
        )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in sk_backend._last_candidate_registry_diagnostics
        ]
        return models

    def _evaluate_candidate_scores(
        self,
        model: BaseEstimator,
        *,
        X: np.ndarray,
        y: np.ndarray,
        cv: StratifiedKFold,
    ) -> np.ndarray:
        bal_scores = np.asarray(
            cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy"),
            dtype=float,
        ).ravel()
        bal_scores = bal_scores[np.isfinite(bal_scores)]
        if bal_scores.size == 0:
            return np.asarray([], dtype=float)
        if not self.use_hybrid_score:
            return bal_scores

        try:
            f1m = np.asarray(
                cross_val_score(model, X, y, cv=cv, scoring="f1_macro"),
                dtype=float,
            ).ravel()
            f1m = f1m[np.isfinite(f1m)]
            if f1m.size == bal_scores.size and f1m.size > 0:
                w_bal = float(max(0.0, self.hybrid_balanced_weight))
                w_f1 = float(max(0.0, self.hybrid_macro_f1_weight))
                denom = float(max(1e-12, w_bal + w_f1))
                return (w_bal * bal_scores + w_f1 * f1m) / denom
        except Exception:
            pass
        return bal_scores

    def _build_tuned_model(
        self,
        *,
        family: str,
        params: Dict[str, Any],
        fallback: BaseEstimator,
        seed: int,
        n_samples: int,
        n_features: int,
        n_classes: int,
        y_train: np.ndarray,
    ) -> BaseEstimator:
        requested_family = str(family)
        fam = str(DEFAULT_CLASSIFIER_REGISTRY.get(requested_family).builder_key)
        p = dict(params or {})

        if fam == "lr":
            return make_logistic_regression(
                random_state=int(seed),
                max_iter=int(self.lr_max_iter),
                solver="lbfgs",
                penalty="l2",
                C=float(p.get("C", 1.0)),
                class_weight="balanced",
            )
        if fam == "elastic_net_lr":
            return make_logistic_regression(
                random_state=int(seed),
                max_iter=max(5000, int(self.lr_max_iter)),
                solver="saga",
                penalty="elasticnet",
                C=float(p.get("C", 1.0)),
                l1_ratio=float(np.clip(float(p.get("l1_ratio", 0.5)), 0.0, 1.0)),
                class_weight="balanced",
            )
        if fam == "svm_rbf":
            gamma_val: Any = p.get("gamma", "scale")
            if isinstance(gamma_val, (int, float)):
                gamma_val = float(max(1e-8, gamma_val))
            else:
                gamma_val = str(gamma_val)
            return SVC(
                kernel="rbf",
                C=float(max(1e-6, p.get("C", 10.0))),
                gamma=gamma_val,
                class_weight="balanced",
                random_state=int(seed),
            )
        if fam == "svm_linear":
            return make_pipeline(
                StandardScaler(),
                SVC(
                    kernel="linear",
                    C=float(max(1e-6, p.get("C", 1.0))),
                    class_weight="balanced",
                    random_state=int(seed),
                ),
            )
        if fam == "dlda":
            return make_pipeline(
                StandardScaler(),
                LinearDiscriminantAnalysis(
                    solver="lsqr",
                    shrinkage=float(np.clip(float(p.get("shrinkage", 0.5)), 0.0, 1.0)),
                ),
            )
        if fam == "nsc":
            return make_pipeline(
                StandardScaler(),
                NearestCentroid(
                    shrink_threshold=float(max(0.0, p.get("shrink_threshold", 0.2))),
                ),
            )
        if fam == "pls_da_classifier":
            max_components = int(max(1, min(n_features, n_samples - 1, max(2, n_classes))))
            n_comp = int(max(1, min(int(p.get("n_components", 2)), max_components)))
            return make_pipeline(
                StandardScaler(),
                PLSDAClassifier(n_components=n_comp, scale=True),
            )
        if fam == "nb":
            return make_pipeline(
                StandardScaler(),
                GaussianNB(var_smoothing=float(max(1e-12, p.get("var_smoothing", 1e-9)))),
            )
        if fam == "knn":
            max_nn = int(max(1, min(31, n_samples - 1)))
            n_neighbors = int(max(1, min(int(p.get("n_neighbors", 7)), max_nn)))
            return make_pipeline(
                StandardScaler(),
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=str(p.get("weights", "distance")),
                ),
            )
        if fam == "rf":
            return RandomForestClassifier(
                n_estimators=int(max(50, p.get("n_estimators", 200))),
                max_depth=None if p.get("max_depth", None) in {None, 0} else int(p.get("max_depth")),
                min_samples_leaf=int(max(1, p.get("min_samples_leaf", 2))),
                class_weight="balanced_subsample",
                random_state=int(seed),
                n_jobs=self.n_jobs,
            )
        if fam == "extra_tree":
            return ExtraTreesClassifier(
                n_estimators=int(max(50, p.get("n_estimators", 250))),
                max_depth=None if p.get("max_depth", None) in {None, 0} else int(p.get("max_depth")),
                min_samples_leaf=int(max(1, p.get("min_samples_leaf", 2))),
                class_weight="balanced",
                random_state=int(seed),
                n_jobs=self.n_jobs,
            )
        if fam == "lgbm" and LGBMClassifier is not None:
            return LGBMClassifier(
                n_estimators=int(max(50, p.get("n_estimators", 250))),
                learning_rate=float(max(1e-4, p.get("learning_rate", 0.05))),
                num_leaves=int(max(4, p.get("num_leaves", 31))),
                random_state=int(seed),
                n_jobs=self.n_jobs,
            )
        if fam == "catboost" and CatBoostClassifier is not None:
            return CatBoostClassifier(
                depth=int(max(2, p.get("depth", 6))),
                learning_rate=float(max(1e-4, p.get("learning_rate", 0.05))),
                n_estimators=int(max(50, p.get("n_estimators", 250))),
                loss_function="MultiClass" if int(np.unique(y_train).size) > 2 else "Logloss",
                verbose=False,
                random_seed=int(seed),
                allow_writing_files=False,
            )

        return clone(fallback)

    @staticmethod
    def _extract_family_params(study_params: Dict[str, Any], family: str) -> Dict[str, Any]:
        prefix = f"{str(family)}__"
        out: Dict[str, Any] = {}
        for key, val in dict(study_params or {}).items():
            k = str(key)
            if k.startswith(prefix):
                out[k[len(prefix):]] = val
        return out

    def fit_and_select(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int = 5,
        scoring: str = "balanced_accuracy",
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        _ = scoring
        _admitted, admission_diagnostics = self._admission_diagnostics(
            n_classes=int(n_classes)
        )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in admission_diagnostics
        ]
        if (
            self._candidate_names
            and not _admitted
            and self._requires_fail_closed(admission_diagnostics)
        ):
            raise ClassifierCandidateAdmissionError(
                self.name(), admission_diagnostics
            )

        counts = np.asarray(class_counts, dtype=int).ravel()
        if counts.size == 0 or int(np.min(counts)) < int(self.min_n_per_class_for_cv):
            lr = make_logistic_regression(
                random_state=int(seed),
                max_iter=10000,
                solver="lbfgs",
                penalty="l2",
                class_weight="balanced",
            )
            meta = {
                "classification_backend_used": "sklearn_fallback",
                "classification_guard_reason": "min_n_per_class_for_cv",
                "optuna_candidate_registry_diagnostics": [
                    dict(value) for value in admission_diagnostics
                ],
            }
            meta.update(
                _selection_identity_metadata(
                    backend="sklearn_fallback",
                    requested_name="lr",
                    outward_name="lr",
                    effective_model_name="lr",
                    canonical_name="lr",
                    fallback_reason="min_n_per_class_for_cv",
                )
            )
            return lr, "lr", float("nan"), float("nan"), 0, meta

        x = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train).ravel()

        if not self.supports_dataset(
            n_samples=int(x.shape[0]),
            n_features=int(x.shape[1]) if x.ndim == 2 else 0,
            n_classes=int(n_classes),
            class_counts=counts,
        ):
            raise RuntimeError("OptunaBackend does not support this dataset regime.")

        try:
            import optuna  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError("Optuna is not installed.") from exc

        models = self._build_candidates(X_train=x, y_train=y, seed=int(seed))
        registry_diagnostics = [
            dict(value) for value in self._last_candidate_registry_diagnostics
        ]
        candidate_names_raw = [name for name in self._candidate_names if name in models]
        candidate_names, alias_dropped = _unique_with_alias_handling(candidate_names_raw)
        registry_fallback_reason: Optional[str] = None
        if not candidate_names:
            if self._candidate_names and self._requires_fail_closed(
                registry_diagnostics
            ):
                raise ClassifierCandidateAdmissionError(
                    self.name(), registry_diagnostics
                )
            if self._candidate_names:
                registry_fallback_reason = (
                    "known_requested_candidates_not_constructible"
                )
            else:
                registry_fallback_reason = "empty_candidate_configuration"
            candidate_names = ["lr"]
            models["lr"] = make_logistic_regression(
                random_state=int(seed),
                max_iter=10000,
                solver="lbfgs",
                penalty="l2",
                class_weight="balanced",
            )

        if cv_plan is None:
            n_splits = int(max(2, min(int(cv_splits), int(np.min(counts)))))
            cv: Any = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=int(seed),
            )
        else:
            cv = [
                (
                    np.asarray(train, dtype=int),
                    np.asarray(test, dtype=int),
                )
                for train, test in cv_plan
            ]
            n_splits = len(cv)
            if n_splits < 2:
                raise RuntimeError(
                    "resolved Optuna CV plan must contain at least two folds"
                )

        score_map: Dict[str, float] = {}
        std_map: Dict[str, float] = {}

        def _eval_baseline(name: str) -> Optional[Tuple[str, float, float]]:
            try:
                arr = self._evaluate_candidate_scores(models[name], X=x, y=y, cv=cv)
                if arr.size == 0:
                    return None
                return (str(name), float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)
            except Exception:
                return None

        # CL-1: Parallel baseline candidate evaluation.
        if self.n_jobs > 1 and len(candidate_names) > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                futures = {pool.submit(_eval_baseline, name): name for name in candidate_names}
                for fut in concurrent.futures.as_completed(futures):
                    result = fut.result()
                    if result is not None:
                        score_map[result[0]] = result[1]
                        std_map[result[0]] = result[2]
        else:
            for name in candidate_names:
                result = _eval_baseline(name)
                if result is not None:
                    score_map[result[0]] = result[1]
                    std_map[result[0]] = result[2]

        for candidate_name in candidate_names:
            _set_registry_evaluation_outcome(
                registry_diagnostics,
                candidate_name=str(candidate_name),
                outcome=("evaluated" if candidate_name in score_map else "failed"),
                reason=(None if candidate_name in score_map else "baseline_cv_failed"),
            )

        if score_map:
            best_name = max(score_map, key=score_map.get)
            best_score = float(score_map[best_name])
            best_std = float(std_map.get(best_name, float("nan")))
        else:
            best_name = "lr"
            best_score = float("nan")
            best_std = float("nan")

        # Baseline fallback: default models only.
        best_model = clone(
            models.get(
                best_name,
                models.get("lr", make_logistic_regression(class_weight="balanced")),
            )
        )
        optuna_meta: Dict[str, Any] = {
            "classification_backend_used": self.name(),
            "optuna_time_budget": int(self.time_budget),
            "optuna_n_trials_requested": int(self.n_trials),
            "optuna_n_trials_completed": 0,
            "optuna_best_family": str(best_name),
            "optuna_best_params": {},
            "optuna_best_value": float(best_score) if np.isfinite(best_score) else float("nan"),
            "optuna_used_tuned_params": False,
            "model_cv_evaluated_candidates": tuple(str(k) for k in score_map.keys()),
            "model_cv_candidate_scores": dict(score_map),
            "model_cv_alias_dropped": tuple(alias_dropped),
            "model_cv_candidate_build_failures": dict(
                self._last_candidate_build_failures
            ),
            "model_cv_resampling_source": (
                "resolved_plan" if cv_plan is not None else "legacy_stratified_kfold"
            ),
            "optuna_candidate_registry_diagnostics": registry_diagnostics,
            "optuna_registry_fallback_reason": registry_fallback_reason,
        }

        def _objective(trial: Any) -> float:
            fam = str(trial.suggest_categorical("family", candidate_names))
            canonical_fam = str(DEFAULT_CLASSIFIER_REGISTRY.get(fam).builder_key)
            pref = f"{fam}__"
            params: Dict[str, Any] = {}

            if canonical_fam in {"lr", "elastic_net_lr", "svm_rbf", "svm_linear"}:
                params["C"] = float(trial.suggest_float(f"{pref}C", 1e-3, 1e2, log=True))
            if canonical_fam == "svm_rbf":
                params["gamma"] = float(trial.suggest_float(f"{pref}gamma", 1e-5, 1e1, log=True))
            if canonical_fam == "elastic_net_lr":
                params["l1_ratio"] = float(trial.suggest_float(f"{pref}l1_ratio", 0.0, 1.0))
            if canonical_fam == "dlda":
                params["shrinkage"] = float(trial.suggest_float(f"{pref}shrinkage", 0.0, 1.0))
            if canonical_fam == "nsc":
                params["shrink_threshold"] = float(
                    trial.suggest_float(f"{pref}shrink_threshold", 0.0, 1.0)
                )
            if canonical_fam == "pls_da_classifier":
                max_components = int(max(1, min(x.shape[1], x.shape[0] - 1, max(2, int(n_classes)))))
                params["n_components"] = int(
                    trial.suggest_int(f"{pref}n_components", 1, max_components)
                )
            if canonical_fam == "nb":
                params["var_smoothing"] = float(
                    trial.suggest_float(f"{pref}var_smoothing", 1e-12, 1e-2, log=True)
                )
            if canonical_fam == "knn":
                max_nn = int(max(1, min(31, x.shape[0] - 1)))
                params["n_neighbors"] = int(trial.suggest_int(f"{pref}n_neighbors", 1, max_nn))
                params["weights"] = str(
                    trial.suggest_categorical(f"{pref}weights", ["uniform", "distance"])
                )
            if canonical_fam in {"rf", "extra_tree"}:
                params["n_estimators"] = int(trial.suggest_int(f"{pref}n_estimators", 100, 400))
                params["max_depth"] = int(trial.suggest_int(f"{pref}max_depth", 2, 16))
                params["min_samples_leaf"] = int(trial.suggest_int(f"{pref}min_samples_leaf", 1, 8))
            if canonical_fam == "lgbm" and LGBMClassifier is not None:
                params["n_estimators"] = int(trial.suggest_int(f"{pref}n_estimators", 100, 400))
                params["learning_rate"] = float(
                    trial.suggest_float(f"{pref}learning_rate", 1e-3, 3e-1, log=True)
                )
                params["num_leaves"] = int(trial.suggest_int(f"{pref}num_leaves", 8, 128))
            if canonical_fam == "catboost" and CatBoostClassifier is not None:
                params["depth"] = int(trial.suggest_int(f"{pref}depth", 3, 10))
                params["learning_rate"] = float(
                    trial.suggest_float(f"{pref}learning_rate", 1e-3, 3e-1, log=True)
                )
                params["n_estimators"] = int(trial.suggest_int(f"{pref}n_estimators", 100, 400))

            model = self._build_tuned_model(
                family=fam,
                params=params,
                fallback=models[fam],
                seed=int(seed),
                n_samples=int(x.shape[0]),
                n_features=int(x.shape[1]),
                n_classes=int(n_classes),
                y_train=y,
            )
            arr = self._evaluate_candidate_scores(model, X=x, y=y, cv=cv)
            if arr.size == 0:
                return 0.0
            return float(np.mean(arr))

        try:
            sampler = optuna.samplers.TPESampler(seed=int(seed))
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(
                _objective,
                n_trials=int(self.n_trials),
                timeout=int(self.time_budget),
                n_jobs=1,
            )
            optuna_meta["optuna_n_trials_completed"] = int(len(getattr(study, "trials", []) or []))
            best_trial = getattr(study, "best_trial", None)
            if best_trial is not None:
                fam = str(getattr(best_trial, "params", {}).get("family", best_name))
                if fam in models:
                    fam_params = self._extract_family_params(getattr(best_trial, "params", {}), fam)
                    tuned = self._build_tuned_model(
                        family=fam,
                        params=fam_params,
                        fallback=models[fam],
                        seed=int(seed),
                        n_samples=int(x.shape[0]),
                        n_features=int(x.shape[1]),
                        n_classes=int(n_classes),
                        y_train=y,
                    )
                    arr = self._evaluate_candidate_scores(tuned, X=x, y=y, cv=cv)
                    if arr.size > 0:
                        best_model = tuned
                        best_name = str(fam)
                        best_score = float(np.mean(arr))
                        best_std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
                        optuna_meta["optuna_best_family"] = str(best_name)
                        optuna_meta["optuna_best_params"] = dict(fam_params)
                        optuna_meta["optuna_best_value"] = float(best_score)
                        optuna_meta["optuna_used_tuned_params"] = bool(len(fam_params) > 0)
        except Exception as exc:
            optuna_meta["optuna_failure_reason"] = str(type(exc).__name__)

        best_model.fit(x, y)
        for diagnostic in registry_diagnostics:
            if (
                diagnostic.get("requested_name") == best_name
                and diagnostic.get("admission_outcome") == "admitted"
            ):
                diagnostic["fit_outcome"] = "fitted_on_full_training_data"
                break
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in registry_diagnostics
        ]
        selected_requested, selected_canonical = _selection_from_diagnostics(
            registry_diagnostics, requested_name=best_name
        )
        if selected_canonical is None and best_name == "lr":
            selected_requested, selected_canonical = "lr", "lr"
        effective_name = f"optuna_{best_name}"
        optuna_executed = bool(
            not optuna_meta.get("optuna_failure_reason")
            and int(optuna_meta.get("optuna_n_trials_completed", 0) or 0) > 0
        )
        optuna_meta.update(
            _selection_identity_metadata(
                backend=self.name(),
                requested_name=selected_requested,
                outward_name=best_name,
                effective_model_name=effective_name,
                canonical_name=selected_canonical,
                executed_tuning_identity=(
                    f"optuna:{best_name}" if optuna_executed else None
                ),
                fallback_reason=registry_fallback_reason,
            )
        )
        return (
            best_model,
            effective_name,
            float(best_score) if np.isfinite(best_score) else float("nan"),
            float(best_std) if np.isfinite(best_std) else float("nan"),
            int(n_splits),
            optuna_meta,
        )


class ClassifierOracle:
    """Compute MNPO classifier oracles and Nash-selection weights."""

    def __init__(
        self,
        *,
        pairwise_delta: float = 0.01,
        weighting_mode: str = "tritrust",
        include_robustness: bool = True,
        include_complexity: bool = True,
        include_calibration: bool = False,
        include_worst_class_recall: bool = False,
        include_james_stein: bool = False,
        complexity_shrinkage: bool = False,
        include_cvar: bool = False,
        cvar_alpha: float = 0.33,
        use_dynamic_complexity: bool = False,
        tuning_meta: Optional[Dict[str, Dict[str, Any]]] = None,
        enable_hoeffding_racing: bool = False,
        hoeffding_delta: float = 0.10,
        incumbent_early_stopping: bool = False,
        candidate_pruning: bool = False,
        candidate_pruning_threshold: float = 0.0,
        enable_bbc: bool = False,
        bbc_bootstrap_rounds: int = 200,
        bbc_ci_level: float = 0.90,
        n_classes: int = 2,
        include_diversity: bool = False,
        flatten_multiclass_complexity: bool = True,
        complexity_prior_overrides: Optional[Dict[str, float]] = None,
    ):
        self.pairwise_delta = float(max(0.0, pairwise_delta))
        self.weighting_mode = str(weighting_mode or "tritrust").strip().lower()
        if self.weighting_mode not in {"tritrust", "uniform", "shapley", "banzhaf"}:
            self.weighting_mode = "tritrust"
        self.include_robustness = bool(include_robustness)
        self.include_complexity = bool(include_complexity)
        self.include_calibration = bool(include_calibration)
        self.include_worst_class_recall = bool(include_worst_class_recall)
        self.include_james_stein = bool(include_james_stein)
        self.complexity_shrinkage = bool(complexity_shrinkage)
        self.include_cvar = bool(include_cvar)
        self.cvar_alpha = float(np.clip(cvar_alpha, 1e-3, 0.95))
        self.use_dynamic_complexity = bool(use_dynamic_complexity)
        self.tuning_meta = {
            str(k): dict(v or {})
            for k, v in dict(tuning_meta or {}).items()
        }
        self.enable_hoeffding_racing = bool(enable_hoeffding_racing)
        self.hoeffding_delta = float(np.clip(hoeffding_delta, 1e-6, 0.99))
        self.enable_bbc = bool(enable_bbc)
        self.bbc_bootstrap_rounds = int(max(0, bbc_bootstrap_rounds))
        self.bbc_ci_level = float(np.clip(bbc_ci_level, 0.50, 0.999))
        self.n_classes = int(max(2, n_classes))
        self.include_diversity = bool(include_diversity)
        self.flatten_multiclass_complexity = bool(flatten_multiclass_complexity)
        self.incumbent_early_stopping = bool(incumbent_early_stopping)
        self.candidate_pruning = bool(candidate_pruning)
        self.candidate_pruning_threshold = float(candidate_pruning_threshold)
        self.complexity_prior_overrides = {
            str(name).strip(): float(np.clip(value, 0.0, 1.0))
            for name, value in dict(complexity_prior_overrides or {}).items()
            if str(name).strip()
        }

    @staticmethod
    def _unwrap_complexity_estimator(model: BaseEstimator) -> BaseEstimator:
        current: BaseEstimator = model
        seen: Set[int] = set()
        while isinstance(current, BaseEstimator):
            marker = id(current)
            if marker in seen:
                break
            seen.add(marker)
            nested = getattr(current, "estimator", None)
            if isinstance(nested, BaseEstimator) and nested is not current:
                current = nested
                continue
            steps = getattr(current, "steps", None)
            if isinstance(steps, list) and steps:
                maybe_last = steps[-1][1]
                if isinstance(maybe_last, BaseEstimator) and maybe_last is not current:
                    current = maybe_last
                    continue
            final_est = getattr(current, "_final_estimator", None)
            if isinstance(final_est, BaseEstimator) and final_est is not current:
                current = final_est
                continue
            break
        return current

    @classmethod
    def _estimate_param_count(cls, model: BaseEstimator) -> int:
        est = cls._unwrap_complexity_estimator(model)

        estimators = getattr(est, "estimators_", None)
        if isinstance(estimators, (list, tuple)) and estimators:
            total = 0
            for child in estimators:
                child_est = child[1] if isinstance(child, tuple) and len(child) == 2 else child
                if isinstance(child_est, BaseEstimator):
                    total += int(max(0, cls._estimate_param_count(child_est)))
            if total > 0:
                return int(total)

        tree = getattr(est, "tree_", None)
        if tree is not None and getattr(tree, "node_count", None) is not None:
            return int(max(0, getattr(tree, "node_count", 0)))

        coef = getattr(est, "coef_", None)
        intercept = getattr(est, "intercept_", None)
        if coef is not None:
            total = int(np.asarray(coef).size)
            if intercept is not None:
                total += int(np.asarray(intercept).size)
            return int(max(0, total))

        support_vectors = getattr(est, "support_vectors_", None)
        if support_vectors is not None:
            return int(max(0, np.asarray(support_vectors).size))

        for attr_names in (
            ("theta_", "var_", "class_prior_"),
            ("means_", "priors_"),
            ("centroids_",),
            ("feature_importances_",),
        ):
            total = 0
            found = False
            for attr_name in attr_names:
                value = getattr(est, attr_name, None)
                if value is None:
                    continue
                total += int(np.asarray(value).size)
                found = True
            if found and total > 0:
                return int(total)

        n_estimators = getattr(est, "n_estimators", None)
        if n_estimators is not None:
            max_depth = getattr(est, "max_depth", None)
            depth_proxy = 1 if max_depth in (None, 0) else int(max(1, max_depth))
            return int(max(1, int(n_estimators) * depth_proxy))

        if hasattr(est, "get_booster"):
            try:
                booster = est.get_booster()
                dump = getattr(booster, "get_dump", lambda *args, **kwargs: [])()
                if isinstance(dump, list) and dump:
                    return int(sum(max(1, str(tree_dump).count("\n")) for tree_dump in dump))
            except Exception:
                pass

        return 0

    @staticmethod
    def _infer_trial_count(tuning_meta: Optional[Dict[str, Any]]) -> Optional[int]:
        meta = dict(tuning_meta or {})
        for key in (
            "flaml_n_trials",
            "n_trials",
            "optuna_n_trials_completed",
            "optuna_n_trials_requested",
            "best_iter",
            "_track_iter",
        ):
            value = meta.get(key)
            try:
                if value is not None:
                    count = int(value)
                    if count > 0:
                        return int(count)
            except Exception:
                continue
        history = meta.get("flaml_config_history") or meta.get("config_history")
        if isinstance(history, dict) and history:
            return int(len(history))
        if isinstance(history, (list, tuple)) and history:
            return int(len(history))
        return None

    def _dynamic_complexity(
        self,
        name: str,
        model: BaseEstimator,
        tuning_meta_entry: Optional[Dict[str, Any]],
        *,
        static_fallback: float,
    ) -> float:
        _ = str(name)
        components: List[float] = []
        meta = dict(tuning_meta_entry or {})

        tuning_time = meta.get("flaml_tuning_time_sec", meta.get("tuning_time"))
        try:
            time_s = float(tuning_time)
        except Exception:
            time_s = float("nan")
        if np.isfinite(time_s) and time_s >= 0.0:
            budget = meta.get("flaml_time_budget", meta.get("time_budget"))
            try:
                budget_s = float(budget)
            except Exception:
                budget_s = float("nan")
            budget_norm = max(1.0, budget_s) if np.isfinite(budget_s) and budget_s > 0.0 else 300.0
            components.append(float(np.clip(np.log1p(time_s) / np.log1p(budget_norm), 0.0, 1.0)))

        n_params = int(max(0, self._estimate_param_count(model)))
        if n_params > 0:
            components.append(float(np.clip(np.log1p(float(n_params)) / np.log1p(1e6), 0.0, 1.0)))

        n_trials = self._infer_trial_count(meta)
        if n_trials is not None and int(n_trials) > 0:
            components.append(float(np.clip(float(n_trials) / 100.0, 0.0, 1.0)))

        if not components:
            return float(np.clip(static_fallback, 0.0, 1.0))

        burden = float(np.mean(np.asarray(components, dtype=float)))
        return float(np.clip(1.0 - burden, 0.0, 1.0))

    @staticmethod
    def _n_splits(y: np.ndarray, cv_splits: int) -> int:
        _, counts = np.unique(np.asarray(y).ravel(), return_counts=True)
        if counts.size == 0:
            return 0
        return int(max(2, min(int(cv_splits), int(np.min(counts)))))

    @staticmethod
    def _multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
        y_arr = np.asarray(y_true).ravel()
        p = np.asarray(proba, dtype=float)
        if p.ndim != 2 or y_arr.size != p.shape[0] or p.shape[0] == 0:
            return float("nan")
        classes = np.unique(y_arr)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        # Align classes with columns if dimensions mismatch.
        if p.shape[1] != int(classes.size):
            return float("nan")
        one_hot = np.zeros_like(p, dtype=float)
        for row, c in enumerate(y_arr):
            idx = class_to_idx.get(c)
            if idx is not None and 0 <= idx < one_hot.shape[1]:
                one_hot[row, idx] = 1.0
        return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))

    @staticmethod
    def _expected_calibration_error(
        y_true: np.ndarray,
        proba: np.ndarray,
        *,
        n_bins: int = 15,
    ) -> float:
        """Expected Calibration Error (ECE) via equal-width binning.

        For multiclass: uses per-sample max-predicted-class confidence vs
        correctness (top-label ECE).  Returns a value in [0, 1] where lower
        is better.  NaN on degenerate inputs.
        """
        y = np.asarray(y_true).ravel()
        p = np.asarray(proba, dtype=float)
        if p.ndim != 2 or y.size != p.shape[0] or p.shape[0] == 0:
            return float("nan")
        # Top-label ECE: compare max predicted probability to correctness
        confidences = np.max(p, axis=1)
        pred_labels = np.argmax(p, axis=1)
        # Accept already aligned integer column indices, including folds where
        # one of the model's fitted classes is absent from validation labels.
        if (
            np.issubdtype(y.dtype, np.integer)
            and y.size > 0
            and int(np.min(y)) >= 0
            and int(np.max(y)) < int(p.shape[1])
        ):
            true_idx = np.asarray(y, dtype=int)
        else:
            classes = np.unique(y)
            class_to_idx = {c: i for i, c in enumerate(classes)}
            if p.shape[1] != int(classes.size):
                return float("nan")
            true_idx = np.array([class_to_idx.get(c, -1) for c in y], dtype=int)
        if np.any(true_idx < 0):
            return float("nan")
        correct = (pred_labels == true_idx).astype(float)

        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n_total = float(y.size)
        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            if b == n_bins - 1:
                mask = (confidences >= lo) & (confidences <= hi)
            else:
                mask = (confidences >= lo) & (confidences < hi)
            n_bin = int(mask.sum())
            if n_bin == 0:
                continue
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (float(n_bin) / n_total) * abs(avg_acc - avg_conf)
        return float(ece)

    @staticmethod
    def _compute_worst_class_recall_signal(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        labels: Optional[Sequence[Any]] = None,
    ) -> float:
        """Minimum per-class recall in [0, 1], NaN on degenerate inputs."""
        y_arr = np.asarray(y_true).ravel()
        p_arr = np.asarray(y_pred).ravel()
        if y_arr.size == 0 or y_arr.size != p_arr.size:
            return float("nan")
        label_arr = np.asarray(list(labels) if labels is not None else np.unique(y_arr))
        if label_arr.size == 0:
            return float("nan")
        try:
            recalls = recall_score(
                y_arr,
                p_arr,
                labels=label_arr,
                average=None,
                zero_division=0,
            )
            recalls = np.asarray(recalls, dtype=float)
            recalls = recalls[np.isfinite(recalls)]
            if recalls.size == 0:
                return float("nan")
            return float(np.clip(float(np.min(recalls)), 0.0, 1.0))
        except Exception:
            return float("nan")

    def _evaluate_fold(
        self,
        candidate_name: str,
        model: BaseEstimator,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
    ) -> Tuple[float, float, float, Any, float, Dict[str, Any]]:
        est = clone(model)
        est.fit(X_tr, y_tr)
        y_pred = np.asarray(est.predict(X_va)).ravel()
        bal = float(balanced_accuracy_score(y_va, y_pred))
        worst_recall = self._compute_worst_class_recall_signal(
            y_va,
            y_pred,
            labels=np.unique(np.concatenate([np.asarray(y_tr).ravel(), np.asarray(y_va).ravel()])),
        )

        brier = float("nan")
        ece = float("nan")
        probability_meta: Dict[str, Any] = {
            "available": False,
            "probability_kind": ProbabilityKind.NONE.value,
            "probability_source": "unavailable",
            "skip_reason": "calibration_disabled",
        }
        if self.include_calibration:
            try:
                canonical_name = DEFAULT_CLASSIFIER_REGISTRY.canonical_name(
                    str(candidate_name)
                )
                descriptor = inspect_fitted_classifier(
                    est,
                    canonical_name=canonical_name,
                    backend="classifier_oracle",
                    requested_name=str(candidate_name),
                    outward_name=str(candidate_name),
                    effective_model_name=str(candidate_name),
                    probe_X=np.asarray(X_tr, dtype=float)[: min(16, len(X_tr))],
                )
                classes = np.asarray(getattr(est, "classes_", np.unique(y_tr))).ravel()
                matrix_result = extract_probability_matrix(
                    est,
                    np.asarray(X_va, dtype=float),
                    descriptor,
                    requirement=ProbabilityRequirement.MATRIX,
                    target_classes=classes,
                )
                probability_meta = {
                    "available": bool(matrix_result.available),
                    "probability_kind": descriptor.fitted_probability_kind.value,
                    "probability_source": str(descriptor.probability_source),
                    "skip_reason": str(matrix_result.reason),
                }
                if matrix_result.available and matrix_result.matrix is not None:
                    proba = np.asarray(matrix_result.matrix, dtype=float)
                    class_to_idx = {
                        (type(value).__module__, type(value).__qualname__, value): idx
                        for idx, value in enumerate(classes.tolist())
                    }
                    true_idx = np.asarray(
                        [
                            class_to_idx.get(
                                (type(value).__module__, type(value).__qualname__, value),
                                -1,
                            )
                            for value in np.asarray(y_va).ravel().tolist()
                        ],
                        dtype=int,
                    )
                    if np.all(true_idx >= 0):
                        one_hot = np.zeros_like(proba)
                        one_hot[np.arange(true_idx.size), true_idx] = 1.0
                        brier = float(
                            np.mean(np.sum((proba - one_hot) ** 2, axis=1))
                        )
                        ece = self._expected_calibration_error(
                            true_idx, proba
                        )
                    else:
                        probability_meta["available"] = False
                        probability_meta["skip_reason"] = "labels:alignment_failed"
            except Exception as exc:
                probability_meta["skip_reason"] = (
                    f"calibration_probe:{type(exc).__name__}"
                )
        return bal, brier, ece, y_pred, worst_recall, probability_meta

    def _score_candidates(
        self,
        candidates: Dict[str, BaseEstimator],
        candidate_names: Sequence[str],
        X: np.ndarray,
        y: np.ndarray,
        *,
        seed: int,
        cv_splits: int,
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
    ) -> Tuple[List[OracleCandidateStats], Dict[str, Any], Dict[str, np.ndarray]]:
        """Score candidates via stratified CV.

        Returns (stats, race_meta, oof_preds) where *oof_preds* maps candidate
        name -> array of OOF predicted labels (same length as *y*; entries are
        set only at validation-fold indices, others left as ``-1``).
        """
        names = [str(n) for n in candidate_names if str(n) in candidates]
        if not names:
            return [], {"racing_applied": False, "racing_eliminated": []}, {}

        if cv_plan is None:
            n_splits = self._n_splits(y, cv_splits)
            if n_splits <= 1:
                return [], {"racing_applied": False, "racing_eliminated": []}, {}
            splitter = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=int(seed),
            )
            splits = list(
                splitter.split(np.asarray(X, dtype=float), np.asarray(y).ravel())
            )
        else:
            splits = [
                (
                    np.asarray(train, dtype=int),
                    np.asarray(test, dtype=int),
                )
                for train, test in cv_plan
            ]
            n_splits = len(splits)
            if n_splits < 2:
                raise RuntimeError(
                    "resolved MNPO CV plan must contain at least two folds"
                )

        fold_scores: Dict[str, List[float]] = {name: [] for name in names}
        fold_brier: Dict[str, List[float]] = {name: [] for name in names}
        fold_ece: Dict[str, List[float]] = {name: [] for name in names}
        fold_probability_meta: Dict[str, List[Dict[str, Any]]] = {
            name: [] for name in names
        }
        fold_worst_recall: Dict[str, List[float]] = {name: [] for name in names}
        # OOF predictions for diversity matrix (Fix 3).
        n_total = int(np.asarray(y).ravel().size)
        oof_preds: Dict[str, np.ndarray] = {name: np.full(n_total, -1, dtype=object) for name in names}

        active = list(names)
        eliminated: List[str] = []
        racing_applied = False

        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            X_tr = np.asarray(X, dtype=float)[tr_idx]
            y_tr = np.asarray(y).ravel()[tr_idx]
            X_va = np.asarray(X, dtype=float)[va_idx]
            y_va = np.asarray(y).ravel()[va_idx]

            for name in list(active):
                model = candidates[name]
                try:
                    score, brier, ece_val, y_pred_fold, worst_recall, probability_meta = self._evaluate_fold(
                        name, model, X_tr, y_tr, X_va, y_va
                    )
                    oof_preds[name][va_idx] = y_pred_fold
                except Exception:
                    score, brier, ece_val, worst_recall = (
                        float("nan"),
                        float("nan"),
                        float("nan"),
                        float("nan"),
                    )
                    probability_meta = {
                        "available": False,
                        "probability_kind": ProbabilityKind.UNKNOWN.value,
                        "probability_source": "unavailable",
                        "skip_reason": "fold_evaluation_failed",
                    }
                fold_scores[name].append(float(score))
                fold_brier[name].append(float(brier))
                fold_ece[name].append(float(ece_val))
                fold_probability_meta[name].append(dict(probability_meta))
                fold_worst_recall[name].append(float(worst_recall))

            if (
                self.enable_hoeffding_racing
                and len(active) > 2
                and fold_idx >= 2
            ):
                racing_applied = True
                means: Dict[str, float] = {}
                radii: Dict[str, float] = {}
                for name in active:
                    vals = np.asarray(fold_scores[name], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    if vals.size == 0:
                        means[name] = -np.inf
                        radii[name] = 1.0
                        continue
                    m = float(np.mean(vals))
                    rad = float(math.sqrt(math.log(2.0 / self.hoeffding_delta) / (2.0 * vals.size)))
                    means[name] = m
                    radii[name] = rad
                best_lb = max(float(means[n] - radii[n]) for n in active)

                # B8: Incumbent-based early stopping — also eliminate any
                # candidate whose upper bound cannot beat the incumbent's
                # point estimate.  This is stricter than the standard
                # Hoeffding test (which compares UB vs best LB) and
                # requires ``incumbent_early_stopping=True``.
                incumbent_mean = max(float(means[n]) for n in active) if self.incumbent_early_stopping else None

                next_active: List[str] = []
                for name in active:
                    ub = float(means[name] + radii[name])
                    if ub + 1e-12 < best_lb:
                        eliminated.append(name)
                    elif incumbent_mean is not None and ub + 1e-12 < incumbent_mean:
                        eliminated.append(name)
                    else:
                        next_active.append(name)
                active = next_active if next_active else active

        stats: List[OracleCandidateStats] = []
        rng = np.random.default_rng(int(seed))
        alpha_lo = float((1.0 - self.bbc_ci_level) / 2.0)
        alpha_hi = float(1.0 - alpha_lo)

        # Current-profile fix: flatten complexity priors on larger multiclass tasks
        # so the oracle is less biased toward globally "safe" linear families.
        adjusted_priors = (
            _adjust_complexity_priors(self.n_classes)
            if self.flatten_multiclass_complexity
            else dict(CLASSIFIER_COMPLEXITY_PRIOR)
        )
        adjusted_priors.update(self.complexity_prior_overrides)

        for name in names:
            vals = np.asarray(fold_scores.get(name, []), dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            mean_score = float(np.mean(vals))
            std_score = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            min_ratio = float(np.min(vals) / max(1e-12, mean_score)) if np.isfinite(mean_score) and mean_score > 0 else 0.0
            worst_vals = np.asarray(fold_worst_recall.get(name, []), dtype=float)
            worst_vals = worst_vals[np.isfinite(worst_vals)]
            worst_class_recall = float(np.mean(worst_vals)) if worst_vals.size > 0 else 0.0

            try:
                complexity_identity = DEFAULT_CLASSIFIER_REGISTRY.canonical_name(name)
            except (TypeError, UnknownClassifierError):
                complexity_identity = str(name)
            static_complexity = float(
                adjusted_priors.get(
                    complexity_identity,
                    adjusted_priors.get(name, 0.5),
                )
            )
            complexity = float(static_complexity)
            if self.use_dynamic_complexity:
                complexity = self._dynamic_complexity(
                    str(name),
                    candidates[name],
                    self.tuning_meta.get(str(name)),
                    static_fallback=static_complexity,
                )

            brier_vals = np.asarray(fold_brier.get(name, []), dtype=float)
            brier_vals = brier_vals[np.isfinite(brier_vals)]
            if brier_vals.size > 0:
                calibration = float(np.clip(1.0 - float(np.mean(brier_vals)), 0.0, 1.0))
            else:
                calibration = 0.5

            cvar_score = float(lower_tail_cvar(vals, alpha=float(self.cvar_alpha))) if vals.size > 0 else float("nan")

            ece_vals = np.asarray(fold_ece.get(name, []), dtype=float)
            ece_vals = ece_vals[np.isfinite(ece_vals)]
            mean_ece = float(np.mean(ece_vals)) if ece_vals.size > 0 else float("nan")
            probability_observations = list(fold_probability_meta.get(name, []))
            probability_available = bool(
                probability_observations
                and all(bool(value.get("available", False)) for value in probability_observations)
            )
            last_probability = (
                probability_observations[-1]
                if probability_observations
                else {
                    "probability_kind": ProbabilityKind.UNKNOWN.value,
                    "probability_source": "unavailable",
                    "skip_reason": "unobserved",
                }
            )

            bbc_corr = float(mean_score)
            ci_low = float("nan")
            ci_high = float("nan")
            if self.enable_bbc and self.bbc_bootstrap_rounds > 0 and vals.size > 1:
                boots = []
                for _ in range(int(self.bbc_bootstrap_rounds)):
                    sample = rng.choice(vals, size=vals.size, replace=True)
                    boots.append(float(np.mean(sample)))
                boot_arr = np.asarray(boots, dtype=float)
                bias = float(np.mean(boot_arr) - mean_score)
                bbc_corr = float(mean_score - bias)
                ci_low = float(np.quantile(boot_arr, alpha_lo))
                ci_high = float(np.quantile(boot_arr, alpha_hi))

            stats.append(
                OracleCandidateStats(
                    name=str(name),
                    scores=vals,
                    mean_score=float(mean_score),
                    std_score=float(std_score),
                    min_mean_ratio=float(np.clip(min_ratio, 0.0, 1.0)),
                    worst_class_recall_score=float(np.clip(worst_class_recall, 0.0, 1.0)),
                    complexity_score=float(np.clip(complexity, 0.0, 1.0)),
                    calibration_score=float(np.clip(calibration, 0.0, 1.0)),
                    cvar_score=float(cvar_score),
                    ece_score=float(mean_ece),
                    bbc_corrected_score=float(bbc_corr),
                    bbc_ci_low=float(ci_low),
                    bbc_ci_high=float(ci_high),
                    calibration_available=bool(probability_available),
                    calibration_probability_kind=str(
                        last_probability.get(
                            "probability_kind", ProbabilityKind.UNKNOWN.value
                        )
                    ),
                    calibration_probability_source=str(
                        last_probability.get("probability_source", "unavailable")
                    ),
                    calibration_skip_reason=(
                        "ok"
                        if probability_available
                        else str(last_probability.get("skip_reason", "unavailable"))
                    ),
                )
            )

        return stats, {
            "racing_applied": bool(racing_applied),
            "racing_eliminated": list(eliminated),
            "n_splits": int(n_splits),
        }, oof_preds

    @staticmethod
    def _build_diversity_matrix(
        oof_preds: Dict[str, np.ndarray],
        names: Sequence[str],
        y_true: np.ndarray,
    ) -> np.ndarray:
        """Build a pairwise diversity matrix from OOF predictions.

        For each pair (i, j), diversity is the fraction of samples where
        exactly one classifier is correct and the other is wrong (double-fault
        diversity).  Higher diversity means more complementary error patterns.
        Returns a matrix in [0, 1] suitable for use as an oracle matrix.
        """
        m = len(names)
        div = np.full((m, m), 0.5, dtype=float)
        y = np.asarray(y_true).ravel()
        for i, j in combinations(range(m), 2):
            pi = oof_preds.get(names[i])
            pj = oof_preds.get(names[j])
            if pi is None or pj is None:
                continue
            # Only compare indices where both classifiers produced predictions.
            valid = (np.asarray(pi) != -1) & (np.asarray(pj) != -1)
            if int(valid.sum()) < 4:
                continue
            # Both candidates share the same symmetric diversity preference.
            div[i, j] = 0.5
            div[j, i] = 0.5
        # For use as an oracle matrix, convert to scalar scores and
        # build a proper asymmetric pairwise matrix.
        # Score each candidate by mean diversity with all others.
        div_scores: List[float] = []
        for i in range(m):
            dvals = []
            for j in range(m):
                if i == j:
                    continue
                pi = oof_preds.get(names[i])
                pj = oof_preds.get(names[j])
                if pi is None or pj is None:
                    continue
                valid = (np.asarray(pi) != -1) & (np.asarray(pj) != -1)
                if int(valid.sum()) < 4:
                    continue
                ci = np.asarray(pi)[valid] == y[valid]
                cj = np.asarray(pj)[valid] == y[valid]
                dvals.append(float(np.mean(ci != cj)))
            div_scores.append(float(np.mean(dvals)) if dvals else 0.0)

        mat, _ = matrix_from_scalar_scores(
            div_scores,
            tie_margin=0.01,
            use_qre_smoothing=False,
            qre_temperature_gamma=1.0,
        )
        return np.asarray(mat, dtype=float)

    def _prune_candidates_by_marginal(
        self,
        stats: List["OracleCandidateStats"],
        oof_preds: Dict[str, np.ndarray],
        y: np.ndarray,
    ) -> Tuple[List["OracleCandidateStats"], List[str]]:
        """Prune candidates with non-positive marginal contribution (B3).

        Inspired by Troupe (2024): before running the full MNPO game,
        compute each candidate's leave-one-out marginal contribution to
        ensemble OOF accuracy.  Candidates whose marginal is below the
        configured threshold are dropped.

        Returns ``(kept_stats, pruned_names)``.
        """
        if len(stats) <= 2:
            return stats, []

        names = [s.name for s in stats]
        y_arr = np.asarray(y).ravel()
        n = y_arr.size
        threshold = float(self.candidate_pruning_threshold)

        # Build mask of valid OOF positions (where ALL candidates have predictions).
        valid_mask = np.ones(n, dtype=bool)
        for name in names:
            preds = oof_preds.get(name)
            if preds is None:
                valid_mask[:] = False
                break
            valid_mask &= np.asarray(preds) != -1
        n_valid = int(valid_mask.sum())
        if n_valid < 4:
            return stats, []

        # Compute majority-vote ensemble accuracy with all candidates.
        y_valid = y_arr[valid_mask]
        raw_pred_matrix = np.column_stack([
            np.asarray(oof_preds[name])[valid_mask] for name in names
        ])  # shape (n_valid, m)

        # Encode all predictions + labels to integers so scipy.stats.mode
        # works with numeric arrays (required since SciPy 1.11).
        from sklearn.preprocessing import LabelEncoder as _LE  # type: ignore

        _le = _LE()
        _all_vals = np.concatenate([raw_pred_matrix.ravel(), y_valid.ravel()])
        _le.fit(_all_vals)
        pred_matrix = _le.transform(raw_pred_matrix.ravel()).reshape(
            raw_pred_matrix.shape
        )
        y_valid_enc = _le.transform(y_valid)

        from scipy.stats import mode as _scipy_mode  # type: ignore

        def _ensemble_acc(cols: List[int]) -> float:
            if not cols:
                return 0.0
            sub = pred_matrix[:, cols]
            majority = _scipy_mode(sub, axis=1, keepdims=False).mode.ravel()
            return float(np.mean(majority == y_valid_enc))

        all_cols = list(range(len(names)))
        full_acc = _ensemble_acc(all_cols)

        # Leave-one-out marginal: full_acc - acc_without_i.
        pruned: List[str] = []
        kept: List["OracleCandidateStats"] = []
        for idx, s in enumerate(stats):
            without = [c for c in all_cols if c != idx]
            loo_acc = _ensemble_acc(without)
            marginal = full_acc - loo_acc
            if marginal < threshold and len(all_cols) - len(pruned) > 2:
                pruned.append(s.name)
            else:
                kept.append(s)

        if len(kept) < 2:
            return stats, []
        return kept, pruned

    def run(
        self,
        candidates: Dict[str, BaseEstimator],
        candidate_names: Sequence[str],
        X: np.ndarray,
        y: np.ndarray,
        *,
        seed: int,
        cv_splits: int,
        top_k: int,
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
    ) -> Dict[str, Any]:
        stats, race_meta, oof_preds = self._score_candidates(
            candidates=candidates,
            candidate_names=candidate_names,
            X=X,
            y=y,
            seed=seed,
            cv_splits=cv_splits,
            cv_plan=cv_plan,
        )

        # B3: Troupe-style candidate pruning before the oracle game.
        pruned_names: List[str] = []
        if self.candidate_pruning and stats and oof_preds:
            stats, pruned_names = self._prune_candidates_by_marginal(
                stats, oof_preds, np.asarray(y).ravel(),
            )
            if pruned_names:
                race_meta = dict(race_meta)
                race_meta["candidate_pruning_applied"] = True
                race_meta["candidate_pruning_removed"] = list(pruned_names)

        if not stats:
            return {
                "selected_names": ["lr"],
                "weights": {"lr": 1.0},
                "oracle_weights": {"performance": 1.0},
                "payoff": np.asarray([[0.0]], dtype=float),
                "candidate_stats": {},
                "oracle_matrices": {"performance": np.asarray([[0.5]], dtype=float)},
                "race_meta": race_meta,
            }

        names = [s.name for s in stats]
        m = int(len(names))
        dataset_meta_features: Dict[str, float] = {}
        if bool(self.complexity_shrinkage):
            try:
                try:
                    from tabnetics.datasets.meta_features import extract_meta_features
                except Exception:
                    from tabnetics.datasets.meta_features import extract_meta_features  # type: ignore
                dataset_meta_features = {
                    str(k): float(v)
                    for k, v in extract_meta_features(
                        np.asarray(X, dtype=float),
                        np.asarray(y).ravel(),
                        expanded=True,
                    ).items()
                }
            except Exception:
                dataset_meta_features = {}

        perf = np.full((m, m), 0.5, dtype=float)
        for i, j in combinations(range(m), 2):
            p = _pairwise_pref_from_fold_scores(
                stats[i].scores,
                stats[j].scores,
                pairwise_delta=self.pairwise_delta,
            )
            perf[i, j] = float(np.clip(p, 0.0, 1.0))
            perf[j, i] = float(np.clip(1.0 - p, 0.0, 1.0))
        np.fill_diagonal(perf, 0.5)

        robustness_scores = [float(s.min_mean_ratio) for s in stats]
        worst_class_recall_scores = [float(s.worst_class_recall_score) for s in stats]
        complexity_scores = [float(s.complexity_score) for s in stats]
        calibration_scores = [float(s.calibration_score) for s in stats]
        cvar_scores = [float(s.cvar_score) for s in stats]

        robust_mat, _ = matrix_from_scalar_scores(
            robustness_scores,
            tie_margin=0.01,
            use_qre_smoothing=False,
            qre_temperature_gamma=1.0,
        )
        complexity_mat, _ = matrix_from_scalar_scores(
            complexity_scores,
            tie_margin=0.01,
            use_qre_smoothing=False,
            qre_temperature_gamma=1.0,
        )

        oracle_mats: Dict[str, np.ndarray] = {
            "performance": np.asarray(perf, dtype=float),
        }
        if self.include_robustness:
            oracle_mats["robustness"] = np.asarray(robust_mat, dtype=float)
        if self.include_worst_class_recall:
            worst_recall_mat, _ = matrix_from_scalar_scores(
                worst_class_recall_scores,
                tie_margin=0.01,
                use_qre_smoothing=False,
                qre_temperature_gamma=1.0,
            )
            oracle_mats["worst_class_recall"] = np.asarray(worst_recall_mat, dtype=float)
        if self.include_complexity:
            oracle_mats["complexity"] = np.asarray(complexity_mat, dtype=float)
        if self.include_calibration:
            cal_mat, _ = matrix_from_scalar_scores(
                calibration_scores,
                tie_margin=0.01,
                use_qre_smoothing=False,
                qre_temperature_gamma=1.0,
            )
            oracle_mats["calibration"] = np.asarray(cal_mat, dtype=float)
        if self.include_cvar:
            cvar_mat, _ = matrix_from_scalar_scores(
                cvar_scores,
                tie_margin=0.01,
                use_qre_smoothing=False,
                qre_temperature_gamma=1.0,
            )
            oracle_mats["cvar"] = np.asarray(cvar_mat, dtype=float)

        # Fix 3: diversity oracle matrix from OOF prediction complementarity.
        if self.include_diversity and oof_preds and m >= 2:
            div_mat = self._build_diversity_matrix(oof_preds, names, np.asarray(y).ravel())
            if div_mat.shape == (m, m):
                oracle_mats["diversity"] = div_mat

        if self.weighting_mode == "uniform":
            oracle_weights = {name: 1.0 for name in oracle_mats}
        elif self.weighting_mode == "shapley":
            oracle_weights, _ = fit_shapley_weights(
                oracle_mats,
                reference="performance",
            )
        elif self.weighting_mode == "banzhaf":
            oracle_weights, _ = compute_banzhaf_values(
                oracle_mats,
                reference="performance",
            )
        else:
            oracle_weights = fit_tritrust_weights(
                oracle_mats,
                reference="performance",
                allow_negative=True,
                no_flip_oracles={"complexity", "calibration", "diversity", "worst_class_recall"},
            )
            if self.include_james_stein:
                fold_counts = [
                    int(np.isfinite(np.asarray(s.scores, dtype=float).ravel()).sum())
                    for s in stats
                ]
                n_eff = float(min(fold_counts)) if fold_counts else 1.0
                if self.complexity_shrinkage and dataset_meta_features:
                    n_eff *= float(_classifier_oracle_shrinkage_factor(dataset_meta_features))
                oracle_weights = _james_stein_shrinkage(oracle_weights, effective_n=n_eff)

        payoff = aggregate_payoff_matrix(oracle_mats, oracle_weights)
        prior = np.full(m, 1.0 / float(m), dtype=float)
        md_steps = 300
        md_eta = 0.15
        md_lambda = 0.08
        p_star = mirror_descent_reference_regularized(
            np.asarray(payoff, dtype=float),
            np.asarray(prior, dtype=float),
            steps=md_steps,
            eta=md_eta,
            lambda_=md_lambda,
            tol_kl=1e-7,
            return_history=False,
        )
        p_star = np.asarray(np.nan_to_num(p_star, nan=0.0, posinf=0.0, neginf=0.0), dtype=float).ravel()
        if p_star.size != m or float(np.sum(p_star)) <= 1e-12:
            p_star = np.full(m, 1.0 / float(m), dtype=float)
        else:
            p_star = p_star / float(np.sum(p_star))

        order = list(np.argsort(-p_star))
        k = int(max(1, min(int(top_k), m)))
        selected = [names[i] for i in order[:k]]

        stats_map = {
            s.name: {
                "mean_score": float(s.mean_score),
                "std_score": float(s.std_score),
                "min_mean_ratio": float(s.min_mean_ratio),
                "worst_class_recall_score": float(s.worst_class_recall_score),
                "complexity_score": float(s.complexity_score),
                "calibration_score": float(s.calibration_score),
                "calibration_available": bool(s.calibration_available),
                "calibration_probability_kind": str(
                    s.calibration_probability_kind
                ),
                "calibration_probability_source": str(
                    s.calibration_probability_source
                ),
                "calibration_skip_reason": str(s.calibration_skip_reason),
                "cvar_score": float(s.cvar_score),
                "ece_score": float(s.ece_score),
                "bbc_corrected_score": float(s.bbc_corrected_score),
                "bbc_ci_low": float(s.bbc_ci_low),
                "bbc_ci_high": float(s.bbc_ci_high),
                "n_folds": int(s.scores.size),
            }
            for s in stats
        }

        return {
            "candidate_order": list(names),
            "selected_names": list(selected),
            "weights": {names[i]: float(p_star[i]) for i in range(m)},
            "oracle_weights": {str(k0): float(v0) for k0, v0 in oracle_weights.items()},
            "payoff": np.asarray(payoff, dtype=float),
            "candidate_stats": stats_map,
            "oracle_matrices": {key: np.asarray(val, dtype=float) for key, val in oracle_mats.items()},
            "race_meta": race_meta,
            "solver_meta": {
                "weighting_mode": str(self.weighting_mode),
                "reference_oracle": "performance",
                "mirror_descent_steps": int(md_steps),
                "mirror_descent_eta": float(md_eta),
                "mirror_descent_lambda": float(md_lambda),
                "top_k": int(k),
                "pairwise_delta": float(self.pairwise_delta),
                "complexity_shrinkage": bool(self.complexity_shrinkage),
                "complexity_meta_features": dict(dataset_meta_features),
            },
            "oof_preds": {str(key): np.asarray(val) for key, val in oof_preds.items()},
        }


class MNPOClassifierBackend(ClassifierBackend):
    """MNPO-hybrid backend: regime gating + oracle selection + per-family HPO."""

    def __init__(
        self,
        *,
        candidate_names: Sequence[str],
        exclude_candidate_names: Sequence[str] = (),
        regime_candidate_exclusions: Sequence[str] = (),
        oracle_complexity_prior_overrides: Sequence[str] = (),
        oracle_k: int = 1,
        oracle_weighting_mode: str = "tritrust",
        oracle_include_robustness: bool = True,
        oracle_include_complexity: bool = True,
        oracle_include_calibration: bool = True,
        oracle_include_worst_class_recall: bool = True,
        oracle_include_james_stein: bool = True,
        oracle_complexity_shrinkage: bool = False,
        oracle_include_cvar: bool = False,
        oracle_cvar_alpha: float = 0.33,
        oracle_use_dynamic_complexity: bool = False,
        oracle_portfolio_diversity: bool = False,
        oracle_portfolio_overlap_threshold: float = 0.75,
        oracle_portfolio_corr_threshold: float = 0.85,
        enable_hoeffding_racing: bool = True,
        hoeffding_delta: float = 0.10,
        enable_bbc: bool = True,
        bbc_bootstrap_rounds: int = 200,
        bbc_ci_level: float = 0.90,
        enable_ensemble: bool = False,
        multiclass_ensemble_threshold: int = 4,
        ensemble_voting_mode: str = "hard",
        greedy_ensemble: bool = False,
        greedy_ensemble_rounds: int = 10,
        candidate_pruning: bool = False,
        candidate_pruning_threshold: float = 0.0,
        incumbent_early_stopping: bool = False,
        oracle_behavior_profile: str = "current",
        flaml_time_budget: int = 60,
        flaml_metric: str = "accuracy",
        flaml_n_jobs: int = 1,
        use_per_family_flaml: bool = True,
        tune_first: bool = False,
        min_n_for_automl: int = 50,
        min_n_per_class_for_automl: int = 10,
        min_n_per_class_for_cv: int = 5,
        max_p_over_n_for_automl: int = 200,
        lr_max_iter: int = 10000,
        use_hybrid_score: bool = False,
        hybrid_balanced_weight: float = 0.6,
        hybrid_macro_f1_weight: float = 0.4,
        n_jobs: int = 1,
        build_xgb_model_fn: Optional[Callable[[np.ndarray, int], OptionalModelBuildReturn]] = None,
        build_tabpfn_model_fn: Optional[Callable[[int], OptionalModelBuildReturn]] = None,
        warn_missing_backend_fn: Optional[Callable[[str, str, Optional[str]], None]] = None,
    ):
        self._candidate_names = tuple(str(c) for c in candidate_names)
        self.exclude_candidate_names = tuple(str(c) for c in exclude_candidate_names)
        self.regime_candidate_exclusions = _parse_regime_candidate_exclusions(regime_candidate_exclusions)
        raw_complexity_overrides = _parse_complexity_prior_overrides(
            oracle_complexity_prior_overrides
        )
        self.oracle_complexity_prior_overrides: Dict[str, float] = {}
        for name, value in raw_complexity_overrides.items():
            try:
                canonical_name = DEFAULT_CLASSIFIER_REGISTRY.canonical_name(name)
            except (TypeError, UnknownClassifierError):
                canonical_name = str(name)
            self.oracle_complexity_prior_overrides[canonical_name] = float(value)
        self.oracle_k = int(max(1, oracle_k))
        self.oracle_weighting_mode = str(oracle_weighting_mode or "tritrust")
        self.oracle_include_robustness = bool(oracle_include_robustness)
        self.oracle_include_complexity = bool(oracle_include_complexity)
        self.oracle_include_calibration = bool(oracle_include_calibration)
        self.oracle_include_worst_class_recall = bool(oracle_include_worst_class_recall)
        self.oracle_include_james_stein = bool(oracle_include_james_stein)
        self.oracle_complexity_shrinkage = bool(oracle_complexity_shrinkage)
        self.oracle_include_cvar = bool(oracle_include_cvar)
        self.oracle_cvar_alpha = float(np.clip(oracle_cvar_alpha, 1e-3, 0.95))
        self.oracle_use_dynamic_complexity = bool(oracle_use_dynamic_complexity)
        self.oracle_portfolio_diversity = bool(oracle_portfolio_diversity)
        self.oracle_portfolio_overlap_threshold = float(
            np.clip(oracle_portfolio_overlap_threshold, 0.0, 1.0)
        )
        self.oracle_portfolio_corr_threshold = float(
            np.clip(oracle_portfolio_corr_threshold, 0.0, 1.0)
        )
        self.enable_hoeffding_racing = bool(enable_hoeffding_racing)
        self.hoeffding_delta = float(np.clip(hoeffding_delta, 1e-6, 0.99))
        self.enable_bbc = bool(enable_bbc)
        self.bbc_bootstrap_rounds = int(max(0, bbc_bootstrap_rounds))
        self.bbc_ci_level = float(np.clip(bbc_ci_level, 0.50, 0.999))
        self.enable_ensemble = bool(enable_ensemble)
        self.multiclass_ensemble_threshold = int(max(0, multiclass_ensemble_threshold))
        self.ensemble_voting_mode = str(ensemble_voting_mode or "hard").strip().lower()
        if self.ensemble_voting_mode not in {"hard", "soft"}:
            self.ensemble_voting_mode = "hard"
        self.greedy_ensemble = bool(greedy_ensemble)
        self.greedy_ensemble_rounds = int(max(1, greedy_ensemble_rounds))
        self.candidate_pruning = bool(candidate_pruning)
        self.candidate_pruning_threshold = float(candidate_pruning_threshold)
        self.incumbent_early_stopping = bool(incumbent_early_stopping)
        behavior_profile = str(oracle_behavior_profile or "current").strip().lower()
        if behavior_profile not in {"current", "val18_compat"}:
            behavior_profile = "current"
        self.oracle_behavior_profile = behavior_profile
        self.flaml_time_budget = int(max(1, flaml_time_budget))
        self.flaml_metric = FLAMLBackend._normalize_metric_key(flaml_metric, default="accuracy")
        self.flaml_n_jobs = int(max(1, flaml_n_jobs))
        self.use_per_family_flaml = bool(use_per_family_flaml)
        self.tune_first = bool(tune_first)
        self.min_n_for_automl = int(max(2, min_n_for_automl))
        self.min_n_per_class_for_automl = int(max(2, min_n_per_class_for_automl))
        self.min_n_per_class_for_cv = int(max(2, min_n_per_class_for_cv))
        self.max_p_over_n_for_automl = int(max(1, max_p_over_n_for_automl))
        self.lr_max_iter = int(max(500, lr_max_iter))
        self.use_hybrid_score = bool(use_hybrid_score)
        self.hybrid_balanced_weight = float(max(0.0, hybrid_balanced_weight))
        self.hybrid_macro_f1_weight = float(max(0.0, hybrid_macro_f1_weight))
        self.n_jobs = int(max(1, n_jobs))
        self._build_xgb_model_fn = build_xgb_model_fn
        self._build_tabpfn_model_fn = build_tabpfn_model_fn
        self._warn_missing_backend_fn = warn_missing_backend_fn
        self._last_candidates: Dict[str, BaseEstimator] = {}
        self._last_candidate_registry_diagnostics: List[Dict[str, Any]] = []


    def name(self) -> str:
        return "mnpo_hybrid"

    def get_candidates(self) -> Optional[Dict[str, BaseEstimator]]:
        return dict(self._last_candidates)

    def get_candidate_registry_diagnostics(self) -> List[Dict[str, Any]]:
        return [dict(value) for value in self._last_candidate_registry_diagnostics]

    def _warn_missing(self, model_name: str, package_name: str, reason: Optional[str] = None) -> None:
        if self._warn_missing_backend_fn is not None:
            self._warn_missing_backend_fn(model_name, package_name, reason)

    def _filtered_candidates_by_regime(
        self,
        *,
        n_samples: int,
        n_features: int,
        n_classes: Optional[int] = None,
    ) -> Tuple[str, List[str], List[str]]:
        regime = classify_regime(n_samples=int(n_samples), n_features=int(n_features))
        requested_names = (
            list(self._candidate_names)
            if self._candidate_names
            else ["lr", "svm_rbf"]
        )
        admitted, diagnostics = _registry_candidate_admissions(
            requested_names,
            runtime=ClassifierRuntimeFacts(n_classes=n_classes),
            config={"enable_svc_probability": False},
            dependency_facts=lambda spec: {
                name: None for name in spec.dependencies
            },
            builder_facts=lambda spec: {
                name: None for name in spec.required_builders
            },
        )

        def _canonical_exclusions(values: Iterable[str]) -> Set[str]:
            out: Set[str] = set()
            for value in values:
                try:
                    out.add(DEFAULT_CLASSIFIER_REGISTRY.canonical_name(str(value)))
                except (TypeError, UnknownClassifierError):
                    continue
            return out

        global_excluded = _canonical_exclusions(self.exclude_candidate_names)
        override_excluded = _canonical_exclusions(
            self.regime_candidate_exclusions.get(str(regime), set())
        )
        allowed_canonical = {
            DEFAULT_CLASSIFIER_REGISTRY.canonical_name(name)
            for name in DEFAULT_CLASSIFIER_REGISTRY.names_for_regime(regime)
        }

        dropped_global: List[str] = []
        dropped_by_regime: List[str] = []
        dropped_by_override: List[str] = []
        names: List[str] = []
        admitted_by_requested = {
            str(requested_name): (spec, resolved)
            for requested_name, spec, resolved in admitted
        }
        for diagnostic in diagnostics:
            if diagnostic.get("admission_outcome") != "admitted":
                continue
            requested_name = str(diagnostic["requested_name"])
            spec, _ = admitted_by_requested[requested_name]
            canonical_name = str(spec.name)
            if canonical_name in global_excluded:
                diagnostic["admission_outcome"] = "rejected"
                diagnostic["rejection_reason"] = (
                    f"filter:global_exclusion:{canonical_name}"
                )
                dropped_global.append(requested_name)
            elif canonical_name not in allowed_canonical:
                diagnostic["admission_outcome"] = "rejected"
                diagnostic["rejection_reason"] = (
                    f"filter:regime_not_allowed:{regime}"
                )
                dropped_by_regime.append(requested_name)
            elif canonical_name in override_excluded:
                diagnostic["admission_outcome"] = "rejected"
                diagnostic["rejection_reason"] = (
                    f"filter:regime_exclusion:{regime}:{canonical_name}"
                )
                dropped_by_override.append(requested_name)
            else:
                names.append(requested_name)

        other_dropped = [
            str(value["requested_name"])
            for value in diagnostics
            if value.get("admission_outcome") == "rejected"
            and str(value["requested_name"])
            not in {*dropped_global, *dropped_by_regime, *dropped_by_override}
        ]
        dropped = [
            *dropped_global,
            *dropped_by_regime,
            *dropped_by_override,
            *other_dropped,
        ]
        if not names and not self._candidate_names:
            names = ["lr"]
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in diagnostics
        ]
        return regime, names, dropped

    def _make_sklearn_backend(self, *, candidate_names: Sequence[str], allow_tree_models: bool) -> SklearnBackend:
        return SklearnBackend(
            candidate_names=tuple(candidate_names),
            lr_max_iter=int(self.lr_max_iter),
            use_hybrid_score=bool(self.use_hybrid_score),
            hybrid_balanced_weight=float(self.hybrid_balanced_weight),
            hybrid_macro_f1_weight=float(self.hybrid_macro_f1_weight),
            allow_tree_models=bool(allow_tree_models),
            n_jobs=int(getattr(self, 'n_jobs', 1) or 1),
            build_xgb_model_fn=self._build_xgb_model_fn,
            build_tabpfn_model_fn=self._build_tabpfn_model_fn,
            warn_missing_backend_fn=self._warn_missing_backend_fn,
        )

    def _per_family_budget(self, weights: Dict[str, float], selected: Sequence[str]) -> Dict[str, int]:
        total = int(max(1, self.flaml_time_budget))
        if len(selected) <= 1:
            return {str(selected[0]): total} if selected else {}

        raw = np.asarray([float(max(0.0, weights.get(name, 0.0))) for name in selected], dtype=float)
        if float(np.sum(raw)) <= 1e-12:
            raw = np.full(len(selected), 1.0 / float(max(1, len(selected))), dtype=float)
        else:
            raw = raw / float(np.sum(raw))

        # Keep FLAML's practical floor where possible, but never violate
        # total-budget feasibility when many families are selected.
        floor = 15 if total >= 15 * len(selected) else 1
        budgets = {str(name): int(max(floor, int(round(total * raw[idx])))) for idx, name in enumerate(selected)}
        used = int(sum(budgets.values()))
        if used > total:
            # Normalize down while keeping floor.
            over = int(used - total)
            for name in sorted(selected, key=lambda n: budgets[str(n)], reverse=True):
                if over <= 0:
                    break
                can_cut = int(max(0, budgets[str(name)] - floor))
                if can_cut <= 0:
                    continue
                cut = int(min(can_cut, over))
                budgets[str(name)] -= cut
                over -= cut
        return budgets

    def _resolve_oracle_controls(self, *, n_classes: int) -> Dict[str, Any]:
        behavior_profile = str(getattr(self, "oracle_behavior_profile", "current") or "current")
        use_val18_compat = behavior_profile == "val18_compat"

        mc_threshold = int(getattr(self, "multiclass_ensemble_threshold", 4))
        effective_ensemble = bool(self.enable_ensemble)
        effective_k = int(self.oracle_k)
        if not use_val18_compat and int(n_classes) >= mc_threshold and mc_threshold > 0:
            effective_ensemble = True
            effective_k = int(max(effective_k, 3))

        include_diversity = (not use_val18_compat) and int(n_classes) >= 3
        return {
            "behavior_profile": str(behavior_profile),
            "use_val18_compat": bool(use_val18_compat),
            "effective_ensemble": bool(effective_ensemble),
            "effective_k": int(effective_k),
            "include_diversity": bool(include_diversity),
        }

    def _build_mnpo_diagnostics(
        self,
        oracle_out: Mapping[str, Any],
        *,
        selected: Sequence[str],
        ranked_selected: Sequence[str],
        effective_k: int,
        behavior_profile: str,
    ) -> Dict[str, Any]:
        candidate_order = [
            str(name)
            for name in list(
                oracle_out.get("candidate_order")
                or list((dict(oracle_out.get("weights") or {})).keys())
            )
        ]
        return {
            "candidate_order": list(candidate_order),
            "selected_candidates_ranked": [str(name) for name in ranked_selected],
            "selected_candidates_effective": [str(name) for name in selected],
            "selected_classifier": str(selected[0]) if selected else "",
            "candidate_weights": {
                str(name): float(weight)
                for name, weight in dict(oracle_out.get("weights") or {}).items()
            },
            "oracle_weights": {
                str(name): float(weight)
                for name, weight in dict(oracle_out.get("oracle_weights") or {}).items()
            },
            "candidate_stats": dict(oracle_out.get("candidate_stats") or {}),
            "race_meta": dict(oracle_out.get("race_meta") or {}),
            "oracle_matrices": {
                str(name): np.asarray(matrix, dtype=float)
                for name, matrix in dict(oracle_out.get("oracle_matrices") or {}).items()
            },
            "payoff": np.asarray(
                oracle_out.get("payoff")
                if oracle_out.get("payoff") is not None
                else np.zeros((0, 0), dtype=float),
                dtype=float,
            ),
            "solver_meta": dict(oracle_out.get("solver_meta") or {}),
            "behavior_profile": str(behavior_profile),
            "effective_oracle_k": int(effective_k),
        }

    def _extract_portfolio(
        self,
        weights: Dict[str, float],
        oof_preds: Dict[str, np.ndarray],
        y_true: np.ndarray,
        *,
        k: int,
        use_diversity: bool = True,
        overlap_threshold: float = 0.75,
        corr_threshold: float = 0.85,
    ) -> List[str]:
        ranked = [
            str(name)
            for name, _ in sorted(
                dict(weights or {}).items(),
                key=lambda item: (-float(item[1]), str(item[0])),
            )
        ]
        if not ranked:
            return []

        max_k = int(max(1, min(int(k), len(ranked))))
        if (not use_diversity) or max_k <= 1:
            return ranked[:max_k]

        y_arr = np.asarray(y_true).ravel()
        overlap_thr = float(np.clip(overlap_threshold, 0.0, 1.0))
        corr_thr = float(np.clip(corr_threshold, 0.0, 1.0))

        selected = [ranked[0]]
        for name in ranked[1:]:
            if len(selected) >= max_k:
                break

            pred_new = oof_preds.get(str(name))
            if pred_new is None:
                selected.append(str(name))
                continue

            pred_new = np.asarray(pred_new)
            redundant = False
            for prev_name in selected:
                pred_prev = oof_preds.get(str(prev_name))
                if pred_prev is None:
                    continue
                pred_prev = np.asarray(pred_prev)
                valid = (pred_new != -1) & (pred_prev != -1)
                if int(np.sum(valid)) < 5:
                    continue

                overlap = float(np.mean(pred_new[valid] == pred_prev[valid]))
                if overlap > overlap_thr:
                    redundant = True
                    break

                correct_new = (pred_new[valid] == y_arr[valid]).astype(float)
                correct_prev = (pred_prev[valid] == y_arr[valid]).astype(float)
                corr = 0.0
                if correct_new.size > 1:
                    std_new = float(np.std(correct_new))
                    std_prev = float(np.std(correct_prev))
                    if std_new > 1e-12 and std_prev > 1e-12:
                        corr_val = np.corrcoef(correct_new, correct_prev)[0, 1]
                        corr = float(corr_val) if np.isfinite(corr_val) else 0.0
                    elif np.array_equal(correct_new, correct_prev):
                        corr = 1.0
                if abs(corr) > corr_thr:
                    redundant = True
                    break

            if not redundant:
                selected.append(str(name))

        if len(selected) < min(2, max_k):
            return ranked[:max_k]
        return selected

    def _greedy_ensemble_selection(
        self,
        selected: List[str],
        oof_preds: Dict[str, np.ndarray],
        y: np.ndarray,
        rounds: int,
    ) -> List[str]:
        """Greedy ensemble selection with replacement (B1, Caruana 2004).

        Starting from *selected* candidates, iteratively add the model
        (allowing duplicates) that maximizes majority-vote OOF accuracy
        for *rounds* iterations.  Returns the final bag of model names
        (may contain repeats).
        """
        y_arr = np.asarray(y).ravel()
        n = y_arr.size

        # Build valid mask: positions where all selected have OOF predictions.
        valid = np.ones(n, dtype=bool)
        for name in selected:
            p = oof_preds.get(str(name))
            if p is None:
                return selected
            valid &= np.asarray(p) != -1
        n_valid = int(valid.sum())
        if n_valid < 4:
            return selected

        y_valid = y_arr[valid]
        # Collect prediction vectors for selected candidates.
        pred_vecs: Dict[str, np.ndarray] = {}
        for name in selected:
            pred_vecs[name] = np.asarray(oof_preds[name])[valid]

        # Encode to integers so scipy.stats.mode works (SciPy >= 1.11).
        from sklearn.preprocessing import LabelEncoder as _LE  # type: ignore

        _le = _LE()
        _all_vals = np.concatenate(
            [v.ravel() for v in pred_vecs.values()] + [y_valid.ravel()]
        )
        _le.fit(_all_vals)
        pred_vecs_enc: Dict[str, np.ndarray] = {
            k: _le.transform(v) for k, v in pred_vecs.items()
        }
        y_valid_enc = _le.transform(y_valid)

        from scipy.stats import mode as _scipy_mode  # type: ignore

        def _bag_accuracy(bag: List[str]) -> float:
            mat = np.column_stack([pred_vecs_enc[n] for n in bag])
            majority = _scipy_mode(mat, axis=1, keepdims=False).mode.ravel()
            return float(np.mean(majority == y_valid_enc))

        bag: List[str] = list(selected)
        best_acc = _bag_accuracy(bag)

        for _ in range(int(max(0, rounds))):
            best_add: Optional[str] = None
            best_new_acc = best_acc
            for name in selected:
                trial = bag + [name]
                acc = _bag_accuracy(trial)
                if acc > best_new_acc + 1e-12:
                    best_new_acc = acc
                    best_add = name
            if best_add is None:
                break
            bag.append(best_add)
            best_acc = best_new_acc

        return bag

    def _fit_family_with_flaml(
        self,
        *,
        family_name: str,
        fallback_model: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int,
        scoring: str,
        budget: int,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        fam = str(family_name)
        classifier_spec = DEFAULT_CLASSIFIER_REGISTRY.get(fam)

        # --- Custom FLAML learner path for non-native families ---
        if classifier_spec.tuning_kind is TuningKind.FLAML_CUSTOM:
            custom_specs = _get_flaml_custom_specs()
            tuning_key = str(classifier_spec.tuning_key)
            spec = custom_specs.get(tuning_key)
            if spec is None:
                return fallback_model, fam, float("nan"), float("nan"), 0, {
                    "classification_backend_used": "mnpo_hybrid_sklearn",
                    "mnpo_flaml_fallback_reason": "family_not_supported_by_flaml",
                    "mnpo_selected_family": fam,
                }
            result = self._fit_custom_family_with_flaml(
                family_name=tuning_key,
                spec=spec,
                fallback_model=fallback_model,
                X_train=X_train,
                y_train=y_train,
                seed=seed,
                n_classes=n_classes,
                class_counts=class_counts,
                cv_splits=cv_splits,
                scoring=scoring,
                budget=budget,
            )
            model, model_name, score, std, n_splits, meta = result
            if fam != classifier_spec.name and model_name == f"flaml_{tuning_key}":
                model_name = f"flaml_{fam}"
            meta = dict(meta or {})
            meta["mnpo_selected_family"] = fam
            meta["mnpo_registry_tuning_identity"] = tuning_key
            return model, model_name, score, std, n_splits, meta

        if classifier_spec.tuning_kind is not TuningKind.FLAML_NATIVE:
            return fallback_model, fam, float("nan"), float("nan"), 0, {
                "classification_backend_used": "mnpo_hybrid_sklearn",
                "mnpo_flaml_fallback_reason": "family_not_supported_by_flaml",
                "mnpo_selected_family": fam,
                "mnpo_registry_tuning_identity": None,
            }

        native = str(classifier_spec.tuning_key)

        backend = FLAMLBackend(
            time_budget=int(max(1, budget)),
            estimator_list=(str(native),),
            metric=str(self.flaml_metric),
            n_jobs=int(self.flaml_n_jobs),
            min_n_for_automl=int(self.min_n_for_automl),
            min_n_per_class_for_cv=int(self.min_n_per_class_for_cv),
            min_n_per_class_for_automl=int(self.min_n_per_class_for_automl),
            max_p_over_n_for_automl=int(self.max_p_over_n_for_automl),
        )
        try:
            model, model_name, score, std, n_splits, meta = backend.fit_and_select(
                np.asarray(X_train, dtype=float),
                np.asarray(y_train).ravel(),
                seed=int(seed),
                n_classes=int(n_classes),
                class_counts=np.asarray(class_counts, dtype=int),
                cv_splits=int(cv_splits),
                scoring=str(scoring),
            )
            meta = dict(meta or {})
            meta["mnpo_selected_family"] = str(fam)
            meta["mnpo_registry_tuning_identity"] = native
            return model, model_name, float(score), float(std), int(n_splits), meta
        except Exception as exc:
            return fallback_model, fam, float("nan"), float("nan"), 0, {
                "classification_backend_used": "mnpo_hybrid_sklearn",
                "mnpo_flaml_fallback_reason": str(type(exc).__name__),
                "mnpo_selected_family": fam,
                "mnpo_registry_tuning_identity": native,
            }

    def _fit_tune_first(
        self,
        *,
        candidates: Dict[str, BaseEstimator],
        candidate_names: Sequence[str],
        X_train: np.ndarray,
        y_train: np.ndarray,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int,
        scoring: str,
        regime: str,
        filtered: Sequence[str],
        dropped: Sequence[str],
        registry_fallback_reason: Optional[str],
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        _ = tuple(filtered)
        registry_diagnostics = [
            dict(value) for value in self._last_candidate_registry_diagnostics
        ]
        controls = self._resolve_oracle_controls(n_classes=int(n_classes))
        effective_ensemble = bool(controls["effective_ensemble"])
        effective_k = int(controls["effective_k"])
        include_diversity = bool(controls["include_diversity"])
        behavior_profile = str(controls["behavior_profile"])
        use_val18_compat = bool(controls["use_val18_compat"])

        tuned_models: Dict[str, BaseEstimator] = {}
        tuned_names: Dict[str, str] = {}
        tuned_meta: Dict[str, Dict[str, Any]] = {}
        tuning_scores: Dict[str, Dict[str, Any]] = {}
        for family_name in candidate_names:
            base_model = candidates.get(str(family_name))
            if base_model is None:
                continue
            started = time.perf_counter()
            tuned_model, tuned_name, tuned_score, tuned_std, tuned_n, fam_meta = self._fit_family_with_flaml(
                family_name=str(family_name),
                fallback_model=base_model,
                X_train=np.asarray(X_train, dtype=float),
                y_train=np.asarray(y_train).ravel(),
                seed=int(seed),
                n_classes=int(n_classes),
                class_counts=np.asarray(class_counts, dtype=int),
                cv_splits=int(cv_splits),
                scoring=str(scoring),
                budget=int(self.flaml_time_budget),
            )
            meta = dict(fam_meta or {})
            meta.setdefault("flaml_time_budget", int(self.flaml_time_budget))
            meta["flaml_tuning_time_sec"] = float(max(0.0, time.perf_counter() - started))
            tuned_models[str(family_name)] = tuned_model
            tuned_names[str(family_name)] = str(tuned_name)
            tuned_meta[str(family_name)] = meta
            tuning_scores[str(family_name)] = {
                "score": float(tuned_score),
                "std": float(tuned_std),
                "n_splits": int(tuned_n),
                "model_name": str(tuned_name),
            }

        if not tuned_models:
            raise RuntimeError("tune_first requested but no classifier families were available.")

        self._last_candidates = dict(tuned_models)

        oracle = ClassifierOracle(
            weighting_mode=str(self.oracle_weighting_mode),
            include_robustness=bool(self.oracle_include_robustness),
            include_complexity=bool(self.oracle_include_complexity),
            include_calibration=bool(self.oracle_include_calibration),
            include_worst_class_recall=bool(self.oracle_include_worst_class_recall),
            include_james_stein=bool(self.oracle_include_james_stein),
            complexity_shrinkage=bool(self.oracle_complexity_shrinkage),
            include_cvar=bool(self.oracle_include_cvar),
            cvar_alpha=float(self.oracle_cvar_alpha),
            use_dynamic_complexity=bool(self.oracle_use_dynamic_complexity),
            tuning_meta=tuned_meta,
            enable_hoeffding_racing=bool(self.enable_hoeffding_racing),
            hoeffding_delta=float(self.hoeffding_delta),
            incumbent_early_stopping=bool(self.incumbent_early_stopping),
            candidate_pruning=bool(self.candidate_pruning),
            candidate_pruning_threshold=float(self.candidate_pruning_threshold),
            enable_bbc=bool(self.enable_bbc),
            bbc_bootstrap_rounds=int(self.bbc_bootstrap_rounds),
            bbc_ci_level=float(self.bbc_ci_level),
            n_classes=int(n_classes),
            include_diversity=bool(include_diversity),
            flatten_multiclass_complexity=not use_val18_compat,
            complexity_prior_overrides=dict(self.oracle_complexity_prior_overrides),
        )
        oracle_out = oracle.run(
            candidates=tuned_models,
            candidate_names=list(tuned_models.keys()),
            X=np.asarray(X_train, dtype=float),
            y=np.asarray(y_train).ravel(),
            seed=int(seed),
            cv_splits=int(cv_splits),
            top_k=int(effective_k),
        )
        evaluated_by_oracle = set((oracle_out.get("candidate_stats") or {}).keys())
        for candidate_name in candidate_names:
            _set_registry_evaluation_outcome(
                registry_diagnostics,
                candidate_name=str(candidate_name),
                outcome=(
                    "evaluated" if candidate_name in evaluated_by_oracle else "failed"
                ),
                reason=(
                    None
                    if candidate_name in evaluated_by_oracle
                    else "mnpo_oracle_evaluation_failed"
                ),
            )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in registry_diagnostics
        ]

        ranked_selected = list(oracle_out.get("selected_names") or [])
        if self.oracle_portfolio_diversity:
            selected = self._extract_portfolio(
                dict(oracle_out.get("weights") or {}),
                dict(oracle_out.get("oof_preds") or {}),
                np.asarray(y_train).ravel(),
                k=int(effective_k),
                use_diversity=True,
                overlap_threshold=float(self.oracle_portfolio_overlap_threshold),
                corr_threshold=float(self.oracle_portfolio_corr_threshold),
            )
        else:
            selected = ranked_selected
        selected = [name for name in selected if name in tuned_models] or [next(iter(tuned_models))]

        top_name = str(selected[0])
        top_stats = dict((oracle_out.get("candidate_stats") or {}).get(top_name) or {})
        top_score = float(top_stats.get("bbc_corrected_score", top_stats.get("mean_score", float("nan"))))
        top_std = float(top_stats.get("std_score", float("nan")))
        n_splits = int((oracle_out.get("race_meta") or {}).get("n_splits", 0) or 0)
        weights = dict(oracle_out.get("weights") or {})
        oof_preds_out = dict(oracle_out.get("oof_preds") or {})

        # B1: Greedy ensemble selection with replacement.
        if self.greedy_ensemble and effective_ensemble and len(selected) > 1 and oof_preds_out:
            selected = self._greedy_ensemble_selection(
                selected, oof_preds_out,
                np.asarray(y_train).ravel(),
                rounds=int(self.greedy_ensemble_rounds),
            )

        if effective_ensemble and len(selected) > 1:
            use_soft = self.ensemble_voting_mode == "soft"
            adapter_cls = _SoftVotingPredictAdapter if use_soft else _HardVotingPredictAdapter
            voting_mode = "soft" if use_soft else "hard"
            # For soft voting, supply Nash weights if available.
            ens_weights_list: Optional[List[float]] = None
            if use_soft and weights:
                raw = [float(weights.get(str(name), 0.0)) for name in selected]
                w_sum = sum(raw)
                if w_sum > 1e-12:
                    ens_weights_list = [w / w_sum for w in raw]
            member_records = _ensemble_member_identity_records(
                selected,
                tuned_names=tuned_names,
                tuning_meta_by_family=tuned_meta,
                weights=ens_weights_list,
                enable_svc_probability=False,
            )
            if use_soft:
                disallowed = [
                    str(value["canonical_name"])
                    for value in member_records
                    if ProbabilityKind(str(value["configured_probability_kind"]))
                    not in {
                        ProbabilityKind.NATIVE,
                        ProbabilityKind.CALIBRATED,
                        ProbabilityKind.SCORE_DERIVED,
                    }
                ]
                if disallowed:
                    raise RuntimeError(
                        "soft_vote_member_probability_unavailable:"
                        + ",".join(disallowed)
                    )
            # Build estimator list with unique names for duplicates (B1).
            ens_estimators: List[Tuple[str, BaseEstimator]] = []
            name_counts: Dict[str, int] = {}
            for name in selected:
                cnt = name_counts.get(name, 0)
                label = str(name) if cnt == 0 else f"{name}_{cnt}"
                name_counts[name] = cnt + 1
                ens_estimators.append((label, adapter_cls(tuned_models[str(name)])))
            model = VotingClassifier(
                estimators=ens_estimators,
                voting=voting_mode,
                weights=ens_weights_list,
                n_jobs=self.n_jobs,
            )
            model_name = "tune_first_ensemble_" + "__".join(str(name) for name in selected)
        else:
            model = tuned_models[top_name]
            model_name = f"tune_first_{top_name}"
            member_records = []

        meta = {
            "classification_backend_used": self.name(),
            "classification_regime": str(regime),
            "classification_regime_pool": list(REGIME_POOLS.get(regime, tuple()) or tuple()),
            "classification_regime_dropped_candidates": list(dropped),
            "classification_excluded_candidates_global": list(self.exclude_candidate_names),
            "classification_regime_candidate_exclusions": {
                str(k): sorted(str(v) for v in values)
                for k, values in self.regime_candidate_exclusions.items()
            },
            "classification_complexity_prior_overrides": {
                str(k): float(v) for k, v in self.oracle_complexity_prior_overrides.items()
            },
            "classification_candidate_registry_diagnostics": [
                dict(value) for value in registry_diagnostics
            ],
            "classification_registry_fallback_reason": registry_fallback_reason,
            "mnpo_selected_classifier": str(top_name),
            "mnpo_selected_candidates_ranked": list(ranked_selected),
            "mnpo_selected_candidates": list(selected),
            "mnpo_candidate_weights": {
                str(k): float(v) for k, v in dict(oracle_out.get("weights") or {}).items()
            },
            "mnpo_oracle_weights": {
                str(k): float(v)
                for k, v in dict(oracle_out.get("oracle_weights") or {}).items()
            },
            "mnpo_candidate_stats": dict(oracle_out.get("candidate_stats") or {}),
            "mnpo_race_meta": dict(oracle_out.get("race_meta") or {}),
            "mnpo_diagnostics": self._build_mnpo_diagnostics(
                oracle_out,
                selected=selected,
                ranked_selected=ranked_selected,
                effective_k=int(effective_k),
                behavior_profile=str(behavior_profile),
            ),
            "mnpo_oracle_behavior_profile": str(behavior_profile),
            "mnpo_multiclass_ensemble_auto": bool(effective_ensemble and not self.enable_ensemble),
            "mnpo_multiclass_diversity_enabled": bool(include_diversity),
            "mnpo_multiclass_complexity_flattened": bool(
                (not use_val18_compat)
                and int(n_classes) >= int(_MULTICLASS_COMPLEXITY_PRIOR_THRESHOLD)
            ),
            "mnpo_effective_oracle_k": int(effective_k),
            "mnpo_hpo_mode": "tune_first",
            "mnpo_tune_first_enabled": True,
            "mnpo_tune_first_equal_budget": int(self.flaml_time_budget),
            "mnpo_tune_first_family_meta": {
                str(name): {
                    "model_name": str(tuned_names.get(str(name), name)),
                    "meta": dict(tuned_meta.get(str(name), {}) or {}),
                    "score": float(tuning_scores.get(str(name), {}).get("score", float("nan"))),
                    "std": float(tuning_scores.get(str(name), {}).get("std", float("nan"))),
                    "n_splits": int(tuning_scores.get(str(name), {}).get("n_splits", 0) or 0),
                }
                for name in tuned_models
            },
            "mnpo_portfolio_diversity_enabled": bool(self.oracle_portfolio_diversity),
            "mnpo_portfolio_overlap_threshold": float(self.oracle_portfolio_overlap_threshold),
            "mnpo_portfolio_corr_threshold": float(self.oracle_portfolio_corr_threshold),
            "mnpo_oracle_include_cvar": bool(self.oracle_include_cvar),
            "mnpo_oracle_cvar_alpha": float(self.oracle_cvar_alpha),
            "mnpo_oracle_use_dynamic_complexity": bool(self.oracle_use_dynamic_complexity),
        }
        if member_records:
            meta.update(
                _selection_identity_metadata(
                    backend=self.name(),
                    requested_name="mnpo_ensemble",
                    outward_name="mnpo_ensemble",
                    effective_model_name=str(model_name),
                    canonical_name=None,
                    composite_identity="mnpo_ensemble",
                    members=member_records,
                    fallback_reason=registry_fallback_reason,
                )
            )
        else:
            selected_requested, selected_canonical = _selection_from_diagnostics(
                registry_diagnostics, canonical_name=top_name
            )
            executed_flaml = _executed_flaml_identity(
                dict(tuned_meta.get(str(top_name)) or {})
            )
            meta.update(
                _selection_identity_metadata(
                    backend=self.name(),
                    requested_name=selected_requested,
                    outward_name=top_name,
                    effective_model_name=str(model_name),
                    canonical_name=selected_canonical,
                    selected_flaml_family=(
                        selected_canonical
                        if executed_flaml is not None
                        else None
                    ),
                    executed_tuning_identity=executed_flaml,
                    fallback_reason=registry_fallback_reason,
                )
            )
        return model, str(model_name), float(top_score), float(top_std), int(n_splits), meta

    def _fit_custom_family_with_flaml(
        self,
        *,
        family_name: str,
        spec: Dict[str, Any],
        fallback_model: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int,
        scoring: str,
        budget: int,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        """Run FLAML HPO for a classifier family using a custom learner."""
        fam = str(family_name)
        try:
            from flaml import AutoML  # type: ignore
        except Exception as exc:
            return fallback_model, fam, float("nan"), float("nan"), 0, {
                "classification_backend_used": "mnpo_hybrid_sklearn",
                "mnpo_flaml_fallback_reason": f"flaml_import_error:{type(exc).__name__}",
                "mnpo_selected_family": fam,
            }

        x = np.asarray(X_train, dtype=float)
        y_raw = np.asarray(y_train).ravel()
        counts = np.asarray(class_counts, dtype=int).ravel()

        if counts.size == 0 or int(np.min(counts)) < int(self.min_n_per_class_for_cv):
            return fallback_model, fam, float("nan"), float("nan"), 0, {
                "classification_backend_used": "mnpo_hybrid_sklearn",
                "mnpo_flaml_fallback_reason": "insufficient_class_counts",
                "mnpo_selected_family": fam,
            }

        label_enc = LabelEncoder()
        y = label_enc.fit_transform(y_raw)
        n_splits = int(max(2, min(int(cv_splits), int(np.min(counts)))))
        metric = FLAMLBackend._map_scoring(scoring, self.flaml_metric)

        learner_name = f"tabnetics_{fam}"
        learner_cls = _make_flaml_custom_learner_class(fam, spec, int(seed))

        try:
            automl = AutoML()
            automl.add_learner(learner_name, learner_cls)
            started = time.perf_counter()
            automl.fit(
                x, y,
                task="classification",
                time_budget=int(max(1, budget)),
                estimator_list=[learner_name],
                metric=metric,
                n_jobs=1,
                seed=int(seed),
                eval_method="cv",
                n_splits=int(n_splits),
                verbose=0,
            )
            tuning_time = float(max(0.0, time.perf_counter() - started))

            best_loss = float(getattr(automl, "best_loss", float("nan")))
            best_val = float(1.0 - best_loss) if np.isfinite(best_loss) else float("nan")
            best_config = getattr(automl, "best_config", {})

            # Refit the final model with best config on full training data.
            build_fn = spec["build"]
            best_model = build_fn(int(seed), **best_config)
            best_model.fit(x, y_raw)

            wrapped = _LabelEncodedEstimator(best_model)
            wrapped._label_encoder = label_enc
            wrapped.classes_ = np.asarray(label_enc.classes_)

            meta: Dict[str, Any] = {
                "classification_backend_used": "mnpo_hybrid_flaml_custom",
                "mnpo_selected_family": fam,
                "flaml_custom_learner": learner_name,
                "flaml_best_loss": best_loss,
                "flaml_best_config": dict(best_config or {}),
                "flaml_time_budget": int(budget),
                "flaml_tuning_time_sec": float(tuning_time),
                "flaml_n_trials": int(ClassifierOracle._infer_trial_count({
                    "best_iter": getattr(automl, "best_iter", None),
                    "_track_iter": getattr(automl, "_track_iter", None),
                    "config_history": getattr(automl, "config_history", None),
                }) or 0),
                "flaml_metric": str(metric),
            }
            return wrapped, f"flaml_{fam}", best_val, float("nan"), int(n_splits), meta

        except Exception as exc:
            logger.debug("FLAML custom learner %s failed: %s", fam, exc)
            return fallback_model, fam, float("nan"), float("nan"), 0, {
                "classification_backend_used": "mnpo_hybrid_sklearn",
                "mnpo_flaml_fallback_reason": f"flaml_custom_error:{type(exc).__name__}",
                "mnpo_selected_family": fam,
            }

    def fit_and_select(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        seed: int,
        n_classes: int,
        class_counts: np.ndarray,
        cv_splits: int = 5,
        scoring: str = "balanced_accuracy",
        cv_plan: Optional[
            Sequence[Tuple[Sequence[int], Sequence[int]]]
        ] = None,
    ) -> Tuple[BaseEstimator, str, float, float, int, Dict[str, Any]]:
        x = np.asarray(X_train, dtype=float)
        y = np.asarray(y_train).ravel()
        counts = np.asarray(class_counts, dtype=int).ravel()
        if cv_plan is not None and (self.tune_first or self.use_per_family_flaml):
            raise RuntimeError(
                "non_iid_internal_resampling_unsupported:classification_mnpo_flaml"
            )
        regime, filtered, dropped = self._filtered_candidates_by_regime(
            n_samples=int(x.shape[0]),
            n_features=int(x.shape[1]),
            n_classes=int(n_classes),
        )
        filter_diagnostics = [
            dict(value) for value in self._last_candidate_registry_diagnostics
        ]
        registry_fallback_reason: Optional[str] = None
        if self._candidate_names and not filtered:
            if _diagnostics_require_fail_closed(filter_diagnostics):
                raise ClassifierCandidateAdmissionError(
                    self.name(), filter_diagnostics
                )
            filtered = ["lr"]
            registry_fallback_reason = "known_candidates_filtered_by_policy"

        if counts.size == 0 or int(np.min(counts)) < 2:
            lr = make_logistic_regression(
                random_state=int(seed),
                max_iter=10000,
                solver="lbfgs",
                penalty="l2",
                class_weight="balanced",
            )
            meta = {
                "classification_backend_used": "mnpo_hybrid_fallback",
                "classification_guard_reason": "insufficient_class_counts",
                "classification_regime": str(regime),
                "classification_candidate_registry_diagnostics": filter_diagnostics,
                "classification_registry_fallback_reason": registry_fallback_reason,
            }
            meta.update(
                _selection_identity_metadata(
                    backend="mnpo_hybrid_fallback",
                    requested_name="lr",
                    outward_name="lr",
                    effective_model_name="lr",
                    canonical_name="lr",
                    fallback_reason="insufficient_class_counts",
                )
            )
            return lr, "lr", float("nan"), float("nan"), 0, meta

        allow_tree_models = regime == REGIME_STANDARD
        sk_backend = self._make_sklearn_backend(
            candidate_names=tuple(filtered),
            allow_tree_models=bool(allow_tree_models),
        )
        candidates = sk_backend._build_candidates(X_train=x, y_train=y, seed=int(seed))
        self._last_candidates = dict(candidates)
        registry_diagnostics = _merge_registry_diagnostics(
            filter_diagnostics,
            sk_backend._last_candidate_registry_diagnostics,
        )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in registry_diagnostics
        ]

        candidate_names = [name for name in filtered if name in candidates]
        if not candidate_names:
            if _diagnostics_require_fail_closed(registry_diagnostics):
                raise ClassifierCandidateAdmissionError(
                    self.name(), registry_diagnostics
                )
            fallback_backend = self._make_sklearn_backend(
                candidate_names=("lr",),
                allow_tree_models=bool(allow_tree_models),
            )
            candidates = fallback_backend._build_candidates(
                X_train=x,
                y_train=y,
                seed=int(seed),
            )
            self._last_candidates = dict(candidates)
            candidate_names = ["lr"]
            registry_fallback_reason = (
                "known_requested_candidates_not_constructible"
            )

        # ── tune_first mode: FLAML-tune ALL candidates, then oracle scores tuned models ──
        if self.tune_first and self.use_per_family_flaml:
            return self._fit_tune_first(
                candidates=candidates,
                candidate_names=candidate_names,
                X_train=x,
                y_train=y,
                seed=int(seed),
                n_classes=int(n_classes),
                class_counts=counts,
                cv_splits=int(cv_splits),
                scoring=str(scoring),
                regime=regime,
                filtered=filtered,
                dropped=dropped,
                registry_fallback_reason=registry_fallback_reason,
            )

        controls = self._resolve_oracle_controls(n_classes=int(n_classes))
        behavior_profile = str(controls["behavior_profile"])
        use_val18_compat = bool(controls["use_val18_compat"])
        effective_ensemble = bool(controls["effective_ensemble"])
        effective_k = int(controls["effective_k"])
        include_diversity = bool(controls["include_diversity"])

        oracle = ClassifierOracle(
            weighting_mode=str(self.oracle_weighting_mode),
            include_robustness=bool(self.oracle_include_robustness),
            include_complexity=bool(self.oracle_include_complexity),
            include_calibration=bool(self.oracle_include_calibration),
            include_worst_class_recall=bool(self.oracle_include_worst_class_recall),
            include_james_stein=bool(self.oracle_include_james_stein),
            complexity_shrinkage=bool(self.oracle_complexity_shrinkage),
            include_cvar=bool(self.oracle_include_cvar),
            cvar_alpha=float(self.oracle_cvar_alpha),
            use_dynamic_complexity=bool(self.oracle_use_dynamic_complexity),
            enable_hoeffding_racing=bool(self.enable_hoeffding_racing),
            hoeffding_delta=float(self.hoeffding_delta),
            incumbent_early_stopping=bool(self.incumbent_early_stopping),
            candidate_pruning=bool(self.candidate_pruning),
            candidate_pruning_threshold=float(self.candidate_pruning_threshold),
            enable_bbc=bool(self.enable_bbc),
            bbc_bootstrap_rounds=int(self.bbc_bootstrap_rounds),
            bbc_ci_level=float(self.bbc_ci_level),
            n_classes=int(n_classes),
            include_diversity=bool(include_diversity),
            flatten_multiclass_complexity=not use_val18_compat,
            complexity_prior_overrides=dict(self.oracle_complexity_prior_overrides),
        )
        oracle_out = oracle.run(
            candidates=candidates,
            candidate_names=candidate_names,
            X=x,
            y=y,
            seed=int(seed),
            cv_splits=int(cv_splits),
            top_k=int(effective_k),
            cv_plan=cv_plan,
        )
        evaluated_by_oracle = set((oracle_out.get("candidate_stats") or {}).keys())
        for candidate_name in candidate_names:
            _set_registry_evaluation_outcome(
                registry_diagnostics,
                candidate_name=str(candidate_name),
                outcome=(
                    "evaluated" if candidate_name in evaluated_by_oracle else "failed"
                ),
                reason=(
                    None
                    if candidate_name in evaluated_by_oracle
                    else "mnpo_oracle_evaluation_failed"
                ),
            )
        self._last_candidate_registry_diagnostics = [
            dict(value) for value in registry_diagnostics
        ]

        ranked_selected = list(
            oracle_out.get("selected_names") or [str(candidate_names[0])]
        )
        if self.oracle_portfolio_diversity:
            selected = self._extract_portfolio(
                dict(oracle_out.get("weights") or {}),
                dict(oracle_out.get("oof_preds") or {}),
                np.asarray(y).ravel(),
                k=int(effective_k),
                use_diversity=True,
                overlap_threshold=float(self.oracle_portfolio_overlap_threshold),
                corr_threshold=float(self.oracle_portfolio_corr_threshold),
            )
        else:
            selected = ranked_selected
        selected = [name for name in selected if name in candidates] or [
            str(candidate_names[0])
        ]
        weights = dict(oracle_out.get("weights") or {})
        oof_preds_out = dict(oracle_out.get("oof_preds") or {})

        # B1: Greedy ensemble selection with replacement.
        if self.greedy_ensemble and effective_ensemble and len(selected) > 1 and oof_preds_out:
            selected = self._greedy_ensemble_selection(
                selected, oof_preds_out,
                np.asarray(y).ravel(),
                rounds=int(self.greedy_ensemble_rounds),
            )

        top_name = str(selected[0])
        top_model = candidates[top_name]
        top_stats = dict((oracle_out.get("candidate_stats") or {}).get(top_name) or {})
        top_score = float(top_stats.get("bbc_corrected_score", top_stats.get("mean_score", float("nan"))))
        top_std = float(top_stats.get("std_score", float("nan")))
        n_splits = int((oracle_out.get("race_meta") or {}).get("n_splits", 0) or 0)

        model: BaseEstimator = top_model
        model_name = f"mnpo_{top_name}"
        hpo_meta: Dict[str, Any] = {}
        member_records: List[Dict[str, Any]] = []

        if self.use_per_family_flaml:
            budgets = self._per_family_budget(weights, selected)
            if effective_ensemble and len(selected) > 1:
                use_soft = self.ensemble_voting_mode == "soft"
                adapter_cls = _SoftVotingPredictAdapter if use_soft else _HardVotingPredictAdapter
                voting_mode = "soft" if use_soft else "hard"
                # Deduplicate families for FLAML tuning (greedy selection
                # may introduce repeats via B1).
                unique_families = list(dict.fromkeys(selected))
                tuned_by_family: Dict[str, BaseEstimator] = {}
                ens_meta: Dict[str, Any] = {}
                for fam in unique_families:
                    fam_model = candidates[fam]
                    budget = int(budgets.get(fam, max(15, int(self.flaml_time_budget // max(1, len(unique_families))))))
                    tuned_model, tuned_name, _, _, _, fam_meta = self._fit_family_with_flaml(
                        family_name=str(fam),
                        fallback_model=fam_model,
                        X_train=x,
                        y_train=y,
                        seed=int(seed),
                        n_classes=int(n_classes),
                        class_counts=counts,
                        cv_splits=int(cv_splits),
                        scoring=str(scoring),
                        budget=int(budget),
                    )
                    tuned_by_family[fam] = tuned_model
                    ens_meta[str(fam)] = {
                        "model_name": str(tuned_name),
                        "meta": dict(fam_meta or {}),
                        "budget": int(budget),
                    }
                # Build estimator list with unique names for duplicates.
                estimators: List[Tuple[str, BaseEstimator]] = []
                name_counts: Dict[str, int] = {}
                for fam in selected:
                    cnt = name_counts.get(fam, 0)
                    label = str(fam) if cnt == 0 else f"{fam}_{cnt}"
                    name_counts[fam] = cnt + 1
                    estimators.append((label, adapter_cls(tuned_by_family[fam])))
                # For soft voting, supply Nash weights if available.
                ens_weights_list: Optional[List[float]] = None
                if use_soft and weights:
                    raw = [float(weights.get(str(f), 0.0)) for f in selected]
                    w_sum = sum(raw)
                    if w_sum > 1e-12:
                        ens_weights_list = [w / w_sum for w in raw]
                member_records = _ensemble_member_identity_records(
                    selected,
                    tuned_names={
                        str(family): str(payload.get("model_name", family))
                        for family, payload in ens_meta.items()
                    },
                    tuning_meta_by_family={
                        str(family): dict(payload.get("meta") or {})
                        for family, payload in ens_meta.items()
                    },
                    weights=ens_weights_list,
                    enable_svc_probability=False,
                )
                if use_soft:
                    disallowed = [
                        str(value["canonical_name"])
                        for value in member_records
                        if ProbabilityKind(str(value["configured_probability_kind"]))
                        not in {
                            ProbabilityKind.NATIVE,
                            ProbabilityKind.CALIBRATED,
                            ProbabilityKind.SCORE_DERIVED,
                        }
                    ]
                    if disallowed:
                        raise RuntimeError(
                            "soft_vote_member_probability_unavailable:"
                            + ",".join(disallowed)
                        )
                model = VotingClassifier(
                    estimators=estimators,
                    voting=voting_mode,
                    weights=ens_weights_list,
                    n_jobs=self.n_jobs,
                )
                model_name = "mnpo_ensemble_" + "__".join(str(f) for f in selected)
                hpo_meta = {
                    "mnpo_hpo_mode": "per_family_ensemble",
                    "mnpo_hpo_by_family": ens_meta,
                }
            else:
                budget = int(budgets.get(top_name, self.flaml_time_budget))
                tuned_model, tuned_name, tuned_score, tuned_std, tuned_n, tuned_meta = self._fit_family_with_flaml(
                    family_name=top_name,
                    fallback_model=top_model,
                    X_train=x,
                    y_train=y,
                    seed=int(seed),
                    n_classes=int(n_classes),
                    class_counts=counts,
                    cv_splits=int(cv_splits),
                    scoring=str(scoring),
                    budget=int(budget),
                )
                model = tuned_model
                model_name = str(tuned_name)
                if np.isfinite(tuned_score):
                    top_score = float(tuned_score)
                if np.isfinite(tuned_std):
                    top_std = float(tuned_std)
                if int(tuned_n) > 0:
                    n_splits = int(tuned_n)
                hpo_meta = {
                    "mnpo_hpo_mode": "per_family_single",
                    "mnpo_hpo_budget": int(budget),
                    "mnpo_hpo_meta": dict(tuned_meta or {}),
                }

        meta = {
            "classification_backend_used": self.name(),
            "classification_regime": str(regime),
            "classification_regime_pool": list(REGIME_POOLS.get(regime, tuple()) or tuple()),
            "classification_regime_dropped_candidates": list(dropped),
            "classification_excluded_candidates_global": list(self.exclude_candidate_names),
            "classification_regime_candidate_exclusions": {
                str(k): sorted(str(v) for v in values)
                for k, values in self.regime_candidate_exclusions.items()
            },
            "classification_complexity_prior_overrides": {
                str(k): float(v) for k, v in self.oracle_complexity_prior_overrides.items()
            },
            "classification_candidate_registry_diagnostics": [
                dict(value) for value in registry_diagnostics
            ],
            "classification_registry_fallback_reason": registry_fallback_reason,
            "mnpo_selected_classifier": str(top_name),
            "mnpo_selected_candidates_ranked": list(ranked_selected),
            "mnpo_selected_candidates": list(selected),
            "mnpo_candidate_weights": {str(k): float(v) for k, v in weights.items()},
            "mnpo_oracle_weights": {
                str(k): float(v)
                for k, v in dict(oracle_out.get("oracle_weights") or {}).items()
            },
            "mnpo_candidate_stats": dict(oracle_out.get("candidate_stats") or {}),
            "mnpo_race_meta": dict(oracle_out.get("race_meta") or {}),
            "mnpo_diagnostics": self._build_mnpo_diagnostics(
                oracle_out,
                selected=selected,
                ranked_selected=ranked_selected,
                effective_k=int(effective_k),
                behavior_profile=str(behavior_profile),
            ),
            "mnpo_oracle_behavior_profile": str(behavior_profile),
            "mnpo_multiclass_ensemble_auto": bool(effective_ensemble and not self.enable_ensemble),
            "mnpo_multiclass_diversity_enabled": bool(include_diversity),
            "mnpo_multiclass_complexity_flattened": bool(
                (not use_val18_compat)
                and int(n_classes) >= int(_MULTICLASS_COMPLEXITY_PRIOR_THRESHOLD)
            ),
            "mnpo_effective_oracle_k": int(effective_k),
            "mnpo_portfolio_diversity_enabled": bool(self.oracle_portfolio_diversity),
            "mnpo_portfolio_overlap_threshold": float(self.oracle_portfolio_overlap_threshold),
            "mnpo_portfolio_corr_threshold": float(self.oracle_portfolio_corr_threshold),
            "mnpo_oracle_include_cvar": bool(self.oracle_include_cvar),
            "mnpo_oracle_cvar_alpha": float(self.oracle_cvar_alpha),
            "mnpo_oracle_use_dynamic_complexity": bool(self.oracle_use_dynamic_complexity),
        }
        meta.update(hpo_meta)
        if member_records:
            meta.update(
                _selection_identity_metadata(
                    backend=self.name(),
                    requested_name="mnpo_ensemble",
                    outward_name="mnpo_ensemble",
                    effective_model_name=str(model_name),
                    canonical_name=None,
                    composite_identity="mnpo_ensemble",
                    members=member_records,
                    fallback_reason=registry_fallback_reason,
                )
            )
        else:
            selected_requested, selected_canonical = _selection_from_diagnostics(
                registry_diagnostics, canonical_name=top_name
            )
            executed_flaml = _executed_flaml_identity(
                dict(hpo_meta.get("mnpo_hpo_meta") or {})
            )
            meta.update(
                _selection_identity_metadata(
                    backend=self.name(),
                    requested_name=selected_requested,
                    outward_name=top_name,
                    effective_model_name=str(model_name),
                    canonical_name=selected_canonical,
                    selected_flaml_family=(
                        selected_canonical
                        if executed_flaml is not None
                        else None
                    ),
                    executed_tuning_identity=executed_flaml,
                    fallback_reason=registry_fallback_reason,
                )
            )
        return model, str(model_name), float(top_score), float(top_std), int(n_splits), meta
