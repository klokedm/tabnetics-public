"""Explicit task and metric contracts. Classification stays on DFFSClassifier."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

from tabnetics.datasets.schema import DatasetSchema, FeatureRole

from .resampling import (
    FitResamplingContext,
    coerce_sample_weights,
    ensure_fit_resampling_context,
    typed_scalar_key,
)


class TaskError(ValueError):
    """Machine-readable reason suitable for recording failed task attempts."""

    def __init__(self, reason: str, **details):
        self.reason = reason
        self.details = details
        super().__init__(f"{reason}: {details}")

    def to_dict(self):
        return {"status": "unsupported", "reason": self.reason, **self.details}


@dataclass(frozen=True)
class MetricSpec:
    name: str
    direction: Literal["minimize", "maximize"]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    target: str
    models: tuple[str, ...]
    metrics: tuple[MetricSpec, ...]
    dependencies: tuple[str, ...] = ("numpy", "scikit-learn")

    def metric(self, name: str) -> MetricSpec:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise TaskError("unsupported_metric", task=self.name, metric=str(name))

    def check_model(self, model: str):
        if model not in self.models:
            raise TaskError("unsupported_model", task=self.name, model=str(model))

    def validate_target(self, y):
        if self.name == "survival":
            if not isinstance(y, SurvivalTarget):
                raise TaskError("explicit_duration_and_event_required")
            return y
        if self.name == "classification":
            labels = np.asarray(y)
            if np.ma.isMaskedArray(y) or labels.ndim != 1 or pd.isna(labels).any():
                raise TaskError("invalid_classification_target")
            check_classification_targets(labels)
            return labels
        return numeric_target(y)


TASKS = MappingProxyType(
    {
        "classification": TaskSpec(
            "classification",
            "class_label",
            ("dffs",),
            (
                MetricSpec("accuracy", "maximize"),
                MetricSpec("roc_auc", "maximize"),
                MetricSpec("log_loss", "minimize"),
            ),
        ),
        "regression": TaskSpec(
            "regression",
            "finite_real",
            ("ridge", "elastic_net", "tree"),
            (
                MetricSpec("mae", "minimize"),
                MetricSpec("mse", "minimize"),
                MetricSpec("rmse", "minimize"),
                MetricSpec("r2", "maximize"),
            ),
        ),
        "survival": TaskSpec(
            "survival",
            "right_censored_duration_and_event",
            ("cox", "cox_quadratic"),
            (MetricSpec("concordance", "maximize"), MetricSpec("brier", "minimize")),
            dependencies=("numpy", "scipy", "scikit-learn"),
        ),
    }
)
__tabnetics_execution_isolated_state__ = {
    "TASKS": {"provider": "clean_isolated_reference_v1", "dependencies": ()}
}


def get_task(name: str) -> TaskSpec:
    if name not in TASKS:
        raise TaskError("unsupported_task", task=str(name))
    return TASKS[name]


def numeric_target(y):
    # Reject numeric-looking strings, booleans and implicitly flattened matrices.
    a = np.asarray(y)
    if (
        np.ma.isMaskedArray(y)
        or a.ndim != 1
        or a.size == 0
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise TaskError("expected_finite_numeric_vector")
    return a.astype(float, copy=False)


@dataclass(frozen=True, eq=False)
class SurvivalTarget:
    """Positive observed times with explicit 1=event and 0=right censored."""

    duration: np.ndarray
    event: np.ndarray
    row_ids: tuple = field(init=False, default=())

    def __post_init__(self):
        duration = numeric_target(self.duration).copy()
        if not np.all(duration > 0):
            raise TaskError("nonpositive_duration")
        status = np.asarray(self.event)
        if (
            np.ma.isMaskedArray(self.event)
            or status.shape != duration.shape
            or status.dtype.kind not in "biuf"
            or not np.isin(status, [0, 1]).all()
        ):
            raise TaskError("expected_aligned_binary_event_vector")
        for field_value in (self.duration, self.event):
            if isinstance(field_value, pd.Series):
                ids = tuple(field_value.index)
                if self.row_ids and _row_keys(ids) != _row_keys(self.row_ids):
                    raise TaskError("row_identity_mismatch")
                object.__setattr__(self, "row_ids", ids)
        event = status.astype(bool)
        duration.flags.writeable = event.flags.writeable = False
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "event", event)

    def __len__(self):
        return len(self.duration)

    def take(self, indices):
        positions = list(indices)
        duration, event = self.duration[positions], self.event[positions]
        if self.row_ids:
            ids = [self.row_ids[i] for i in positions]
            return SurvivalTarget(
                pd.Series(duration, index=ids), pd.Series(event, index=ids)
            )
        return SurvivalTarget(duration, event)


def _row_keys(values):
    return tuple(typed_scalar_key(i) for i in values)


def _outcome_weights(values, n):
    """Validate metadata and shape before the common weight coercer flattens arrays."""
    if np.ma.is_masked(values):
        raise TaskError("masked_weights_unsupported")
    raw = np.asarray(values)
    if raw.shape != (n,) or not n or raw.dtype.kind not in "iuf":
        raise TaskError("expected_weight_vector")
    return coerce_sample_weights(values, n_rows=n, require_positive_mass=True)


def metric_weights(y, sample_weight, prediction=None):
    """Bind labeled predictions and weights to target rows before stripping labels."""
    n = len(y)
    if isinstance(y, pd.Series):
        ids = tuple(y.index)
    elif isinstance(y, SurvivalTarget):
        ids = y.row_ids
    else:
        ids = ()
    if ids and len(set(_row_keys(ids))) != n:
        raise TaskError("duplicate_row_ids")
    for vector in (prediction, sample_weight):
        if isinstance(vector, pd.Series) and _row_keys(vector.index) != _row_keys(
            ids or range(n)
        ):
            raise TaskError("row_identity_mismatch")
    if sample_weight is None:
        return np.ones(n)
    return np.asarray(_outcome_weights(sample_weight, n))


def task_context(X, y, context, sample_weight):
    """Bind labeled rows, resolve one weight vector, preserve protected split metadata."""
    n = len(y)
    if sparse.issparse(X):
        raise TaskError("sparse_outcome_input_unsupported")
    if np.ma.isMaskedArray(X):
        raise TaskError("masked_predictors_unsupported")
    if len(X) != n:
        raise TaskError("row_count_mismatch")
    if context is None and isinstance(X, pd.DataFrame):
        context = FitResamplingContext.iid(n, row_ids=tuple(X.index))
    context = ensure_fit_resampling_context(context, n_rows=n)
    for vector in (X, y, sample_weight):
        if isinstance(vector, (pd.Series, pd.DataFrame)) and _row_keys(
            vector.index
        ) != _row_keys(context.row_ids):
            raise TaskError("row_identity_mismatch")
    if (
        isinstance(y, SurvivalTarget)
        and y.row_ids
        and _row_keys(y.row_ids) != _row_keys(context.row_ids)
    ):
        raise TaskError("row_identity_mismatch")
    if context.policy.stratified or context.policy.class_coverage_required:
        raise TaskError(
            "class_policy_for_continuous_outcome", policy=context.policy.kind
        )
    if sample_weight is not None:
        weights = _outcome_weights(sample_weight, n)
        if not weights or (
            context.sample_weights and context.sample_weights != weights
        ):
            raise TaskError("conflicting_or_empty_weights")
        if not context.sample_weights:
            if context.supplied_splits:
                raise TaskError("bind_weights_before_supplying_splits")
            context = replace(context, sample_weights=weights)
    if context.sample_weights and not any(context.sample_weights):
        raise TaskError("zero_training_mass")
    return context


def take_rows(x, index):
    if np.ma.isMaskedArray(x):
        raise TaskError("masked_rows_unsupported")
    if isinstance(x, SurvivalTarget):
        return x.take(index)
    return (
        x.iloc[list(index)]
        if isinstance(x, (pd.DataFrame, pd.Series))
        else np.asarray(x)[list(index)]
    )


def weights_for(context):
    return (
        np.asarray(context.sample_weights)
        if context.sample_weights
        else np.ones(context.n_rows)
    )


def require_numeric_schema(schema):
    allowed = {
        FeatureRole.CONTINUOUS,
        FeatureRole.COUNT,
        FeatureRole.BINARY,
        FeatureRole.ORDINAL,
    }
    if (
        not isinstance(schema, DatasetSchema)
        or not set(schema.feature_roles) <= allowed
    ):
        raise TaskError("dense_numeric_predictors_only")


def _matrix(x, schema):
    if sparse.issparse(x) or np.ma.isMaskedArray(x):
        raise TaskError("dense_numeric_predictors_only")
    require_numeric_schema(schema)
    schema.validate_inference_input(x)
    if isinstance(x, pd.DataFrame):
        if any(dtype.kind not in "biuf" for dtype in x.dtypes):
            raise TaskError("dense_numeric_predictors_only")
        x = x.to_numpy(dtype=float, na_value=np.nan)
    z = np.asarray(x)
    if z.ndim != 2 or not len(z) or z.dtype.kind not in "biuf" or np.isinf(z).any():
        raise TaskError("expected_finite_or_missing_numeric_matrix")
    return z.astype(float, copy=False)


class OutcomeEstimator(BaseEstimator):
    """Shared training-only numeric transform and schema lineage."""

    def _begin_fit(self):
        for key in list(vars(self)):
            if key.endswith("_"):
                delattr(self, key)
        get_task(self.task).check_model(self.model)

    def _design(self, X, context, score):
        schema = self.schema if self.schema is not None else DatasetSchema.from_input(X)
        raw = _matrix(X, schema)
        n, p = raw.shape
        if n != context.n_rows:
            raise TaskError("row_count_mismatch")
        k = self.k if self.k is not None else p
        if (
            isinstance(k, bool)
            or not isinstance(k, (int, np.integer))
            or not 1 <= k <= p
        ):
            raise TaskError("invalid_feature_count", width=p)
        w = weights_for(context)
        if np.count_nonzero(w) < 2:
            raise TaskError("need_two_positive_weight_rows")
        # Learn each mean from observed, positive-weight values. Columns
        # entirely absent on training rows become zero after imputation.
        observed = ~np.isnan(raw)
        mass = w @ observed
        means = np.divide(
            w @ np.where(observed, raw, 0), mass, out=np.zeros(p), where=mass > 0
        )
        centered = np.where(observed, raw - means, 0)
        scales = np.sqrt(np.average(centered**2, axis=0, weights=w))
        scales[scales == 0] = 1
        z = centered / scales
        if not np.isfinite(z).all() or not np.isfinite(scales).all():
            raise TaskError("nonfinite_training_transform")
        selected = np.arange(p)
        if k < p:
            importance = score(z, w)
            if not np.isfinite(importance).all():
                raise TaskError("nonfinite_selection_score")
            selected = np.sort(np.argsort(-np.abs(importance), kind="stable")[:k])
        self.mean_ = means
        self.scale_ = scales
        self.selected_indices_ = selected
        self.schema_ = schema
        self.selected_schema_ = schema.select(
            selected, operation=self.task + "_selection"
        )
        self.n_features_in_ = p
        self.feature_names_in_ = np.array(schema.feature_names, dtype=object)
        self.fit_provenance_ = {
            "task": self.task,
            "model": self.model,
            "source_schema": schema.fingerprint,
            "selected_schema": self.selected_schema_.fingerprint,
            "selected_indices": selected.tolist(),
            "context": context.to_metadata(
                sample_weights_consumed=True,
                sample_weight_usage="preprocessing_selection_and_fit",
            ),
        }
        return z[:, selected], w

    def transform(self, X):
        check_is_fitted(self, "state_")
        z = _matrix(X, self.schema_)
        scaled = (np.where(np.isnan(z), self.mean_, z) - self.mean_) / self.scale_
        if not np.isfinite(scaled).all():
            raise TaskError("nonfinite_inference_transform")
        return scaled[:, self.selected_indices_]

    def _record_fit(self):
        from .bundle import _sha256_json

        self.fit_provenance_["inference_sha256"] = _sha256_json(
            {
                "mean": self.mean_,
                "scale": self.scale_,
                "selected": self.selected_indices_,
                "state": self.state_,
                "interval_radius": getattr(self, "interval_radius_", None),
            }
        )
        return self

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "state_")
        if (
            input_features is not None
            and tuple(input_features) != self.schema_.feature_names
        ):
            raise TaskError("input_feature_mismatch")
        return self.feature_names_in_[self.selected_indices_]

    def to_safe_bundle(self):
        from .outcome_bundle import create_outcome_bundle

        check_is_fitted(self, "state_")
        return create_outcome_bundle(self)
