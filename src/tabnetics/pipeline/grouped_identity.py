"""Supplied feature identity and fixed-map attestation for grouped pipelines."""

import hashlib
import json
from dataclasses import asdict, dataclass
from numbers import Real
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

from tabnetics.feature_selection.grouped_correlation import GroupedCorrelationFit, _ids
from tabnetics.feature_selection.grouped_preparation import (
    correlation_policy,
    validate_correlation_options,
)

CORRELATION_FIELDS = (
    "correlation_mode",
    "correlation_threshold",
    "correlation_block_size",
    "correlation_min_representatives",
    "correlation_min_class_count",
    "correlation_protected_feature_ids",
)


def grouped_options(config):
    """Validate the single public option authority, including nested conflict."""
    options = {key: getattr(config, "fs_" + key) for key in CORRELATION_FIELDS}
    validate_correlation_options(
        options["correlation_mode"],
        options["correlation_block_size"],
        options["correlation_min_representatives"],
        options["correlation_min_class_count"],
        options["correlation_protected_feature_ids"],
    )
    threshold = options["correlation_threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or not 0 < threshold <= 1
    ):
        raise ValueError("grouped_threshold_must_be_finite_in_0_1")
    nested = getattr(config, "fs_config", None)
    nested_mode = (
        nested.get("correlation_mode", "legacy")
        if isinstance(nested, dict)
        else getattr(nested, "correlation_mode", "legacy")
    )
    if nested_mode == "grouped" and options["correlation_mode"] != "grouped":
        raise ValueError("nested_fs_config_grouped_conflicts_with_fs_correlation_mode")
    return options


def validate_grouped_input(X, feature_ids=None, *, allow_missing=True):
    """Require supplied IDs before conversion; retain numeric missing values."""
    if np.ma.isMaskedArray(X) or sparse.issparse(X):
        raise ValueError("grouped_requires_dense_unmasked_numeric_input")
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.dtype.kind not in "biuf":
        raise ValueError("grouped_requires_dense_numeric_input")
    if np.isinf(arr).any() or (not allow_missing and not np.isfinite(arr).all()):
        raise ValueError("grouped_nonfinite_input")
    named = (
        _ids(tuple(X.columns), arr.shape[1]) if isinstance(X, pd.DataFrame) else None
    )
    if feature_ids is None:
        if named is None:
            raise ValueError("grouped_requires_supplied_feature_ids_or_named_frame")
        ids = named
    else:
        ids = _ids(feature_ids, arr.shape[1])
        if named is not None and named != ids:
            raise ValueError("grouped_explicit_dataframe_ids_conflict")
    return X if named is not None else pd.DataFrame(arr, columns=ids)


def checked_indices(values, width, *, name, output_width=None):
    if not isinstance(values, np.ndarray) and any(
        isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
        for i in values
    ):
        raise ValueError("grouped_invalid_integer_map:" + name)
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError("grouped_invalid_integer_map:" + name)
    result = tuple(int(i) for i in arr)
    if len(set(result)) != len(result) or any(i < 0 or i >= width for i in result):
        raise ValueError("grouped_invalid_map:" + name)
    if output_width is not None and len(result) != output_width:
        raise ValueError("grouped_map_width_mismatch:" + name)
    return result


def mapped_ids(ids, indices, *, name, output_width=None):
    return tuple(
        ids[i]
        for i in checked_indices(
            indices, len(ids), name=name, output_width=output_width
        )
    )


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True)
class GroupedIdentity:
    version: str
    origin: str
    input_feature_ids: tuple
    model_input_feature_ids: tuple
    selector_input_feature_ids: tuple
    selected_feature_ids: tuple
    prefilter_indices: tuple
    variance_keep_indices: tuple
    selected_indices: tuple
    fitted_policy: tuple
    requested_protected_feature_ids: tuple = ()
    protected_removed_by_rank: int = 0
    protected_removed_by_variance: int = 0

    def __post_init__(self):
        if self.version != "tabnetics_grouped_identity_v1" or self.origin != "supplied":
            raise ValueError("grouped_identity_version_or_origin_invalid")
        for name in (
            "input_feature_ids",
            "model_input_feature_ids",
            "selector_input_feature_ids",
            "selected_feature_ids",
            "requested_protected_feature_ids",
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple) or _ids(values, len(values)) != values:
                raise ValueError("grouped_identity_ids_invalid:" + name)
        if self.input_feature_ids != self.model_input_feature_ids:
            raise ValueError("grouped_source_model_identity_mismatch")
        if any(
            not isinstance(getattr(self, key), tuple)
            for key in (
                "prefilter_indices",
                "variance_keep_indices",
                "selected_indices",
            )
        ):
            raise ValueError("grouped_identity_maps_must_be_immutable")
        p = checked_indices(
            self.prefilter_indices, len(self.model_input_feature_ids), name="P"
        )
        v = checked_indices(self.variance_keep_indices, len(p), name="V")
        s = checked_indices(self.selected_indices, len(v), name="S")
        if (
            tuple(self.model_input_feature_ids[p[i]] for i in v)
            != self.selector_input_feature_ids
            or tuple(self.selector_input_feature_ids[i] for i in s)
            != self.selected_feature_ids
        ):
            raise ValueError("grouped_identity_map_schema_mismatch")
        if not isinstance(self.fitted_policy, tuple) or len(self.fitted_policy) != 7:
            raise ValueError("grouped_identity_policy_invalid")
        if not isinstance(self.fitted_policy[-1], tuple):
            raise TypeError("grouped_identity_policy_must_be_immutable")
        fields = (
            "correlation_mode",
            "problem_type",
            "correlation_threshold",
            "correlation_block_size",
            "correlation_min_representatives",
            "correlation_min_class_count",
            "correlation_protected_feature_ids",
        )
        if (
            correlation_policy(SimpleNamespace(**dict(zip(fields, self.fitted_policy))))
            != self.fitted_policy
            or self.fitted_policy[0] != "grouped"
        ):
            raise ValueError("grouped_identity_policy_invalid")
        requested = set(self.requested_protected_feature_ids)
        if not requested.issubset(self.input_feature_ids):
            raise ValueError("grouped_unknown_protected_feature_ids")
        pre_ids = {self.model_input_feature_ids[i] for i in p}
        expected_counts = (
            len(requested - pre_ids),
            len((requested & pre_ids) - set(self.selector_input_feature_ids)),
        )
        for name, expected in zip(
            ("protected_removed_by_rank", "protected_removed_by_variance"),
            expected_counts,
        ):
            count = getattr(self, name)
            if type(count) is not int or count != expected:
                raise ValueError("grouped_identity_protection_count_invalid")
        if set(self.fitted_policy[-1]) != requested.intersection(
            self.selector_input_feature_ids
        ):
            raise ValueError("grouped_identity_protected_policy_mismatch")

    def to_record(self):
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_record(cls, record):
        data = dict(record)
        for key in (
            "input_feature_ids",
            "model_input_feature_ids",
            "selector_input_feature_ids",
            "selected_feature_ids",
            "prefilter_indices",
            "variance_keep_indices",
            "selected_indices",
            "fitted_policy",
            "requested_protected_feature_ids",
        ):
            data[key] = tuple(data[key])
        policy = list(data["fitted_policy"])
        policy[-1] = tuple(policy[-1])
        data["fitted_policy"] = tuple(policy)
        result = cls(**data)
        if (
            result.version != "tabnetics_grouped_identity_v1"
            or result.origin != "supplied"
        ):
            raise ValueError("grouped_identity_version_or_origin_invalid")
        return result

    def aggregate_record(self):
        return {
            "schema_version": self.version,
            "origin": self.origin,
            "named_inference_required": True,
            "input_schema_sha256": _digest(self.input_feature_ids),
            "model_schema_sha256": _digest(self.model_input_feature_ids),
            "selector_schema_sha256": _digest(self.selector_input_feature_ids),
            "selected_schema_sha256": _digest(self.selected_feature_ids),
            "prefilter_map_sha256": _digest(self.prefilter_indices),
            "variance_map_sha256": _digest(self.variance_keep_indices),
            "selected_map_sha256": _digest(self.selected_indices),
            "fitted_policy_sha256": _digest(self.fitted_policy),
            "identity_sha256": _digest(self.to_record()),
            "n_input_features": len(self.input_feature_ids),
            "n_selector_features": len(self.selector_input_feature_ids),
            "n_selected_features": len(self.selected_feature_ids),
            "protected_removed_by_rank": self.protected_removed_by_rank,
            "protected_removed_by_variance": self.protected_removed_by_variance,
            "fit_boundary": "selector_input",
            "whole_pipeline_nested": False,
        }


def grouped_base_selector(selector):
    return getattr(selector, "base_selector", None) or selector


def build_grouped_identity(
    runtime, *, input_feature_ids, model_input_feature_ids, protected_feature_ids=()
):
    source = _ids(input_feature_ids, runtime.n_input_features)
    model_ids = _ids(model_input_feature_ids, len(source))
    if source != model_ids:
        raise ValueError("grouped_source_model_identity_mismatch")
    p = checked_indices(runtime.prefilter_indices, len(model_ids), name="P")
    v = checked_indices(runtime.variance_keep_indices, len(p), name="V")
    selector_ids = tuple(model_ids[p[i]] for i in v)
    base = grouped_base_selector(runtime.selector)
    if getattr(base, "_fit_correlation_mode", None) != "grouped":
        raise ValueError("grouped_selector_not_fitted")
    policy = correlation_policy(base)
    if policy != getattr(base, "_grouped_policy_", None):
        raise ValueError("grouped_fitted_policy_mismatch")
    if selector_ids != getattr(base, "_grouped_input_feature_ids_", None):
        raise ValueError("grouped_selector_input_identity_mismatch")
    kernel = getattr(base, "correlation_prefilter_fit_", None)
    result = getattr(base, "selection_result_", None)
    if not isinstance(kernel, GroupedCorrelationFit) or result is None:
        raise ValueError("grouped_kernel_fitted_state_missing")
    low_variance = result.eliminated_features.get("low_variance", ())
    removed = (
        set(checked_indices(low_variance, len(selector_ids), name="selector_variance"))
        if len(low_variance)
        else set()
    )
    if kernel.feature_ids != tuple(
        name for i, name in enumerate(selector_ids) if i not in removed
    ):
        raise ValueError("grouped_kernel_feature_identity_mismatch")
    kernel_policy = (
        "grouped",
        kernel.problem_type,
        kernel.threshold,
        kernel.block_size,
        kernel.min_representatives,
        kernel.min_class_count,
        tuple(
            name
            for name in base.correlation_protected_feature_ids
            if name in kernel.feature_ids
        ),
    )
    if kernel_policy[:-1] != policy[:-1] or kernel.protected_ids != tuple(
        sorted(kernel_policy[-1])
    ):
        raise ValueError("grouped_kernel_policy_mismatch")
    diagnostics = result.config.get("correlation_prefilter", {})
    for key, value in kernel.diagnostics().items():
        if key != "scope" and diagnostics.get(key) != value:
            raise ValueError("grouped_kernel_diagnostics_mismatch")
    s = checked_indices(
        runtime.selector.get_selected_features_indices(), len(selector_ids), name="S"
    )
    base_s = checked_indices(
        base.get_selected_features_indices(), len(selector_ids), name="base_S"
    )
    if any(selector_ids[i] not in kernel.selected_ids for i in base_s):
        raise ValueError("grouped_final_selection_outside_kernel_retained_ids")
    if not set(s).issubset(base_s):
        raise ValueError("grouped_cap_not_subset_of_fitted_selection")
    protected = set(_ids(protected_feature_ids, len(protected_feature_ids)))
    if not protected.issubset(source):
        raise ValueError("grouped_unknown_protected_feature_ids")
    pre_ids = {model_ids[i] for i in p}
    return GroupedIdentity(
        "tabnetics_grouped_identity_v1",
        "supplied",
        source,
        model_ids,
        selector_ids,
        tuple(selector_ids[i] for i in s),
        p,
        v,
        s,
        policy,
        tuple(protected_feature_ids),
        len(protected - pre_ids),
        len((protected & pre_ids) - set(selector_ids)),
    )


def validate_grouped_runtime(runtime, source_schema=None, model_input_schema=None):
    record = getattr(runtime, "grouped_identity", None)
    base = grouped_base_selector(runtime.selector)
    requested = getattr(base, "correlation_mode", "legacy") == "grouped"
    fitted = getattr(base, "_fit_correlation_mode", None) == "grouped"
    if record is None:
        if requested or fitted:
            raise ValueError("grouped_runtime_missing_identity")
        return None
    if not isinstance(record, GroupedIdentity) or not requested or not fitted:
        raise ValueError("grouped_runtime_identity_mode_mismatch")
    actual = build_grouped_identity(
        runtime,
        input_feature_ids=record.input_feature_ids,
        model_input_feature_ids=record.model_input_feature_ids,
        protected_feature_ids=record.requested_protected_feature_ids,
    )
    expected = record.to_record()
    observed = actual.to_record()
    if observed != expected:
        raise ValueError("grouped_runtime_fitted_identity_mismatch")
    for schema, ids in (
        (source_schema, record.input_feature_ids),
        (model_input_schema, record.model_input_feature_ids),
    ):
        if schema is not None and tuple(schema.feature_names) != ids:
            raise ValueError("grouped_runtime_schema_mismatch")
    return record
