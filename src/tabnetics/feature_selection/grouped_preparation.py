"""Identity/configuration seam for opt-in grouped selector preparation."""

from numbers import Real

import numpy as np
import pandas as pd

from .grouped_correlation import _ids, _integer, _matrix


def validate_correlation_options(mode, block_size, minimum, min_class, protected):
    if mode not in {"legacy", "grouped"}:
        raise ValueError("correlation_mode_must_be_legacy_or_grouped")
    return (
        mode,
        _integer(block_size, "correlation_block_size", 1),
        _integer(minimum, "correlation_min_representatives", 2),
        _integer(min_class, "correlation_min_class_count", 2),
        _ids(protected, len(protected)),
    )


def resolve_feature_ids(X, feature_ids=None):
    """No positional IDs invented; explicit and named schemas must agree."""
    if np.ma.isMaskedArray(X):
        raise ValueError("grouped_correlation_masked_features_unsupported")
    shape = _matrix(X).shape
    named = _ids(tuple(X.columns), shape[1]) if isinstance(X, pd.DataFrame) else None
    if feature_ids is None:
        if named is None:
            raise ValueError("grouped_correlation_requires_explicit_feature_ids")
        return named
    resolved = _ids(feature_ids, shape[1])
    if named is not None and resolved != named:
        raise ValueError("grouped_correlation_explicit_dataframe_ids_conflict")
    return resolved


def correlation_policy(selector):
    validate_correlation_options(
        selector.correlation_mode,
        selector.correlation_block_size,
        selector.correlation_min_representatives,
        selector.correlation_min_class_count,
        selector.correlation_protected_feature_ids,
    )
    threshold = selector.correlation_threshold
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or not 0 < threshold <= 1
    ):
        raise ValueError("threshold_must_be_finite_in_0_1")
    if selector.problem_type not in {"classification", "regression"}:
        raise ValueError("problem_type_must_be_classification_or_regression")
    return (
        selector.correlation_mode,
        selector.problem_type,
        selector.correlation_threshold,
        selector.correlation_block_size,
        selector.correlation_min_representatives,
        selector.correlation_min_class_count,
        tuple(selector.correlation_protected_feature_ids),
    )


def transform_selected(selector, X, feature_ids):
    if getattr(selector, "_grouped_policy_", None) != correlation_policy(selector):
        raise RuntimeError("grouped_correlation_policy_changed_requires_refit")
    ids = resolve_feature_ids(X, feature_ids)
    fitted_ids = selector._grouped_input_feature_ids_
    if fitted_ids is None or set(ids) != set(fitted_ids):
        raise ValueError("grouped_selector_transform_feature_identity_mismatch")
    positions = {name: i for i, name in enumerate(ids)}
    selected = [positions[fitted_ids[i]] for i in selector.selected_features_indices_]
    # resolve_feature_ids already checked the finite numeric contract. Preserve
    # the original dtype/values here, just like FeatureSelector.fit_transform;
    # converting large integers to float64 would silently change raw replay.
    return np.asarray(X)[:, selected]
