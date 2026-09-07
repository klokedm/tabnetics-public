"""Opt-in honest OOF stacking of complete, freshly fitted DFFS pipelines.

The singleton regularization/prior are fixed before fitting. OOF loss used to
fit weights is a training diagnostic, never a generalization estimate. Use the
separate outer evaluator to evaluate the complete learning procedure.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib import hash as content_hash
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

from tabnetics.classification.conformance import _label_records

from .estimator import DFFSClassifier
from .resampling import (
    FitResamplingContext,
    ResamplingContractError,
    _time_blocks,
    coerce_sample_weights,
    ensure_fit_resampling_context,
    resolve_cv,
    typed_scalar_key,
)
from .stacking_weights import solve_simplex_weights


@dataclass(frozen=True)
class StackingConfig:
    """Predeclared bounds, not automatically selected hyperparameters.

    Small-n thresholds are engineering guards, not validated HDLSS optima.
    Complete fit caps bound outer pipeline invocations, not their internal CV
    classifier fits. Each member's own configuration controls that inner work.
    """

    baseline_id: str = "baseline"
    prior: str = "baseline"
    n_splits: int = 3
    regularization: float = 0.1
    min_oof_rows: int = 30
    min_effective_rows: float = 20.0
    min_class_rows: int = 3
    temporal_coverage: str = "reject"
    max_members: int = 4
    max_complete_fits: int = 32
    max_iter: int = 300
    tol: float = 1e-9
    epsilon: float = 1e-12

    def __post_init__(self):
        for name, lower, upper in (
            ("n_splits", 2, 10),
            ("min_oof_rows", 2, 1_000_000),
            ("min_class_rows", 1, 1_000_000),
            ("max_members", 1, 16),
            ("max_complete_fits", 1, 10_000),
            ("max_iter", 1, 10_000),
        ):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise TypeError(f"stacking_{name}_requires_integer")
            if not lower <= value <= upper:
                raise ValueError(f"stacking_{name}_out_of_bounds")
            object.__setattr__(self, name, int(value))
        for name in ("regularization", "min_effective_rows", "tol", "epsilon"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"stacking_{name}_requires_finite_positive")
            object.__setattr__(self, name, float(value))
        if self.epsilon >= 1:
            raise ValueError("stacking_epsilon_must_be_less_than_one")
        if not isinstance(self.baseline_id, str) or not self.baseline_id.strip():
            raise ValueError("stacking_baseline_id_requires_nonempty_string")
        if self.prior not in {"baseline", "uniform"}:
            raise ValueError("stacking_unknown_prior")
        if self.temporal_coverage not in {"reject", "forward_prefix"}:
            raise ValueError("stacking_unknown_temporal_coverage")


def _record(value):
    """Strict configuration serialization: no repr of opaque mutable objects."""
    if isinstance(value, Enum):
        return _record(value.value)
    if isinstance(value, np.generic):
        narrowed = value.item()
        if isinstance(narrowed, np.generic):
            raise TypeError("stacking_configuration_scalar_precision_unsupported")
        return _record(narrowed)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return _record(asdict(value))
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _record(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_record(item) for item in value]
    raise ValueError(f"stacking_unhashable_configuration:{type(value).__name__}")


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            _record(value),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _seed(seed, *parts):
    if seed is None:
        seed = 0
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise TypeError("stacking_random_state_requires_integer_or_none")
    return int(_digest([int(seed), *parts])[:8], 16) % (2**31 - 1)


def _take_rows(X, indices):
    positions = np.asarray(indices, dtype=int)
    if hasattr(X, "iloc"):
        return X.iloc[positions].copy()
    return (
        X[positions].copy() if hasattr(X, "shape") else np.asarray(X)[positions].copy()
    )


def _keys(values):
    return tuple(typed_scalar_key(value) for value in values)


@dataclass(frozen=True)
class _PreparedInputs:
    X: object
    y: np.ndarray
    context: FitResamplingContext
    batches: np.ndarray | None
    sample_weight: np.ndarray | None
    row_identity_origin: str


def _prepare_inputs(X, y, sample_weight, resampling_context, batch_labels):
    if (
        np.ma.isMaskedArray(X)
        or np.ma.isMaskedArray(y)
        or np.ma.isMaskedArray(sample_weight)
    ):
        raise ValueError("stacking_masked_targets_or_weights_unsupported")
    y = np.asarray(y)
    shape = getattr(X, "shape", np.shape(X))
    if len(shape) != 2 or y.ndim != 1 or shape[0] != len(y):
        raise ValueError("stacking_input_shape_mismatch")
    if len(y) < 2 or shape[1] < 1 or any(value is None for value in y):
        raise ValueError("stacking_requires_rows_features_and_valid_labels")
    if y.dtype.kind in "fc" and not np.isfinite(y).all():
        raise ValueError("stacking_nonfinite_labels")
    if sample_weight is not None and np.asarray(sample_weight).ndim != 1:
        raise ValueError("stacking_sample_weight_requires_vector")
    if sample_weight is not None:
        raw_weight = np.asarray(sample_weight)
        if (
            raw_weight.dtype.kind not in "iuf"
            or not np.isfinite(raw_weight).all()
            or np.any(raw_weight < 0)
            or any(isinstance(value, (bool, np.bool_)) for value in sample_weight)
        ):
            raise ValueError("stacking_invalid_raw_sample_weight")
    weights = coerce_sample_weights(
        sample_weight, n_rows=len(y), require_positive_mass=True
    )
    if sample_weight is not None and not weights:
        raise ValueError("stacking_empty_explicit_sample_weight")
    context = ensure_fit_resampling_context(resampling_context, n_rows=len(y))
    if resampling_context is None:
        context = FitResamplingContext.iid(len(y), sample_weights=weights or None)
    elif weights and weights != context.sample_weights:
        raise ValueError("stacking_sample_weight_context_mismatch")
    if context.sample_weights:
        weights = coerce_sample_weights(
            context.sample_weights,
            n_rows=len(y),
            require_positive_mass=True,
        )
    if batch_labels is None:
        batches = (
            np.asarray(context.batch_ids, dtype=object) if context.batch_ids else None
        )
    else:
        batches = np.asarray(batch_labels, dtype=object)
        if batches.ndim != 1 or len(batches) != len(y):
            raise ValueError("stacking_batch_labels_shape_mismatch")
        if context.batch_ids and _keys(batches) != _keys(context.batch_ids):
            raise ValueError("stacking_batch_identity_mismatch")
    order = tuple(range(len(y)))
    origin = "generated_positional_no_row_permutation_guarantee"
    if resampling_context is not None:
        order = tuple(sorted(order, key=lambda i: typed_scalar_key(context.row_ids[i])))
        # A context does not attest whether its caller generated positional IDs.
        origin = "caller_context_ids_stability_not_attested"
        context = context.take(order)
    return _PreparedInputs(
        _take_rows(X, order),
        y[list(order)].copy(),
        context,
        None if batches is None else batches[list(order)].copy(),
        None if not weights else np.asarray(weights, dtype=float)[list(order)],
        origin,
    )


def _coverage(plan, context, temporal_coverage):
    counts = np.zeros(context.n_rows, dtype=int)
    fingerprints = set()
    split_ids = set()
    block_positions = None
    if context.policy.temporal_order_required:
        block_positions = {
            row: i for i, block in enumerate(_time_blocks(context)) for row in block
        }
    for split in plan.splits:
        if split.fingerprint in fingerprints or split.assignment.split_id in split_ids:
            raise ValueError("stacking_duplicate_split_identity")
        fingerprints.add(split.fingerprint)
        split_ids.add(split.assignment.split_id)
        train, test = split.train_indices, split.test_indices
        if (
            len(set(test)) != len(test)
            or len(set(train)) != len(train)
            or set(train).intersection(test)
        ):
            raise ValueError("stacking_duplicate_or_overlapping_split_rows")
        if (
            not train
            or not test
            or min((*train, *test)) < 0
            or max((*train, *test)) >= context.n_rows
        ):
            raise ValueError("stacking_invalid_split_indices")
        if block_positions is not None and (
            min(block_positions[row] for row in test)
            - max(block_positions[row] for row in train)
            <= context.policy.temporal_gap
        ):
            raise ValueError("stacking_temporal_order_or_gap_violation")
        counts[list(test)] += 1
    if np.any(counts > 1):
        raise ValueError("stacking_duplicate_oof_cells")
    mask = counts == 1
    if not mask.all():
        if not (
            context.policy.temporal_order_required
            and temporal_coverage == "forward_prefix"
        ):
            raise ValueError("stacking_incomplete_oof_coverage")
        blocks = _time_blocks(context)
        flags = []
        for block in blocks:
            block_flags = mask[list(block)]
            if np.any(block_flags) != np.all(block_flags):
                raise ValueError("stacking_partial_temporal_block_coverage")
            flags.append(bool(np.all(block_flags)))
        if not any(flags) or any(not flag for flag in flags[flags.index(True) :]):
            raise ValueError("stacking_temporal_coverage_requires_warmup_prefix_only")
    return mask


class _ProbabilityIneligible(ValueError):
    """Whole-candidate probability contract exclusion, not a row-fit failure."""


def _descriptor(estimator):
    descriptor = estimator.components_.runtime_model.metadata.get(
        "classification_final_fitted_descriptor",
        {},
    )
    if not isinstance(descriptor, dict) or (
        descriptor.get("fitted_probability_kind") not in {"native", "calibrated"}
        or descriptor.get("matrix_observation") != "passed"
        or descriptor.get("matrix_finite") is not True
        or descriptor.get("matrix_simplex") is not True
    ):
        raise _ProbabilityIneligible("stacking_genuine_observed_probability_required")
    model = estimator.components_.runtime_model.classifier_model
    classes = np.asarray(getattr(model, "classes_", ()))
    if (
        classes.ndim != 1
        or len(classes) < 2
        or len(set(_keys(classes))) != len(classes)
    ):
        raise _ProbabilityIneligible("stacking_invalid_fitted_classes")
    records = [value.to_dict() for value in _label_records(classes)]
    if (
        descriptor.get("class_order") != records
        or descriptor.get("probability_column_order") != records
        or _keys(estimator.classes_) != _keys(classes)
    ):
        raise _ProbabilityIneligible("stacking_descriptor_model_class_order_mismatch")
    return descriptor, classes


def _probabilities(estimator, X, classes, batches=None):
    _, actual = _descriptor(estimator)
    wanted, observed = _keys(classes), _keys(actual)
    if set(wanted) != set(observed):
        raise _ProbabilityIneligible("stacking_missing_or_extra_classes")
    # Schema errors deliberately propagate, never exclude only convenient rows.
    matrix = np.asarray(estimator.predict_proba(X, batch_labels=batches))
    if (
        matrix.ndim != 2
        or matrix.shape != (X.shape[0], len(classes))
        or matrix.dtype.kind not in "iuf"
        or not np.isfinite(matrix).all()
        or np.any(matrix < 0)
        or np.any(matrix > 1)
        or not np.allclose(matrix.sum(axis=1), 1, atol=1e-10, rtol=0)
    ):
        raise _ProbabilityIneligible("stacking_invalid_actual_probability_matrix")
    return matrix[:, [observed.index(key) for key in wanted]].astype(float, copy=True)


def _member_lineage(estimator):
    descriptor, _ = _descriptor(estimator)
    components = estimator.components_
    runtime = components.runtime_model

    def index_record(values):
        array = np.asarray(values)
        if (
            array.ndim != 1
            or array.dtype.kind not in "iu"
            or np.any(array < 0)
            or len(set(array.tolist())) != len(array)
        ):
            raise ValueError("stacking_invalid_member_feature_map")
        return array.tolist()

    return {
        "feature_alignment": estimator.feature_alignment_,
        "n_features_in": int(estimator.n_features_in_),
        "feature_maps": {
            "prefilter": index_record(runtime.prefilter_indices),
            "variance": index_record(runtime.variance_keep_indices),
            "selector": index_record(runtime.selector.get_selected_features_indices()),
        },
        "source_schema": None
        if components.source_schema is None
        else components.source_schema.to_record(),
        "selected_feature_schema": copy.deepcopy(components.selected_feature_schema),
        "model_input_schema": None
        if components.model_input_schema is None
        else components.model_input_schema.to_record(),
        "probability_descriptor": copy.deepcopy(descriptor),
        "fit_provenance_sha256": _digest(components.fit_provenance),
        "config_snapshot_sha256": _digest(components.config_snapshot),
    }


def _effective_rows(weights):
    weights = np.asarray(weights, dtype=float)
    maximum = weights.max(initial=0)
    if maximum <= 0:
        return 0.0
    scaled = weights / maximum
    return float(scaled.sum() ** 2 / np.dot(scaled, scaled))


_METHOD_EXECUTION_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "timed_out",
        "crashed",
        "rss_limit_exceeded",
        "launch_failed",
        "isolation_unavailable",
        "orphaned_descendant",
    }
)
_METHOD_STOP_REASONS = frozenset(
    {
        "method_timeout",
        "method_exception",
        "malformed_worker_result",
        "process_isolation_unavailable",
        "runtime_budget_exhausted",
        "unique_pair_evaluation_budget_exhausted",
        "evaluation_budget_exhausted",
        "target_reached",
        "candidate_pool_exhausted",
        "completed",
    }
)


def _observed_nonnegative_number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _method_outcome(name, payload, *, selector, fit_config, admitted):
    """Project only allowlisted aggregate observations, never arbitrary text."""
    from tabnetics.feature_selection.mnpo.portfolio import selector_result_eligibility

    observed = isinstance(payload, dict)
    result = payload if observed else {}
    raw_status = result.get("execution_status")
    status = (
        raw_status
        if isinstance(raw_status, str) and raw_status in _METHOD_EXECUTION_STATUSES
        else None
    )
    selected = result.get("selected_indices")
    selected_count = None
    if isinstance(selected, (list, tuple, np.ndarray)):
        array = np.asarray(selected)
        if array.ndim == 1 and (array.size == 0 or array.dtype.kind in "iu"):
            selected_count = int(array.size)
    # A returned empty dictionary is the documented Diakrino empty contract.
    if observed and not any(
        key in result for key in ("selected_indices", "scores", "all_scores")
    ):
        selected_count = 0
    eligibility = selector_result_eligibility(result) if observed else None
    raw_reason = result.get("stop_reason")
    reason = (
        raw_reason
        if isinstance(raw_reason, str) and raw_reason in _METHOD_STOP_REASONS
        else None
    )
    reason_source = "method_payload_allowlist" if reason else "observer_interpretation"
    qualification = "unobserved"
    if not observed:
        interpretation = "unobserved"
        reason = "no_accessible_method_result"
        if admitted is False:
            interpretation, reason = (
                "not_admitted",
                "effective_selector_policy_exclusion",
            )
            reason_source = "derived_effective_selector_policy"
            resampling = getattr(selector, "resampling_diagnostics_", {})
            if isinstance(resampling, dict) and (
                name in resampling.get("excluded_methods", ())
                and resampling.get("exclusion_reason")
                == "non_iid_internal_resampling_unsupported"
            ):
                interpretation = "contract_skip"
                reason = "non_iid_internal_resampling_unsupported"
                reason_source = "selector_resampling_diagnostics_allowlist"
    elif raw_status is not None and status is None:
        interpretation, reason = (
            "malformed_or_unrecognized_status",
            "raw_status_redacted",
        )
    elif status == "timed_out" or result.get("timed_out") is True:
        interpretation, reason = "timeout", reason or "observed_timeout"
    elif status in _METHOD_EXECUTION_STATUSES - {"completed", "timed_out"}:
        interpretation, reason = "failure", reason or "observed_terminal_failure"
    elif result.get("skipped_by_contract") is True:
        interpretation, reason = "contract_skip", "observed_contract_skip"
    elif eligibility["execution_state_malformed"]:
        interpretation, reason = "malformed_candidate_state", "invalid_execution_fields"
    elif eligibility["fallback_applied"]:
        interpretation = (
            "budget_fallback" if eligibility["budget_exhausted"] else "fallback"
        )
        reason = reason or "observed_fallback_not_complete_candidate"
    elif eligibility["incomplete"]:
        interpretation, reason = "incomplete", reason or "observed_incomplete_candidate"
    elif selected_count == 0:
        interpretation, reason = "empty_or_abstention", "observed_empty_result"
        # These are FIRST guards, not assertions that any later qualification
        # or sidecar checks ran. Unknown later empty causes stay unknown.
        sidecar = getattr(fit_config, "diakrino_sidecar_path", None)
        selector_sidecar = getattr(selector, "diakrino_prior_sidecar_path", None)
        conformal_enabled = getattr(
            fit_config, "diakrino_conformal_selection_enabled", None
        )
        selector_enabled = getattr(
            selector, "diakrino_conformal_selection_enabled", None
        )
        if (
            name == "diakrino_conformal_selection"
            and conformal_enabled is False
            and selector_enabled is False
        ):
            interpretation, reason = (
                "disabled",
                "diakrino_disabled_before_qualification",
            )
            qualification = "not_reached_by_known_guard"
        elif (
            name
            in {
                "diakrino_prior",
                "diakrino_screening_prior",
                "diakrino_conformal_selection",
            }
            and sidecar == ""
            and selector_sidecar == ""
            and (
                name != "diakrino_conformal_selection"
                or (conformal_enabled is True and selector_enabled is True)
            )
        ):
            interpretation, reason = (
                "missing_prerequisite",
                "diakrino_missing_sidecar_path",
            )
            qualification = "not_reached_by_known_guard"
        if interpretation in {"disabled", "missing_prerequisite"}:
            reason_source = "derived_frozen_config_observed_empty_known_guard"
    elif selected_count is None:
        interpretation, reason = "candidate_shape_unobserved", "no_valid_selected_count"
    else:
        interpretation = (
            "candidate_available"
            if eligibility["complete"] is True
            else "candidate_completeness_unreported"
        )
        reason = reason or "nonempty_result_not_proof_of_scientific_utility"
    provenance = result.get("execution_provenance", {})
    provenance = provenance if isinstance(provenance, dict) else {}
    runtime = _observed_nonnegative_number(provenance.get("runtime_seconds"))
    runtime_source = (
        "execution_provenance.runtime_seconds" if runtime is not None else None
    )
    if runtime is None:
        runtime = _observed_nonnegative_number(result.get("elapsed_seconds"))
        runtime_source = (
            "method_payload.elapsed_seconds" if runtime is not None else None
        )
    return {
        "method_id": name,
        "execution_admitted": admitted,
        "admission_basis": "observed_result"
        if observed
        else "effective_selector_policy"
        if admitted is not None
        else "unobserved",
        "result_observed": observed,
        "terminal_observation": "explicit_execution_status"
        if status is not None
        else "returned_result_without_status"
        if observed
        else "unobserved",
        "terminal_status_observed": status is not None,
        "execution_status": status,
        "execution_status_unrecognized": raw_status is not None and status is None,
        "scientific_interpretation": interpretation,
        "scientific_utility_evaluated": False,
        "selected_count": selected_count,
        "candidate_complete": None if eligibility is None else eligibility["complete"],
        "candidate_incomplete": None
        if eligibility is None
        else eligibility["incomplete"],
        "mnpo_eligibility_flag": None
        if eligibility is None
        else eligibility["mnpo_candidate_eligible"],
        "eligibility_is_not_nonempty_scientific_success": True,
        "runtime_seconds": runtime,
        "runtime_source": runtime_source,
        "reason": reason,
        "reason_provenance": reason_source,
        "qualification_checks": qualification,
    }


def _observe_method_execution(model, fit_config):
    """Bounded per-complete-fit observation before an OOF selector is discarded.

    No interception or replay of methods: missing local/process results remain
    unobserved. Internal selector subfits are not counted by this ledger.
    """
    from tabnetics.feature_selection.registry import METHOD_REGISTRY

    declared = getattr(fit_config, "enabled_methods", None)
    requested = (
        {name for name, spec in METHOD_REGISTRY.items() if spec.default_enabled}
        if declared is None
        else set(declared)
    )
    components = getattr(model, "components_", None)
    runtime = getattr(components, "runtime_model", None)
    selector = getattr(runtime, "selector", None)
    wrappers = 0
    while (
        getattr(selector, "selection_result_", None) is None
        and getattr(selector, "base_selector", None) is not None
        and wrappers < 8
    ):
        selector = selector.base_selector
        wrappers += 1
    selection = getattr(selector, "selection_result_", None)
    results = getattr(selection, "method_results", {})
    results = results if isinstance(results, dict) else {}
    effective = getattr(
        selector, "_fit_enabled_methods", getattr(selector, "enabled_methods", None)
    )
    effective = None if effective is None else set(effective)
    outcomes = []
    # Registry-bounded order prevents arbitrary payload keys becoming a log.
    for name in sorted((requested | set(results)).intersection(METHOD_REGISTRY)):
        payload = results.get(name)
        admitted = None
        if isinstance(payload, dict):
            admitted = True
        elif selector is not None:
            spec = METHOD_REGISTRY[name]
            admitted = bool(
                (effective is None or name in effective)
                and spec.maturity != "deprecated"
                and (
                    spec.default_enabled or effective is not None and name in effective
                )
                and (
                    not spec.requires_gpu or getattr(selector, "_gpu_available", False)
                )
                and callable(getattr(selector, spec.fn_name, None))
            )
        outcome = _method_outcome(
            name, payload, selector=selector, fit_config=fit_config, admitted=admitted
        )
        outcome["requested"] = name in requested
        if name == "pathway_group_sparse_lasso":
            outcome["method_role"] = "cpu_training_only_inferred_grouping"
        outcomes.append(outcome)
    return {
        "schema_version": "stacking_method_execution_v1",
        "scope": "accessible_final_selector_of_this_complete_fit",
        "internal_selector_subfits_accounted": False,
        "requested_methods": sorted(requested.intersection(METHOD_REGISTRY)),
        "unregistered_requested_count": len(requested.difference(METHOD_REGISTRY)),
        "requested_methods_sha256": _digest(sorted(requested)),
        "registry_sha256": _digest(
            {name: asdict(spec) for name, spec in METHOD_REGISTRY.items()}
        ),
        "observer_dependencies_sha256": {
            path: hashlib.sha256(
                (Path(__file__).resolve().parents[1] / path).read_bytes()
            ).hexdigest()
            for path in (
                "feature_selection/base.py",
                "feature_selection/registry.py",
                "feature_selection/mnpo/portfolio.py",
                "feature_selection/methods/diakrino_prior.py",
                "feature_selection/diakrino_conformal_selection.py",
            )
        },
        "fit_config_sha256": _digest(fit_config),
        "selector_type": None
        if selector is None
        else type(selector).__module__ + "." + type(selector).__qualname__,
        "selector_wrappers_followed": wrappers,
        "selector_config_identity_sha256": _digest(
            {
                "fit_config_sha256": _digest(fit_config),
                "effective_methods": None if effective is None else sorted(effective),
                "selection_strategy": getattr(selector, "selection_strategy", None),
                "oracle_fit_mode": getattr(selector, "oracle_fit_mode", None),
            }
        ),
        "selector_result_observed": selection is not None,
        "observed_result_count": sum(item["result_observed"] for item in outcomes),
        "observed_terminal_count": sum(
            item["terminal_status_observed"] for item in outcomes
        ),
        "observed_terminal_count_basis": "explicit_allowlisted_execution_status_only",
        "unobserved_result_count": sum(
            not item["result_observed"] for item in outcomes
        ),
        "unobserved_work_accounting": "unknown_not_zero_including_killed_or_unpublished_work",
        "outcomes": outcomes,
    }


def _probability_diversity(member_ids, probabilities, sample_weight):
    """Aggregate pairwise TV; equality is observed, never identity collapse."""
    cube = np.asarray(probabilities)
    weights = np.asarray(sample_weight)
    if (
        cube.ndim != 3
        or cube.shape[1] != len(member_ids)
        or cube.shape[0] < 1
        or cube.shape[2] < 2
        or cube.dtype.kind not in "iuf"
        or not np.isfinite(cube).all()
        or np.any(cube < 0)
        or np.any(cube > 1)
        or not np.allclose(cube.sum(axis=2), 1, atol=1e-10, rtol=0)
        or weights.shape != (cube.shape[0],)
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError("stacking_invalid_diversity_inputs")
    normalized = weights / weights.max()
    normalized = normalized / normalized.sum()
    working_cube = cube.astype(np.result_type(cube.dtype, np.float64), copy=False)
    pairs = []
    for left in range(len(member_ids)):
        for right in range(left + 1, len(member_ids)):
            distance = (
                np.abs(working_cube[:, left] - working_cube[:, right]).sum(axis=1) * 0.5
            )
            pairs.append(
                {
                    "left_member": member_ids[left],
                    "right_member": member_ids[right],
                    "weighted_mean_total_variation": float(
                        np.dot(normalized, distance)
                    ),
                    "exact_equal_on_all_eligible_rows": bool(
                        np.array_equal(cube[:, left], cube[:, right])
                    ),
                }
            )
    return {
        "pair_count": len(pairs),
        "eligible_rows": cube.shape[0],
        "mean_pair_total_variation": None
        if not pairs
        else float(np.mean([pair["weighted_mean_total_variation"] for pair in pairs])),
        "exact_equal_pair_count": sum(
            pair["exact_equal_on_all_eligible_rows"] for pair in pairs
        ),
        "equality_scope": "all_eligible_rows_including_zero_weight_rows_not_future_equivalence",
        "pairs": pairs,
    }


class DFFSStackingClassifier(ClassifierMixin, BaseEstimator):
    """Shrinkage stack with fresh OOF bases and full-training serving refits.

    A fixed named baseline is required and must remain probability-admissible.
    Distinct configurations with identical predictions are legitimate members.
    No prefit estimators, test-set tuning, automatic calibration, or unsafe
    probability conversion is permitted. Ties use the stored class order.
    """

    def __init__(self, estimators, *, config=None, random_state=None):
        self.estimators = estimators
        self.config = config
        self.random_state = random_state

    @property
    def evidence_(self):
        check_is_fitted(self, attributes=["_evidence_json_"])
        return json.loads(self._evidence_json_)

    @property
    def failure_evidence_(self):
        """Aggregate failed-attempt evidence, never a partial fitted model."""
        return json.loads(getattr(self, "_failure_json_", "null"))

    def _clear_fit(self):
        for name in tuple(self.__dict__):
            if name.endswith("_"):
                del self.__dict__[name]

    def _members(self, config):
        if (
            not isinstance(self.estimators, (tuple, list))
            or not 1 <= len(self.estimators) <= config.max_members
        ):
            raise ValueError("stacking_member_count_out_of_bounds")
        members, identities, names = [], set(), set()
        for entry in self.estimators:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError("stacking_requires_named_members")
            name, estimator = entry
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("stacking_duplicate_or_invalid_member_id")
            if type(estimator) is not DFFSClassifier:
                raise TypeError("stacking_requires_complete_DFFSClassifier_prototypes")
            if any(key.endswith("_") for key in estimator.__dict__):
                raise ValueError("stacking_prefit_member_rejected")
            # dataset_name is a diagnostic label, not algorithmic diversity.
            identity = _digest(
                {
                    "config": estimator._build_fit_config(),
                    "schema": estimator.schema,
                    "alignment": estimator._resolved_alignment(),
                }
            )
            if identity in identities:
                raise ValueError("stacking_duplicate_complete_configuration")
            names.add(name)
            identities.add(identity)
            members.append((name, estimator, identity))
        if config.baseline_id not in names:
            raise ValueError("stacking_fixed_baseline_not_declared")
        return tuple(sorted(members, key=lambda member: member[0]))

    def fit(
        self,
        X,
        y,
        sample_weight=None,
        *,
        resampling_context=None,
        batch_labels=None,
        feature_ids=None,
    ):
        self._clear_fit()
        self._fit_progress_ = {"complete_fits_started": 0, "status": "running"}
        try:
            result = self._fit(
                X,
                y,
                sample_weight,
                resampling_context=resampling_context,
                batch_labels=batch_labels,
                feature_ids=feature_ids,
            )
        except Exception as exc:
            failure = dict(self._fit_progress_)
            failure.update(
                status="failed",
                error_type=type(exc).__name__,
                error_code=getattr(exc, "code", None),
            )
            self._clear_fit()
            self._failure_json_ = json.dumps(failure, sort_keys=True)
            raise
        self.__dict__.pop("_fit_progress_", None)
        return result

    def _fit(
        self,
        X,
        y,
        sample_weight=None,
        *,
        resampling_context=None,
        batch_labels=None,
        feature_ids=None,
    ):
        started = perf_counter()
        config = self.config if self.config is not None else StackingConfig()
        if not isinstance(config, StackingConfig):
            raise TypeError("stacking_config_requires_StackingConfig")
        config.__post_init__()
        seed = _seed(self.random_state, "stack")
        members = self._members(config)
        if feature_ids is not None:
            feature_ids = tuple(feature_ids)
            if any(
                prototype._build_fit_config().fs_correlation_mode != "grouped"
                for _, prototype, _ in members
            ):
                raise ValueError(
                    "stacking_explicit_feature_ids_require_grouped_members"
                )
            from .grouped_identity import validate_grouped_input

            X = validate_grouped_input(X, feature_ids)
        data = _prepare_inputs(X, y, sample_weight, resampling_context, batch_labels)
        X, y, context, batches = data.X, data.y, data.context, data.batches
        row_weight = (
            np.ones(len(y)) if data.sample_weight is None else data.sample_weight
        )
        keys = _keys(y)
        class_keys = tuple(sorted(set(keys)))
        if len(class_keys) < 2:
            raise ValueError("stacking_requires_two_classes")
        classes = np.asarray([y[keys.index(key)] for key in class_keys], dtype=y.dtype)
        targets = np.asarray([class_keys.index(key) for key in keys], dtype=int)
        if any(not np.any(row_weight[targets == i] > 0) for i in range(len(classes))):
            raise ValueError("stacking_class_has_zero_positive_weight_mass")
        plan = None
        fallback = None
        eligible = np.zeros(len(y), dtype=bool)
        try:
            plan = resolve_cv(
                context,
                y,
                n_splits=config.n_splits,
                seed=_seed(seed, "oof_plan"),
                purpose="stacking_oof",
            )
        except ResamplingContractError as exc:
            feasible_codes = {
                "cv_split_impossible",
                "stratification_impossible",
                "group_cv_impossible",
                "group_stratification_impossible",
                "temporal_cv_impossible",
            }
            if context.policy.kind == "supplied" or exc.code not in feasible_codes:
                raise
            fallback = f"split_feasibility:{exc.code}"
        if plan is not None:
            if len(plan.splits) != config.n_splits:
                raise ValueError("stacking_unexpected_oof_split_count")
            eligible = _coverage(plan, context, config.temporal_coverage)
            if int(eligible.sum()) < config.min_oof_rows:
                fallback = "small_oof_row_count"
            elif _effective_rows(row_weight[eligible]) < config.min_effective_rows:
                fallback = "small_effective_oof_row_count"
            elif any(
                np.count_nonzero((targets[eligible] == i) & (row_weight[eligible] > 0))
                < config.min_class_rows
                for i in range(len(classes))
            ):
                fallback = "small_positive_oof_class_count"
            for split in plan.splits:
                train = np.asarray(split.train_indices)
                test = np.asarray(split.test_indices)
                if not np.any(row_weight[test] > 0):
                    raise ValueError("stacking_zero_oof_partition_weight_mass")
                if any(
                    not np.any((targets[train] == i) & (row_weight[train] > 0))
                    for i in range(len(classes))
                ):
                    # Supplied contracts must not escape through a small-n guard.
                    if (
                        context.policy.kind == "supplied"
                        or split.assignment.source.startswith("caller")
                    ):
                        raise ValueError(
                            "stacking_supplied_train_missing_positive_class"
                        )
                    fallback = "split_train_missing_positive_class"
        required_fits = 1 if fallback else len(members) * (config.n_splits + 1)
        if required_fits > config.max_complete_fits:
            raise ValueError("stacking_complete_fit_budget_exceeded_before_fit")
        count = 0
        observations = []
        self._fit_progress_["fits"] = observations
        exclusions = []

        def fit_member(name, prototype, identity, indices, split=None):
            nonlocal count
            if count >= config.max_complete_fits:
                raise ValueError("stacking_complete_fit_budget_exceeded")
            count += 1
            self._fit_progress_["complete_fits_started"] = count
            split_id = "full_refit" if split is None else split.fingerprint
            child = (
                context
                if split is None
                else context.take(
                    indices,
                    parent_split_fingerprint=split.fingerprint,
                )
            )
            model = clone(prototype)
            model.random_state = _seed(seed, name, identity, split_id)
            fit_config = model._build_fit_config()
            before = perf_counter()
            observation = {
                "member_id": name,
                "scope": "full_refit" if split is None else "stacking_oof",
                "split_fingerprint": split_id,
                "configuration_sha256": identity,
                "seed": model.random_state,
                "fit_status": "failed_or_unfinished",
            }
            try:
                model.fit(
                    _take_rows(X, indices),
                    y[list(indices)],
                    sample_weight=None
                    if data.sample_weight is None
                    else row_weight[list(indices)],
                    resampling_context=child,
                    batch_labels=None if batches is None else batches[list(indices)],
                    feature_ids=feature_ids,
                )
                observation["fit_status"] = "completed"
            finally:
                observation["fit_seconds"] = perf_counter() - before
                try:
                    ledger = _observe_method_execution(model, fit_config)
                except Exception:  # noqa: BLE001 -- diagnostics cannot replace fit outcome
                    # Reporting must not replace a fit failure or modify the
                    # learning algorithm. Never serialize observer exceptions.
                    ledger = {
                        "schema_version": "stacking_method_execution_v1",
                        "observer_failed": True,
                        "unobserved_work_accounting": "unknown_observer_failure",
                    }
                ledger["fit_identity_sha256"] = _digest(
                    {
                        "member_id": name,
                        "configuration_sha256": identity,
                        "split_fingerprint": split_id,
                        "context_sha256": child.fingerprint,
                        "seed": model.random_state,
                    }
                )
                observation["method_execution"] = ledger
                if observation["fit_status"] != "completed":
                    observations.append(observation)
            observations.append(
                {
                    **observation,
                    "context": child.to_metadata(
                        sample_weights_consumed=data.sample_weight is not None,
                        sample_weight_usage="classifier_routing_recorded_separately_not_weighted_feature_selection",
                    ),
                    "sample_weight_routing": copy.deepcopy(
                        model.components_.runtime_model.metadata.get(
                            "classification_final_fitted_descriptor",
                            {},
                        )
                    ).get("sample_weight_routed_observation", "unobserved"),
                }
            )
            return model

        all_indices = tuple(range(len(y)))
        fitted, matrices, retained_ids = [], [], []
        solver = None
        oof_diversity = None
        if fallback:
            name, prototype, identity = next(
                member for member in members if member[0] == config.baseline_id
            )
            model = fit_member(name, prototype, identity, all_indices)
            _probabilities(model, X, classes, batches)
            fitted.append((name, model))
            weights = (1.0,)
        else:
            for name, prototype, identity in members:
                matrix = np.empty((int(eligible.sum()), len(classes)))
                full_matrix = np.empty((len(y), len(classes)))
                try:
                    for split in plan.splits:
                        model = fit_member(
                            name, prototype, identity, split.train_indices, split
                        )
                        test = list(split.test_indices)
                        full_matrix[test] = _probabilities(
                            model,
                            _take_rows(X, test),
                            classes,
                            None if batches is None else batches[test],
                        )
                        observations[-1]["probability_descriptor"] = copy.deepcopy(
                            _descriptor(model)[0]
                        )
                    matrix[:] = full_matrix[eligible]
                    model = fit_member(name, prototype, identity, all_indices)
                    # Admission on full-training rows does not contribute to OOF loss.
                    _probabilities(model, X, classes, batches)
                except _ProbabilityIneligible as exc:
                    if name == config.baseline_id:
                        raise ValueError(
                            f"stacking_fixed_baseline_ineligible:{exc}"
                        ) from exc
                    exclusions.append(
                        {
                            "member_id": name,
                            "reason": str(exc),
                            "scope": "entire_local_universe",
                        }
                    )
                    continue
                fitted.append((name, model))
                matrices.append(matrix)
                retained_ids.append(name)
            probabilities = np.stack(matrices, axis=1)
            oof_diversity = _probability_diversity(
                retained_ids, probabilities, row_weight[eligible]
            )
            prior = (
                np.ones(len(fitted)) / len(fitted)
                if config.prior == "uniform"
                else np.asarray(
                    [float(name == config.baseline_id) for name, _ in fitted],
                )
            )
            solver = solve_simplex_weights(
                probabilities,
                targets[eligible],
                sample_weight=row_weight[eligible],
                prior=prior,
                regularization=config.regularization,
                max_iter=config.max_iter,
                tol=config.tol,
                epsilon=config.epsilon,
            )
            if solver.success:
                weights = solver.weights
            else:
                fallback = f"optimizer:{solver.reason}"
                # Keep already refitted admissible bases for honest uniform controls.
                weights = tuple(float(name == config.baseline_id) for name, _ in fitted)

        lineage = {name: _member_lineage(model) for name, model in fitted}
        source_schemas = {
            _digest(record["source_schema"]) for record in lineage.values()
        }
        if len(source_schemas) != 1:
            raise ValueError("stacking_incompatible_member_source_schemas")
        source_root = Path(__file__).resolve().parents[1]
        source_files = (
            "pipeline/stacking.py",
            "pipeline/stacking_weights.py",
            "pipeline/estimator.py",
            "pipeline/pipeline.py",
            "pipeline/resampling.py",
            "classification/conformance.py",
        )
        evidence = {
            "artifact_type": "complete_pipeline_stacking_fit",
            "schema_version": 1,
            "config": asdict(config),
            "config_sha256": _digest(config),
            "source_sha256": {
                path: hashlib.sha256((source_root / path).read_bytes()).hexdigest()
                for path in source_files
            },
            "context": context.to_metadata(
                sample_weights_consumed=data.sample_weight is not None,
                sample_weight_usage=(
                    "meta_loss_and_classifier_routes_not_weighted_feature_selection"
                    if solver is not None
                    else "fixed_baseline_classifier_route_no_meta_loss"
                ),
            ),
            "row_identity_origin": data.row_identity_origin,
            "input_content_identity": {
                "algorithm": "joblib-sha1",
                "X": content_hash(X, hash_name="sha1"),
                "y": content_hash(y, hash_name="sha1"),
                "batch_labels": content_hash(batches, hash_name="sha1"),
                "feature_ids_sha256": _digest(
                    None if feature_ids is None else list(feature_ids)
                ),
                "meaning": "content_consistency_not_source_authentication",
            },
            "class_order": [value.to_dict() for value in _label_records(classes)],
            "declared_members": [
                {"member_id": name, "configuration_sha256": identity}
                for name, _, identity in members
            ],
            "member_ids": [name for name, _ in fitted],
            "member_lineage": lineage,
            "weights": list(weights),
            "exclusions": exclusions,
            "fallback_reason": fallback,
            "solver": None if solver is None else asdict(solver),
            "oof_weight_fit_scores_are_training_diagnostics": True,
            "oof_training_probability_diversity": oof_diversity,
            "oof_plan": None if plan is None else plan.to_metadata(),
            "oof_eligible_rows": int(eligible.sum()),
            "oof_excluded_rows": int((~eligible).sum()),
            "oof_eligible_row_ids_sha256": _digest(
                [typed_scalar_key(context.row_ids[i]) for i in np.flatnonzero(eligible)]
            ),
            "oof_effective_rows": _effective_rows(row_weight[eligible]),
            "oof_completed": solver is not None,
            "fits": observations,
            "complete_fits": count,
            "planned_complete_fit_bound": required_fits,
            "base_internal_cv_budget": "member_configuration_controlled_not_counted_as_complete_fits",
            "serving_policy": "full_training_refits_raw_probability_simplex_mixture",
            "selection_lineage": "per_member_not_one_shared_feature_set",
            "fit_seconds": perf_counter() - started,
            "promotion_eligible": False,
        }
        # Encode before publication; no raw targets, row arrays or OOF predictions
        # survive fit. Public diagnostics are always defensive JSON copies.
        evidence_json = json.dumps(_record(evidence), sort_keys=True, allow_nan=False)
        fitted_tuple = tuple(fitted)
        fitted_weights = tuple(float(value) for value in weights)
        fitted_classes = classes.copy()
        fitted_classes.setflags(write=False)
        state_hash = _digest(
            {
                "weights": fitted_weights,
                "classes": _keys(fitted_classes),
                "lineage": lineage,
            }
        )
        self.__dict__.update(
            estimators_=fitted_tuple,
            weights_=fitted_weights,
            classes_=fitted_classes,
            n_features_in_=X.shape[1],
            _evidence_json_=evidence_json,
            _members_identity_=tuple((name, id(model)) for name, model in fitted_tuple),
            _state_sha256_=state_hash,
        )
        return self

    def _validate_fitted_state(self):
        """Validate mutable fitted identities without needing inference rows."""
        check_is_fitted(
            self, attributes=["estimators_", "weights_", "classes_", "_state_sha256_"]
        )
        if type(self.n_features_in_) is not int or any(
            model.n_features_in_ != self.n_features_in_ for _, model in self.estimators_
        ):
            raise ValueError("stacking_mutated_fitted_width")
        if (
            not isinstance(self.estimators_, tuple)
            or tuple((name, id(model)) for name, model in self.estimators_)
            != self._members_identity_
        ):
            raise ValueError("stacking_mutated_fitted_member_map")
        weights = np.asarray(self.weights_)
        if (
            weights.shape != (len(self.estimators_),)
            or weights.dtype.kind not in "iuf"
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0)
        ):
            raise ValueError("stacking_invalid_fitted_simplex")
        lineage = {name: _member_lineage(model) for name, model in self.estimators_}
        if (
            _digest(
                {
                    "weights": self.weights_,
                    "classes": _keys(self.classes_),
                    "lineage": lineage,
                }
            )
            != self._state_sha256_
        ):
            raise ValueError("stacking_mutated_fitted_identity")

    def _aligned_member_probabilities(self, X, *, batch_labels=None):
        self._validate_fitted_state()
        matrices = [
            _probabilities(model, X, self.classes_, batch_labels)
            for _, model in self.estimators_
        ]
        return tuple(name for name, _ in self.estimators_), np.stack(matrices, axis=1)

    def predict_proba(self, X, *, batch_labels=None):
        _, probabilities = self._aligned_member_probabilities(
            X, batch_labels=batch_labels
        )
        return np.einsum("nmc,m->nc", probabilities, self.weights_)

    def predict(self, X, *, batch_labels=None):
        return self.classes_[
            self.predict_proba(X, batch_labels=batch_labels).argmax(axis=1)
        ]

    def to_safe_bundle(self):
        from .stacking_bundle import export_stacking_bundle

        return export_stacking_bundle(self)
