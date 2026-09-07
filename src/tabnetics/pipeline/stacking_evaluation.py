"""Untouched outer evaluation of the complete, explicitly constructed stack.

Uniform and fixed-baseline controls reuse exactly the same outer-training full
refits, never OOF fold estimators. Only aggregate/hash evidence escapes this
module; the returned object contains neither estimators nor row-level arrays.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib import hash as content_hash
from sklearn.base import clone

from .resampling import ResamplingContractError, resolve_cv, typed_scalar_key
from .stacking import (
    _METHOD_EXECUTION_STATUSES,
    _METHOD_STOP_REASONS,
    DFFSStackingClassifier,
    StackingConfig,
    _coverage,
    _digest,
    _effective_rows,
    _prepare_inputs,
    _probability_diversity,
    _seed,
    _take_rows,
)

_ARMS = ("learned_stack", "uniform", "fixed_baseline")
_PUBLIC_CODES = frozenset(
    {
        "outer_source_changed_during_evaluation",
        "outer_prepared_type_invalid",
        "outer_prepared_input_or_config_changed",
        "outer_fold_ordinal_out_of_range",
        "outer_complete_fit_budget_exceeded_actual",
        "outer_fitted_simplex_invalid",
        "outer_receipt_schema_invalid",
        "outer_receipt_checksum_mismatch",
        "outer_receipt_extra_fold",
        "outer_receipt_identity_mismatch",
        "outer_receipt_fold_coverage_mismatch",
        "outer_receipt_arm_coverage_mismatch",
        "outer_receipt_additive_schema_invalid",
        "outer_receipt_confusion_invalid",
        "outer_receipt_mass_or_loss_invalid",
        "outer_receipt_mass_or_support_mismatch",
        "outer_receipt_fold_metrics_mismatch",
        "outer_receipt_duplicate_fold",
        "outer_receipt_missing_folds",
        "outer_receipt_private_payload_rejected",
        "outer_receipt_fold_schema_invalid",
        "outer_receipt_member_universe_invalid",
        "outer_receipt_stack_schema_invalid",
        "outer_receipt_diversity_invalid",
        "outer_requires_complete_DFFSStackingClassifier",
        "outer_temporal_coverage_invalid",
        "outer_requires_StackingConfig",
        "outer_explicit_feature_ids_require_grouped_members",
        "outer_requires_multiple_classes",
        "outer_complete_fit_budget_exceeded_preflight",
        "outer_partition_has_zero_weight_mass",
        "outer_training_class_missing",
        "outer_training_class_has_zero_weight_mass",
        "outer_fixed_baseline_or_unique_members_missing",
        "outer_member_class_universe_mismatch",
        "outer_member_probabilities_invalid",
        "outer_member_probability_shape_mismatch",
    }
)


@dataclass(frozen=True)
class StackingOuterCVResult:
    """Immutable aggregate payload with defensive views, not a fitted model."""

    _payload_json: str = field(repr=False)

    @property
    def evidence_(self):
        return json.loads(self._payload_json)

    def to_dict(self):
        return self.evidence_


class StackingEvaluationError(ValueError):
    """A failed whole evaluation, with no partial scorecard advertised."""

    def __init__(self, code, evidence):
        super().__init__(code)
        self.code = str(code)
        self._payload_json = json.dumps(evidence, sort_keys=True, allow_nan=False)

    @property
    def evidence_(self):
        return json.loads(self._payload_json)

    def to_dict(self):
        return self.evidence_


def _source_identity():
    parent = Path(__file__).resolve().parent
    names = (
        "stacking_evaluation.py",
        "stacking.py",
        "stacking_weights.py",
        "resampling.py",
        "estimator.py",
        "grouped_identity.py",
    )
    result = {
        name: hashlib.sha256((parent / name).read_bytes()).hexdigest() for name in names
    }
    for relative in (
        "pipeline/pipeline.py",
        "feature_selection/registry.py",
        "feature_selection/base.py",
        "feature_selection/mnpo/portfolio.py",
    ):
        result[relative] = hashlib.sha256(
            (parent.parent / relative).read_bytes()
        ).hexdigest()
    return result


def _positive_integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name}_requires_integer_at_least_{minimum}")
    return int(value)


def _weight_summary(weights):
    scaled = weights / np.max(weights)
    return {
        "rows": len(weights),
        "positive_weight_rows": int(np.count_nonzero(weights)),
        "effective_rows": float(scaled.sum() ** 2 / np.square(scaled).sum()),
    }


def _additive(encoded, probabilities, weights, epsilon, scale):
    weights = weights / scale
    confusion = np.zeros((probabilities.shape[1], probabilities.shape[1]), dtype=float)
    np.add.at(confusion, (encoded, probabilities.argmax(axis=1)), weights)
    return {
        "confusion": confusion.tolist(),
        "weight_mass": float(weights.sum()),
        "loss_numerator": float(
            -np.dot(
                weights,
                np.log(
                    np.maximum(probabilities[np.arange(len(encoded)), encoded], epsilon)
                ),
            )
        ),
    }


def _metrics_from_additive(stats):
    """Weighted BA over supported classes; F1 over the fixed class universe."""
    confusion = np.asarray(stats["confusion"], dtype=float)
    count = len(confusion)
    support = confusion.sum(axis=1)
    predicted_mass = confusion.sum(axis=0)
    correct = np.diag(confusion)
    present = support > 0
    recalls = np.divide(correct, support, out=np.zeros(count), where=present)
    denominators = support + predicted_mass
    f1 = np.divide(
        2 * correct, denominators, out=np.zeros(count), where=denominators > 0
    )
    return {
        "balanced_accuracy": float(recalls[present].mean()),
        "macro_f1": float(f1.mean()),
        "worst_class_recall": float(recalls[present].min()),
        "per_class_recall": [
            float(value) if observed else None
            for value, observed in zip(recalls, present)
        ],
        "scored_class_count": int(present.sum()),
        "log_loss": float(stats["loss_numerator"] / stats["weight_mass"]),
    }


def _metrics(encoded, probabilities, weights, epsilon):
    return _metrics_from_additive(
        _additive(encoded, probabilities, weights, epsilon, np.max(weights))
    )


@dataclass(frozen=True)
class PreparedStackingOuterCV:
    """Private in-memory data plus defensive aggregate plan, never a receipt.

    Reconstruct this object from pinned inputs in each worker. Do not serialize
    its private attributes: they deliberately retain raw training inputs.
    """

    _state: dict = field(repr=False)
    _payload_json: str = field(repr=False)

    @property
    def evidence_(self):
        return json.loads(self._payload_json)


def _input_identity(state):
    data = state["prepared"]
    estimator = state["estimator"]
    config = state["config"]
    # joblib hashing is read-only (no pickle loading or artifact persistence).
    # Include values/dtypes/column order, not a caller's unsupported assertion.
    return _digest(
        {
            "input_content_sha1": content_hash(
                (data.X, data.y, data.batches, data.sample_weight), hash_name="sha1"
            ),
            "context": data.context.to_metadata(),
            "members": [
                (name, identity) for name, _, identity in estimator._members(config)
            ],
            "config": asdict(config),
            "seed": estimator.random_state,
            "feature_ids": state["feature_ids"],
            "plan": state["plan"].to_metadata(),
            "coverage": state["coverage"].tolist(),
            "fit_cap": state["fit_cap"],
            "temporal_coverage": state["temporal_coverage"],
            "environment": {
                "python": platform.python_version(),
                "machine": platform.machine(),
                "system": platform.system(),
                "packages": {
                    name: version(name)
                    for name in ("numpy", "scipy", "scikit-learn", "pandas", "joblib")
                },
            },
        }
    )


def _validate_cube(member_ids, cube, classes, expected_classes, n_rows, baseline_id):
    ids = tuple(member_ids)
    if not ids or len(set(ids)) != len(ids) or baseline_id not in ids:
        raise ValueError("outer_fixed_baseline_or_unique_members_missing")
    keys = tuple(typed_scalar_key(value) for value in classes)
    if len(keys) != len(set(keys)) or set(keys) != set(expected_classes):
        raise ValueError("outer_member_class_universe_mismatch")
    raw = np.asarray(cube)
    if raw.dtype.kind not in "biuf" or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("outer_member_probabilities_invalid")
    values = np.asarray(raw, dtype=float)
    if values.shape != (n_rows, len(ids), len(keys)):
        raise ValueError("outer_member_probability_shape_mismatch")
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.allclose(values.sum(axis=2), 1, rtol=1e-9, atol=1e-9)
    ):
        raise ValueError("outer_member_probabilities_invalid")
    positions = [keys.index(key) for key in expected_classes]
    return ids, values[:, :, positions]


def prepare_stacking_outer_cv(
    estimator,
    X,
    y,
    *,
    n_splits=3,
    sample_weight=None,
    resampling_context=None,
    batch_labels=None,
    feature_ids=None,
    max_complete_fits=128,
    temporal_coverage="reject",
    identity_manifest=None,
):
    """Refit the entire stack inside each resolved outer training partition.

    There is no tuning or final all-data fitted estimator in this operation.
    Each fold's three controls share its admitted final-refit member universe,
    test rows, class alignment and sample weights. The baseline must be admitted
    even when the learned stack assigned it zero weight. Conservative preflight
    reserves ``outer_folds * config.max_complete_fits`` complete DFFS fits; this
    is not a bound on base pipelines' internal CV or wall-clock time.

    Partial temporal coverage requires an explicit strict-forward-prefix policy.
    Other holes, duplicate test cells, missing supplied scopes, invalid weights,
    failed fits and probability violations fail closed. Failed evaluations raise
    ``StackingEvaluationError`` with aggregate failure evidence, not partial scores.
    """
    status = {
        "schema": "stacking_outer_cv_v1",
        "status": "failed",
        "promotion_eligible": False,
        "expected_folds": 0,
        "completed_folds": 0,
        "complete_fits": 0,
        "complete_fits_count_semantics": "started_complete_pipeline_invocations_including_failures_when_reported",
        "arms": list(_ARMS),
    }
    active_stack_fit_unreported = False
    started = perf_counter()
    try:
        if not isinstance(estimator, DFFSStackingClassifier):
            raise TypeError("outer_requires_complete_DFFSStackingClassifier")
        requested_folds = _positive_integer(n_splits, "n_splits", 2)
        fit_cap = _positive_integer(max_complete_fits, "max_complete_fits")
        if temporal_coverage not in {"reject", "forward_prefix"}:
            raise ValueError("outer_temporal_coverage_invalid")
        config = estimator.config if estimator.config is not None else StackingConfig()
        if not isinstance(config, StackingConfig):
            raise TypeError("outer_requires_StackingConfig")
        config.__post_init__()
        members = estimator._members(config)
        if feature_ids is not None:
            feature_ids = tuple(feature_ids)
            if any(
                prototype._build_fit_config().fs_correlation_mode != "grouped"
                for _, prototype, _ in members
            ):
                raise ValueError("outer_explicit_feature_ids_require_grouped_members")
            from .grouped_identity import validate_grouped_input

            X = validate_grouped_input(X, feature_ids)
        per_fold_cap = _positive_integer(
            config.max_complete_fits, "stack_max_complete_fits"
        )
        prepared = _prepare_inputs(
            X, y, sample_weight, resampling_context, batch_labels
        )
        context = prepared.context
        labels = np.asarray(prepared.y)
        keys = tuple(sorted({typed_scalar_key(value) for value in labels}))
        if len(keys) < 2:
            raise ValueError("outer_requires_multiple_classes")
        class_positions = {key: j for j, key in enumerate(keys)}
        encoded = np.array(
            [class_positions[typed_scalar_key(value)] for value in labels]
        )
        weights = (
            np.ones(len(labels), dtype=float)
            if prepared.sample_weight is None
            else np.asarray(prepared.sample_weight, dtype=float)
        )
        if np.any((weights > 0) & (weights / np.max(weights) == 0)):
            raise ValueError("outer_weight_scale_underflow")
        source_before = _source_identity()
        status["source_sha256_before"] = source_before
        plan = resolve_cv(
            context,
            labels,
            n_splits=requested_folds,
            seed=_seed(estimator.random_state, "stacking_outer"),
            purpose="stacking_outer",
            n_repeats=1,
        )
        status["expected_folds"] = len(plan.splits)
        coverage = _coverage(plan, context, temporal_coverage)
        reserved = len(plan.splits) * per_fold_cap
        status["budget"] = {
            "max_complete_fits": fit_cap,
            "reserved_complete_fits": reserved,
            "per_stack_complete_fit_cap": per_fold_cap,
            "base_internal_cv_included_in_complete_fit": True,
            "base_internal_subfit_count_bounded_here": False,
        }
        if reserved > fit_cap:
            raise ValueError("outer_complete_fit_budget_exceeded_preflight")
        # Preflight every outer partition before any fit. Missing classes in a
        # test fold remain explicit null per-class recalls, not fabricated zeros.
        train_contexts = []
        for split in plan.splits:
            train, test = (
                np.asarray(split.train_indices),
                np.asarray(split.test_indices),
            )
            if not np.any(weights[train] > 0) or not np.any(weights[test] > 0):
                raise ValueError("outer_partition_has_zero_weight_mass")
            if set(encoded[train]) != set(range(len(keys))):
                raise ValueError("outer_training_class_missing")
            if any(
                not np.any(weights[train][encoded[train] == c] > 0)
                for c in range(len(keys))
            ):
                raise ValueError("outer_training_class_has_zero_weight_mass")
            train_contexts.append(
                context.take(train, parent_split_fingerprint=split.fingerprint)
            )
        status["plan"] = plan.to_metadata()
        scale = float(np.max(weights))
        state = {
            "estimator": clone(estimator),
            "prepared": prepared,
            "config": config,
            "feature_ids": feature_ids,
            "labels": labels,
            "keys": keys,
            "encoded": encoded,
            "weights": weights,
            "scale": scale,
            "plan": plan,
            "coverage": coverage,
            "train_contexts": train_contexts,
            "fit_cap": fit_cap,
            "per_fold_cap": per_fold_cap,
            "temporal_coverage": temporal_coverage,
            "status": status,
            "source_before": source_before,
            "started": started,
        }
        # A caller manifest contributes only its hash to public records; it may
        # include source, registry and environment receipts without leaking paths.
        manifest_hash = _digest({} if identity_manifest is None else identity_manifest)
        state["input_identity"] = _input_identity(state)
        evaluation_identity = _digest(
            {
                "input": state["input_identity"],
                "source": source_before,
                "external_manifest": manifest_hash,
            }
        )
        jobs = []
        for ordinal, split in enumerate(plan.splits):
            test = np.asarray(split.test_indices)
            scaled = weights[test] / scale
            jobs.append(
                {
                    "fold_ordinal": ordinal,
                    "job_identity_sha256": _digest(
                        {
                            "evaluation": evaluation_identity,
                            "ordinal": ordinal,
                            "split": split.fingerprint,
                        }
                    ),
                    "split_fingerprint": split.fingerprint,
                    "test_rows": len(test),
                    "test_row_ids_sha256": _digest(
                        [typed_scalar_key(context.row_ids[j]) for j in test]
                    ),
                    "scaled_weight_mass": float(scaled.sum()),
                    "scaled_class_support": np.bincount(
                        encoded[test], weights=scaled, minlength=len(keys)
                    ).tolist(),
                }
            )
        manifest = {
            "schema": "stacking_outer_prepared_v1",
            "evaluation_identity_sha256": evaluation_identity,
            "identity_manifest_sha256": manifest_hash,
            "source_sha256": source_before,
            "class_order_sha256": _digest(keys),
            "class_count": len(keys),
            "global_weight_scale": scale,
            "expected_jobs": jobs,
        }
        return PreparedStackingOuterCV(
            state, json.dumps(manifest, sort_keys=True, allow_nan=False)
        )
    except Exception as error:  # noqa: BLE001 - sanitized public failure boundary
        _raise_failure(error, status, started, active_stack_fit_unreported)


def _raise_failure(error, status, started, unreported=False):
    if isinstance(error, StackingEvaluationError):
        raise error
    status = dict(status)
    status.update(
        status="failed",
        failure_type=type(error).__name__,
        unreported_failed_stack_fit_work_possible=unreported,
        complete_fits_is_lower_bound=unreported,
        elapsed_seconds=perf_counter() - started,
    )
    # Only static evaluator codes escape. Never persist arbitrary error payloads.
    code = "stacking_outer_evaluation_failed"
    message = str(error)
    if isinstance(error, (ValueError, TypeError)) and message in _PUBLIC_CODES:
        code = message
    raise StackingEvaluationError(code, status) from error


def _validated_prepared(prepared):
    if not isinstance(prepared, PreparedStackingOuterCV):
        raise TypeError("outer_prepared_type_invalid")
    state = prepared._state
    if _input_identity(state) != state["input_identity"]:
        raise ValueError("outer_prepared_input_or_config_changed")
    return state, prepared.evidence_


def _check_source(state):
    if _source_identity() != state["source_before"]:
        raise ValueError("outer_source_changed_during_evaluation")


def run_stacking_outer_fold(prepared, fold_ordinal):
    """Run one real partition from a globally validated plan; return no row data.

    The caller owns atomic storage and attempt history. Exceptions expose only
    aggregate failure evidence. A killed worker has unknown/lower-bound work:
    absence of a successful receipt must never become an exact zero-fit claim.
    """
    started = perf_counter()
    status = {
        "status": "failed",
        "expected_folds": 0,
        "completed_folds": 0,
        "complete_fits": 0,
        "promotion_eligible": False,
        "arms": list(_ARMS),
    }
    unreported = False
    try:
        state, manifest = _validated_prepared(prepared)
        status.update(state["status"])
        _check_source(state)
        ordinal = _positive_integer(fold_ordinal, "outer_fold_ordinal", 0)
        if ordinal >= len(manifest["expected_jobs"]):
            raise ValueError("outer_fold_ordinal_out_of_range")
        job = manifest["expected_jobs"][ordinal]
        status.update(
            active_fold_ordinal=ordinal,
            evaluation_identity_sha256=manifest["evaluation_identity_sha256"],
            job_identity_sha256=job["job_identity_sha256"],
        )
        data, config = state["prepared"], state["config"]
        split = state["plan"].splits[ordinal]
        training_context = state["train_contexts"][ordinal]
        train, test = np.asarray(split.train_indices), np.asarray(split.test_indices)
        labels, weights, encoded = state["labels"], state["weights"], state["encoded"]
        fitted = clone(state["estimator"])
        fitted.set_params(
            random_state=_seed(
                state["estimator"].random_state, "stacking_outer_fit", split.fingerprint
            )
        )
        train_batch = None if data.batches is None else _take_rows(data.batches, train)
        test_batch = None if data.batches is None else _take_rows(data.batches, test)
        unreported = True
        try:
            fitted.fit(
                _take_rows(data.X, train),
                labels[train],
                sample_weight=None if data.sample_weight is None else weights[train],
                resampling_context=training_context,
                batch_labels=train_batch,
                feature_ids=state["feature_ids"],
            )
        except Exception:
            failure = fitted.failure_evidence_
            partial = (
                failure.get("complete_fits_started")
                if isinstance(failure, dict)
                else None
            )
            if (
                isinstance(partial, Integral)
                and not isinstance(partial, bool)
                and partial >= 0
            ):
                status["failed_stack_complete_fits_started"] = int(partial)
                status["complete_fits"] = int(partial)
                status["failed_stack_fit_budget_exceeded"] = (
                    partial > state["per_fold_cap"]
                )
                unreported = False
            if isinstance(failure, dict):
                status["failed_stack_evidence"] = _project_failure(
                    failure, state, ordinal, partial
                )
            raise
        stack_evidence = fitted.evidence_
        consumed = _positive_integer(
            stack_evidence["complete_fits"], "reported_complete_fits"
        )
        status["complete_fits"] = consumed
        unreported = False
        if consumed > state["per_fold_cap"] or consumed > state["fit_cap"]:
            raise ValueError("outer_complete_fit_budget_exceeded_actual")
        member_ids, cube = fitted._aligned_member_probabilities(
            _take_rows(data.X, test), batch_labels=test_batch
        )
        member_ids, cube = _validate_cube(
            member_ids,
            cube,
            fitted.classes_,
            state["keys"],
            len(test),
            config.baseline_id,
        )
        raw_weights = np.asarray(fitted.weights_)
        if (
            raw_weights.dtype.kind not in "biuf"
            or not np.isfinite(raw_weights).all()
            or np.any(raw_weights < 0)
        ):
            raise ValueError("outer_fitted_simplex_invalid")
        mixture = np.asarray(raw_weights, dtype=float)
        if (
            mixture.shape != (len(member_ids),)
            or not np.isfinite(mixture).all()
            or np.any(mixture < 0)
            or not np.isclose(mixture.sum(), 1, rtol=1e-9, atol=1e-9)
        ):
            raise ValueError("outer_fitted_simplex_invalid")
        probabilities = {
            "learned_stack": np.einsum("nmc,m->nc", cube, mixture),
            "uniform": cube.mean(axis=1),
            "fixed_baseline": cube[:, member_ids.index(config.baseline_id), :],
        }
        additive = {
            arm: _additive(
                encoded[test],
                probability,
                weights[test],
                config.epsilon,
                state["scale"],
            )
            for arm, probability in probabilities.items()
        }
        fold = {
            "fold_ordinal": ordinal,
            "split": split.to_metadata(),
            "train_context": training_context.to_metadata(),
            "test_rows": len(test),
            "test_weight_summary": _weight_summary(weights[test]),
            "member_ids": list(member_ids),
            "untouched_outer_probability_diversity": _probability_diversity(
                member_ids, cube, weights[test]
            ),
            "baseline_id": config.baseline_id,
            "control_training_universe": "same_outer_training_full_refit_members",
            "stack_evidence": _project_stack_evidence(stack_evidence, state, ordinal),
            "fit_and_predict_seconds": perf_counter() - started,
            "metrics": {
                arm: _metrics_from_additive(stats) for arm, stats in additive.items()
            },
        }
        _schema(fold["stack_evidence"]["weights"] == mixture.tolist())
        receipt = {
            "schema": "stacking_outer_fold_v1",
            "status": "completed",
            "evaluation_identity_sha256": manifest["evaluation_identity_sha256"],
            "job_identity_sha256": job["job_identity_sha256"],
            "fold_ordinal": ordinal,
            "class_order_sha256": manifest["class_order_sha256"],
            "source_sha256": manifest["source_sha256"],
            "additive": additive,
            "fold": fold,
        }
        receipt["checksum_sha256"] = _digest(receipt)
        _validate_receipt(receipt, state, manifest)
        _check_source(state)
        # JSON round-trip rules out nonfinite/unserializable observer payloads.
        return json.loads(json.dumps(receipt, sort_keys=True, allow_nan=False))
    except Exception as error:  # noqa: BLE001 - sanitized public failure boundary
        _raise_failure(error, status, started, unreported)


_RECEIPT_KEYS = {
    "schema",
    "status",
    "evaluation_identity_sha256",
    "job_identity_sha256",
    "fold_ordinal",
    "class_order_sha256",
    "source_sha256",
    "additive",
    "fold",
    "checksum_sha256",
}

_FOLD_KEYS = {
    "fold_ordinal",
    "split",
    "train_context",
    "test_rows",
    "test_weight_summary",
    "member_ids",
    "untouched_outer_probability_diversity",
    "baseline_id",
    "control_training_universe",
    "stack_evidence",
    "fit_and_predict_seconds",
    "metrics",
}


def _reject_private_payload(value, path=()):
    """Fail closed on row-level fields anywhere in a rich observer receipt."""
    prohibited = {
        "row_ids",
        "train_indices",
        "test_indices",
        "labels",
        "targets",
        "y",
        "X",
        "probabilities",
        "predictions",
        "sample_weights",
        "raw_exception",
        "error_message",
        "traceback",
        "row_arrays",
        "raw_data",
    }
    if isinstance(value, dict):
        if path and path[-1] == "input_content_identity":
            digest_keys = {"X", "y", "batch_labels", "feature_ids_sha256"}
            if (
                set(value) != digest_keys | {"algorithm", "meaning"}
                or value["algorithm"] != "joblib-sha1"
                or value["meaning"] != "content_consistency_not_source_authentication"
            ) or any(
                not isinstance(value[key], str)
                or len(value[key]) != (64 if key == "feature_ids_sha256" else 40)
                or any(char not in "0123456789abcdef" for char in value[key])
                for key in digest_keys
            ):
                raise ValueError("outer_receipt_private_payload_rejected")
            return  # Legacy stack fields named X/y hold hashes, never row data.
        if set(value) & prohibited:
            raise ValueError("outer_receipt_private_payload_rejected")
        for key, child in value.items():
            _reject_private_payload(child, (*path, key))
    elif isinstance(value, (tuple, list)):
        for child in value:
            _reject_private_payload(child, path)


def _schema(condition):
    if not condition:
        raise ValueError("outer_receipt_stack_schema_invalid")


def _hex(value, length=64):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(char in "0123456789abcdef" for char in value)
    )


def _number(value, minimum=0, maximum=None):
    return (
        type(value) in (int, float)
        and np.isfinite(value)
        and value >= minimum
        and (maximum is None or value <= maximum)
    )


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _fit_contract(estimator, context, labels, weights):
    """Reconstruct identity-only expectations; never fit a selector or classifier."""
    config = estimator.config or StackingConfig()
    order = sorted(
        range(len(labels)), key=lambda i: typed_scalar_key(context.row_ids[i])
    )
    context, labels, weights = (
        context.take(order),
        np.asarray(labels)[order],
        np.asarray(weights)[order],
    )
    seed = _seed(estimator.random_state, "stack")
    members = estimator._members(config)
    plan, fallback = None, None
    eligible = np.zeros(len(labels), dtype=bool)
    try:
        plan = resolve_cv(
            context,
            labels,
            n_splits=config.n_splits,
            seed=_seed(seed, "oof_plan"),
            purpose="stacking_oof",
        )
    except ResamplingContractError as error:
        if context.policy.kind == "supplied" or error.code not in {
            "cv_split_impossible",
            "stratification_impossible",
            "group_cv_impossible",
            "group_stratification_impossible",
            "temporal_cv_impossible",
        }:
            raise
        fallback = "split_feasibility:" + error.code
    if plan is not None:
        _schema(len(plan.splits) == config.n_splits)
        eligible = _coverage(plan, context, config.temporal_coverage)
        if eligible.sum() < config.min_oof_rows:
            fallback = "small_oof_row_count"
        elif _effective_rows(weights[eligible]) < config.min_effective_rows:
            fallback = "small_effective_oof_row_count"
        elif any(
            np.count_nonzero((labels[eligible] == label) & (weights[eligible] > 0))
            < config.min_class_rows
            for label in set(labels)
        ):
            fallback = "small_positive_oof_class_count"
        for split in plan.splits:
            train = np.asarray(split.train_indices)
            if any(
                not np.any((labels[train] == label) & (weights[train] > 0))
                for label in set(labels)
            ):
                if (
                    context.policy.kind == "supplied"
                    or split.assignment.source.startswith("caller")
                ):
                    raise ValueError("outer_training_class_has_zero_weight_mass")
                fallback = "split_train_missing_positive_class"
    expected = {}
    for name, prototype, identity in members:
        sequence = []
        splits = [None] if fallback else [*plan.splits, None]
        for split in splits:
            split_id = "full_refit" if split is None else split.fingerprint
            child = (
                context
                if split is None
                else context.take(
                    split.train_indices, parent_split_fingerprint=split.fingerprint
                )
            )
            model = clone(prototype)
            model.random_state = _seed(seed, name, identity, split_id)
            binding = {
                "member_id": name,
                "configuration_sha256": identity,
                "split_fingerprint": split_id,
                "context_sha256": child.fingerprint,
                "seed": model.random_state,
            }
            sequence.append(
                {
                    **binding,
                    "scope": "full_refit" if split is None else "stacking_oof",
                    "fit_identity_sha256": _digest(binding),
                    "fit_config": model._build_fit_config(),
                }
            )
        expected[name] = sequence
    return {
        "context": context,
        "labels": labels,
        "weights": weights,
        "plan": plan,
        "fallback": fallback,
        "eligible": eligible,
        "expected": expected,
    }


def _outer_fit_contract(state, ordinal):
    split = state["plan"].splits[ordinal]
    model = clone(state["estimator"])
    model.random_state = _seed(
        model.random_state, "stacking_outer_fit", split.fingerprint
    )
    indices = np.asarray(split.train_indices)
    return _fit_contract(
        model,
        state["train_contexts"][ordinal],
        state["labels"][indices],
        state["weights"][indices],
    )


_LEDGER_KEYS = {
    "schema_version",
    "scope",
    "internal_selector_subfits_accounted",
    "requested_methods",
    "unregistered_requested_count",
    "requested_methods_sha256",
    "registry_sha256",
    "observer_dependencies_sha256",
    "fit_config_sha256",
    "selector_type",
    "selector_wrappers_followed",
    "selector_config_identity_sha256",
    "selector_result_observed",
    "observed_result_count",
    "observed_terminal_count",
    "observed_terminal_count_basis",
    "unobserved_result_count",
    "unobserved_work_accounting",
    "outcomes",
    "fit_identity_sha256",
}
_OUTCOME_KEYS = {
    "method_id",
    "execution_admitted",
    "admission_basis",
    "result_observed",
    "terminal_observation",
    "terminal_status_observed",
    "execution_status",
    "execution_status_unrecognized",
    "scientific_interpretation",
    "scientific_utility_evaluated",
    "selected_count",
    "candidate_complete",
    "candidate_incomplete",
    "mnpo_eligibility_flag",
    "eligibility_is_not_nonempty_scientific_success",
    "runtime_seconds",
    "runtime_source",
    "reason",
    "reason_provenance",
    "qualification_checks",
    "requested",
}
_INTERPRETATIONS = {
    "unobserved",
    "not_admitted",
    "malformed_or_unrecognized_status",
    "timeout",
    "failure",
    "contract_skip",
    "malformed_candidate_state",
    "budget_fallback",
    "fallback",
    "incomplete",
    "empty_or_abstention",
    "disabled",
    "missing_prerequisite",
    "candidate_shape_unobserved",
    "candidate_available",
    "candidate_completeness_unreported",
}
_REASONS = _METHOD_STOP_REASONS | {
    "no_accessible_method_result",
    "effective_selector_policy_exclusion",
    "non_iid_internal_resampling_unsupported",
    "raw_status_redacted",
    "observed_timeout",
    "observed_terminal_failure",
    "observed_contract_skip",
    "invalid_execution_fields",
    "observed_fallback_not_complete_candidate",
    "observed_incomplete_candidate",
    "observed_empty_result",
    "diakrino_disabled_before_qualification",
    "diakrino_missing_sidecar_path",
    "no_valid_selected_count",
    "nonempty_result_not_proof_of_scientific_utility",
}
__tabnetics_execution_isolated_state__ = {
    "_REASONS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}
_OBSERVER_PATHS = (
    "feature_selection/base.py",
    "feature_selection/registry.py",
    "feature_selection/mnpo/portfolio.py",
    "feature_selection/methods/diakrino_prior.py",
    "feature_selection/diakrino_conformal_selection.py",
)


def _validate_ledger(ledger, expected):
    from tabnetics.feature_selection.registry import METHOD_REGISTRY

    _schema(isinstance(ledger, dict))
    if ledger.get("observer_failed") is True:
        _schema(
            set(ledger)
            == {
                "schema_version",
                "observer_failed",
                "unobserved_work_accounting",
                "fit_identity_sha256",
            }
        )
        _schema(
            ledger["schema_version"] == "stacking_method_execution_v1"
            and ledger["unobserved_work_accounting"] == "unknown_observer_failure"
            and ledger["fit_identity_sha256"] == expected["fit_identity_sha256"]
        )
        return
    _schema(set(ledger) == _LEDGER_KEYS)
    config = expected["fit_config"]
    declared = config.enabled_methods
    requested = (
        set(declared)
        if declared is not None
        else {name for name, spec in METHOD_REGISTRY.items() if spec.default_enabled}
    )
    wanted = sorted(requested.intersection(METHOD_REGISTRY))
    _schema(
        ledger["schema_version"] == "stacking_method_execution_v1"
        and ledger["scope"] == "accessible_final_selector_of_this_complete_fit"
        and ledger["internal_selector_subfits_accounted"] is False
        and ledger["requested_methods"] == wanted
        and ledger["unregistered_requested_count"]
        == len(requested.difference(METHOD_REGISTRY))
        and _integer(ledger["unregistered_requested_count"])
        and ledger["requested_methods_sha256"] == _digest(sorted(requested))
        and ledger["fit_config_sha256"] == _digest(config)
        and ledger["fit_identity_sha256"] == expected["fit_identity_sha256"]
        and ledger["registry_sha256"]
        == _digest({name: asdict(spec) for name, spec in METHOD_REGISTRY.items()})
    )
    root = Path(__file__).resolve().parents[1]
    _schema(
        ledger["observer_dependencies_sha256"]
        == {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest()
            for path in _OBSERVER_PATHS
        }
    )
    _schema(
        ledger["selector_type"] is None
        or (
            isinstance(ledger["selector_type"], str)
            and ledger["selector_type"].startswith("tabnetics.")
            and all(char.isalnum() or char in "._" for char in ledger["selector_type"])
        )
    )
    _schema(
        _integer(ledger["selector_wrappers_followed"])
        and ledger["selector_wrappers_followed"] <= 8
        and _hex(ledger["selector_config_identity_sha256"])
        and type(ledger["selector_result_observed"]) is bool
        and ledger["observed_terminal_count_basis"]
        == "explicit_allowlisted_execution_status_only"
        and ledger["unobserved_work_accounting"]
        == "unknown_not_zero_including_killed_or_unpublished_work"
    )
    outcomes = ledger["outcomes"]
    _schema(isinstance(outcomes, list) and len(outcomes) <= len(METHOD_REGISTRY))
    names = []
    for outcome in outcomes:
        _schema(isinstance(outcome, dict))
        name = outcome.get("method_id")
        _schema(isinstance(name, str) and name in METHOD_REGISTRY)
        _schema(
            set(outcome)
            == _OUTCOME_KEYS
            | ({"method_role"} if name == "pathway_group_sparse_lasso" else set())
        )
        if name == "pathway_group_sparse_lasso":
            _schema(outcome["method_role"] == "cpu_training_only_inferred_grouping")
        names.append(name)
        for key in (
            "execution_admitted",
            "candidate_complete",
            "candidate_incomplete",
            "mnpo_eligibility_flag",
        ):
            _schema(outcome[key] is None or type(outcome[key]) is bool)
        for key in (
            "result_observed",
            "terminal_status_observed",
            "execution_status_unrecognized",
            "requested",
        ):
            _schema(type(outcome[key]) is bool)
        _schema(
            outcome["requested"] == (name in requested)
            and outcome["scientific_utility_evaluated"] is False
            and outcome["eligibility_is_not_nonempty_scientific_success"] is True
            and (
                outcome["selected_count"] is None or _integer(outcome["selected_count"])
            )
            and outcome["admission_basis"]
            in {"observed_result", "effective_selector_policy", "unobserved"}
            and outcome["scientific_interpretation"] in _INTERPRETATIONS
            and outcome["reason"] in _REASONS
            and outcome["reason_provenance"]
            in {
                "method_payload_allowlist",
                "observer_interpretation",
                "derived_effective_selector_policy",
                "selector_resampling_diagnostics_allowlist",
                "derived_frozen_config_observed_empty_known_guard",
            }
            and outcome["qualification_checks"]
            in {"unobserved", "not_reached_by_known_guard"}
        )
        status = outcome["execution_status"]
        _schema(status is None or status in _METHOD_EXECUTION_STATUSES)
        _schema(
            outcome["terminal_status_observed"] == (status is not None)
            and outcome["terminal_observation"]
            == (
                "explicit_execution_status"
                if status is not None
                else "returned_result_without_status"
                if outcome["result_observed"]
                else "unobserved"
            )
        )
        _schema(
            outcome["runtime_seconds"] is None or _number(outcome["runtime_seconds"])
        )
        _schema(
            outcome["runtime_source"]
            in {
                None,
                "execution_provenance.runtime_seconds",
                "method_payload.elapsed_seconds",
            }
        )
        _schema(
            (outcome["runtime_seconds"] is None) == (outcome["runtime_source"] is None)
        )
        if outcome["result_observed"]:
            _schema(
                outcome["execution_admitted"] is True
                and outcome["admission_basis"] == "observed_result"
            )
        if outcome["scientific_interpretation"] in {"disabled", "missing_prerequisite"}:
            _schema(
                name.startswith("diakrino_")
                and outcome["selected_count"] == 0
                and outcome["qualification_checks"] == "not_reached_by_known_guard"
            )
    _schema(names == sorted(set(names)) and set(wanted).issubset(names))
    for key, total in (
        ("observed_result_count", sum(item["result_observed"] for item in outcomes)),
        (
            "observed_terminal_count",
            sum(item["terminal_status_observed"] for item in outcomes),
        ),
        (
            "unobserved_result_count",
            sum(not item["result_observed"] for item in outcomes),
        ),
    ):
        _schema(_integer(ledger[key]) and ledger[key] == total)


_PROJECT_KEYS = {
    "schema_version",
    "rich_evidence_sha256",
    "projection_sha256",
    "complete_fits",
    "training_rows",
    "training_row_ids_sha256",
    "member_ids",
    "weights",
    "fallback_reason",
    "config_sha256",
    "input_content_identity",
    "oof_plan_sha256",
    "oof_eligible_rows",
    "oof_excluded_rows",
    "oof_effective_rows",
    "oof_completed",
    "oof_training_probability_diversity",
    "fits",
    "exclusions",
    "lineage_sha256",
    "solver_sha256",
}
_FIT_KEYS = {
    "member_id",
    "scope",
    "split_fingerprint",
    "configuration_sha256",
    "seed",
    "fit_status",
    "fit_seconds",
    "context_sha256",
    "method_execution",
}


def _project_stack_evidence(rich, state, ordinal):
    contract = _outer_fit_contract(state, ordinal)
    projected = {
        "schema_version": "stacking_outer_fit_projection_v1",
        "rich_evidence_sha256": _digest(rich),
        "complete_fits": rich["complete_fits"],
        "training_rows": len(contract["labels"]),
        "training_row_ids_sha256": _digest(contract["context"].row_ids),
        "member_ids": rich["member_ids"],
        "weights": rich["weights"],
        "fallback_reason": rich["fallback_reason"],
        "config_sha256": rich["config_sha256"],
        "input_content_identity": rich["input_content_identity"],
        "oof_plan_sha256": None
        if rich["oof_plan"] is None
        else _digest(rich["oof_plan"]),
        "oof_eligible_rows": rich["oof_eligible_rows"],
        "oof_excluded_rows": rich["oof_excluded_rows"],
        "oof_effective_rows": rich["oof_effective_rows"],
        "oof_completed": rich["oof_completed"],
        "oof_training_probability_diversity": rich[
            "oof_training_probability_diversity"
        ],
        "lineage_sha256": _digest(rich["member_lineage"]),
        "solver_sha256": _digest(rich["solver"]),
        "fits": [],
        "exclusions": [
            {"member_id": item["member_id"], "reason_sha256": _digest(item["reason"])}
            for item in rich["exclusions"]
        ],
    }
    for fit in rich["fits"]:
        expected = next(
            item
            for item in contract["expected"][fit["member_id"]]
            if item["split_fingerprint"] == fit["split_fingerprint"]
        )
        projected["fits"].append(
            {
                **{key: fit[key] for key in _FIT_KEYS - {"context_sha256"}},
                "context_sha256": expected["context_sha256"],
            }
        )
    projected["projection_sha256"] = _digest(projected)
    return projected


def _project_failure(rich, state, ordinal, started_count):
    """Project accessible failure ledgers; malformed/missing ones stay unknown."""
    output = {
        "schema_version": "stacking_outer_failure_projection_v1",
        "fits": [],
        "complete_fits_started": started_count if _integer(started_count) else None,
        "missing_or_invalid_fit_ledgers": None,
        "work_accounting": "unknown_unpublished_work",
    }
    try:
        contract = _outer_fit_contract(state, ordinal)
        seen = set()
        for raw in rich.get("fits", []):
            try:
                target = next(
                    item
                    for item in contract["expected"][raw["member_id"]]
                    if item["split_fingerprint"] == raw["split_fingerprint"]
                )
                _schema(target["fit_identity_sha256"] not in seen)
                _schema(
                    all(
                        raw[key] == target[key]
                        for key in (
                            "member_id",
                            "scope",
                            "split_fingerprint",
                            "configuration_sha256",
                            "seed",
                        )
                    )
                )
                _schema(
                    raw["fit_status"] in {"completed", "failed_or_unfinished"}
                    and _number(raw["fit_seconds"])
                )
                _validate_ledger(raw["method_execution"], target)
                output["fits"].append(
                    {
                        **{key: raw[key] for key in _FIT_KEYS - {"context_sha256"}},
                        "context_sha256": target["context_sha256"],
                    }
                )
                seen.add(target["fit_identity_sha256"])
            except (ValueError, KeyError, TypeError, StopIteration):
                continue  # Do not serialize the malformed observer record.
    except Exception:  # noqa: BLE001 - reporting never replaces the fit failure
        output["fits"] = []
    if _integer(started_count):
        output["missing_or_invalid_fit_ledgers"] = max(
            0, started_count - len(output["fits"])
        )
    return output


def _validate_projection(value, state, ordinal):
    _schema(isinstance(value, dict) and set(value) == _PROJECT_KEYS)
    _schema(
        value["schema_version"] == "stacking_outer_fit_projection_v1"
        and value["projection_sha256"]
        == _digest(
            {key: child for key, child in value.items() if key != "projection_sha256"}
        )
    )
    for key in ("rich_evidence_sha256", "lineage_sha256", "solver_sha256"):
        _schema(_hex(value[key]))
    contract = _outer_fit_contract(state, ordinal)
    _schema(
        value["training_rows"] == len(contract["labels"])
        and _integer(value["training_rows"], 1)
        and value["training_row_ids_sha256"] == _digest(contract["context"].row_ids)
        and value["config_sha256"] == _digest(state["config"])
    )
    content = value["input_content_identity"]
    _schema(
        isinstance(content, dict)
        and set(content)
        == {"algorithm", "meaning", "X", "y", "batch_labels", "feature_ids_sha256"}
    )
    _schema(
        content["algorithm"] == "joblib-sha1"
        and content["meaning"] == "content_consistency_not_source_authentication"
        and all(_hex(content[key], 40) for key in ("X", "y", "batch_labels"))
        and _hex(content["feature_ids_sha256"])
    )
    plan = contract["plan"]
    _schema(
        value["oof_plan_sha256"]
        == (None if plan is None else _digest(plan.to_metadata()))
        and _integer(value["oof_eligible_rows"])
        and _integer(value["oof_excluded_rows"])
        and value["oof_eligible_rows"] == int(contract["eligible"].sum())
        and value["oof_excluded_rows"] == int((~contract["eligible"]).sum())
        and _number(value["oof_effective_rows"])
        and np.isclose(
            value["oof_effective_rows"],
            _effective_rows(contract["weights"][contract["eligible"]]),
            rtol=1e-12,
            atol=1e-12,
        )
    )
    _schema(type(value["oof_completed"]) is bool)
    fallback = value["fallback_reason"]
    if contract["fallback"] is not None:
        _schema(
            fallback == contract["fallback"]
            and value["oof_completed"] is False
            and value["member_ids"] == [state["config"].baseline_id]
        )
    else:
        _schema(
            value["oof_completed"] is True
            and (
                fallback is None
                or isinstance(fallback, str)
                and fallback
                in {
                    "optimizer:optimizer_exception",
                    "optimizer:optimizer_failed",
                    "optimizer:invalid_optimizer_result",
                }
            )
        )
    ids = value["member_ids"]
    _schema(
        isinstance(ids, list)
        and ids
        and all(isinstance(name, str) for name in ids)
        and len(set(ids)) == len(ids)
        and set(ids) <= set(contract["expected"])
    )
    weights = value["weights"]
    _schema(
        isinstance(weights, list)
        and len(weights) == len(ids)
        and all(_number(weight, maximum=1) for weight in weights)
        and np.isclose(sum(weights), 1, rtol=1e-9, atol=1e-9)
    )
    exclusions = value["exclusions"]
    _schema(isinstance(exclusions, list))
    excluded = []
    for item in exclusions:
        _schema(
            isinstance(item, dict)
            and set(item) == {"member_id", "reason_sha256"}
            and isinstance(item["member_id"], str)
            and _hex(item["reason_sha256"])
        )
        excluded.append(item["member_id"])
    _schema(excluded == sorted(set(excluded)) and not set(excluded) & set(ids))
    if contract["fallback"] is None:
        _schema(set(ids) | set(excluded) == set(contract["expected"]))
    else:
        _schema(not excluded)
    fits = value["fits"]
    _schema(
        isinstance(fits, list)
        and _integer(value["complete_fits"], 1)
        and len(fits) == value["complete_fits"]
    )
    cursor = 0
    for name in sorted(set(ids) | set(excluded)):
        observed = []
        while cursor < len(fits) and fits[cursor].get("member_id") == name:
            observed.append(fits[cursor])
            cursor += 1
        expected = contract["expected"][name]
        _schema(
            len(observed) == len(expected)
            if name in ids
            else 1 <= len(observed) <= len(expected)
        )
        for fit, target in zip(observed, expected):
            _schema(isinstance(fit, dict) and set(fit) == _FIT_KEYS)
            _schema(
                all(
                    fit[key] == target[key]
                    for key in (
                        "member_id",
                        "scope",
                        "split_fingerprint",
                        "configuration_sha256",
                        "seed",
                        "context_sha256",
                    )
                )
            )
            _schema(
                fit["fit_status"] == "completed"
                and _number(fit["fit_seconds"])
                and type(fit["seed"]) is int
            )
            _validate_ledger(fit["method_execution"], target)
    _schema(cursor == len(fits))
    if value["oof_completed"]:
        _validate_diversity(
            value["oof_training_probability_diversity"], ids, value["oof_eligible_rows"]
        )
    else:
        _schema(value["oof_training_probability_diversity"] is None)


def validate_stacking_outer_fold_receipt(prepared, receipt):
    """Validate one receipt before publication; return a defensive JSON copy."""
    state, manifest = _validated_prepared(prepared)
    _check_source(state)
    _validate_receipt(receipt, state, manifest)
    return json.loads(json.dumps(receipt, sort_keys=True, allow_nan=False))


_FAILURE_RECEIPT_KEYS = {
    "schema",
    "status",
    "evaluation_identity_sha256",
    "job_identity_sha256",
    "fold_ordinal",
    "code",
    "evidence",
    "checksum_sha256",
}
_FAILURE_PROJECTION_KEYS = {
    "schema_version",
    "fits",
    "complete_fits_started",
    "missing_or_invalid_fit_ledgers",
    "work_accounting",
}


def _validate_failure_projection(value, state, ordinal, started):
    _schema(isinstance(value, dict) and set(value) == _FAILURE_PROJECTION_KEYS)
    _schema(
        value["schema_version"] == "stacking_outer_failure_projection_v1"
        and value["work_accounting"] == "unknown_unpublished_work"
        and value["complete_fits_started"]
        == (started if _integer(started) else None)
    )
    fits = value["fits"]
    _schema(isinstance(fits, list))
    if _integer(started):
        _schema(
            len(fits) <= started
            and value["missing_or_invalid_fit_ledgers"] == started - len(fits)
        )
    else:
        _schema(value["missing_or_invalid_fit_ledgers"] is None)
    contract = _outer_fit_contract(state, ordinal)
    expected = [item for sequence in contract["expected"].values() for item in sequence]
    cursor = 0
    for fit in fits:
        _schema(isinstance(fit, dict) and set(fit) == _FIT_KEYS)
        matched = None
        while cursor < len(expected):
            target = expected[cursor]
            cursor += 1
            if all(
                fit.get(key) == target[key]
                for key in (
                    "member_id",
                    "scope",
                    "split_fingerprint",
                    "configuration_sha256",
                    "seed",
                    "context_sha256",
                )
            ):
                matched = target
                break
        _schema(matched is not None)
        _schema(
            fit["fit_status"] in {"completed", "failed_or_unfinished"}
            and _number(fit["fit_seconds"])
            and type(fit["seed"]) is int
        )
        _validate_ledger(fit["method_execution"], matched)


def _validate_failure_evidence(evidence, state, manifest, ordinal):
    required = set(state["status"]) | {
        "active_fold_ordinal",
        "evaluation_identity_sha256",
        "job_identity_sha256",
        "failure_type",
        "unreported_failed_stack_fit_work_possible",
        "complete_fits_is_lower_bound",
        "elapsed_seconds",
    }
    optional = {
        "failed_stack_complete_fits_started",
        "failed_stack_fit_budget_exceeded",
        "failed_stack_evidence",
    }
    _schema(
        isinstance(evidence, dict)
        and required <= set(evidence) <= required | optional
    )
    _reject_private_payload(evidence)
    for key, value in state["status"].items():
        if key not in {"status", "complete_fits"}:
            _schema(evidence[key] == value)
    job = manifest["expected_jobs"][ordinal]
    _schema(
        evidence["schema"] == "stacking_outer_cv_v1"
        and evidence["status"] == "failed"
        and evidence["promotion_eligible"] is False
        and evidence["completed_folds"] == 0
        and _integer(evidence["complete_fits"])
        and evidence["active_fold_ordinal"] == ordinal
        and evidence["evaluation_identity_sha256"]
        == manifest["evaluation_identity_sha256"]
        and evidence["job_identity_sha256"] == job["job_identity_sha256"]
        and isinstance(evidence["failure_type"], str)
        and 1 <= len(evidence["failure_type"]) <= 128
        and all(char.isalnum() or char in "_." for char in evidence["failure_type"])
        and type(evidence["unreported_failed_stack_fit_work_possible"]) is bool
        and type(evidence["complete_fits_is_lower_bound"]) is bool
        and evidence["complete_fits_is_lower_bound"]
        == evidence["unreported_failed_stack_fit_work_possible"]
        and _number(evidence["elapsed_seconds"])
    )
    has_started = "failed_stack_complete_fits_started" in evidence
    _schema(has_started == ("failed_stack_fit_budget_exceeded" in evidence))
    started = evidence.get("failed_stack_complete_fits_started")
    if has_started:
        _schema(
            _integer(started)
            and started == evidence["complete_fits"]
            and type(evidence["failed_stack_fit_budget_exceeded"]) is bool
            and evidence["failed_stack_fit_budget_exceeded"]
            == (started > state["per_fold_cap"])
        )
    if "failed_stack_evidence" in evidence:
        _validate_failure_projection(
            evidence["failed_stack_evidence"], state, ordinal, started
        )


def validate_stacking_outer_fold_failure_receipt(prepared, receipt):
    """Validate one aggregate-only failed-fold transport receipt."""
    state, manifest = _validated_prepared(prepared)
    _check_source(state)
    _schema(isinstance(receipt, dict) and set(receipt) == _FAILURE_RECEIPT_KEYS)
    ordinal = receipt.get("fold_ordinal")
    _schema(_integer(ordinal) and ordinal < len(manifest["expected_jobs"]))
    job = manifest["expected_jobs"][ordinal]
    _schema(
        receipt["schema"] == "stacking_outer_fold_failure_v1"
        and receipt["status"] == "failed"
        and receipt["evaluation_identity_sha256"]
        == manifest["evaluation_identity_sha256"]
        and receipt["job_identity_sha256"] == job["job_identity_sha256"]
        and receipt["code"]
        in _PUBLIC_CODES | {"stacking_outer_evaluation_failed"}
        and receipt["checksum_sha256"]
        == _digest(
            {key: value for key, value in receipt.items() if key != "checksum_sha256"}
        )
    )
    _validate_failure_evidence(receipt["evidence"], state, manifest, ordinal)
    return json.loads(json.dumps(receipt, sort_keys=True, allow_nan=False))


def make_stacking_outer_fold_failure_receipt(prepared, fold_ordinal, error):
    """Convert only this evaluator's sanitized exception into strict transport."""
    if not isinstance(error, StackingEvaluationError):
        raise TypeError("outer_failure_requires_StackingEvaluationError")
    state, manifest = _validated_prepared(prepared)
    _check_source(state)
    ordinal = _positive_integer(fold_ordinal, "outer_fold_ordinal", 0)
    if ordinal >= len(manifest["expected_jobs"]):
        raise ValueError("outer_fold_ordinal_out_of_range")
    job = manifest["expected_jobs"][ordinal]
    receipt = {
        "schema": "stacking_outer_fold_failure_v1",
        "status": "failed",
        "evaluation_identity_sha256": manifest["evaluation_identity_sha256"],
        "job_identity_sha256": job["job_identity_sha256"],
        "fold_ordinal": ordinal,
        "code": error.code,
        "evidence": error.evidence_,
    }
    receipt["checksum_sha256"] = _digest(receipt)
    return validate_stacking_outer_fold_failure_receipt(prepared, receipt)


def _validate_diversity(diversity, members, rows):
    expected_pairs = [
        (left, right) for j, left in enumerate(members) for right in members[j + 1 :]
    ]
    if (
        not isinstance(diversity, dict)
        or set(diversity)
        != {
            "pair_count",
            "eligible_rows",
            "mean_pair_total_variation",
            "exact_equal_pair_count",
            "equality_scope",
            "pairs",
        }
        or diversity["pair_count"] != len(expected_pairs)
        or diversity["eligible_rows"] != rows
        or not isinstance(diversity["pairs"], list)
        or len(diversity["pairs"]) != len(expected_pairs)
    ):
        raise ValueError("outer_receipt_diversity_invalid")
    _schema(
        all(
            _integer(diversity[key])
            for key in ("pair_count", "eligible_rows", "exact_equal_pair_count")
        )
    )
    _schema(
        diversity["mean_pair_total_variation"] is None
        or _number(diversity["mean_pair_total_variation"], maximum=1 + 1e-9)
    )
    distances, equals = [], []
    for pair, (left, right) in zip(diversity["pairs"], expected_pairs):
        if (
            not isinstance(pair, dict)
            or set(pair)
            != {
                "left_member",
                "right_member",
                "weighted_mean_total_variation",
                "exact_equal_on_all_eligible_rows",
            }
            or pair["left_member"] != left
            or pair["right_member"] != right
        ):
            raise ValueError("outer_receipt_diversity_invalid")
        distance, equal = (
            pair["weighted_mean_total_variation"],
            pair["exact_equal_on_all_eligible_rows"],
        )
        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not np.isfinite(distance)
            or not 0 <= distance <= 1 + 1e-9
            or not isinstance(equal, bool)
            or (equal and distance != 0)
        ):
            raise ValueError("outer_receipt_diversity_invalid")
        distances.append(distance)
        equals.append(equal)
    if (
        diversity["exact_equal_pair_count"] != sum(equals)
        or diversity["mean_pair_total_variation"]
        != (float(np.mean(distances)) if distances else None)
        or diversity["equality_scope"]
        != "all_eligible_rows_including_zero_weight_rows_not_future_equivalence"
    ):
        raise ValueError("outer_receipt_diversity_invalid")


def _validate_receipt(receipt, state, manifest):
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_KEYS:
        raise ValueError("outer_receipt_schema_invalid")
    _reject_private_payload(receipt)
    unsigned = {
        key: value for key, value in receipt.items() if key != "checksum_sha256"
    }
    if _digest(unsigned) != receipt["checksum_sha256"]:
        raise ValueError("outer_receipt_checksum_mismatch")
    ordinal = _positive_integer(receipt["fold_ordinal"], "outer_fold_ordinal", 0)
    if ordinal >= len(manifest["expected_jobs"]):
        raise ValueError("outer_receipt_extra_fold")
    job = manifest["expected_jobs"][ordinal]
    if (
        receipt["schema"] != "stacking_outer_fold_v1"
        or receipt["status"] != "completed"
        or receipt["evaluation_identity_sha256"]
        != manifest["evaluation_identity_sha256"]
        or receipt["job_identity_sha256"] != job["job_identity_sha256"]
        or receipt["class_order_sha256"] != manifest["class_order_sha256"]
        or receipt["source_sha256"] != manifest["source_sha256"]
    ):
        raise ValueError("outer_receipt_identity_mismatch")
    fold = receipt["fold"]
    if not isinstance(fold, dict) or set(fold) != _FOLD_KEYS:
        raise ValueError("outer_receipt_fold_schema_invalid")
    _schema(_integer(fold["fold_ordinal"]) and _integer(fold["test_rows"], 1))
    _validate_projection(fold["stack_evidence"], state, ordinal)
    members = fold["member_ids"]
    requested = {name for name, _, _ in state["estimator"]._members(state["config"])}
    if (
        not isinstance(members, list)
        or not members
        or any(not isinstance(name, str) for name in members)
        or len(set(members)) != len(members)
        or not set(members) <= requested
        or state["config"].baseline_id not in members
    ):
        raise ValueError("outer_receipt_member_universe_invalid")
    stack_members = fold.get("stack_evidence", {}).get("member_ids")
    if stack_members is not None and stack_members != members:
        raise ValueError("outer_receipt_member_universe_invalid")
    seconds = fold["fit_and_predict_seconds"]
    test = np.asarray(state["plan"].splits[ordinal].test_indices)
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not np.isfinite(seconds)
        or seconds < 0
        or fold["test_weight_summary"] != _weight_summary(state["weights"][test])
    ):
        raise ValueError("outer_receipt_fold_coverage_mismatch")
    _validate_diversity(
        fold["untouched_outer_probability_diversity"], members, job["test_rows"]
    )
    if (
        not isinstance(fold, dict)
        or fold.get("fold_ordinal") != ordinal
        or fold.get("split") != state["plan"].splits[ordinal].to_metadata()
        or fold.get("train_context") != state["train_contexts"][ordinal].to_metadata()
        or fold.get("test_rows") != job["test_rows"]
        or fold.get("baseline_id") != state["config"].baseline_id
        or fold.get("control_training_universe")
        != "same_outer_training_full_refit_members"
    ):
        raise ValueError("outer_receipt_fold_coverage_mismatch")
    stats = receipt["additive"]
    if not isinstance(stats, dict) or set(stats) != set(_ARMS):
        raise ValueError("outer_receipt_arm_coverage_mismatch")
    metric_keys = {
        "balanced_accuracy",
        "macro_f1",
        "worst_class_recall",
        "per_class_recall",
        "scored_class_count",
        "log_loss",
    }
    metrics = fold["metrics"]
    _schema(isinstance(metrics, dict) and set(metrics) == set(_ARMS))
    for metric in metrics.values():
        _schema(isinstance(metric, dict) and set(metric) == metric_keys)
        _schema(
            all(
                _number(metric[key], maximum=1)
                for key in ("balanced_accuracy", "macro_f1", "worst_class_recall")
            )
            and _number(metric["log_loss"])
            and _integer(metric["scored_class_count"], 1)
            and isinstance(metric["per_class_recall"], list)
            and len(metric["per_class_recall"]) == len(state["keys"])
            and all(
                value is None or _number(value, maximum=1)
                for value in metric["per_class_recall"]
            )
        )
    for arm in _ARMS:
        entry = stats[arm]
        if not isinstance(entry, dict) or set(entry) != {
            "confusion",
            "weight_mass",
            "loss_numerator",
        }:
            raise ValueError("outer_receipt_additive_schema_invalid")
        matrix = np.asarray(entry["confusion"])
        if (
            matrix.dtype.kind not in "iuf"
            or matrix.shape != (len(state["keys"]),) * 2
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
        ):
            raise ValueError("outer_receipt_confusion_invalid")
        mass, loss = entry["weight_mass"], entry["loss_numerator"]
        if (
            any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not np.isfinite(v)
                for v in (mass, loss)
            )
            or mass <= 0
            or loss < 0
        ):
            raise ValueError("outer_receipt_mass_or_loss_invalid")
        if (
            not np.isclose(mass, job["scaled_weight_mass"], rtol=1e-12, atol=0)
            or not np.allclose(
                matrix.sum(axis=1), job["scaled_class_support"], rtol=1e-12, atol=0
            )
            or loss > -np.log(state["config"].epsilon) * mass + 1e-10
        ):
            raise ValueError("outer_receipt_mass_or_support_mismatch")
        expected_metrics = _metrics_from_additive(entry)
        if fold.get("metrics", {}).get(arm) != expected_metrics:
            raise ValueError("outer_receipt_fold_metrics_mismatch")
    consumed = _positive_integer(
        fold.get("stack_evidence", {}).get("complete_fits"),
        "outer_receipt_complete_fits",
    )
    if consumed > state["per_fold_cap"]:
        raise ValueError("outer_complete_fit_budget_exceeded_actual")
    return ordinal, consumed


def reduce_stacking_outer_cv(prepared, receipts):
    """Validate exactly one successful receipt per frozen fold, then sum in order.

    Confusions/losses share the global dataset weight scale. Fold means are not
    pooled; fold diversity stays attached to its own admitted member universe.
    """
    started = perf_counter()
    status = {
        "expected_folds": 0,
        "completed_folds": 0,
        "complete_fits": 0,
        "status": "failed",
        "promotion_eligible": False,
        "arms": list(_ARMS),
    }
    indexed = {}
    try:
        state, manifest = _validated_prepared(prepared)
        status.update(state["status"])
        for receipt in receipts:
            ordinal, consumed = _validate_receipt(receipt, state, manifest)
            if ordinal in indexed:
                raise ValueError("outer_receipt_duplicate_fold")
            indexed[ordinal] = receipt
            status["complete_fits"] += consumed
            status["completed_folds"] += 1
        if set(indexed) != set(range(len(manifest["expected_jobs"]))):
            raise ValueError("outer_receipt_missing_folds")
        if status["complete_fits"] > state["fit_cap"]:
            raise ValueError("outer_complete_fit_budget_exceeded_actual")
        _check_source(state)
        ordered = [indexed[j] for j in range(len(indexed))]
        totals = {}
        for arm in _ARMS:
            confusion = np.zeros((len(state["keys"]), len(state["keys"])))
            mass = loss = 0.0
            for receipt in ordered:
                entry = receipt["additive"][arm]
                confusion += np.asarray(entry["confusion"])
                mass += entry["weight_mass"]
                loss += entry["loss_numerator"]
            totals[arm] = {
                "confusion": confusion.tolist(),
                "weight_mass": mass,
                "loss_numerator": loss,
            }
        data, coverage = state["prepared"], state["coverage"]
        records = [receipt["fold"] for receipt in ordered]
        status.update(
            {
                "status": "completed",
                "source_sha256_after": state["source_before"],
                "evaluation_identity_sha256": manifest["evaluation_identity_sha256"],
                "scope": "entire_stack_refitted_inside_untouched_outer_folds",
                "controls": "same_admitted_full_refit_members_same_rows_same_weights",
                "metric_aggregation": "pooled_outer_rows_not_independent_fold_replications",
                "additive_aggregation": "global_max_weight_scale_canonical_fold_order",
                "numerical_equivalence_tolerance": {"rtol": 1e-12, "atol": 1e-12},
                "metric_contract": "weighted_BA_present_classes;macro_F1_fixed_classes_zero_division0;clipped_NLL",
                "log_loss_epsilon": state["config"].epsilon,
                "class_count": len(state["keys"]),
                "class_order_sha256": _digest(state["keys"]),
                "row_identity_origin": data.row_identity_origin,
                "context": data.context.to_metadata(
                    sample_weights_consumed=True,
                    sample_weight_usage="outer_metrics_and_forwarded_training_weights",
                ),
                "coverage": {
                    "total_rows": len(data.y),
                    "eligible_rows": int(coverage.sum()),
                    "excluded_rows": int((~coverage).sum()),
                    "temporal_policy": state["temporal_coverage"],
                    "eligible_row_ids_sha256": _digest(
                        [
                            typed_scalar_key(data.context.row_ids[j])
                            for j in np.flatnonzero(coverage)
                        ]
                    ),
                    "excluded_row_ids_sha256": _digest(
                        [
                            typed_scalar_key(data.context.row_ids[j])
                            for j in np.flatnonzero(~coverage)
                        ]
                    ),
                },
                "metrics": {
                    arm: _metrics_from_additive(total) for arm, total in totals.items()
                },
                "folds": records,
                "paired_fold_harm_counts": {
                    control: sum(
                        fold["metrics"]["learned_stack"]["balanced_accuracy"]
                        < fold["metrics"][control]["balanced_accuracy"]
                        for fold in records
                    )
                    for control in ("uniform", "fixed_baseline")
                },
                "elapsed_seconds": perf_counter() - state["started"],
            }
        )
        return StackingOuterCVResult(
            json.dumps(status, sort_keys=True, allow_nan=False)
        )
    except Exception as error:  # noqa: BLE001 - sanitized public failure boundary
        missing = sorted(set(range(status["expected_folds"])) - set(indexed))
        status["missing_fold_ordinals"] = missing
        status["failed_or_missing_attempt_work_not_in_success_receipts"] = bool(missing)
        _raise_failure(error, status, started, bool(missing))


def evaluate_stacking_outer_cv(
    estimator,
    X,
    y,
    *,
    n_splits=3,
    sample_weight=None,
    resampling_context=None,
    batch_labels=None,
    feature_ids=None,
    max_complete_fits=128,
    temporal_coverage="reject",
    identity_manifest=None,
):
    """Sequential convenience API using the same prepare, worker and reducer."""
    prepared = prepare_stacking_outer_cv(
        estimator,
        X,
        y,
        n_splits=n_splits,
        sample_weight=sample_weight,
        resampling_context=resampling_context,
        batch_labels=batch_labels,
        feature_ids=feature_ids,
        max_complete_fits=max_complete_fits,
        temporal_coverage=temporal_coverage,
        identity_manifest=identity_manifest,
    )
    receipts = []
    try:
        for job in prepared.evidence_["expected_jobs"]:
            receipts.append(run_stacking_outer_fold(prepared, job["fold_ordinal"]))
    except StackingEvaluationError as error:
        evidence = error.evidence_
        evidence["completed_folds"] = len(receipts)
        evidence["complete_fits"] += sum(
            receipt["fold"]["stack_evidence"]["complete_fits"] for receipt in receipts
        )
        raise StackingEvaluationError(error.code, evidence) from error
    return reduce_stacking_outer_cv(prepared, receipts)
