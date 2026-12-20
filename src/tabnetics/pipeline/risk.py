"""Opt-in raw-row calibration of one portable numeric DFFS classifier."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

from tabnetics.classification.conformal_risk import DensityRatioProvenance, _finite_real
from tabnetics.classification.conformance import (
    ProbabilityRequirement,
    extract_probability_matrix,
    inspect_fitted_classifier,
)
from tabnetics.classification.risk_policy import (
    RiskPolicy,
    _calibrate,
    _group_keys,
    _positions,
)
from tabnetics.datasets.schema import DatasetSchema

from .bundle import _encode_labels, _sha256_json, load_safe_dffs_bundle
from .estimator import DFFSClassifier
from .resampling import (
    FitResamplingContext,
    SplitAssignment,
    _sha256,
    _vector_record,
    ensure_fit_resampling_context,
    resolve_assignment,
    resolve_holdout,
    typed_scalar_key,
)
from .risk_bundle import _aligned_index, _iid, _make_bundle, load_safe_risk_bundle

_PURPOSE = "risk_calibration"
_DEFAULT_POLICY = RiskPolicy()
__tabnetics_execution_isolated_state__ = {
    "_DEFAULT_POLICY": {"provider": "clean_isolated_reference_v1", "dependencies": ()}
}


def _risk_context(X, y, context):
    if context is None:
        return FitResamplingContext.iid(len(X), row_ids=_aligned_index(X, y))
    context = ensure_fit_resampling_context(context, n_rows=len(X))
    if context.sample_weights:
        raise ValueError("risk control does not support context sample weights")
    _aligned_index(X, y, row_ids=context.row_ids)
    return context


def _take(X, positions):
    return (
        X.iloc[list(positions)]
        if hasattr(X, "iloc")
        else np.asarray(X)[list(positions)]
    )


def _labels(y):
    raw = np.asarray(y, dtype=object)
    labels = np.asarray(y)
    if (
        np.ma.isMaskedArray(y)
        or raw.ndim != 1
        or any(typed_scalar_key(a) != typed_scalar_key(b) for a, b in zip(raw, labels))
    ):
        raise ValueError("expected one typed label per row without coercion")
    return labels


def _axis(policy):
    return "groups" if policy.group_axis == "cohort_ids" else policy.group_axis


def _identity_keys(context, field):
    return frozenset(_sha256_json(typed_scalar_key(v)) for v in getattr(context, field))


@dataclass(frozen=True)
class RiskSplit:
    """Raw positional split for fitting a separate, label-free ratio source."""

    train_indices: tuple[int, ...]
    calibration_indices: tuple[int, ...]
    training_rows_sha256: str
    calibration_rows_sha256: str
    context_fingerprint: str
    split_fingerprint: str
    feature_schema_sha256: str

    def bind_ratios(
        self,
        ratios,
        *,
        estimator_sha256,
        trained_without_labels,
        trained_without_evaluation_rows,
        **limits,
    ):
        """Bind precomputed ratios in calibration_indices order. Training flags are attestations."""
        if np.ma.isMaskedArray(ratios) or np.ndim(ratios) != 1:
            raise ValueError("density_ratio_vector_required")
        index = _aligned_index(ratios)
        if (
            index is not None
            and FitResamplingContext.iid(len(index), row_ids=index).row_ids_fingerprint
            != self.calibration_rows_sha256
        ):
            raise ValueError("density_ratio_index_mismatch")
        ratios = tuple(ratios)
        if not all(_finite_real(value) and value > 0 for value in ratios):
            raise ValueError("density_ratio_nonpositive_or_nonfinite")
        source = DensityRatioProvenance(
            ratios=ratios,
            ratio_sha256=_sha256_json([float(x) for x in ratios]),
            estimator_sha256=estimator_sha256,
            trained_without_labels=trained_without_labels,
            trained_without_evaluation_rows=trained_without_evaluation_rows,
            training_rows_sha256=self.training_rows_sha256,
            calibration_rows_sha256=self.calibration_rows_sha256,
            feature_schema_sha256=self.feature_schema_sha256,
            context_fingerprint=self.context_fingerprint,
            **limits,
        )
        source._checked_ratios(
            n_calibration=len(self.calibration_indices),
            calibration_rows_sha256=self.calibration_rows_sha256,
            context_fingerprint=self.context_fingerprint,
        )
        return source

    def _record(self, context, child_context):
        return {
            "n_training": len(self.train_indices),
            "n_calibration": len(self.calibration_indices),
            "training_rows_sha256": self.training_rows_sha256,
            "calibration_rows_sha256": self.calibration_rows_sha256,
            "context_fingerprint": self.context_fingerprint,
            "training_context_fingerprint": child_context.fingerprint,
            "split_fingerprint": self.split_fingerprint,
            "feature_schema_sha256": self.feature_schema_sha256,
            "resampling_policy": context.policy.to_record(),
        }


class RiskControlledDFFSClassifier(ClassifierMixin, BaseEstimator):
    """Fit a DFFS child on proper training rows and a policy on untouched rows.

    The ordinary sklearn methods keep the child's decision. Use
    predict_selective for masks, prediction sets and explicit abstention.
    """

    def __init__(
        self, estimator: DFFSClassifier, *, policy: RiskPolicy = _DEFAULT_POLICY
    ):
        self.estimator = estimator
        self.policy = policy

    def calibration_split(self, X, y, *, resampling_context=None) -> RiskSplit:
        """Resolve the same indices and provenance used by fit, without fitting."""
        if (
            type(self.policy) is not RiskPolicy
            or type(self.estimator) is not DFFSClassifier
        ):
            raise TypeError("expected DFFSClassifier and RiskPolicy")
        if np.ndim(X) != 2:
            raise ValueError("invalid calibration input alignment")
        context = _risk_context(X, y, resampling_context)
        y = _labels(y)
        if len(X) != len(y):
            raise ValueError("invalid calibration input alignment")
        boundaries = context.policy.enforced_boundaries
        if _axis(self.policy) in boundaries:
            raise ValueError("serving stratum must differ from protected boundary")
        if (
            context.patient_ids
            and len(_identity_keys(context, "patient_ids")) < len(y)
            and "patient_ids" not in boundaries
        ):
            raise ValueError(
                "repeated patients require an enforced patient_ids boundary"
            )
        if self.policy.group_axis and not getattr(context, _axis(self.policy)):
            raise ValueError("serving stratum metadata required")
        fraction = self.policy.calibration_fraction
        seed = self.policy.random_state
        if context.policy.kind == "iid":
            # The general IID holdout can auto-stratify on y. Generate an
            # independent random assignment here and retain the #228 audit.
            count = math.ceil(len(y) * fraction)
            order = np.random.default_rng(seed).permutation(len(y))
            assignment = SplitAssignment(
                scope=_PURPOSE,
                split_id=f"risk-{seed}",
                source="iid_random",
                train_indices=tuple(order[count:]),
                test_indices=tuple(order[:count]),
                parent_context_fingerprint=context.base_fingerprint,
            )
            split = resolve_assignment(context, assignment, y=y).primary
        else:
            split = resolve_holdout(
                context, y, seed=seed, test_size=fraction, purpose=_PURPOSE
            ).primary
        train, cal = split.train_indices, split.test_indices
        schema = DatasetSchema.from_input(_take(X, train))

        def digest(indices):
            return _sha256(
                {
                    "schema_version": context.schema_version,
                    "row_ids": _vector_record(
                        tuple(context.row_ids[i] for i in indices)
                    ),
                }
            )

        return RiskSplit(
            train,
            cal,
            digest(train),
            digest(cal),
            context.fingerprint,
            split.fingerprint,
            _sha256_json(schema.to_record()),
        )

    def fit(
        self,
        X,
        y,
        *,
        resampling_context: FitResamplingContext | None = None,
        density_ratio: DensityRatioProvenance | None = None,
    ):
        """Reserve calibration rows before any preprocessing, selection or tuning."""
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        split = self.calibration_split(X, y, resampling_context=resampling_context)
        if self.estimator._resolved_alignment() != "strict":
            raise ValueError("risk serving requires strict feature alignment")
        context = _risk_context(X, y, resampling_context)
        indexed = resampling_context is None and _aligned_index(X, y) is not None
        train, cal = split.train_indices, split.calibration_indices
        training = context.take(train, parent_split_fingerprint=split.split_fingerprint)
        y = _labels(y)
        child = clone(self.estimator).fit(
            _take(X, train), y[list(train)], resampling_context=training
        )
        child_bundle = child.to_safe_bundle()
        model = child.components_.runtime_model.classifier_model
        descriptor = inspect_fitted_classifier(
            model, canonical_name="lr", backend="sklearn"
        )
        X_cal = _take(X, cal)
        genuine = extract_probability_matrix(
            model,
            child.transform(X_cal),
            descriptor,
            requirement=ProbabilityRequirement.GENUINE,
        )
        if (
            not genuine.available
            or _encode_labels(child.classes_) != child_bundle["class_order"]
            or _encode_labels(np.unique(y[list(train)])) != child_bundle["class_order"]
        ):
            raise ValueError(
                "genuine fitted probability and matching typed class order required"
            )
        scorer = load_safe_dffs_bundle(child_bundle)
        probabilities = scorer.predict_proba(X_cal)
        if not np.allclose(genuine.matrix, probabilities, atol=1e-12, rtol=1e-12):
            raise ValueError("safe score provenance mismatch")
        truth = _positions(y[list(cal)], scorer.classes_, len(cal))
        groups = None
        if self.policy.group_axis:
            values = getattr(context, _axis(self.policy))
            groups = [values[i] for i in cal]
        keys = _group_keys(self.policy.group_axis, groups, len(cal))
        evidence = split._record(context, training)
        iid = _iid(self.policy, evidence)
        rows, ratio = _calibrate(
            self.policy,
            probabilities,
            truth,
            keys,
            iid=iid,
            density_ratio=density_ratio,
            split=evidence,
        )
        fitted = load_safe_risk_bundle(
            _make_bundle(child_bundle, self.policy, evidence, rows, ratio)
        )
        identities = (
            {}
            if resampling_context is None and not indexed
            else {
                field: _identity_keys(context, field)
                for field in ("row_ids", *context.policy.enforced_boundaries)
            }
        )
        self._indexed_fit_ = indexed
        self._training_identities_ = identities
        self._inference_ = fitted
        self.classes_ = fitted.classes_
        self.n_features_in_ = fitted.n_features_in_
        if hasattr(child, "feature_names_in_"):
            self.feature_names_in_ = child.feature_names_in_.copy()
        return self

    def _fitted(self):
        check_is_fitted(self, attributes=["_inference_"])
        return self._inference_

    @property
    def calibration_(self):
        return self._fitted().calibration_

    def predict_proba(self, X):
        return self._fitted().predict_proba(X)

    def predict(self, X):
        return self._fitted().predict(X)

    def predict_selective(self, X, *, groups=None):
        return self._fitted().predict_selective(X, groups=groups)

    def evaluate(self, X, y, *, evaluation_context=None):
        """Report fixed-policy performance on a separately supplied evaluation partition."""
        fitted = self._fitted()
        if self._indexed_fit_ and evaluation_context is None:
            index = _aligned_index(X, y)
            if index is not None:
                evaluation_context = FitResamplingContext.iid(len(X), row_ids=index)
        if self._training_identities_ and evaluation_context is None:
            raise ValueError(
                "evaluation_context required to audit evaluation identities"
            )
        if evaluation_context is not None:
            context = _risk_context(X, y, evaluation_context)
            for field, trained in self._training_identities_.items():
                values = getattr(context, field)
                if (
                    not values
                    or any(
                        v is None or (isinstance(v, float) and not math.isfinite(v))
                        for v in values
                    )
                    or trained.intersection(_identity_keys(context, field))
                ):
                    raise ValueError(f"missing or overlapping evaluation {field}")
        axis = _axis(fitted.policy_)
        groups = getattr(evaluation_context, axis, None) if axis else None
        report = fitted.evaluate(X, y, groups=groups or None)
        report["evaluation_rows_sha256"] = (
            evaluation_context.row_ids_fingerprint if evaluation_context else None
        )
        return report

    def to_safe_bundle(self):
        return self._fitted().to_safe_bundle()
