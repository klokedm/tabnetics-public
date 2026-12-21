"""Independent and cross-fitted calibration with portable replay for numeric joint classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.validation import check_is_fitted

from tabnetics.classification.calibration import BrierShrinkage, fit_brier_shrinkage
from tabnetics.core._checks import count, number, probabilities
from tabnetics.core.rank_geometry import classification_labels

from .bundle import SafeBundleSchemaError, _add_integrity, _verify_integrity
from .joint_bundle import JointViewPredictor, load_joint_view_bundle, numeric_input
from .joint_views import JOINT_VIEW_PURPOSE, JointViewClassifier, _joint_context
from .resampling import (
    ResolvedSplit,
    ResolvedSplitPlan,
    _component_labels,
    resolve_cv,
    resolve_holdout,
)
from .stacking_bundle import _checked_json

JOINT_CALIBRATION_PURPOSE = "joint_calibration"
JOINT_CROSS_CALIBRATION_PURPOSE = "joint_cross_calibration"
_SCHEMA = "tabnetics_calibrated_joint_view_v1"


@dataclass(frozen=True)
class CalibratedJointViewPredictor:
    """A fixed numerical joint predictor and a class-preserving probability map."""

    base: JointViewPredictor
    calibration: BrierShrinkage
    split_fingerprint: str

    @property
    def classes_(self):
        return self.base.classes_

    @property
    def n_features_in_(self):
        return self.base.n_features_in_

    def predict_proba(self, X):
        return self.calibration.transform(self.base.predict_proba(X))

    def predict(self, X):
        return self.base.predict(X)

    def to_bundle(self):
        """Return a literal JSON envelope containing no calibration rows."""
        return _add_integrity(
            {
                "schema": _SCHEMA,
                "predictor": self.base.to_bundle(),
                "weight": self.calibration.weight,
                "split_fingerprint": self.split_fingerprint,
            }
        )


def load_calibrated_joint_view_bundle(bundle) -> CalibratedJointViewPredictor:
    """Verify both envelopes and load only a numeric joint model and one weight."""
    data = _checked_json(bundle)
    if type(data) is not dict or set(data) != {
        "schema",
        "predictor",
        "weight",
        "split_fingerprint",
        "integrity",
    }:
        raise SafeBundleSchemaError("Invalid calibrated joint bundle fields")
    data = _verify_integrity(data)
    if data["schema"] != _SCHEMA or type(data["predictor"]) is not dict:
        raise SafeBundleSchemaError("Invalid calibrated joint bundle schema")
    weight, fingerprint = data["weight"], data["split_fingerprint"]
    if type(weight) not in (int, float) or not 0 <= weight < 1:
        raise SafeBundleSchemaError("Invalid uniform weight")
    if (
        type(fingerprint) is not str
        or len(fingerprint) != 64
        or any(c not in "0123456789abcdef" for c in fingerprint)
    ):
        raise SafeBundleSchemaError("Invalid calibration split fingerprint")
    base = load_joint_view_bundle(data["predictor"])
    return CalibratedJointViewPredictor(
        base, BrierShrinkage(len(base.classes_), float(weight)), fingerprint
    )


def _take(X, indices):
    positions = list(indices)
    return X.iloc[positions] if hasattr(X, "iloc") else np.asarray(X)[positions]


class _CalibratedOutput(ClassifierMixin, BaseEstimator):
    """Both fitting strategies deploy the same row-free numerical predictor."""

    def _bind(self, child, mapping, fingerprint, diagnostics):
        self.estimator_ = child
        self.classes_ = child.classes_
        self.n_features_in_ = child.n_features_in_
        if hasattr(child, "feature_names_in_"):
            self.feature_names_in_ = child.feature_names_in_.copy()
        self.calibration_ = {"split_fingerprint": fingerprint, **diagnostics}
        self.predictor_ = CalibratedJointViewPredictor(
            child.predictor_, mapping, fingerprint
        )
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "predictor_")

    def predict_proba(self, X):
        check_is_fitted(self, attributes=["predictor_"])
        return self.predictor_.predict_proba(X)

    def predict(self, X):
        check_is_fitted(self, attributes=["predictor_"])
        return self.predictor_.predict(X)

    def to_bundle(self):
        check_is_fitted(self, attributes=["predictor_"])
        return self.predictor_.to_bundle()


class CalibratedJointViewClassifier(_CalibratedOutput):
    """Fit a joint classifier on proper training rows and shrink its probabilities.

    Reserve calibration rows (whole groups when supplied) before feature
    selection. The base estimator is cloned and never refitted on the
    reserve. The calibration weight is zero when support is insufficient
    or any single-unit deletion removes the benefit. The chosen label stays
    the same as the proper training fit. Scores can still fail under shift.
    """

    def __init__(
        self,
        estimator: JointViewClassifier,
        *,
        calibration_fraction=0.25,
        max_weight=0.5,
        random_state=0,
    ):
        self.estimator = estimator
        self.calibration_fraction = calibration_fraction
        self.max_weight = max_weight
        self.random_state = random_state

    def _partition(self, X, y, groups, context):
        if type(self.estimator) is not JointViewClassifier:
            raise TypeError("Expected JointViewClassifier")
        fraction = number(self.calibration_fraction, "calibration_fraction", 0, 1)
        if not 0 < fraction < 1:
            raise ValueError(
                "calibration_fraction must be strictly between zero and one"
            )
        if number(self.max_weight, "max_weight", 0, 1) >= 1:
            raise ValueError("max_weight must be less than one")
        seed = count(self.random_state, "random_state", high=2**32 - 1)
        labels = classification_labels(y)
        values, _ = numeric_input(X)
        if len(values) != len(labels):
            raise ValueError("Expected one class label per row")
        context = _joint_context(X, y, labels, groups, context)
        supplied = [
            s for s in context.supplied_splits if s.scope == JOINT_CALIBRATION_PURPOSE
        ]
        if len(supplied) > 1:
            raise ValueError("Supply only one joint calibration holdout")
        split = resolve_holdout(
            context,
            labels,
            seed=seed,
            test_size=fraction,
            purpose=JOINT_CALIBRATION_PURPOSE,
            supplied_split_id=supplied[0].split_id if supplied else None,
        ).primary
        if split.audit.n_unassigned:
            raise ValueError("Expected every row in training or calibration")
        # A custom inner plan must be defined entirely on the proper fit.
        proper = set(split.train_indices)
        for part in context.supplied_splits:
            if part.scope != JOINT_VIEW_PURPOSE:
                continue
            if part.parent_context_fingerprint not in (None, context.base_fingerprint):
                raise ValueError(
                    "A supplied joint fold belongs to a different row context"
                )
            if not (
                proper.issuperset(part.train_indices)
                and proper.issuperset(part.test_indices)
            ):
                raise ValueError(
                    "All supplied joint folds must stay within proper training"
                )
        return labels, context, split

    def calibration_split(
        self, X, y, *, groups=None, resampling_context=None
    ) -> ResolvedSplit:
        """Resolve the split without fitting. test_indices are the calibration rows."""
        return self._partition(X, y, groups, resampling_context)[2]

    def fit(self, X, y, *, groups=None, resampling_context=None, sample_weight=None):
        """Resolve the raw holdout, fit its complement and calibrate the frozen result."""
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if sample_weight is not None:
            raise ValueError("Joint calibration does not support sample weights")
        labels, context, split = self._partition(X, y, groups, resampling_context)
        train, cal = split.train_indices, split.test_indices
        training = context.take(train, parent_split_fingerprint=split.fingerprint)
        classes, codes = np.unique(labels, return_inverse=True)
        if not np.array_equal(np.unique(labels[list(train)]), classes):
            raise ValueError("Proper training needs every class")
        child = clone(self.estimator).fit(
            _take(X, train), labels[list(train)], resampling_context=training
        )
        if not np.array_equal(child.classes_, classes):
            raise ValueError("Unexpected joint classifier class order")
        p = child.predict_proba(_take(X, cal))
        mapping, diagnostics = fit_brier_shrinkage(
            p,
            codes[list(cal)],
            units=_component_labels(context)[list(cal)],
            max_weight=self.max_weight,
        )
        return self._bind(
            child,
            mapping,
            split.fingerprint,
            {
                "training_rows": len(train),
                "calibration_rows": len(cal),
                **diagnostics,
            },
        )


class CrossFittedJointViewClassifier(_CalibratedOutput):
    """Calibrate a joint search out of fold and fit its final clone on all rows.

    Each outer fold reruns the complete selection process without its
    assessment units. Fit one Brier shrinkage map to the resulting scores.
    Deployment uses a new all-row fit of the requested estimator, which can
    select a different view. The scores are dependent across folds and do
    not constitute an independent calibration sample for that final fit.

    cv sets the number of outer folds. Inside each fold the requested
    estimator.cv is capped by the available rows in the smallest class.
    The final fit always uses the original estimator.cv. Each connected
    unit has equal weight. The default guarded method discounts the
    direction of improvement by its variation across units and limits
    the step on omitting each whole fold. Use method="pooled" for a
    single optimum or method="conservative" to check each single-unit
    deletion on the fixed out-of-fold predictions.
    """

    def __init__(
        self,
        estimator: JointViewClassifier,
        *,
        cv=3,
        method="guarded",
        max_weight=0.5,
        random_state=0,
    ):
        self.estimator = estimator
        self.cv = cv
        self.method = method
        self.max_weight = max_weight
        self.random_state = random_state

    def _partition(self, X, y, groups, context):
        if type(self.estimator) is not JointViewClassifier:
            raise TypeError("Expected JointViewClassifier")
        if type(self.method) is not str or self.method not in (
            "conservative",
            "pooled",
            "guarded",
        ):
            raise ValueError("Expected method='conservative', 'pooled' or 'guarded'")
        if number(self.max_weight, "max_weight", 0, 1) >= 1:
            raise ValueError("max_weight must be less than one")
        seed = count(self.random_state, "random_state", high=2**32 - 1)
        cv = count(self.cv, "cv", 2, 20)
        count(self.estimator.cv, "estimator.cv", 2, 20)
        labels = classification_labels(y)
        values, _ = numeric_input(X)
        classes, codes = np.unique(labels, return_inverse=True)
        if len(values) != len(labels) or len(classes) < 2:
            raise ValueError("Expected one label per row and at least two classes")
        context = _joint_context(X, y, labels, groups, context)
        if context.policy.kind == "supplied" or any(
            s.scope != JOINT_CROSS_CALIBRATION_PURPOSE for s in context.supplied_splits
        ):
            raise ValueError(
                "Provide only outer cross-calibration splits and a policy that can generate inner folds"
            )
        plan = resolve_cv(
            context,
            labels,
            n_splits=cv,
            seed=seed,
            purpose=JOINT_CROSS_CALIBRATION_PURPOSE,
            stratified=True,
        )
        if len(plan.splits) != cv or any(s.audit.n_unassigned for s in plan.splits):
            raise ValueError("Expected cv complete outer partitions")
        tests = np.concatenate([s.test_indices for s in plan.splits])
        if not np.array_equal(np.sort(tests), np.arange(len(labels))):
            raise ValueError("Expected exactly one calibration prediction per row")
        # A class confined to one connected unit would disappear from
        # training when the inner search assesses that unit.
        cells = _component_labels(context) * len(classes) + codes
        for split in plan.splits:
            support = np.bincount(
                np.unique(cells[list(split.train_indices)]) % len(classes),
                minlength=len(classes),
            )
            if support.min() < 2:
                raise ValueError(
                    "Each outer training fold needs at least two independent units per class for selection"
                )
        return labels, context, plan

    def calibration_plan(
        self, X, y, *, groups=None, resampling_context=None
    ) -> ResolvedSplitPlan:
        """Resolve the outer folds without fitting. Assessment indices cover each row once."""
        return self._partition(X, y, groups, resampling_context)[2]

    def _cross_predictions(self, X, labels, classes, codes, context, plan):
        oof = np.full((len(labels), len(classes)), np.nan)
        folds = []
        for split in plan.splits:
            train, test = split.train_indices, split.test_indices
            child_context = context.take(
                train, parent_split_fingerprint=split.fingerprint, supplied_splits=()
            )
            inner_cv = min(
                int(self.estimator.cv), int(np.bincount(codes[list(train)]).min())
            )
            child = (
                clone(self.estimator)
                .set_params(cv=inner_cv)
                .fit(
                    _take(X, train),
                    labels[list(train)],
                    resampling_context=child_context,
                )
            )
            if not np.array_equal(child.classes_, classes):
                raise ValueError("Unexpected joint classifier class order")
            oof[list(test)] = probabilities(
                child.predict_proba(_take(X, test)), shape=(len(test), len(classes))
            )
            folds.append(
                {
                    "split_fingerprint": split.fingerprint,
                    "training_rows": len(train),
                    "assessment_rows": len(test),
                    "inner_cv": inner_cv,
                    "inner_plan": child.evidence_["plan_fingerprint"],
                    "weights": child.weights_.copy(),
                }
            )
        return oof, folds

    def fit(self, X, y, *, groups=None, resampling_context=None, sample_weight=None):
        """Learn the map on cross-fitted predictions and refit the unmodified recipe."""
        for name in tuple(vars(self)):
            if name.endswith("_"):
                delattr(self, name)
        if sample_weight is not None:
            raise ValueError("Joint calibration does not support sample weights")
        labels, context, plan = self._partition(X, y, groups, resampling_context)
        classes, codes = np.unique(labels, return_inverse=True)
        oof, folds = self._cross_predictions(X, labels, classes, codes, context, plan)
        fold_ids = None
        if self.method == "guarded":
            fold_ids = np.empty(len(labels), dtype=np.intp)
            for fold, part in enumerate(plan.splits):
                fold_ids[list(part.test_indices)] = fold
        mapping, diagnostics = fit_brier_shrinkage(
            oof,
            codes,
            units=_component_labels(context),
            max_weight=self.max_weight,
            method=self.method,
            fold_ids=fold_ids,
        )
        child = clone(self.estimator).fit(X, labels, resampling_context=context)
        if not np.array_equal(child.classes_, classes):
            raise ValueError("Unexpected final joint classifier class order")
        return self._bind(
            child,
            mapping,
            plan.fingerprint,
            {
                "training_rows": len(labels),
                "calibration_rows": len(labels),
                "method": self.method,
                "folds": folds,
                **diagnostics,
            },
        )
