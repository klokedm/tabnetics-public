"""Opt-in equal blend calibrated on explicitly supplied out-of-fold feature views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import normalize

from tabnetics.core.compat import make_logistic_regression
from tabnetics.pipeline.resampling import validate_scoring_plan


CALIBRATION_PURPOSE = "calibrated_multiclass_blend_cv"
RIDGE_STRENGTHS = (0.1, 1.0, 10.0)
TEMPERATURES = (.1, .3, 1., 3.)


@dataclass
class BlendMembers:
    estimators: dict
    cosine_centers: np.ndarray

    def predict_proba(self, X):
        probabilities = {name: model.predict_proba(X) for name, model in self.estimators.items()}
        probabilities["cosine"] = softmax(normalize(X) @ self.cosine_centers.T, axis=1)
        return probabilities


def fit_blend_members(X, y, seed, *, ridge_strengths=RIDGE_STRENGTHS):
    """Fit the balanced ridge grid, shrinkage LDA and shrunken cosine centroids."""
    from .backends import SklearnBackend

    classes, counts = np.unique(y, return_counts=True)
    estimators = {
        f"ridge_{strength}": make_logistic_regression(
            C=strength, solver="lbfgs", penalty="l2", class_weight="balanced",
            max_iter=3000, random_state=seed,
        ).fit(X, y)
        for strength in ridge_strengths
    }
    dlda = SklearnBackend(candidate_names=("dlda",))._build_candidates(X_train=X, y_train=y, seed=seed)["dlda"]
    estimators["dlda"] = dlda.fit(X, y)
    unit = normalize(X)
    prior = 2 * unit.mean(axis=0)
    centers = np.array([(unit[y == c].sum(axis=0) + prior) / (count + 2)
                        for c, count in zip(classes, counts, strict=True)])
    return BlendMembers(estimators, normalize(centers))


@dataclass(frozen=True)
class BlendCalibration:
    ridge_strength: float
    temperatures: tuple[tuple[str, float], ...]

    @property
    def ridge_key(self):
        return f"ridge_{self.ridge_strength}"

    def apply(self, probabilities):
        return {name: _temperature(probabilities[name], factor) for name, factor in self.temperatures}


def _temperature(probabilities, factor):
    return softmax(np.log(np.clip(probabilities, 1e-15, 1.0)) / factor, axis=1)


def calibrate_blend(y, fold_predictions):
    """Choose ridge strength by mean fold BA and each temperature by pooled OOF log loss."""
    labels = np.unique(y)
    ridge = max(RIDGE_STRENGTHS, key=lambda strength: np.mean([
        balanced_accuracy_score(y[rows], labels[np.argmax(p[f"ridge_{strength}"], axis=1)])
        for rows, p in fold_predictions
    ]))
    target = np.concatenate([y[rows] for rows, _ in fold_predictions])
    calibrated = []
    for name in (f"ridge_{ridge}", "dlda", "cosine"):
        pooled = np.concatenate([p[name] for _, p in fold_predictions])
        factor = min(TEMPERATURES, key=lambda t: log_loss(target, _temperature(pooled, t), labels=labels))
        calibrated.append((name, factor))
    return BlendCalibration(ridge, tuple(calibrated))


@dataclass
class FittedCalibratedMulticlassBlend:
    classes_: np.ndarray
    members: BlendMembers
    calibration: BlendCalibration
    calibration_plan_fingerprint: str

    def predict_proba(self, X):
        probabilities = self.calibration.apply(self.members.predict_proba(X))
        return np.mean(list(probabilities.values()), axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def fit_calibrated_multiclass_blend(X, y, *, context, calibration_plan, fold_views, seed):
    """Calibrate from one OOF prediction per training row and refit on the final view.

    ``fold_views(train_positions, validation_positions)`` supplies the two views
    after fitting the representation on the indicated training positions only.
    The final ``X`` is the representation fitted on the complete training set.
    Inference accepts matrices transformed by that final representation.
    """
    y = np.asarray(y)
    plan = validate_scoring_plan(calibration_plan, context=context, y=y, purpose=CALIBRATION_PURPOSE)
    if len(X) != len(y):
        raise ValueError("Final representation rows must match calibration labels")
    classes = np.unique(y)
    splits = plan.resolved_plan.splits
    validation = np.concatenate([np.asarray(split.test_indices) for split in splits])
    if not np.array_equal(np.sort(validation), np.arange(len(y))):
        raise ValueError("Calibration requires exactly one validation prediction per training row")
    if any(split.audit.class_support_ok is not True or len(split.train_indices) <= len(classes) for split in splits):
        raise ValueError("Every calibration fold requires all classes and LDA residual degrees of freedom")

    fold_predictions = []
    for split in splits:
        train, valid = np.asarray(split.train_indices), np.asarray(split.test_indices)
        X_train, X_valid = fold_views(train, valid)
        if len(X_train) != len(train) or len(X_valid) != len(valid):
            raise ValueError("Fold representation rows differ from the calibration split")
        members = fit_blend_members(X_train, y[train], seed)
        fold_predictions.append((valid, members.predict_proba(X_valid)))
    calibration = calibrate_blend(y, fold_predictions)
    members = fit_blend_members(X, y, seed, ridge_strengths=(calibration.ridge_strength,))
    return FittedCalibratedMulticlassBlend(classes, members, calibration, plan.fingerprint)
