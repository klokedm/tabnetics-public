"""Fold-local outcome evaluation. No implicit model selection or split fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone

from .bundle import _sha256_json
from .resampling import resolve_cv
from .tasks import (
    OutcomeEstimator,
    TaskError,
    get_task,
    metric_weights,
    numeric_target,
    take_rows,
    task_context,
    weights_for,
)


def regression_metrics(y, prediction, *, sample_weight=None):
    """Weighted errors. R2 is undefined for a constant validation outcome."""
    target, fitted = numeric_target(y), numeric_target(prediction)
    if target.shape != fitted.shape:
        raise TaskError("prediction_shape_mismatch")
    weights = metric_weights(y, sample_weight, prediction)
    keep = weights > 0
    target, fitted, w = target[keep], fitted[keep], weights[keep]
    diff = target - fitted
    mse = float(np.average(diff**2, weights=w))
    # A rounded weighted mean can leave a tiny nonzero variance for a constant.
    variance = (
        0.0
        if np.all(target == target[0])
        else np.average((target - np.average(target, weights=w)) ** 2, weights=w)
    )
    if not np.isfinite(mse) or not np.isfinite(variance):
        raise TaskError("nonfinite_regression_metric")
    return {
        "mae": float(np.average(np.abs(diff), weights=w)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(1 - mse / variance) if variance > 0 else None,
    }


@dataclass(frozen=True)
class TaskEvaluation:
    task: str
    model: str
    identity: str
    plan: dict
    folds: tuple[dict, ...]
    refit: OutcomeEstimator | None

    def to_record(self):
        return {
            "task": self.task,
            "model": self.model,
            "identity": self.identity,
            "plan": self.plan,
            "folds": list(self.folds),
            "refit": self.refit.fit_provenance_ if self.refit is not None else None,
        }


def evaluate_task(
    estimator,
    X,
    y,
    *,
    resampling_context=None,
    sample_weight=None,
    n_splits=5,
    seed=42,
    refit=True,
    horizon=None,
):
    """Score one fixed recipe, optionally adding survival IPCW Brier at horizon."""
    if not isinstance(estimator, OutcomeEstimator):
        raise TaskError("expected_outcome_estimator")
    task = get_task(estimator.task)
    task.check_model(estimator.model)
    target = task.validate_target(y)
    context = task_context(X, y, resampling_context, sample_weight)
    if task.name == "survival":
        from tabnetics.survival.metrics import (
            CensoringKM,
            check_horizon,
            concordance_index,
        )

        if horizon is not None:
            horizon = check_horizon(horizon)
        endpoint = {
            "duration": target.duration,
            "event": target.event,
            "horizon": horizon,
        }
    elif horizon is not None:
        raise TaskError("horizon_requires_survival", task=task.name)
    else:
        endpoint = target
    # Continuous labels must not enter the classifier's stratification machinery.
    plan = resolve_cv(
        context,
        np.zeros(len(target)),
        n_splits=n_splits,
        seed=seed,
        purpose=task.name + "_cv",
        stratified=False,
    )
    identity = _sha256_json(
        {"task": task.name, "plan": plan.fingerprint, "target": endpoint}
    )
    rows = []
    for split in plan.splits:
        train, test = split.train_indices, split.test_indices
        child = context.take(train, parent_split_fingerprint=split.fingerprint)
        training = take_rows(target, train)
        candidate = clone(estimator).fit(
            take_rows(X, train), training, resampling_context=child
        )
        held = take_rows(X, test)
        truth = take_rows(target, test)
        weights = take_rows(weights_for(context), test)
        scoring = {}
        if task.name == "survival":
            scores = {
                "concordance": concordance_index(
                    truth, candidate.predict_risk(held), sample_weight=weights
                )
            }
            if horizon is not None:
                km = CensoringKM(training, sample_weight=weights_for(child))
                survival = candidate.predict_survival_function(held, [horizon])[:, 0]
                scores["brier"] = km.brier_score(
                    truth, survival, horizon=horizon, sample_weight=weights
                )
                scoring = {
                    "horizon": horizon,
                    "training_censoring_sha256": _sha256_json([km.times, km.survival]),
                }
        else:
            scores = regression_metrics(
                truth, candidate.predict(held), sample_weight=weights
            )
        rows.append(
            {
                "split": split.fingerprint,
                "n_train": len(train),
                "n_test": len(test),
                "metrics": scores,
                "fit": candidate.fit_provenance_,
                **scoring,
            }
        )
    final = (
        clone(estimator).fit(X, target, resampling_context=context) if refit else None
    )
    return TaskEvaluation(
        task.name, estimator.model, identity, plan.to_metadata(), tuple(rows), final
    )


def paired_comparison(candidate, reference, metric):
    """Per-split improvements. Positive always favors the candidate."""
    if candidate.task != reference.task or candidate.identity != reference.identity:
        raise TaskError("paired_outcome_identity_mismatch")
    direction = get_task(candidate.task).metric(metric).direction
    sign = 1 if direction == "maximize" else -1
    records = []
    for a, b in zip(candidate.folds, reference.folds, strict=True):
        if a["split"] != b["split"]:
            raise TaskError("paired_split_mismatch")
        value, control = a["metrics"].get(metric), b["metrics"].get(metric)
        if value is None or control is None:
            raise TaskError("undefined_paired_metric", metric=metric, split=a["split"])
        records.append(
            {
                "split": a["split"],
                "metric": metric,
                "direction": direction,
                "candidate": value,
                "reference": control,
                "improvement": sign * (value - control),
            }
        )
    return records
