"""Portable numerical inference for the fitted joint view search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_softmax, softmax
from sklearn.utils.validation import check_array

from .bundle import (
    SafeBundleSchemaError,
    _add_integrity,
    _decode_labels,
    _encode_labels,
    _verify_integrity,
)
from .stacking_bundle import _checked_json

LINEAR = ("lr", "elastic_net_lr", "dlda")
GAUSSIAN = ("nb", "diagonal_shrinkage")
SCHEMA = "tabnetics_joint_view_classifier_v1"


def numeric_input(X):
    """Use positional arrays or strictly ordered, unique string columns."""
    if np.ma.isMaskedArray(X):
        raise ValueError("Use NaN to mark missing observations")
    names = tuple(X.columns) if hasattr(X, "columns") else None
    if names is not None and (
        len(set(names)) != len(names) or any(type(c) is not str or not c for c in names)
    ):
        raise ValueError("Expected distinct nonempty string column names")
    arr = check_array(X, dtype=None, ensure_all_finite="allow-nan")
    if arr.dtype.kind not in "iuf" or arr.dtype.itemsize > 8:
        raise ValueError("Expected a dense real numeric matrix")
    return arr.astype(np.float64, copy=False), names


@dataclass(frozen=True)
class ViewParameters:
    """One linear or diagonal Gaussian refit on original input coordinates."""

    model: str
    view: str
    columns: np.ndarray
    median: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    variances: np.ndarray | None

    @property
    def key(self):
        return f"{self.model}/{self.view}"

    def _scores(self, X):
        selected = X[:, self.columns]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = (
                np.where(np.isnan(selected), self.median, selected) - self.center
            ) / self.scale
            if self.model in LINEAR:
                return z @ self.coefficients.T + self.intercept
            return np.column_stack(
                [
                    bias
                    - 0.5 * (np.log(var).sum() + (((z - mean) ** 2) / var).sum(axis=1))
                    for bias, mean, var in zip(
                        self.intercept,
                        self.coefficients,
                        self.variances,
                        strict=True,
                    )
                ]
            )

    def probabilities(self, X):
        scores = self._scores(X)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if scores.shape[1] == 1:
                positive = expit(scores[:, 0])
                return np.column_stack((1 - positive, positive))
            return softmax(scores, axis=1)

    def log_probabilities(self, X):
        """Normalize before exponentiation, including binary linear margins."""
        scores = self._scores(X)
        if scores.shape[1] == 1:
            scores = np.column_stack((np.zeros(len(scores)), scores))
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            return log_softmax(scores, axis=1)

    def record(self):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(self).items()
        }


@dataclass(frozen=True)
class JointViewPredictor:
    """Inference-only object with one or two numerical refits and no row data."""

    classes_: np.ndarray
    n_features_in_: int
    columns: tuple[str, ...] | None
    plan_fingerprint: str
    members: tuple[ViewParameters, ...]
    weights: tuple[float, ...]

    def _values(self, X):
        values, names = numeric_input(X)
        if names != self.columns or values.shape[1] != self.n_features_in_:
            raise ValueError("Prediction schema must match fitted columns and order")
        return values

    def predict_proba(self, X):
        values = self._values(X)
        result = sum(
            w * m.probabilities(values)
            for m, w in zip(self.members, self.weights, strict=True)
        )
        if not np.isfinite(result).all() or not np.allclose(
            result.sum(axis=1), 1.0, rtol=0, atol=1e-8
        ):
            raise ValueError("Invalid joint probability matrix")
        return result

    def predict_log_proba(self, X):
        """Return log probabilities in class order, including very small tails."""
        values = self._values(X)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            result = np.logaddexp.reduce(
                [
                    np.log(w) + m.log_probabilities(values)
                    for m, w in zip(self.members, self.weights, strict=True)
                ]
            )
        if not np.isfinite(result).all():
            raise ValueError("Invalid joint log probabilities")
        return result

    def predict_log_odds(self, X):
        """Return one-vs-rest log odds, one column per class, for ranking.

        A winning log probability can round to zero. Sum the remaining
        classes in log space instead of subtracting a probability from one.
        For mixtures this computes the odds of the mixed probabilities.
        """
        logs = self.predict_log_proba(X)
        if logs.shape[1] == 2:
            return logs - logs[:, ::-1]
        # Prefix and suffix sums exclude each column in linear time.
        others = np.full_like(logs, -np.inf)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            others[:, 1:] = np.logaddexp.accumulate(logs[:, :-1], axis=1)
            right = np.logaddexp.accumulate(logs[:, :0:-1], axis=1)
            others[:, :-1] = np.logaddexp(others[:, :-1], right[:, ::-1])
            return logs - others

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    def to_bundle(self):
        return _add_integrity(
            {
                "schema": SCHEMA,
                "class_order": _encode_labels(self.classes_),
                "n_features": self.n_features_in_,
                "columns": None if self.columns is None else list(self.columns),
                "plan_fingerprint": self.plan_fingerprint,
                "members": [m.record() for m in self.members],
                "weights": list(self.weights),
            }
        )


def _require(ok, field):
    if not ok:
        raise SafeBundleSchemaError(f"Invalid joint view bundle {field}")


def _array(values, shape):
    _require(type(values) is list, "array")
    if len(shape) == 2:
        _require(
            len(values) == shape[0]
            and all(type(row) is list and len(row) == shape[1] for row in values),
            "matrix shape",
        )
        entries = (x for row in values for x in row)
    else:
        entries = iter(values)
    _require(all(type(x) in (float, int) for x in entries), "array values")
    try:
        arr = np.array(values, dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise SafeBundleSchemaError("Invalid numeric array") from exc
    _require(arr.shape == shape and np.isfinite(arr).all(), "array shape or range")
    arr.setflags(write=False)
    return arr


def _member(data, n, k):
    _require(
        type(data) is dict
        and data.keys() == ViewParameters.__dataclass_fields__.keys(),
        "member",
    )
    model, view = data["model"], data["view"]
    _require(model in LINEAR + GAUSSIAN, "model")
    indices = data["columns"]
    _require(
        type(indices) is list
        and 1 <= len(indices) <= n
        and all(type(i) is int and 0 <= i < n for i in indices)
        and sorted(set(indices)) == indices,
        "indices",
    )
    p = len(indices)
    _require(
        view == "full" if p == n else view in (f"anova:{p}", f"pair_coverage:{p}"),
        "view lineage",
    )
    if model == "dlda":
        _require(p <= 512, "DLDA width")
    rows = 1 if model in LINEAR and k == 2 else k
    scale = _array(data["scale"], (p,))
    _require(np.all(scale > 0), "scale")
    variances = None
    if model in GAUSSIAN:
        variances = _array(data["variances"], (k, p))
        _require(np.all(variances > 0), "variances")
    else:
        _require(data["variances"] is None, "linear variances")
    columns = np.array(indices, dtype=int)
    columns.setflags(write=False)
    return ViewParameters(
        model,
        view,
        columns,
        _array(data["median"], (p,)),
        _array(data["center"], (p,)),
        scale,
        _array(data["coefficients"], (rows, p)),
        _array(data["intercept"], (rows,)),
        variances,
    )


def load_joint_view_bundle(bundle) -> JointViewPredictor:
    """Validate bounded literal JSON and reconstruct only allowlisted operations."""
    record = _checked_json(bundle)
    _require(
        type(record) is dict
        and set(record)
        == {
            "schema",
            "class_order",
            "n_features",
            "columns",
            "plan_fingerprint",
            "members",
            "weights",
            "integrity",
        },
        "fields",
    )
    record = _verify_integrity(record)
    _require(record["schema"] == SCHEMA, "schema")
    n = record["n_features"]
    _require(type(n) is int and 1 <= n <= 1_000_000, "n_features")
    names = record["columns"]
    if names is not None:
        _require(
            type(names) is list
            and len(names) == n
            and all(type(s) is str and s for s in names)
            and len(set(names)) == n,
            "columns",
        )
        names = tuple(names)
    labels = _decode_labels(record["class_order"])
    _require(
        len({type(c) for c in labels}) == 1 and tuple(sorted(set(labels))) == labels,
        "class order",
    )
    classes = np.asarray(labels)
    _require(_encode_labels(classes) == record["class_order"], "label precision")
    classes.setflags(write=False)
    fingerprint = record["plan_fingerprint"]
    _require(
        type(fingerprint) is str
        and len(fingerprint) == 64
        and all(c in "0123456789abcdef" for c in fingerprint),
        "plan fingerprint",
    )
    members = record["members"]
    _require(type(members) is list and len(members) in (1, 2), "member count")
    models = tuple(_member(row, n, len(classes)) for row in members)
    _require(len({m.key for m in models}) == len(models), "duplicate member")
    weights = tuple(_array(record["weights"], (len(models),)).tolist())
    _require(weights in ((1.0,), (0.75, 0.25), (0.5, 0.5)), "weights")
    return JointViewPredictor(classes, n, names, fingerprint, models, weights)
