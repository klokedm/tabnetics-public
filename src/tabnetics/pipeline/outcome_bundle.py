"""Finite JSON inference state. No deserialization of code or estimator objects."""

import numpy as np

from tabnetics.datasets.schema import DatasetSchema

from .bundle import (
    SafeBundleIntegrityError,
    SafeBundleSchemaError,
    _plain_json,
    _require_exact_keys,
    _sha256_json,
)
from .regression import TabneticsRegressor
from .survival import TabneticsSurvival
from .tasks import get_task, require_numeric_schema

_ARTIFACT = "tabnetics_outcome_v1"


def _keys(data, *names):
    if not isinstance(data, dict):
        raise SafeBundleSchemaError("Expected object")
    _require_exact_keys(data, field="outcome", required=set(names))


def _number(value):
    if type(value) not in (int, float) or not np.isfinite(float(value)):
        raise SafeBundleSchemaError("Expected finite number")
    return float(value)


def _vector(values, length, *, integer=False):
    if not isinstance(values, list) or not len(values) == length or not length:
        raise SafeBundleSchemaError("Invalid vector length")
    if integer:
        if not all(type(v) is int for v in values):
            raise SafeBundleSchemaError("Expected integer indices")
        return np.asarray(values, dtype=np.intp)
    return np.array([_number(v) for v in values])


def _tree(data, k):
    _keys(data, "left", "right", "feature", "threshold", "value")
    n = len(data["left"])
    if n > 2**17 - 1:
        raise SafeBundleSchemaError("Oversized outcome tree")
    state = {
        name: _vector(v, n, integer=name in ("left", "right", "feature"))
        for name, v in data.items()
    }
    seen = set()
    todo = [(0, 0)]
    while todo:
        node, depth = todo.pop()
        if not 0 <= node < n or node in seen or depth > 16:
            raise SafeBundleSchemaError("Invalid tree edges")
        seen.add(node)
        left, right, feature = (
            state[key][node] for key in ("left", "right", "feature")
        )
        if left == right == -1 and feature == -2:
            continue
        if not 0 <= feature < k:
            raise SafeBundleSchemaError("Invalid tree feature")
        todo.extend(((left, depth + 1), (right, depth + 1)))
    if len(seen) != n:
        raise SafeBundleSchemaError("Unreachable tree node")
    return state


def create_outcome_bundle(estimator):
    payload = _plain_json(
        {
            "artifact": _ARTIFACT,
            "task": estimator.task,
            "model": estimator.fit_provenance_["model"],
            "schema": estimator.schema_.to_record(),
            "selection": estimator.selected_indices_,
            "selected_schema": estimator.selected_schema_.fingerprint,
            "mean": estimator.mean_,
            "scale": estimator.scale_,
            "state": estimator.state_,
            "interval_radius": getattr(estimator, "interval_radius_", None),
        }
    )
    bundle = {"payload": payload, "sha256": _sha256_json(payload)}
    load_outcome_bundle(bundle)
    return bundle


def load_outcome_bundle(bundle):
    """Check integrity, schema lineage and allowlisted numerical inference state."""
    try:
        return _load(_plain_json(bundle))
    except (SafeBundleIntegrityError, SafeBundleSchemaError):
        raise
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise SafeBundleSchemaError("Invalid outcome schema or state") from exc


def _load(bundle):
    _keys(bundle, "payload", "sha256")
    p = bundle["payload"]
    if _sha256_json(p) != bundle["sha256"]:
        raise SafeBundleIntegrityError("Outcome bundle digest mismatch")
    _keys(
        p,
        "artifact",
        "task",
        "model",
        "schema",
        "selection",
        "selected_schema",
        "mean",
        "scale",
        "state",
        "interval_radius",
    )
    if p["artifact"] != _ARTIFACT or p["task"] not in ("regression", "survival"):
        raise SafeBundleSchemaError("Unknown outcome route")
    task = get_task(p["task"])
    task.check_model(p["model"])
    schema = DatasetSchema.from_record(p["schema"])
    require_numeric_schema(schema)
    if schema.to_record() != p["schema"] or len(schema.features) > 1_000_000:
        raise SafeBundleSchemaError("Invalid outcome schema")
    k = len(p["selection"])
    index = _vector(p["selection"], k, integer=True)
    if np.any(np.diff(index) <= 0):
        raise SafeBundleSchemaError("Invalid selection order")
    selected = schema.select(index, operation=p["task"] + "_selection")
    if selected.fingerprint != p["selected_schema"]:
        raise SafeBundleSchemaError("Selection lineage mismatch")
    width = schema.n_features
    estimator_type = (
        TabneticsSurvival if task.name == "survival" else TabneticsRegressor
    )
    estimator = estimator_type(model=p["model"])
    state = p["state"]
    radius = p["interval_radius"]
    if task.name == "survival":
        _keys(state, "coef", "event_times", "cumulative_hazard")
        n = len(state["event_times"])
        times = _vector(state["event_times"], n)
        hazard = _vector(state["cumulative_hazard"], n)
        if (
            radius is not None
            or times[0] <= 0
            or np.any(np.diff(times) <= 0)
            or hazard[0] <= 0
            or np.any(np.diff(hazard) < 0)
        ):
            raise SafeBundleSchemaError("Invalid survival baseline or interval state")
        estimator.state_ = {
            "coef": _vector(state["coef"], k if p["model"] == "cox" else 2 * k),
            "event_times": times,
            "cumulative_hazard": hazard,
        }
    elif p["model"] == "tree":
        estimator.state_ = _tree(state, k)
    else:
        _keys(state, "coef", "intercept")
        estimator.state_ = {
            "coef": _vector(state["coef"], k),
            "intercept": _number(state["intercept"]),
        }
    if task.name == "regression":
        if radius is not None and _number(radius) < 0:
            raise SafeBundleSchemaError("Invalid interval radius")
        estimator.interval_radius_ = radius
    estimator.mean_ = _vector(p["mean"], width)
    estimator.scale_ = _vector(p["scale"], width)
    if np.any(estimator.scale_ <= 0):
        raise SafeBundleSchemaError("Invalid scale")
    estimator.schema_ = schema
    estimator.selected_schema_ = selected
    estimator.selected_indices_ = index
    estimator.n_features_in_ = width
    estimator.feature_names_in_ = np.array(schema.feature_names, dtype=object)
    estimator.fit_provenance_ = {
        "task": task.name,
        "model": p["model"],
        "bundle_sha256": bundle["sha256"],
    }
    return estimator
