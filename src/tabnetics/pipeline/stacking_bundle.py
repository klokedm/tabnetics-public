"""Additive non-executable wrapper around existing safe complete DFFS codecs.

Only the numeric median/scaler/logistic-regression subset can be exported.
Integrity hashes establish consistency, not authentic training provenance.
No fitted Python objects are persisted or exposed by the serving wrapper.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from .bundle import (
    SAFE_DFFS_BUNDLE_ARTIFACT,
    SAFE_DFFS_BUNDLE_TRUST_MODE,
    SafeBundleSchemaError,
    UnsupportedSafeBundleStateError,
    _add_integrity,
    _canonical_json,
    _decode_labels,
    _encode_labels,
    _sha256_json,
    _verify_integrity,
    create_safe_dffs_bundle,
    load_safe_dffs_bundle,
)

SAFE_STACKING_BUNDLE_ARTIFACT = "tabnetics_complete_stacking_safe_inference_bundle"
SAFE_STACKING_BUNDLE_SCHEMA_VERSION = "1"
_POLICY = "full_training_refits_raw_probability_simplex_mixture"
_MAX_MEMBERS = 16
_MAX_BYTES = 128 * 1024 * 1024
_MAX_NODES = 8_000_000
__tabnetics_execution_isolated_state__ = {
    "_MAX_BYTES": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}
_KEYS = {
    "artifact_type",
    "schema_version",
    "trust_mode",
    "serving_policy",
    "class_order",
    "source_schema",
    "n_features_in",
    "members",
    "weights",
    "fit_evidence_sha256",
    "evidence",
    "integrity",
}


def _exact(value, keys, field):
    if type(value) is not dict or set(value) != keys:
        raise SafeBundleSchemaError(f"Stacking {field} has unsupported keys/types.")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SafeBundleSchemaError("Stacking JSON has duplicate object keys.")
        result[key] = value
    return result


def _checked_json(payload):
    """Bound depth/size and reject cycles before recursive codec functions."""
    if isinstance(payload, (str, bytes, bytearray)):
        if len(payload) > _MAX_BYTES:
            raise SafeBundleSchemaError("Stacking JSON exceeds byte limit.")
        try:
            payload = json.loads(payload, object_pairs_hook=_pairs)
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            raise SafeBundleSchemaError("Invalid stacking JSON.") from exc
    stack, active, count = [(payload, 0, False)], set(), 0
    while stack:
        value, depth, leaving = stack.pop()
        if leaving:
            active.remove(id(value))
            continue
        count += 1
        if depth > 64 or count > _MAX_NODES:
            raise SafeBundleSchemaError("Stacking JSON exceeds structural limits.")
        if type(value) in (dict, list):
            if id(value) in active:
                raise SafeBundleSchemaError("Cyclic stacking payload is forbidden.")
            active.add(id(value))
            stack.append((value, depth, True))
            if type(value) is dict:
                if any(type(key) is not str for key in value):
                    raise SafeBundleSchemaError("Stacking JSON requires string keys.")
                if "artifact_type" in value and (
                    (depth, value["artifact_type"])
                    not in (
                        (0, SAFE_STACKING_BUNDLE_ARTIFACT),
                        (3, SAFE_DFFS_BUNDLE_ARTIFACT),
                        (1, "complete_stacking_safe_serving_evidence"),
                    )
                ):
                    raise SafeBundleSchemaError(
                        "Nested or disallowed artifact envelopes are forbidden."
                    )
                children = value.values()
            else:
                children = value
            if count + len(children) > _MAX_NODES:
                raise SafeBundleSchemaError("Stacking JSON exceeds structural limits.")
            stack.extend((item, depth + 1, False) for item in children)
        elif value is not None and type(value) not in (str, bool, int, float):
            raise SafeBundleSchemaError("Stacking payload requires literal JSON types.")
        elif type(value) is float and not math.isfinite(value):
            raise SafeBundleSchemaError("Stacking JSON requires finite numbers.")
    try:
        encoded = _canonical_json(payload)
    except (ValueError, RecursionError) as exc:
        raise SafeBundleSchemaError("Invalid stacking JSON numbers.") from exc
    if len(encoded) > _MAX_BYTES:
        raise SafeBundleSchemaError("Stacking JSON exceeds byte limit.")
    return json.loads(encoded)


def _class_keys(records):
    classes = _decode_labels(records)
    canonical = _encode_labels(classes)
    if _canonical_json(records) != _canonical_json(canonical):
        raise SafeBundleSchemaError("Stacking labels require canonical typed records.")
    return tuple(_canonical_json(record) for record in canonical)


def _evidence(bundle):
    """Strict derived serving evidence, without raw training/OOF row arrays."""
    return {
        "artifact_type": "complete_stacking_safe_serving_evidence",
        "schema_version": 1,
        "serving_policy": _POLICY,
        "weights": bundle["weights"],
        "class_order": bundle["class_order"],
        "source_schema_sha256": _sha256_json(bundle["source_schema"]),
        "fit_evidence_sha256": bundle["fit_evidence_sha256"],
        "hash_meaning": "consistency_not_source_authentication",
        "training_evidence_included": False,
        "promotion_eligible": False,
        "members": [
            {
                "member_id": member["member_id"],
                "class_indices": member["class_indices"],
                "alignment": member["alignment"],
                "bundle_sha256": member["bundle"]["integrity"]["sha256"],
                "model_input_schema_sha256": _sha256_json(
                    member["bundle"]["schemas"]["model_input"]
                ),
                "selected_schema_sha256": _sha256_json(
                    member["bundle"]["schemas"]["selected"]
                ),
            }
            for member in bundle["members"]
        ],
    }


def _validated(payload):
    bundle = _checked_json(payload)
    _exact(bundle, _KEYS, "bundle")
    bundle = _verify_integrity(bundle)
    if (
        bundle["artifact_type"] != SAFE_STACKING_BUNDLE_ARTIFACT
        or bundle["schema_version"] != SAFE_STACKING_BUNDLE_SCHEMA_VERSION
        or bundle["trust_mode"] != SAFE_DFFS_BUNDLE_TRUST_MODE
        or bundle["serving_policy"] != _POLICY
    ):
        raise SafeBundleSchemaError("Unsupported stacking artifact/schema/policy.")
    width = bundle["n_features_in"]
    if type(width) is not int or not 1 <= width <= 1_000_000:
        raise SafeBundleSchemaError("Stacking source width requires bounded integer.")
    keys = _class_keys(bundle["class_order"])
    members, weights = bundle["members"], bundle["weights"]
    if type(members) is not list or not 1 <= len(members) <= _MAX_MEMBERS:
        raise SafeBundleSchemaError("Stacking member count is out of bounds.")
    if (
        type(weights) is not list
        or len(weights) != len(members)
        or any(type(w) not in (int, float) or not 0 <= w <= 1 for w in weights)
        or not math.isclose(sum(weights), 1, abs_tol=1e-10, rel_tol=0)
    ):
        raise SafeBundleSchemaError("Stacking weights require a finite simplex.")
    digest = bundle["fit_evidence_sha256"]
    if (
        type(digest) is not str
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise SafeBundleSchemaError("Stacking fit evidence digest is malformed.")
    seen, models = set(), []
    for member in members:
        _exact(member, {"member_id", "class_indices", "alignment", "bundle"}, "member")
        name = member["member_id"]
        if type(name) is not str or not name.strip() or name in seen:
            raise SafeBundleSchemaError("Stacking member IDs must be unique strings.")
        seen.add(name)
        if member["alignment"] not in ("strict", "reorder"):
            raise SafeBundleSchemaError("Stacking member alignment is unsupported.")
        child = member["bundle"]
        if type(child) is not dict or (
            child.get("artifact_type") != SAFE_DFFS_BUNDLE_ARTIFACT
            or child.get("schema_version") not in ("2", "3", "4")
            or child.get("source_kind") != "fitted_pipeline_components"
        ):
            raise SafeBundleSchemaError(
                "Stacking accepts only complete safe DFFS children."
            )
        model = load_safe_dffs_bundle(child)
        if (
            model.n_features_in_ != width
            or _canonical_json(child["schemas"]["source"])
            != _canonical_json(bundle["source_schema"])
            or _canonical_json(model.source_schema.to_record())
            != _canonical_json(bundle["source_schema"])
        ):
            raise SafeBundleSchemaError(
                "Stacking children must share exact original source schema."
            )
        child_keys = _class_keys(child["class_order"])
        if (
            set(keys) != set(child_keys)
            or _class_keys(_encode_labels(model.classes_)) != child_keys
        ):
            raise SafeBundleSchemaError(
                "Stacking child classes require a typed bijection."
            )
        indices = member["class_indices"]
        if (
            type(indices) is not list
            or len(indices) != len(keys)
            or any(type(index) is not int for index in indices)
            or indices != [child_keys.index(key) for key in keys]
        ):
            raise SafeBundleSchemaError(
                "Stacking class mapping contradicts child class order."
            )
        models.append(model)
    if _canonical_json(bundle["evidence"]) != _canonical_json(_evidence(bundle)):
        raise SafeBundleSchemaError("Stacking evidence contradicts serving state.")
    return bundle, tuple(models)


@dataclass(frozen=True, slots=True)
class SafeStackingInferenceModel:
    """Immutable JSON-backed serving state; properties return defensive values.

    Children are decoded afresh per inference, so callers cannot mutate cached
    coefficient arrays. Prediction ties use stored outer class-order argmax.
    """

    _payload_json: str

    def __post_init__(self):
        bundle, _ = _validated(self._payload_json)
        object.__setattr__(self, "_payload_json", _canonical_json(bundle))

    @property
    def classes_(self):
        labels = _decode_labels(json.loads(self._payload_json)["class_order"])
        # Preserve ordinary numeric/string prediction dtypes; object prevents
        # coercion only when the manifest explicitly mixes scalar types.
        dtype = object if len({type(label) for label in labels}) > 1 else None
        return np.asarray(labels, dtype=dtype)

    @property
    def weights_(self):
        return tuple(json.loads(self._payload_json)["weights"])

    @property
    def n_features_in_(self):
        return json.loads(self._payload_json)["n_features_in"]

    @property
    def source_schema(self):
        from tabnetics.datasets.schema import DatasetSchema

        return DatasetSchema.from_record(
            json.loads(self._payload_json)["source_schema"]
        )

    @property
    def evidence_(self):
        return json.loads(self._payload_json)["evidence"]

    @property
    def bundle_sha256_(self):
        return json.loads(self._payload_json)["integrity"]["sha256"]

    def to_safe_bundle(self):
        return json.loads(self._payload_json)

    def predict_proba(self, X, *, alignment=None, batch_labels=None):
        if batch_labels is not None:
            raise SafeBundleSchemaError(
                "Safe stacking numeric route has no batch-label transform."
            )
        if alignment not in (None, "strict", "reorder"):
            raise SafeBundleSchemaError("Stacking alignment must be strict or reorder.")
        bundle, models = _validated(self._payload_json)
        matrices = []
        for member, model in zip(bundle["members"], models):
            matrix = model.predict_proba(X, alignment=alignment or member["alignment"])
            if (
                not np.isfinite(matrix).all()
                or np.any(matrix < 0)
                or not np.allclose(matrix.sum(axis=1), 1, atol=1e-10, rtol=0)
            ):
                raise SafeBundleSchemaError(
                    "Stacking child produced invalid probabilities."
                )
            matrices.append(matrix[:, member["class_indices"]])
        return np.einsum("mnc,m->nc", np.stack(matrices), bundle["weights"])

    def predict(self, X, *, alignment=None, batch_labels=None):
        return self.classes_[
            self.predict_proba(
                X, alignment=alignment, batch_labels=batch_labels
            ).argmax(axis=1)
        ]


def load_safe_stacking_bundle(payload):
    """Validate a bounded schema-v1 wrapper and every independent child codec."""
    bundle, _ = _validated(payload)
    return SafeStackingInferenceModel(_canonical_json(bundle))


def export_stacking_bundle(fitted):
    """Export only validated current complete-stack state; never unsafe fallback."""
    from .stacking import DFFSStackingClassifier

    if type(fitted) is not DFFSStackingClassifier:
        raise UnsupportedSafeBundleStateError(
            "Safe stacking export requires a complete stack."
        )
    fitted._validate_fitted_state()
    classes = _encode_labels(fitted.classes_)
    keys = _class_keys(classes)
    members = []
    for name, estimator in fitted.estimators_:
        child = create_safe_dffs_bundle(estimator.components_)
        child_keys = _class_keys(child["class_order"])
        if set(child_keys) != set(keys):
            raise UnsupportedSafeBundleStateError("Fitted child class set mismatch.")
        members.append(
            {
                "member_id": name,
                "class_indices": [child_keys.index(key) for key in keys],
                "alignment": estimator.feature_alignment_,
                "bundle": child,
            }
        )
    bundle = {
        "artifact_type": SAFE_STACKING_BUNDLE_ARTIFACT,
        "schema_version": SAFE_STACKING_BUNDLE_SCHEMA_VERSION,
        "trust_mode": SAFE_DFFS_BUNDLE_TRUST_MODE,
        "serving_policy": _POLICY,
        "class_order": classes,
        "source_schema": members[0]["bundle"]["schemas"]["source"],
        "n_features_in": fitted.n_features_in_,
        "members": members,
        "weights": list(fitted.weights_),
        "fit_evidence_sha256": _sha256_json(fitted.evidence_),
    }
    bundle["evidence"] = _evidence(bundle)
    bundle = _add_integrity(bundle)
    load_safe_stacking_bundle(bundle)
    return bundle
