"""Non-executable JSON for a calibrated policy and its single numeric scorer."""

from __future__ import annotations

import json

import numpy as np

from tabnetics.classification.conformal_risk import (
    _check_ratio_limits,
    _finite_real,
    _hoeffding_upper_risk,
    _valid_sha256,
)
from tabnetics.classification.risk_policy import (
    RiskPolicy,
    _apply,
    _evaluate,
    _group_keys,
    _status,
    _supported,
)

from .bundle import (
    SAFE_DFFS_BUNDLE_TRUST_MODE,
    SAFE_DFFS_ROUTE_ID,
    SafeBundleIntegrityError,
    SafeBundleSchemaError,
    _add_integrity,
    _canonical_json,
    _encode_labels,
    _sha256_json,
    _verify_integrity,
    load_safe_dffs_bundle,
)
from .resampling import ResamplingPolicy, typed_scalar_key

_ARTIFACT = "tabnetics_safe_risk_control"
_LIMIT = 134_217_728  # 128 MiB


def _check(condition, field):
    if not condition:
        raise SafeBundleSchemaError(f"Invalid risk bundle {field}.")


def _exact(value, fields):
    _check(type(value) is dict and set(value) == set(fields.split()), "record keys")


def _unique(pairs):
    record = {}
    for key, value in pairs:
        _check(key not in record, "duplicate key")
        record[key] = value
    return record


def _json(payload):
    if isinstance(payload, (bytes, bytearray, str)):
        _check(len(payload) <= _LIMIT, "size")
        payload = json.loads(payload, object_pairs_hook=_unique)

    seen = set()

    def visit(value, depth):
        _check(depth < 64, "depth")
        if type(value) in (dict, list):
            _check(id(value) not in seen, "cyclic or aliased object")
            seen.add(id(value))
        if type(value) is dict:
            for k, v in value.items():
                _check(type(k) is str, "key")
                visit(v, depth + 1)
        elif type(value) is list:
            for item in value:
                visit(item, depth + 1)
        else:
            _check(value is None or type(value) in (str, int, float, bool), "literal")

    visit(payload, 0)
    _check(
        type(payload) is dict and len(_canonical_json(payload)) <= _LIMIT,
        "size or type",
    )
    return _verify_integrity(payload)


def _score_identity(child):
    _check(child["route"]["id"] == SAFE_DFFS_ROUTE_ID, "numeric logistic route")
    descriptor = child["config"]["classification_final_fitted_descriptor"]
    order = descriptor["class_order"]
    _check(
        child["config"]["train_only_components"] is True
        and descriptor["canonical_name"] == "lr"
        and descriptor["fitted_probability_kind"] == "native"
        and descriptor["probability_source"] == "predict_proba_native"
        and descriptor["matrix_observation"] == "passed"
        and descriptor["class_alignment"] == "aligned"
        and _canonical_json(order)
        == _canonical_json(descriptor["probability_column_order"])
        and all(
            r["python_type"] == f"builtins.{type(r['value']).__name__}" for r in order
        )
        and _encode_labels([r["value"] for r in order]) == child["class_order"],
        "fitted probability provenance",
    )
    return {
        "source": "predict_proba_native",
        "kind": "native",
        "class_order": child["class_order"],
        "descriptor_sha256": _sha256_json(descriptor),
        "model_sha256": child["hashes"]["model_sha256"],
        "child_sha256": child["integrity"]["sha256"],
    }


def _aligned_index(*vectors, row_ids=None):
    """Match typed row identities before array conversion can erase them."""
    index = row_ids
    expected = None
    for vector in vectors:
        if np.ma.isMaskedArray(vector):
            raise ValueError("masked risk inputs are unsupported")
        labels = getattr(vector, "index", None)
        if labels is None or callable(labels):
            continue
        labels = tuple(labels)
        keys = tuple(map(typed_scalar_key, labels))
        if index is None:
            index, expected = labels, keys
            if len(set(keys)) != len(keys):
                raise ValueError("risk input row_ids must be unique")
        if expected is None:
            expected = tuple(map(typed_scalar_key, index))
        if keys != expected:
            raise ValueError("risk input index must match ordered row_ids")
    return index


def _iid(policy, split):
    return (
        policy.assume_iid
        and split["resampling_policy"] == ResamplingPolicy().to_record()
    )


def _make_bundle(child, policy, split, rows, ratio):
    calibration = {
        "score": _score_identity(child),
        "policy": policy.to_record(),
        "class_role": policy.class_role,
        "split": split,
        "strata": rows,
        "density_ratio": ratio,
        "guarantee_status": _status(policy, _iid(policy, split), bool(ratio), rows),
    }
    return _add_integrity(
        {
            "artifact_type": _ARTIFACT,
            "schema_version": "1",
            "trust_mode": SAFE_DFFS_BUNDLE_TRUST_MODE,
            "child": child,
            "calibration": calibration,
            "calibration_sha256": _sha256_json(calibration),
        }
    )


def _check_split(split, child):
    _exact(
        split,
        "n_training n_calibration training_rows_sha256 calibration_rows_sha256 context_fingerprint training_context_fingerprint split_fingerprint feature_schema_sha256 resampling_policy",
    )
    fit = child["config"]["fit_context"]
    _check(
        all(
            _valid_sha256(v)
            for k, v in split.items()
            if k.endswith(("sha256", "fingerprint"))
        ),
        "split digest",
    )
    _check(
        fit["sample_weights_present"] is False
        and type(split["n_training"]) is int
        and split["n_training"] == fit["n_rows"] >= 2
        and type(split["n_calibration"]) is int
        and split["n_calibration"] >= 1
        and split["training_rows_sha256"] == fit["row_ids_fingerprint"]
        and split["training_context_fingerprint"] == fit["context_fingerprint"]
        and split["training_rows_sha256"] != split["calibration_rows_sha256"]
        and split["split_fingerprint"] == fit["parent_split_fingerprint"]
        and split["feature_schema_sha256"] == child["hashes"]["source_schema_sha256"]
        and split["resampling_policy"]
        == fit["policy"]
        == ResamplingPolicy(**fit["policy"]).to_record(),
        "training and split provenance",
    )


_OVERLAP = "effective_sample_size overlap_fraction clipped_fraction"


def _overlap_ok(data, size):
    ess = data["effective_sample_size"]
    overlap = data["overlap_fraction"]
    clipped = data["clipped_fraction"]
    _check(
        _finite_real(ess)
        and 1 - 1e-10 <= ess <= size + 1e-10
        and _finite_real(overlap)
        and 0 <= overlap <= 1
        and _finite_real(clipped)
        and clipped == 1 - overlap,
        "overlap",
    )


def _check_ratio(ratio, split):
    if ratio == {}:
        return
    _exact(
        ratio,
        "ratio_sha256 estimator_sha256 feature_schema_sha256 training_rows_sha256 calibration_rows_sha256 context_fingerprint clip_min clip_max minimum_effective_sample_size minimum_overlap trained_without_labels trained_without_evaluation_rows "
        + _OVERLAP,
    )
    _check(
        all(
            ratio[k] == split[k]
            for k in (
                "training_rows_sha256",
                "calibration_rows_sha256",
                "feature_schema_sha256",
                "context_fingerprint",
            )
        )
        and _valid_sha256(ratio["estimator_sha256"])
        and _valid_sha256(ratio["ratio_sha256"])
        and ratio["trained_without_labels"] is True
        and ratio["trained_without_evaluation_rows"] is True,
        "ratio source",
    )
    _check_ratio_limits(
        ratio["clip_min"],
        ratio["clip_max"],
        ratio["minimum_effective_sample_size"],
        ratio["minimum_overlap"],
    )
    _overlap_ok(ratio, split["n_calibration"])


def _check_rows(policy, split, ratio, rows, width):
    _check(type(rows) is list and rows and len(rows) % width == 0, "strata")
    keys = set()
    total = 0
    finite = _iid(policy, split) and not ratio
    for i, r in enumerate(rows):
        _exact(
            r,
            "group_sha256 class_index count threshold fallback_reason overlap accepted accepted_overlap risk risk_upper",
        )
        group = r["group_sha256"]
        n = r["count"]
        _check(
            _valid_sha256(group) if policy.group_axis else group == "", "group identity"
        )
        _check(
            type(r["class_index"]) is int
            and r["class_index"] == i % width
            and type(n) is int
            and n >= 0,
            "class or support",
        )
        if i % width == 0:
            _check(group not in keys, "duplicate group")
            keys.add(group)
        else:
            _check(group == rows[i - 1]["group_sha256"], "group ordering")
            if policy.mode == "prediction_set":
                _check(
                    r["fallback_reason"] == rows[i - 1]["fallback_reason"],
                    "incomplete prediction set group",
                )
        total += n
        if ratio and n:
            _exact(r["overlap"], _OVERLAP)
            _overlap_ok(r["overlap"], n)
        else:
            _check(r["overlap"] == {}, "unexpected overlap")
        reason = r["fallback_reason"]
        threshold = r["threshold"]
        if reason:
            _check(
                (
                    reason == "insufficient_mondrian_stratum"
                    or (
                        reason == "no_risk_qualified_threshold"
                        and policy.mode == "selective"
                    )
                    or (reason == "density_ratio_overlap_failure" and ratio)
                )
                and threshold is None,
                "fallback",
            )
        else:
            _check(
                reason == ""
                and n >= policy.min_stratum_size
                and _finite_real(threshold)
                and 0 <= threshold <= 1,
                "threshold",
            )
            _check(
                not ratio
                or (_supported(ratio, ratio) and _supported(r["overlap"], ratio)),
                "ratio support",
            )
        if reason or policy.mode == "prediction_set":
            _check(
                all(r[k] is None for k in ("accepted", "risk", "risk_upper"))
                and r["accepted_overlap"] == {},
                "inapplicable risk",
            )
            continue
        accepted = r["accepted"]
        risk = r["risk"]
        _check(
            threshold in policy.threshold_grid
            and type(accepted) is int
            and policy.min_stratum_size <= accepted <= n
            and _finite_real(risk)
            and 0 <= risk <= policy.target_risk,
            "selected risk",
        )
        if ratio:
            _exact(r["accepted_overlap"], _OVERLAP)
            _overlap_ok(r["accepted_overlap"], accepted)
            _check(_supported(r["accepted_overlap"], ratio), "accepted overlap")
        else:
            _check(
                r["accepted_overlap"] == {}
                and round(risk * accepted) / accepted == risk,
                "accepted risk",
            )
        if finite:
            delta = policy.confidence_delta / (len(rows) * len(policy.threshold_grid))
            upper = _hoeffding_upper_risk(round(risk * accepted), accepted, delta=delta)
            _check(
                upper == r["risk_upper"] and upper <= policy.target_risk, "risk bound"
            )
        else:
            _check(r["risk_upper"] is None, "empirical bound")
    _check(total == split["n_calibration"], "calibration count")


class SafeRiskInferenceModel:
    """Immutable JSON snapshot. The calibration evidence is returned by value."""

    def __init__(self, payload, *, expected_sha256=None):
        try:
            bundle = _json(payload)
            if (
                expected_sha256 is not None
                and bundle["integrity"]["sha256"] != expected_sha256
            ):
                raise SafeBundleIntegrityError(
                    "Risk bundle differs from the trusted digest."
                )
            calibration = bundle["calibration"]
            _check(
                _sha256_json(calibration) == bundle["calibration_sha256"],
                "calibration digest",
            )
            config = calibration["policy"]
            policy = RiskPolicy(
                **{**config, "threshold_grid": tuple(config["threshold_grid"])}
            )
            child = bundle["child"]
            scorer = load_safe_dffs_bundle(child)
            split = calibration["split"]
            ratio = calibration["density_ratio"]
            rows = calibration["strata"]
            _check_split(split, child)
            _check_ratio(ratio, split)
            _check_rows(policy, split, ratio, rows, len(scorer.classes_))
            expected = _make_bundle(child, policy, split, rows, ratio)
            if _canonical_json(bundle) != _canonical_json(expected):
                raise SafeBundleIntegrityError(
                    "Risk evidence does not match the child and policy."
                )
        except (SafeBundleIntegrityError, SafeBundleSchemaError):
            raise
        except (
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            ArithmeticError,
            RecursionError,
            IndexError,
        ) as exc:
            raise SafeBundleSchemaError("Invalid risk bundle.") from exc
        self._json = _canonical_json(bundle)
        self._scorer = scorer
        self._policy = policy
        self._rows = rows
        self._status = calibration["guarantee_status"]

    @property
    def policy_(self):
        return self._policy

    @property
    def classes_(self):
        return self._scorer.classes_.copy()

    @property
    def n_features_in_(self):
        return self._scorer.n_features_in_

    @property
    def calibration_(self):
        return self.to_safe_bundle()["calibration"]

    def to_safe_bundle(self):
        return json.loads(self._json)

    def predict_proba(self, X):
        _aligned_index(X)
        p = self._scorer.predict_proba(X)
        _check(
            np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1),
            "prediction probabilities",
        )
        return p

    def predict(self, X):
        _aligned_index(X)
        return self._scorer.predict(X)

    def predict_selective(self, X, *, groups=None):
        _aligned_index(X, groups)
        p = self.predict_proba(X)
        keys = _group_keys(self._policy.group_axis, groups, len(p))
        # Float saturation can tie probability columns even when decision
        # margins differ. Keep the child's exact decision on every fallback.
        return _apply(
            self._policy,
            self._rows,
            self._status,
            p,
            self.classes_,
            keys,
            default_labels=self.predict(X),
        )

    def evaluate(self, X, y, *, groups=None):
        """Descriptive evaluation only. The caller owns evaluation row separation."""
        _aligned_index(X, y, groups)
        prediction = self.predict_selective(X, groups=groups)
        keys = _group_keys(self._policy.group_axis, groups, len(prediction.labels))
        return {
            "calibration": self.calibration_,
            **_evaluate(self._policy, prediction, y, keys),
        }


def load_safe_risk_bundle(payload, *, expected_sha256=None):
    """Check all bindings and load a JSON risk envelope without deserializing code."""
    return SafeRiskInferenceModel(payload, expected_sha256=expected_sha256)
