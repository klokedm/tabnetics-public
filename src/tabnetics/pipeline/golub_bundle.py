"""Allowlisted, score-only Golub state for positional safe bundle v5."""
from __future__ import annotations

import numpy as np

SCHEMA_VERSION = "5"
ROUTE_ID = "dffs_numeric_median_standard_golub_positional_v5"
KIND = "golub_weighted_vote_state"
_ARRAYS = {"mean": "mean_", "scale": "scale_", "class_means": "class_means_",
           "class_std": "class_std_", "weights": "weights_", "midpoints": "midpoints_",
           "selected_weights": "selected_weights_", "selected_midpoints": "selected_midpoints_"}
__tabnetics_execution_isolated_state__ = {
    "_KEYS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}
_KEYS = {"kind", "n_features_in", "requested_n_features", "effective_n_features", "feature_id_kind",
         "feature_ids", "selected_indices", "selected_feature_ids", "input_schema_names", "class_order",
         "class_counts", "rejection_threshold", "conventions", *_ARRAYS}


def _real(value, shape, name):
    from .bundle import SafeBundleSchemaError
    def check_leaves(item):
        if isinstance(item, (list, tuple)):
            for leaf in item:
                check_leaves(leaf)
        elif isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise SafeBundleSchemaError(f"Golub {name} requires real non-Boolean numeric leaves.")
    if not isinstance(value, np.ndarray):
        check_leaves(value)
    raw = np.asarray(value)
    if (np.ma.isMaskedArray(value) or raw.dtype.kind not in "iuf" or raw.shape != shape
            or not np.all(np.isfinite(raw))):
        raise SafeBundleSchemaError(f"Golub {name} must have finite real values and shape {shape}.")
    with np.errstate(over="raise", invalid="raise"):
        result = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(result)):
        raise SafeBundleSchemaError(f"Golub {name} conversion overflowed.")
    return result


def _validate_state(record, *, n_selected, schema_names, classes_encoded):
    """Recompute internal consistency, not training provenance or authenticity."""
    from .bundle import (SafeBundleSchemaError, _require_exact_keys, _require_mapping,
                         _require_int, _decode_labels)
    record = _require_mapping(record, field="model.classifier")
    _require_exact_keys(record, field="model.classifier", required=_KEYS)
    if record["kind"] != KIND:
        raise SafeBundleSchemaError("Golub v5 requires its exact classifier kind.")
    p = _require_int(record["n_features_in"], field="golub.n_features_in", minimum=2)
    requested = _require_int(record["requested_n_features"], field="golub.requested_n_features", minimum=2)
    count = _require_int(record["effective_n_features"], field="golub.effective_n_features", minimum=2)
    if p != n_selected or count != 2 * (min(requested, p)//2):
        raise SafeBundleSchemaError("Golub feature counts disagree with the selected input route.")
    if record["input_schema_names"] != list(schema_names):
        raise SafeBundleSchemaError("Golub input schema lineage mismatch.")
    ids = record["feature_ids"]
    if not isinstance(ids, list) or len(ids) != p:
        raise SafeBundleSchemaError("Golub feature IDs must match input width.")
    if record["feature_id_kind"] == "positional":
        if any(type(v) is not int for v in ids) or ids != list(range(p)):
            raise SafeBundleSchemaError("Golub positional IDs must enumerate classifier input positions.")
    elif record["feature_id_kind"] == "named":
        if any(type(v) is not str or not v for v in ids) or ids != list(schema_names) or len(set(ids)) != p:
            raise SafeBundleSchemaError("Golub named IDs must equal ordered classifier-input schema names.")
    else:
        raise SafeBundleSchemaError("Unknown Golub feature-ID kind.")
    selected = record["selected_indices"]
    if (not isinstance(selected, list) or len(selected) != count or any(type(v) is not int or not 0 <= v < p for v in selected)
            or len(set(selected)) != count):
        raise SafeBundleSchemaError("Golub selected indices are invalid.")
    selected_ids = record["selected_feature_ids"]
    if (not isinstance(selected_ids, list) or len(selected_ids) != count
            or any(type(value) is not type(ids[i]) or value != ids[i] for value, i in zip(selected_ids, selected))):
        raise SafeBundleSchemaError("Golub selected feature IDs disagree with selected indices.")
    if record["class_order"] != classes_encoded:
        raise SafeBundleSchemaError("Golub class order differs from the bundle class order.")
    labels = _decode_labels(classes_encoded)
    if len(labels) != 2 or len({item["type"] for item in classes_encoded}) != 1 or not labels[0] < labels[1]:
        raise SafeBundleSchemaError("Golub requires two homogeneous typed classes in increasing order.")
    if classes_encoded[0]["type"] == "float" and any(not float(v).is_integer() for v in labels):
        raise SafeBundleSchemaError("Golub floating class labels must be integral classification targets.")
    counts = record["class_counts"]
    if not isinstance(counts, list) or len(counts) != 2 or any(type(v) is not int or v < 2 for v in counts):
        raise SafeBundleSchemaError("Golub class counts must be integers >=2.")
    threshold = float(_real(record["rejection_threshold"], (), "rejection_threshold"))
    if not 0 <= threshold <= 1:
        raise SafeBundleSchemaError("Golub rejection threshold must lie in [0,1].")
    arrays = {name: _real(record[name], (2, p) if name in {"class_means", "class_std"}
                         else (count,) if name.startswith("selected_") else (p,), name)
              for name in _ARRAYS}
    if np.any(arrays["scale"] <= 0) or np.any(arrays["class_std"] < 0):
        raise SafeBundleSchemaError("Golub scales must be positive and class SD nonnegative.")
    convention = _require_mapping(record["conventions"], field="golub.conventions")
    fixed = dict(ddof=1, denominator_units="standardized_training_coordinates", input_transform="none",
        decision="signed_sum_of_selected_gene_votes_toward_classes_[1]", forced_tie="classes_[0]",
        zero_vote_strength=0., reject_rule="prediction_strength <= threshold",
        feature_count_rule="even_floor_of_min_requested_and_available", ranking="disjoint_high_and_low_signed_weight_tails",
        exact_published_protocol=False)
    numeric_keys = {"denominator_floor", "tail_size", "positive_selected", "negative_selected", "zero_selected", "constant_features"}
    _require_exact_keys(convention, field="golub.conventions", required=set(fixed) | numeric_keys)
    for key, expected in fixed.items():
        if type(convention[key]) is not type(expected) or convention[key] != expected:
            raise SafeBundleSchemaError(f"Unknown Golub convention: {key}.")
    floor = float(_real(convention["denominator_floor"], (), "denominator_floor"))
    if floor < 0:
        raise SafeBundleSchemaError("Golub denominator floor must be nonnegative.")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        numerator = arrays["class_means"][1] - arrays["class_means"][0]
        denominator = np.maximum(arrays["class_std"].sum(axis=0), floor)
        if np.any((denominator == 0) & (numerator != 0)):
            raise SafeBundleSchemaError("Golub zero denominator has nonzero signal.")
        expected_weights = np.divide(numerator, denominator, out=np.zeros(p), where=denominator != 0)
        expected_midpoints = arrays["class_means"].sum(axis=0)/2
    if (not np.allclose(arrays["weights"], expected_weights, rtol=1e-12, atol=0.)
            or not np.allclose(arrays["midpoints"], expected_midpoints, rtol=1e-12, atol=0.)
            or not np.array_equal(arrays["selected_weights"], arrays["weights"][selected])
            or not np.array_equal(arrays["selected_midpoints"], arrays["midpoints"][selected])):
        raise SafeBundleSchemaError("Golub weights/midpoints disagree with fitted class statistics or selection.")
    high = sorted(range(p), key=lambda j: (-arrays["weights"][j], ids[j]))[:count//2]
    low = sorted(set(range(p)) - set(high), key=lambda j: (arrays["weights"][j], ids[j]))[:count//2]
    if selected != high + low:
        raise SafeBundleSchemaError("Golub selected features violate deterministic signed-tail ranking.")
    constant = np.all(arrays["class_means"] == 0, axis=0) & np.all(arrays["class_std"] == 0, axis=0)
    if np.any(arrays["scale"][constant] != 1):
        raise SafeBundleSchemaError("Golub constant-feature scale convention is inconsistent.")
    summaries = dict(tail_size=count//2, positive_selected=int(np.sum(arrays["selected_weights"] > 0)),
        negative_selected=int(np.sum(arrays["selected_weights"] < 0)), zero_selected=int(np.sum(arrays["selected_weights"] == 0)),
        constant_features=int(np.sum(constant)))
    for key, expected in summaries.items():
        if type(convention[key]) is not int or convention[key] != expected:
            raise SafeBundleSchemaError(f"Golub fitted summary {key} is inconsistent.")
    for value in arrays.values():
        value.setflags(write=False)
    return arrays, np.asarray(labels), np.asarray(selected, dtype=int)


def validate_state(record, **kwargs):
    from .bundle import SafeBundleSchemaError
    try:
        return _validate_state(record, **kwargs)
    except SafeBundleSchemaError:
        raise
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
        raise SafeBundleSchemaError(f"Invalid Golub numeric state: {exc}") from exc


def export_state(model, *, n_selected, schema_names):
    from tabnetics.classification.golub import GolubWeightedVoteClassifier
    from .bundle import UnsupportedSafeBundleStateError, _encode_labels, _plain_json
    if type(model) is not GolubWeightedVoteClassifier:
        raise UnsupportedSafeBundleStateError("Golub bundles require the exact fitted GolubWeightedVoteClassifier.")
    try:
        record = dict(kind=KIND, n_features_in=model.n_features_in_, requested_n_features=model.requested_n_features_,
            effective_n_features=model.effective_n_features_, feature_ids=list(model.feature_ids_),
            feature_id_kind="named" if all(isinstance(v, str) for v in model.feature_ids_) else "positional",
            selected_indices=model.selected_indices_.tolist(), selected_feature_ids=list(model.selected_feature_ids_),
            input_schema_names=list(schema_names), class_order=_encode_labels(model.classes_),
            class_counts=model.class_counts_.tolist(), rejection_threshold=model.rejection_threshold_, conventions=model.fit_metadata_)
        for name, attr in _ARRAYS.items():
            value = getattr(model, attr)
            raw = np.asarray(value)
            _real(value, raw.shape, name)
            record[name] = raw.tolist()
        record = _plain_json(record)
        validate_state(record, n_selected=n_selected, schema_names=schema_names, classes_encoded=record["class_order"])
        return record
    except (ValueError, TypeError, AttributeError, OverflowError, FloatingPointError) as exc:
        raise UnsupportedSafeBundleStateError(f"Invalid fitted Golub bundle state: {exc}") from exc


class SafeGolubInferenceModel:
    """Non-executable numeric replay; deliberately has no probability interface."""

    def __init__(self, *, source_schema, model_input_schema, selected_schema, imputer_statistics,
                 scaler_mean, scaler_scale, selected_positions, state, bundle_sha256):
        self.source_schema, self.model_input_schema, self.selected_schema = source_schema, model_input_schema, selected_schema
        self.imputer_statistics_, self.scaler_mean_, self.scaler_scale_ = imputer_statistics, scaler_mean, scaler_scale
        self.selected_model_input_indices_ = selected_positions
        self.named_input_required_ = False
        self.bundle_sha256_ = bundle_sha256
        self.golub_state_ = state
        arrays, self.classes_, self.golub_selected_indices_ = validate_state(state,
            n_selected=len(selected_positions), schema_names=selected_schema.feature_names, classes_encoded=state["class_order"])
        for name, value in arrays.items():
            setattr(self, "golub_" + name + "_", value)
        self.classes_.setflags(write=False)
        self.golub_selected_indices_.setflags(write=False)
        self.rejection_threshold_ = state["rejection_threshold"]

    @property
    def n_features_in_(self):
        return self.source_schema.n_features

    def _checked_matrix(self, X, *, alignment):
        from .bundle import SafeDFFSInferenceModel, SafeBundleSchemaError
        if np.ma.isMaskedArray(X) or np.iscomplexobj(X):
            raise SafeBundleSchemaError("Golub safe input must be real and unmasked.")
        return SafeDFFSInferenceModel._checked_matrix(self, X, alignment=alignment)

    def transform(self, X, *, alignment="strict"):
        from .bundle import SafeDFFSInferenceModel, SafeBundleSchemaError
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = SafeDFFSInferenceModel.transform(self, X, alignment=alignment)
        if not np.all(np.isfinite(result)):
            raise SafeBundleSchemaError("Golub upstream preprocessing produced nonfinite values.")
        return result

    def _votes(self, X, *, alignment):
        from .bundle import SafeBundleSchemaError
        values = self.transform(X, alignment=alignment)
        indices = self.golub_selected_indices_
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = (values[:, indices] - self.golub_mean_[indices]) / self.golub_scale_[indices]
            votes = (z - self.golub_selected_midpoints_) * self.golub_selected_weights_
        if not np.all(np.isfinite(votes)):
            raise SafeBundleSchemaError("Golub safe prediction produced nonfinite votes.")
        return votes

    def decision_function(self, X, *, alignment="strict"):
        with np.errstate(over="raise", invalid="raise"):
            return np.sum(self._votes(X, alignment=alignment), axis=1)

    def predict(self, X, *, alignment="strict"):
        return self.classes_[(self.decision_function(X, alignment=alignment) > 0).astype(int)]

    def prediction_strength(self, X, *, alignment="strict"):
        votes = self._votes(X, alignment=alignment)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            total = np.abs(votes.sum(axis=1))
            magnitude = np.abs(votes).sum(axis=1)
            result = np.divide(total, magnitude, out=np.zeros(len(votes)), where=magnitude != 0)
        return np.clip(result, 0., 1.)

    def rejection_mask(self, X, *, alignment="strict"):
        return self.prediction_strength(X, alignment=alignment) <= self.rejection_threshold_

    def get_feature_names_out(self):
        return np.asarray(self.selected_schema.feature_names, dtype=object)
