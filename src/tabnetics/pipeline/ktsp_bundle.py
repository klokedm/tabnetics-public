"""Allowlisted positional k-TSP state, with consistency checks, not provenance."""
from __future__ import annotations

import numpy as np

SCHEMA_VERSION = "6"
ROUTE_ID = "dffs_numeric_median_standard_ktsp_positional_v6"
KIND = "ktsp_vote_state"
_ARRAYS = {"pairs": "pairs_", "less_class_indices": "less_class_indices_",
           "pair_scores": "pair_scores_", "secondary_scores": "secondary_scores_",
           "pair_class_probabilities": "pair_class_probabilities_",
           "pair_ordering_counts": "pair_ordering_counts_", "class_rank_sums_twice": "class_rank_sums_twice_"}
_INTEGERS = {"pairs", "less_class_indices", "pair_ordering_counts", "class_rank_sums_twice", "class_counts"}
__tabnetics_execution_isolated_state__ = {
    "_KEYS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}
_KEYS = {"kind", "n_features_in", "requested_n_pairs", "n_pairs", "feature_id_kind", "feature_ids",
         "pair_feature_ids", "input_schema_names", "class_order", "class_counts", "conventions", *_ARRAYS}
_CONVENTIONS = {
    "input_transform": "none",
    "pair_search": "exhaustive_greedy_disjoint",
    "primary_score": "abs(P(Xi<Xj|C0)-P(Xi<Xj|C1))",
    "secondary_score": "abs(class_mean_rank_difference_C0-class_mean_rank_difference_C1)",
    "rank_scope": "all_supplied_features",
    "rank_ties": "average",
    "tertiary_ties": "canonical_feature_ids",
    "pair_order": "ascending_feature_ids_or_positions",
    "comparison": "strict_less",
    "equal_values": "otherwise_branch",
    "equal_class_probabilities": "less_votes_classes_[1]",
    "decision": "unweighted_vote_margin_toward_classes_[1]",
    "k_selection": "fixed_user_positive_odd",
    "exact_published_protocol": False,
}


def _numeric(value, shape, name):
    from .bundle import SafeBundleSchemaError
    integer = name in _INTEGERS
    def check(item):
        if isinstance(item, (list, tuple)):
            for leaf in item:
                check(leaf)
        elif (isinstance(item, (bool, np.bool_)) or not isinstance(item,
                (int, np.integer) if integer else (int, float, np.integer, np.floating))):
            raise SafeBundleSchemaError(f"k-TSP {name} contains invalid numeric types.")
    if not isinstance(value, np.ndarray):
        check(value)
    raw = np.asarray(value)
    if (np.ma.isMaskedArray(value) or raw.shape != shape or raw.dtype.kind not in ("iu" if integer else "iuf")
            or not np.all(np.isfinite(raw))):
        raise SafeBundleSchemaError(f"k-TSP {name} requires finite {'integer' if integer else 'real'} values of shape {shape}.")
    if integer and (np.any(raw < 0) or np.any(raw > np.iinfo(np.int64).max)):
        raise SafeBundleSchemaError(f"k-TSP {name} integers must lie in the nonnegative int64 range.")
    with np.errstate(over="raise", invalid="raise"):
        out = np.asarray(raw, dtype=np.int64 if integer else float)
    if not np.all(np.isfinite(out)):
        raise SafeBundleSchemaError(f"k-TSP {name} numeric conversion overflowed.")
    return out


def _validate_state(record, *, n_selected, schema_names, classes_encoded):
    """Check summaries and replay consistency, not global selection or training provenance."""
    from .bundle import SafeBundleSchemaError, _require_exact_keys, _require_mapping, _require_int, _decode_labels
    record = _require_mapping(record, field="model.classifier")
    _require_exact_keys(record, field="model.classifier", required=_KEYS)
    if record["kind"] != KIND:
        raise SafeBundleSchemaError("k-TSP v6 requires its exact classifier kind.")
    p = _require_int(record["n_features_in"], field="ktsp.n_features_in", minimum=2)
    k = _require_int(record["n_pairs"], field="ktsp.n_pairs", minimum=1)
    requested = _require_int(record["requested_n_pairs"], field="ktsp.requested_n_pairs", minimum=1)
    if p != n_selected or k != requested or k % 2 != 1 or 2*k > p:
        raise SafeBundleSchemaError("k-TSP requires the requested odd K disjoint pairs within the input width.")
    if record["input_schema_names"] != list(schema_names):
        raise SafeBundleSchemaError("k-TSP classifier input schema lineage mismatch.")
    ids = record["feature_ids"]
    if not isinstance(ids, list) or len(ids) != p:
        raise SafeBundleSchemaError("k-TSP feature IDs must match input width.")
    if record["feature_id_kind"] == "positional":
        if any(type(v) is not int for v in ids) or ids != list(range(p)):
            raise SafeBundleSchemaError("k-TSP positional IDs must enumerate classifier input positions.")
    elif record["feature_id_kind"] == "named":
        if any(type(v) is not str or not v for v in ids) or ids != list(schema_names) or len(set(ids)) != p:
            raise SafeBundleSchemaError("k-TSP named IDs must equal ordered classifier input schema names.")
    else:
        raise SafeBundleSchemaError("Unknown k-TSP feature-ID kind.")
    labels = _decode_labels(record["class_order"])
    if (record["class_order"] != classes_encoded or len(labels) != 2
            or len({item["type"] for item in record["class_order"]}) != 1 or not labels[0] < labels[1]):
        raise SafeBundleSchemaError("k-TSP requires the same two homogeneous increasing typed classes as the bundle.")
    if classes_encoded[0]["type"] == "float" and any(not float(v).is_integer() for v in labels):
        raise SafeBundleSchemaError("k-TSP floating class labels must be integral classification targets.")
    counts = _numeric(record["class_counts"], (2,), "class_counts")
    if np.any(counts < 2):
        raise SafeBundleSchemaError("k-TSP requires at least two training rows per class.")
    shapes = dict(pairs=(k, 2), less_class_indices=(k,), pair_scores=(k,), secondary_scores=(k,),
        pair_class_probabilities=(k, 2), pair_ordering_counts=(k, 2), class_rank_sums_twice=(2, p))
    arrays = {name: _numeric(record[name], shapes[name], name) for name in _ARRAYS}
    pairs = arrays["pairs"]
    if np.any(pairs >= p) or len(set(pairs.ravel().tolist())) != 2*k:
        raise SafeBundleSchemaError("k-TSP pairs must be in-range and disjoint.")
    if any(ids[i] >= ids[j] for i, j in pairs):
        raise SafeBundleSchemaError("k-TSP pair order must be canonical by feature ID.")
    pair_ids = record["pair_feature_ids"]
    if (not isinstance(pair_ids, list) or len(pair_ids) != k
            or any(not isinstance(row, list) or len(row) != 2 for row in pair_ids)
            or any(type(v) is not type(ids[index]) or v != ids[index]
                   for row, pair in zip(pair_ids, pairs) for v, index in zip(row, pair))):
        raise SafeBundleSchemaError("k-TSP pair IDs disagree with pair positions.")
    conventions = _require_mapping(record["conventions"], field="ktsp.conventions")
    _require_exact_keys(conventions, field="ktsp.conventions", required=set(_CONVENTIONS))
    if any(type(conventions[key]) is not type(value) or conventions[key] != value for key, value in _CONVENTIONS.items()):
        raise SafeBundleSchemaError("Unknown k-TSP voting convention.")
    n0, n1 = map(int, counts)
    ranks = arrays["class_rank_sums_twice"].tolist()
    for row, count in zip(ranks, (n0, n1)):
        if any(not 2*count <= value <= 2*p*count for value in row) or sum(row) != count*p*(p+1):
            raise SafeBundleSchemaError("k-TSP doubled-rank sums violate bounds or the full-profile rank total.")
    for index, (i, j) in enumerate(pairs):
        c0, c1 = map(int, arrays["pair_ordering_counts"][index])
        if c0 > n0 or c1 > n1:
            raise SafeBundleSchemaError("k-TSP comparison count exceeds its class size.")
        delta = c0*n1-c1*n0
        gamma = (ranks[0][i]-ranks[0][j])*n1-(ranks[1][i]-ranks[1][j])*n0
        if (arrays["less_class_indices"][index] != (0 if delta > 0 else 1)
                or arrays["pair_scores"][index] != abs(delta)/(n0*n1)
                or arrays["secondary_scores"][index] != abs(gamma)/(2*n0*n1)
                or not np.array_equal(arrays["pair_class_probabilities"][index], [c0/n0, c1/n1])):
            raise SafeBundleSchemaError("k-TSP orientation, probabilities or scores disagree with integer summaries.")
    # Full candidate ordering cannot be verified from selected-pair summaries.
    for value in arrays.values():
        value.setflags(write=False)
    return arrays, np.asarray(labels)


def validate_state(record, **kwargs):
    from .bundle import SafeBundleSchemaError
    try:
        return _validate_state(record, **kwargs)
    except SafeBundleSchemaError:
        raise
    except (ValueError, TypeError, OverflowError, FloatingPointError, IndexError) as exc:
        raise SafeBundleSchemaError(f"Invalid k-TSP numeric state: {exc}") from exc


def export_state(model, *, n_selected, schema_names):
    from tabnetics.classification.ktsp import KTSPClassifier
    from .bundle import UnsupportedSafeBundleStateError, _encode_labels, _plain_json
    if type(model) is not KTSPClassifier:
        raise UnsupportedSafeBundleStateError("k-TSP bundles require the exact fitted KTSPClassifier.")
    try:
        record = dict(kind=KIND, n_features_in=model.n_features_in_, requested_n_pairs=model.requested_n_pairs_,
            n_pairs=model.n_pairs_, feature_ids=list(model.feature_ids_),
            feature_id_kind="named" if all(isinstance(v, str) for v in model.feature_ids_) else "positional",
            pair_feature_ids=[list(row) for row in model.pair_feature_ids_], input_schema_names=list(schema_names),
            class_order=_encode_labels(model.classes_), conventions=model.fit_metadata_)
        for name, attr in {**_ARRAYS, "class_counts": "class_counts_"}.items():
            value = getattr(model, attr)
            raw = np.asarray(value)
            _numeric(value, raw.shape, name)
            record[name] = raw.tolist()
        record = _plain_json(record)
        validate_state(record, n_selected=n_selected, schema_names=schema_names, classes_encoded=record["class_order"])
        return record
    except (ValueError, TypeError, AttributeError, OverflowError, FloatingPointError, IndexError) as exc:
        raise UnsupportedSafeBundleStateError(f"Invalid fitted k-TSP bundle state: {exc}") from exc


class SafeKTSPInferenceModel:
    """Numeric score-only replay; no estimator reconstruction or probability API."""

    def __init__(self, *, source_schema, model_input_schema, selected_schema, imputer_statistics,
                 scaler_mean, scaler_scale, selected_positions, state, bundle_sha256):
        self.source_schema, self.model_input_schema, self.selected_schema = source_schema, model_input_schema, selected_schema
        self.imputer_statistics_, self.scaler_mean_, self.scaler_scale_ = imputer_statistics, scaler_mean, scaler_scale
        self.selected_model_input_indices_ = selected_positions
        self.named_input_required_ = False
        self.bundle_sha256_ = bundle_sha256
        self.ktsp_state_ = state
        arrays, self.classes_ = validate_state(state, n_selected=len(selected_positions),
            schema_names=selected_schema.feature_names, classes_encoded=state["class_order"])
        for name, value in arrays.items():
            setattr(self, "ktsp_" + name + "_", value)
        self.classes_.setflags(write=False)

    @property
    def n_features_in_(self):
        return self.source_schema.n_features

    def _checked_matrix(self, X, *, alignment):
        from .bundle import SafeDFFSInferenceModel, SafeBundleSchemaError
        if np.ma.isMaskedArray(X) or np.iscomplexobj(X):
            raise SafeBundleSchemaError("k-TSP safe input must be real and unmasked.")
        return SafeDFFSInferenceModel._checked_matrix(self, X, alignment=alignment)

    def transform(self, X, *, alignment="strict"):
        from .bundle import SafeDFFSInferenceModel, SafeBundleSchemaError
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = SafeDFFSInferenceModel.transform(self, X, alignment=alignment)
        if not np.all(np.isfinite(result)):
            raise SafeBundleSchemaError("k-TSP upstream preprocessing produced nonfinite values.")
        return result

    def decision_function(self, X, *, alignment="strict"):
        values = self.transform(X, alignment=alignment)
        pairs = self.ktsp_pairs_
        less = values[:, pairs[:, 0]] < values[:, pairs[:, 1]]
        votes = np.where(less, self.ktsp_less_class_indices_, 1-self.ktsp_less_class_indices_)
        return (2*votes-1).sum(axis=1)

    def predict(self, X, *, alignment="strict"):
        return self.classes_[(self.decision_function(X, alignment=alignment) > 0).astype(int)]

    def get_feature_names_out(self):
        return np.asarray(self.selected_schema.feature_names, dtype=object)
