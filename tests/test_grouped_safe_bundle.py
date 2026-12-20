"""Actual grouped estimator fits and strict non-executable v4 replay."""

import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from tabnetics.pipeline.bundle import (
    SafeBundleSchemaError,
    UnsupportedSafeBundleStateError,
    create_safe_dffs_bundle,
    load_safe_dffs_bundle,
)
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig


def _data(seed=43, *, missing=True):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1], 40)
    X = rng.normal(size=(80, 9))
    X[:, 0] = 1
    X[:, 1] += 3 * y
    X[:, 2] = X[:, 1] + rng.normal(scale=0.02, size=80)
    X[:, 3] = X[:, 1] + rng.normal(scale=0.03, size=80)
    if missing:
        X[3, 5] = np.nan
    return pd.DataFrame(
        X,
        columns=[
            "constant",
            "signal",
            "copy_a",
            "copy_b",
            "age",
            "mass",
            "height",
            "temp",
            "count",
        ],
    ), y


def _config(**overrides):
    args = {
        "random_seed": 43,
        "fs_fraction": 1.0,
        "n_final_features": 4,
        "enabled_methods": ("anova_f",),
        "selection_strategy": "legacy_voting",
        "fs_correlation_mode": "grouped",
        "use_rank_prefilter": False,
        "apply_cdf_transform": False,
        "folding_method": "none",
        "stage2_ratio_augmentation_enabled": False,
        "model_candidates": ("lr",),
        "include_elastic_net_model": False,
        "include_rf_model": False,
        "include_knn_model": False,
        "include_svm_linear_model": False,
        "include_dlda_model": False,
        "include_nb_model": False,
        "fs_max_selected_features_cap": 2,
        "fs_correlation_protected_feature_ids": ("constant", "signal"),
    }
    args.update(overrides)
    return DFFSConfig(**args)


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _reseal(bundle):
    bundle = copy.deepcopy(bundle)
    bundle.pop("integrity", None)
    bound = {
        "config_sha256": bundle["config"],
        "model_sha256": bundle["model"],
        "package_sha256": bundle["package"],
        "source_schema_sha256": bundle["schemas"]["source"],
        "model_input_schema_sha256": bundle["schemas"]["model_input"],
        "selected_schema_sha256": bundle["schemas"]["selected"],
    }
    bundle["hashes"].update({name: _hash(value) for name, value in bound.items()})
    bundle["integrity"] = {
        "algorithm": "sha256",
        "scope": "bundle_without_integrity",
        "sha256": _hash(bundle),
    }
    return bundle


@pytest.fixture(scope="module")
def fitted():
    X, y = _data()
    estimator = DFFSClassifier(config=_config()).fit(X, y)
    return estimator, X, estimator.to_safe_bundle()


@pytest.mark.parametrize("rank", [False, True])
@pytest.mark.parametrize("array_entry", [False, True])
def test_real_estimator_safe_roundtrip(rank, array_entry):
    X, y = _data()
    estimator = DFFSClassifier(
        config=_config(
            use_rank_prefilter=rank,
            prefilter_top_k=6,
            fs_correlation_protected_feature_ids=tuple(X.columns)
            if rank
            else ("constant", "signal"),
        )
    )
    estimator.fit(
        X.to_numpy() if array_entry else X,
        y,
        **({"feature_ids": tuple(X.columns)} if array_entry else {}),
    )
    bundle = estimator.to_safe_bundle()
    assert bundle["schema_version"] == "4"
    evidence = bundle["grouped_execution"]["evidence"]
    assert evidence["named_inference_required"] is True
    assert evidence["whole_pipeline_nested"] is False
    assert evidence["n_selected_features"] == 2
    if rank:
        assert len(bundle["model"]["selection"]["prefilter_indices"]) == 6
        assert evidence["protected_removed_by_rank"] == X.shape[1] - 6
    else:
        assert evidence["protected_removed_by_variance"] == 1
        assert len(bundle["model"]["selection"]["variance_keep_indices"]) == 8
    safe = load_safe_dffs_bundle(json.dumps(bundle))
    np.testing.assert_allclose(
        safe.transform(X), estimator.transform(X), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        safe.predict_proba(X), estimator.predict_proba(X), atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(safe.predict(X), estimator.predict(X))
    np.testing.assert_allclose(
        safe.predict_proba(X.iloc[:, ::-1], alignment="reorder"),
        estimator.predict_proba(X),
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    "malformation",
    ["array", "reorder", "missing", "extra", "duplicate", "substituted", "numeric_ids"],
)
def test_named_outer_input_is_required(fitted, malformation):
    estimator, X, bundle = fitted
    bad = X.copy()
    if malformation == "array":
        bad = bad.to_numpy()
    elif malformation == "reorder":
        bad = bad.iloc[:, ::-1]
    elif malformation == "missing":
        bad = bad.iloc[:, :-1]
    elif malformation == "extra":
        bad["extra"] = 0.0
    elif malformation == "duplicate":
        bad.columns = ["signal", *bad.columns[1:]]
    elif malformation == "substituted":
        bad = bad.rename(columns={"signal": "new_signal"})
    else:
        bad.columns = range(bad.shape[1])
    for model in (estimator, load_safe_dffs_bundle(bundle)):
        with pytest.raises(ValueError):
            model.predict(bad)


@pytest.mark.parametrize(
    "map_name",
    [
        "prefilter_indices",
        "variance_keep_indices",
        "selector_indices",
        "selected_model_input_indices",
    ],
)
@pytest.mark.parametrize("invalid", [True, 1.0, "1"])
def test_resealed_noninteger_maps_reject_before_coercion(fitted, map_name, invalid):
    bundle = copy.deepcopy(fitted[2])
    bundle["model"]["selection"][map_name][0] = invalid
    with pytest.raises(SafeBundleSchemaError, match="literal integer"):
        load_safe_dffs_bundle(_reseal(bundle))


@pytest.mark.parametrize(
    "field,value",
    [
        ("named_inference_required", False),
        ("whole_pipeline_nested", True),
        ("protected_removed_by_variance", True),
        ("protected_removed_by_rank", 1),
        ("selected_map_sha256", "0" * 64),
        ("fit_boundary", "whole_pipeline"),
        ("unexpected", "value"),
    ],
)
def test_resealed_false_evidence_rejected(fitted, field, value):
    bundle = copy.deepcopy(fitted[2])
    bundle["grouped_execution"]["evidence"][field] = value
    with pytest.raises(SafeBundleSchemaError, match="evidence"):
        load_safe_dffs_bundle(_reseal(bundle))


@pytest.mark.parametrize(
    "field,value",
    [
        ("correlation_mode", "legacy"),
        ("correlation_threshold", True),
        ("correlation_block_size", 256.0),
        ("correlation_min_class_count", False),
        ("correlation_protected_feature_ids", ["unknown"]),
        ("requested_protected_feature_ids", ["unknown"]),
        ("unexpected", 1),
    ],
)
def test_resealed_malformed_policy_rejected(fitted, field, value):
    bundle = copy.deepcopy(fitted[2])
    bundle["grouped_execution"]["policy"][field] = value
    with pytest.raises(SafeBundleSchemaError):
        load_safe_dffs_bundle(_reseal(bundle))


@pytest.mark.parametrize(
    "mutation",
    ["version", "origin", "route", "missing_envelope", "requested_config", "schema"],
)
def test_resealed_cross_contract_mismatch_rejected(fitted, mutation):
    bundle = copy.deepcopy(fitted[2])
    if mutation == "version":
        bundle["schema_version"] = "3"
    elif mutation == "origin":
        bundle["source_kind"] = "runtime_model_only_generated_positional_schema"
    elif mutation == "route":
        bundle["route"]["input_kind"] = "numeric_only"
    elif mutation == "missing_envelope":
        bundle.pop("grouped_execution")
    elif mutation == "requested_config":
        bundle["config"]["fs_correlation_block_size"] = 17
    else:
        bundle["grouped_execution"]["evidence"]["input_schema_sha256"] = "0" * 64
    with pytest.raises(SafeBundleSchemaError):
        load_safe_dffs_bundle(_reseal(bundle))


@pytest.mark.parametrize("schema", ["source", "model_input", "selected"])
@pytest.mark.parametrize("invalid", [0, "", " signal "])
def test_schema_ids_are_checked_before_legacy_normalization(fitted, schema, invalid):
    bundle = copy.deepcopy(fitted[2])
    bundle["schemas"][schema]["features"][0]["name"] = invalid
    bundle["schemas"][schema].pop("fingerprint", None)
    with pytest.raises(SafeBundleSchemaError, match="exact nonempty string"):
        load_safe_dffs_bundle(_reseal(bundle))


@pytest.mark.parametrize("invalid", [-1, 10**100])
def test_grouped_out_of_bounds_maps_fail_before_numpy_conversion(fitted, invalid):
    bundle = copy.deepcopy(fitted[2])
    bundle["model"]["selection"]["prefilter_indices"][0] = invalid
    with pytest.raises(SafeBundleSchemaError, match="bounds"):
        load_safe_dffs_bundle(_reseal(bundle))


def test_runtime_only_export_cannot_invent_grouped_names(fitted):
    with pytest.raises(UnsupportedSafeBundleStateError, match="supplied-schema"):
        create_safe_dffs_bundle(fitted[0].components_.runtime_model)


def test_all_missing_training_column_preserves_width_and_replay():
    X, y = _data()
    X["constant"] = np.nan
    estimator = DFFSClassifier(config=_config()).fit(X, y)
    bundle = estimator.to_safe_bundle()
    assert bundle["model"]["imputer"]["keep_empty_features"] is True
    assert bundle["model"]["imputer"]["statistics"][0] == 0.0
    assert bundle["grouped_execution"]["evidence"]["protected_removed_by_variance"] == 1
    safe = load_safe_dffs_bundle(bundle)
    for probe in (X, X.assign(constant=19.0)):
        np.testing.assert_allclose(safe.transform(probe), estimator.transform(probe))
        np.testing.assert_allclose(
            safe.predict_proba(probe), estimator.predict_proba(probe)
        )


@pytest.mark.parametrize("labels", ["multiclass", "renamed"])
def test_safe_class_order_and_probability_parity(labels):
    X, y = _data()
    if labels == "multiclass":
        y = np.arange(len(y)) % 3
    else:
        y = np.where(y == 0, "case", "control")
    estimator = DFFSClassifier(config=_config()).fit(X, y)
    safe = load_safe_dffs_bundle(estimator.to_safe_bundle())
    np.testing.assert_array_equal(safe.classes_, estimator.classes_)
    np.testing.assert_allclose(safe.predict_proba(X), estimator.predict_proba(X))
    np.testing.assert_array_equal(safe.predict(X), estimator.predict(X))


@pytest.mark.parametrize("rank", [False, True])
def test_grouped_estimator_and_safe_replay_under_feature_permutation(rank):
    X, y = _data(seed=17, missing=False)
    config = _config(
        random_seed=17,
        use_rank_prefilter=rank,
        prefilter_top_k=6,
        fs_correlation_protected_feature_ids=(),
    )
    reference = DFFSClassifier(config=config).fit(X, y)
    reference_ids = reference.components_.grouped_identity.selected_feature_ids
    reference_proba = reference.predict_proba(X)
    for order in ([8, 7, 6, 5, 4, 3, 2, 1, 0], [3, 0, 8, 1, 5, 2, 7, 4, 6]):
        permuted = X.iloc[:, order]
        estimator = DFFSClassifier(config=config).fit(permuted, y)
        assert (
            estimator.components_.grouped_identity.selected_feature_ids == reference_ids
        )
        np.testing.assert_allclose(
            estimator.predict_proba(permuted), reference_proba, atol=1e-12, rtol=0
        )
        safe = load_safe_dffs_bundle(estimator.to_safe_bundle())
        np.testing.assert_allclose(
            safe.predict_proba(X, alignment="reorder"),
            reference_proba,
            atol=1e-12,
            rtol=0,
        )


@pytest.mark.parametrize("invalid", [1, "true", None])
def test_v4_imputer_flag_requires_literal_boolean(fitted, invalid):
    bundle = copy.deepcopy(fitted[2])
    bundle["model"]["imputer"]["keep_empty_features"] = invalid
    with pytest.raises(SafeBundleSchemaError):
        load_safe_dffs_bundle(_reseal(bundle))


@pytest.mark.parametrize("failure", ["unnamed", "masked_target", "wrong_config"])
def test_failed_grouped_estimator_refit_clears_old_result(failure):
    X, y = _data()
    estimator = DFFSClassifier(config=_config()).fit(X, y)
    if failure == "wrong_config":
        estimator.config = "invalid"
    bad_X = X.to_numpy() if failure == "unnamed" else X
    bad_y = np.ma.array(y, mask=False) if failure == "masked_target" else y
    with pytest.raises((ValueError, TypeError)):
        estimator.fit(bad_X, bad_y)
    with pytest.raises(NotFittedError):
        estimator.predict(X)
    assert not hasattr(estimator, "config_snapshot_")


@pytest.mark.parametrize("prefilter", [False, True])
def test_grouped_pair_coverage_cap_preserves_named_replay(prefilter):
    X, y = _data()
    config = _config(
        fs_cap_ranking="pair_coverage",
        rank_prefilter_method="pair_coverage",
        use_rank_prefilter=prefilter,
        prefilter_top_k=6,
    )
    estimator = DFFSClassifier(config=config).fit(X, y)
    assert estimator.config_snapshot_["fs_cap_meta"]["ranking"] == "pair_coverage"
    assert len(estimator.components_.runtime_model.prefilter_indices) == (6 if prefilter else 9)
    portable = load_safe_dffs_bundle(estimator.to_safe_bundle())
    assert portable.transform(X).shape == (len(y), 2)
    np.testing.assert_array_equal(portable.predict(X), estimator.predict(X))
