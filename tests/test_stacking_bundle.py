"""Actual complete-stack codec parity and resealed adversarial contracts."""

import copy
import json
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from tabnetics.pipeline.bundle import (
    SafeBundleIntegrityError,
    SafeBundleSchemaError,
    UnsupportedSafeBundleStateError,
    _add_integrity,
    _sha256_json,
)
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig
from tabnetics.pipeline.stacking import DFFSStackingClassifier, StackingConfig
from tabnetics.pipeline.stacking_bundle import (
    SAFE_STACKING_BUNDLE_ARTIFACT,
    SafeStackingInferenceModel,
    _evidence,
    export_stacking_bundle,
    load_safe_stacking_bundle,
)


def _config(grouped, width):
    return DFFSConfig(
        random_seed=91,
        fs_fraction=1.0,
        n_final_features=width,
        enabled_methods=("anova_f",),
        selection_strategy="legacy_voting",
        use_rank_prefilter=False,
        apply_cdf_transform=False,
        folding_method="none",
        stage2_ratio_augmentation_enabled=False,
        model_candidates=("lr",),
        include_elastic_net_model=False,
        include_rf_model=False,
        include_knn_model=False,
        include_svm_linear_model=False,
        include_dlda_model=False,
        include_nb_model=False,
        fs_correlation_mode="grouped" if grouped else "legacy",
    )


@pytest.fixture(scope="module", params=[False, True], ids=["legacy", "grouped"])
def fitted(request):
    rng = np.random.default_rng(91)
    y = np.tile([0, 1], 30)
    X = rng.normal(size=(60, 7))
    X[:, 0] += 2 * y
    X[:, 1] = X[:, 0] + rng.normal(scale=0.05, size=len(y))
    X[2, 5] = np.nan
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(7)])
    stack = DFFSStackingClassifier(
        (
            ("baseline", DFFSClassifier(config=_config(request.param, 2))),
            ("wider", DFFSClassifier(config=_config(request.param, 4))),
        ),
        config=StackingConfig(n_splits=2),
        random_state=91,
    ).fit(X, y)
    return stack, X, stack.to_safe_bundle()


def _reseal(bundle, *, evidence=False):
    bundle = copy.deepcopy(bundle)
    bundle.pop("integrity", None)
    if evidence:
        bundle["evidence"] = _evidence(bundle)
    return _add_integrity(bundle)


def _child_reseal(child):
    child.pop("integrity", None)
    for name, value in {
        "config": child["config"],
        "model": child["model"],
        "package": child["package"],
        "source_schema": child["schemas"]["source"],
        "model_input_schema": child["schemas"]["model_input"],
        "selected_schema": child["schemas"]["selected"],
    }.items():
        child["hashes"][name + "_sha256"] = _sha256_json(value)
    return _add_integrity(child)


@pytest.mark.parametrize("encoding", ["dict", "str", "bytes", "bytearray"])
def test_actual_complete_stack_roundtrip(fitted, encoding):
    stack, X, bundle = fitted
    payload = bundle if encoding == "dict" else json.dumps(bundle)
    if encoding == "bytes":
        payload = payload.encode()
    elif encoding == "bytearray":
        payload = bytearray(payload.encode())
    safe = load_safe_stacking_bundle(payload)
    assert bundle["artifact_type"] == SAFE_STACKING_BUNDLE_ARTIFACT
    assert bundle["schema_version"] == "1"
    assert safe.n_features_in_ == stack.n_features_in_
    assert safe.source_schema.to_record() == bundle["source_schema"]
    np.testing.assert_allclose(
        safe.predict_proba(X), stack.predict_proba(X), atol=1e-12
    )
    np.testing.assert_array_equal(safe.predict(X), stack.predict(X))
    assert safe.weights_ == stack.weights_
    assert safe.to_safe_bundle() == bundle
    assert safe.evidence_["training_evidence_included"] is False
    assert safe.evidence_["fit_evidence_sha256"] == _sha256_json(stack.evidence_)


def test_immutable_state_and_defensive_properties(fitted):
    stack, X, bundle = fitted
    payload = copy.deepcopy(bundle)
    safe = load_safe_stacking_bundle(payload)
    before = safe.predict_proba(X)
    payload["members"][0]["bundle"]["model"]["classifier"]["coef"][0][0] = 1000
    safe.classes_[0] = 99
    safe.evidence_["weights"][0] = -10
    safe.to_safe_bundle()["weights"][0] = -1
    with pytest.raises((FrozenInstanceError, AttributeError)):
        safe._payload_json = "{}"
    np.testing.assert_array_equal(safe.predict_proba(X), before)
    np.testing.assert_array_equal(safe.predict(X), stack.predict(X))
    assert not hasattr(safe, "estimators_")


@pytest.mark.parametrize(
    "mutation", ["reorder", "missing", "extra", "rename", "duplicate", "dtype"]
)
def test_original_source_contract_and_explicit_reorder(fitted, mutation):
    stack, X, bundle = fitted
    bad = X.copy()
    if mutation == "reorder":
        bad = bad.iloc[:, ::-1]
    elif mutation == "missing":
        bad = bad.iloc[:, :-1]
    elif mutation == "extra":
        bad["extra"] = 1.0
    elif mutation == "rename":
        bad = bad.rename(columns={"f0": "other"})
    elif mutation == "duplicate":
        bad.columns = ["f1", *bad.columns[1:]]
    else:
        bad["f0"] = bad["f0"].astype(str)
    safe = load_safe_stacking_bundle(bundle)
    with pytest.raises(ValueError):
        safe.predict(bad)
    if mutation == "reorder":
        np.testing.assert_allclose(
            safe.predict_proba(bad, alignment="reorder"),
            stack.predict_proba(X),
            atol=1e-12,
        )
    else:
        with pytest.raises(ValueError):
            safe.predict(bad, alignment="reorder")


def test_grouped_requires_original_named_frame(fitted):
    _, X, bundle = fitted
    if bundle["members"][0]["bundle"]["schema_version"] != "4":
        pytest.skip("Grouped named-input contract only")
    safe = load_safe_stacking_bundle(bundle)
    with pytest.raises(ValueError):
        safe.predict(X.to_numpy())
    bad = X.copy()
    bad.columns = range(X.shape[1])
    with pytest.raises(ValueError):
        safe.predict(bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 1),
        ("n_features_in", True),
        ("n_features_in", 7.0),
        ("n_features_in", 1_000_001),
        ("serving_policy", "fold_model_average"),
        ("trust_mode", "pickle"),
        ("artifact_type", "tabnetics_dffs_safe_inference_bundle"),
        ("fit_evidence_sha256", "wrong"),
        ("unknown", 1),
    ],
)
def test_resealed_outer_contract_rejected(fitted, field, value):
    bad = copy.deepcopy(fitted[2])
    bad[field] = value
    with pytest.raises(SafeBundleSchemaError):
        load_safe_stacking_bundle(_reseal(bad))


@pytest.mark.parametrize(
    "weights", [[True, False], [-0.1, 1.1], [0.2, 0.2], [], ["0.5", 0.5]]
)
def test_resealed_simplex_rejected_even_with_matching_evidence(fitted, weights):
    bad = copy.deepcopy(fitted[2])
    bad["weights"] = weights
    with pytest.raises(SafeBundleSchemaError):
        load_safe_stacking_bundle(_reseal(bad, evidence=True))


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate_id",
        "blank_id",
        "bool_map",
        "float_map",
        "wrong_map",
        "extra_map",
        "alignment",
        "extra_key",
        "class_type",
        "class_duplicate",
        "source",
        "evidence",
        "nested_wrapper",
        "runtime_only",
        "pickle",
    ],
)
def test_resealed_semantic_corruption_rejected(fitted, mutation):
    bad = copy.deepcopy(fitted[2])
    member = bad["members"][1]
    if mutation == "duplicate_id":
        member["member_id"] = bad["members"][0]["member_id"]
    elif mutation == "blank_id":
        member["member_id"] = " "
    elif mutation == "bool_map":
        member["class_indices"][0] = False
    elif mutation == "float_map":
        member["class_indices"][0] = 0.0
    elif mutation == "wrong_map":
        member["class_indices"].reverse()
    elif mutation == "extra_map":
        member["class_indices"].append(2)
    elif mutation == "alignment":
        member["alignment"] = "ignore"
    elif mutation == "extra_key":
        member["callable"] = "exec"
    elif mutation == "class_type":
        bad["class_order"][0] = {"type": "bool", "value": False}
    elif mutation == "class_duplicate":
        bad["class_order"][1] = bad["class_order"][0]
    elif mutation == "source":
        bad["source_schema"]["features"][0]["dtype"] = "int64"
    elif mutation == "evidence":
        bad["evidence"]["promotion_eligible"] = True
    elif mutation == "nested_wrapper":
        member["bundle"] = copy.deepcopy(fitted[2])
    elif mutation == "runtime_only":
        member["bundle"]["source_kind"] = (
            "runtime_model_only_generated_positional_schema"
        )
    else:
        member["bundle"]["pickle_payload"] = "base64"
    with pytest.raises(ValueError):
        load_safe_stacking_bundle(_reseal(bad))


def test_independent_child_integrity_and_resealed_semantics(fitted):
    bad = copy.deepcopy(fitted[2])
    child = bad["members"][0]["bundle"]
    child["model"]["scaler"]["scale"][0] = -1.0
    with pytest.raises(SafeBundleIntegrityError):
        load_safe_stacking_bundle(_reseal(bad))
    bad["members"][0]["bundle"] = _child_reseal(child)
    with pytest.raises(SafeBundleSchemaError):
        load_safe_stacking_bundle(_reseal(bad, evidence=True))


def test_class_order_mapping_is_applied_not_assumed(fitted):
    stack, X, bundle = fitted
    reordered = copy.deepcopy(bundle)
    reordered["class_order"].reverse()
    for member in reordered["members"]:
        member["class_indices"].reverse()
    safe = load_safe_stacking_bundle(_reseal(reordered, evidence=True))
    np.testing.assert_allclose(
        safe.predict_proba(X), stack.predict_proba(X)[:, ::-1], atol=1e-12
    )
    np.testing.assert_array_equal(safe.predict(X), stack.predict(X))


@pytest.mark.parametrize("mutation", ["weights", "members", "classes"])
def test_export_revalidates_current_stack_without_X(fitted, mutation):
    stack = copy.copy(fitted[0])
    if mutation == "weights":
        stack.weights_ = (-1.0, 2.0)
    elif mutation == "members":
        stack.estimators_ = stack.estimators_[::-1]
    else:
        stack.classes_ = stack.classes_[::-1]
    with pytest.raises(ValueError):
        export_stacking_bundle(stack)


def test_no_generic_or_unfitted_export():
    with pytest.raises(UnsupportedSafeBundleStateError):
        export_stacking_bundle(object())
    with pytest.raises(ValueError):
        export_stacking_bundle(DFFSStackingClassifier(()))


def test_parser_cycle_depth_duplicate_keys_and_nonfinite_rejected(fitted):
    cyclic = {}
    cyclic["self"] = cyclic
    deep = []
    for _ in range(66):
        deep = [deep]
    for payload in (
        cyclic,
        deep,
        '{"x":1,"x":2}',
        {"x": float("nan")},
        {"x": (1, 2)},
        {1: "x"},
    ):
        with pytest.raises(SafeBundleSchemaError):
            load_safe_stacking_bundle(payload)
    bad = copy.deepcopy(fitted[2])
    bad["members"] *= 9
    with pytest.raises(SafeBundleSchemaError):
        load_safe_stacking_bundle(_reseal(bad))
    with pytest.raises(SafeBundleSchemaError):
        SafeStackingInferenceModel("{}")


def test_no_unsupported_inference_policy(fitted):
    safe = load_safe_stacking_bundle(fitted[2])
    with pytest.raises(SafeBundleSchemaError):
        safe.predict(fitted[1], alignment="ignore")
    with pytest.raises(SafeBundleSchemaError):
        safe.predict(fitted[1], batch_labels=np.zeros(len(fitted[1])))


def test_existing_v2_children_remain_supported(fitted):
    stack, X, bundle = fitted
    if bundle["members"][0]["bundle"]["schema_version"] != "3":
        pytest.skip("v2 applies only to the legacy numeric route")
    old = copy.deepcopy(bundle)
    for member in old["members"]:
        child = member["bundle"]
        child["schema_version"] = "2"
        child["route"]["id"] = "dffs_numeric_median_standard_lr_positional_v2"
        child["package"]["codec"] = "dffs_numeric_median_standard_lr_positional_v2"
        child["config"].pop("training_balance")
        child["config"].pop("training_balance_provenance")
        member["bundle"] = _child_reseal(child)
    safe = load_safe_stacking_bundle(_reseal(old, evidence=True))
    np.testing.assert_allclose(
        safe.predict_proba(X), stack.predict_proba(X), atol=1e-12
    )
    assert safe.classes_.dtype == stack.classes_.dtype
    assert safe.predict(X).dtype == stack.predict(X).dtype


def test_exact_argmax_ties_use_outer_class_order(fitted):
    bundle = copy.deepcopy(fitted[2])
    for member in bundle["members"]:
        child = member["bundle"]
        classifier = child["model"]["classifier"]
        classifier["coef"] = np.zeros_like(classifier["coef"]).tolist()
        classifier["intercept"] = np.zeros_like(classifier["intercept"]).tolist()
        member["bundle"] = _child_reseal(child)
    safe = load_safe_stacking_bundle(_reseal(bundle, evidence=True))
    np.testing.assert_allclose(safe.predict_proba(fitted[1]), 0.5)
    assert np.all(safe.predict(fitted[1]) == safe.classes_[0])


def test_arbitrary_nested_artifact_in_child_config_rejected(fitted):
    bundle = copy.deepcopy(fitted[2])
    child = bundle["members"][0]["bundle"]
    child["config"]["unexpected_payload"] = copy.deepcopy(fitted[2])
    bundle["members"][0]["bundle"] = _child_reseal(child)
    with pytest.raises(SafeBundleSchemaError, match="Nested"):
        load_safe_stacking_bundle(_reseal(bundle, evidence=True))


def test_valid_in_memory_cdf_route_rejects_safe_export(fitted):
    _, X, _ = fitted
    config = _config(False, 3)
    config.apply_cdf_transform = True
    stack = DFFSStackingClassifier(
        (("baseline", DFFSClassifier(config=config)),),
        config=StackingConfig(n_splits=2, min_oof_rows=100),
        random_state=91,
    ).fit(X, np.tile([0, 1], len(X) // 2))
    assert np.isfinite(stack.predict_proba(X)).all()
    with pytest.raises(UnsupportedSafeBundleStateError):
        stack.to_safe_bundle()


@pytest.mark.parametrize("label_kind", ["string", "float"])
def test_actual_multiclass_typed_labels_and_stored_reorder_policy(label_kind):
    rng = np.random.default_rng(311)
    indices = np.tile([0, 1, 2], 20)
    labels = np.asarray(
        ["zebra", "ant", "moth"] if label_kind == "string" else [2.0, -1.0, 0.0]
    )
    X = pd.DataFrame(rng.normal(size=(60, 7)), columns=[f"f{i}" for i in range(7)])
    X["f0"] += indices * 2
    stack = DFFSStackingClassifier(
        (
            (
                "baseline",
                DFFSClassifier(config=_config(False, 2), feature_alignment="reorder"),
            ),
            (
                "wider",
                DFFSClassifier(config=_config(False, 4), feature_alignment="reorder"),
            ),
        ),
        config=StackingConfig(n_splits=2),
        random_state=311,
    ).fit(X, labels[indices])
    safe = load_safe_stacking_bundle(stack.to_safe_bundle())
    np.testing.assert_allclose(
        safe.predict_proba(X.iloc[:, ::-1]), stack.predict_proba(X), atol=1e-12
    )
    np.testing.assert_array_equal(safe.classes_, stack.classes_)
    np.testing.assert_array_equal(safe.predict(X), stack.predict(X))
    assert safe.predict(X).dtype == stack.predict(X).dtype


@pytest.mark.parametrize("limit", ["_MAX_BYTES", "_MAX_NODES"])
def test_parser_enforces_size_limits_before_child_decoding(fitted, monkeypatch, limit):
    import tabnetics.pipeline.stacking_bundle as codec

    monkeypatch.setattr(codec, limit, 20)
    with pytest.raises(SafeBundleSchemaError, match="limit"):
        load_safe_stacking_bundle(fitted[2])
