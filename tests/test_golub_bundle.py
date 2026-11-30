"""Positional v5 Golub bundle roundtrip and resealed-state rejection witnesses."""
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabnetics.classification.golub import GolubWeightedVoteClassifier
from tabnetics.datasets.schema import DatasetSchema
from tabnetics.pipeline.balancing import TrainingBalanceConfig
from tabnetics.pipeline.bundle import create_safe_dffs_bundle, load_safe_dffs_bundle, SafeBundleSchemaError, UnsupportedSafeBundleStateError
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig, DFFSReproducibleModel, FittedPipelineComponents, _FixedIndexFeatureSelector
from tabnetics.pipeline.resampling import FitResamplingContext


def fixture(*, named=False, labels="int", constant=False, cls=GolubWeightedVoteClassifier):
    raw = np.random.default_rng(253).normal(size=(48, 6))
    y = np.tile([0, 1], 24)
    raw[:, 2] += 2*y
    raw[3, 0] = np.nan
    if constant: raw[:] = constant
    if labels == "str": y = np.where(y, "positive", "negative")
    elif labels == "bool": y = y.astype(bool)
    elif labels == "float": y = y.astype(float)+3
    frame = pd.DataFrame(raw, columns=[f"f{i}" for i in range(6)])
    schema = DatasetSchema.from_dataframe(frame)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    values = scaler.fit_transform(imputer.fit_transform(raw))
    prefilter, variance, selector = [5, 4, 3, 2, 1, 0], [0, 2, 3, 5], [2, 0, 3, 1]
    selected = np.array([2, 5, 0, 3])
    ids = tuple(frame.columns[selected]) if named else None
    model = cls(n_features=3, feature_ids=ids, rejection_threshold=0. if constant else .3).fit(values[:, selected], y)
    runtime = DFFSReproducibleModel(n_input_features=6, imputer=imputer,
        batch_model={"mode": "none", "n_features": 6, "label_to_code": {}},
        face_meta={"face_projection_applied": False}, face_pca=None, face_lda=None,
        ratio_meta={"ratio_features_applied": False, "ratio_pairs": []}, scaler_base=scaler,
        distribution_plan={"apply_cdf_transform": False, "feature_plans": [], "dist_feature_indices": [], "df_stage_position": "after_fs"},
        prefilter_indices=tuple(prefilter), folding_meta={"folding_applied": False}, folding_transformer=None,
        folding_standardize_mean=None, folding_standardize_scale=None,
        selector=_FixedIndexFeatureSelector(np.array(selector)),
        stage2_ratio_meta={"stage2_ratio_features_applied": False, "stage2_ratio_pairs": []},
        classifier_model=model, variance_keep_indices=tuple(variance), metadata={"model_name": "golub_weighted_vote"})
    components = FittedPipelineComponents(runtime_model=runtime, classes=model.classes_,
        fit_resampling_context=FitResamplingContext.iid(len(y)),
        config_snapshot={"random_seed": 253, "diakrino_prefilter_enabled": False,
            "training_balance": TrainingBalanceConfig().to_dict(), "training_balance_provenance": {}},
        model_name="golub_weighted_vote", source_schema=schema, model_input_schema=schema,
        selected_feature_schema=schema.select(selected.tolist(), operation="feature_selection_output").to_record(),
        selected_model_input_indices=tuple(selected.tolist()))
    return components, frame, values[:, selected], y


def reseal(bundle):
    result = copy.deepcopy(bundle)
    result.pop("integrity", None)
    def sha(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    for key, value in dict(config_sha256=result["config"], model_sha256=result["model"], package_sha256=result["package"],
        source_schema_sha256=result["schemas"]["source"], model_input_schema_sha256=result["schemas"]["model_input"],
        selected_schema_sha256=result["schemas"]["selected"]).items():
        result["hashes"][key] = sha(value)
    result["integrity"] = dict(algorithm="sha256", scope="bundle_without_integrity", sha256=sha(result))
    return result


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("labels", ["int", "float", "bool", "str"])
def test_complete_json_roundtrip_typed_classes_lineage_and_scores(named, labels):
    components, frame, transformed, _ = fixture(named=named, labels=labels)
    model = components.runtime_model.classifier_model
    bundle = create_safe_dffs_bundle(components)
    assert bundle["schema_version"] == "5"
    assert bundle["route"]["id"] == "dffs_numeric_median_standard_golub_positional_v5"
    safe = load_safe_dffs_bundle(json.dumps(bundle))
    assert not hasattr(safe, "predict_proba") and not hasattr(safe, "coef_")
    np.testing.assert_allclose(safe.transform(frame), transformed, atol=1e-12)
    np.testing.assert_allclose(safe.decision_function(frame), model.decision_function(transformed), atol=1e-12)
    np.testing.assert_allclose(safe.prediction_strength(frame), model.prediction_strength(transformed), atol=1e-12)
    np.testing.assert_array_equal(safe.predict(frame), model.predict(transformed))
    np.testing.assert_array_equal(safe.rejection_mask(frame), model.rejection_mask(transformed))
    record = bundle["model"]["classifier"]
    assert record["requested_n_features"] == 3 and record["effective_n_features"] == 2
    assert record["input_schema_names"] == ["f2", "f5", "f0", "f3"]
    assert record["feature_ids"] == (["f2", "f5", "f0", "f3"] if named else [0, 1, 2, 3])
    assert safe.get_feature_names_out().tolist() == ["f2", "f5", "f0", "f3"]
    with pytest.raises(SafeBundleSchemaError): safe.predict(frame.iloc[:, ::-1])
    np.testing.assert_array_equal(safe.predict(frame.iloc[:, ::-1], alignment="reorder"), safe.predict(frame))
    for name in ("mean", "scale", "class_means", "class_std", "weights", "midpoints", "selected_weights", "selected_midpoints"):
        np.testing.assert_array_equal(getattr(safe, "golub_"+name+"_"), getattr(model, name+"_"))
        assert not getattr(safe, "golub_"+name+"_").flags.writeable


def config(**kwargs):
    values = dict(random_seed=253, fs_fraction=1., n_final_features=4, enabled_methods=("anova_f",),
        selection_strategy="legacy_voting", use_rank_prefilter=False, apply_cdf_transform=False,
        folding_method="none", stage2_ratio_augmentation_enabled=False, model_candidates=("golub_weighted_vote",),
        include_elastic_net_model=False, include_rf_model=False, include_knn_model=False,
        include_svm_linear_model=False, include_dlda_model=False, include_nb_model=False)
    values.update(kwargs)
    return DFFSConfig(**values)


def test_actual_production_estimator_json_roundtrip():
    _, frame, _, y = fixture()
    estimator = DFFSClassifier(config=config()).fit(frame, y)
    safe = load_safe_dffs_bundle(json.dumps(estimator.to_safe_bundle()))
    model = estimator.components_.runtime_model.classifier_model
    assert type(model) is GolubWeightedVoteClassifier
    transformed = estimator.transform(frame)
    np.testing.assert_allclose(safe.transform(frame), transformed, atol=1e-12)
    np.testing.assert_array_equal(safe.predict(frame), estimator.predict(frame))
    np.testing.assert_allclose(safe.decision_function(frame), model.decision_function(transformed), atol=1e-12)
    np.testing.assert_allclose(safe.prediction_strength(frame), model.prediction_strength(transformed), atol=1e-12)
    np.testing.assert_array_equal(safe.rejection_mask(frame), model.rejection_mask(transformed))


@pytest.mark.parametrize("value", [1., .1])
def test_constants_zero_strength_class_zero_tie_and_inclusive_rejection(value):
    components, frame, _, _ = fixture(constant=value)
    safe = load_safe_dffs_bundle(create_safe_dffs_bundle(components))
    np.testing.assert_array_equal(safe.decision_function(frame), np.zeros(len(frame)))
    np.testing.assert_array_equal(safe.prediction_strength(frame), np.zeros(len(frame)))
    np.testing.assert_array_equal(safe.predict(frame), np.zeros(len(frame), dtype=int))
    assert safe.rejection_mask(frame).all()


def test_export_uses_fitted_requested_count_and_threshold_not_mutated_constructor():
    components, _, _, _ = fixture()
    model = components.runtime_model.classifier_model
    model.n_features, model.denominator_floor, model.rejection_threshold = 100, 1., .9
    record = create_safe_dffs_bundle(components)["model"]["classifier"]
    assert record["requested_n_features"] == 3 and record["rejection_threshold"] == .3
    assert record["conventions"]["denominator_floor"] == 1e-12


@pytest.mark.parametrize("mutation", ["extra", "kind", "width", "requested", "effective", "duplicate", "indexbool",
    "range", "ids", "selectedids", "schema_names", "classcounts", "classes", "classorder", "mixedclasses",
    "mean_shape", "scale", "classstd", "weights", "midpoints", "selected_weights", "selected_midpoints",
    "ranking", "threshold", "floor", "ddof", "tie", "summary", "boolvalue", "mixed_bool_vector",
    "mixed_bool_matrix", "stringvalue", "convention_extra"])
def test_resealed_classifier_tampering_is_rejected(mutation):
    components, _, _, _ = fixture(named=True)
    bundle = create_safe_dffs_bundle(components)
    state = bundle["model"]["classifier"]
    if mutation == "extra": state["executable"] = "not allowed"
    elif mutation == "kind": state["kind"] = "sklearn_logistic_regression_coefficients"
    elif mutation == "width": state["n_features_in"] += 1
    elif mutation == "requested": state["requested_n_features"] = 1
    elif mutation == "effective": state["effective_n_features"] = 3
    elif mutation == "duplicate": state["selected_indices"] = [0, 0]
    elif mutation == "indexbool": state["selected_indices"][0] = True
    elif mutation == "range": state["selected_indices"][0] = 999
    elif mutation == "ids": state["feature_ids"].reverse()
    elif mutation == "selectedids": state["selected_feature_ids"] = list(reversed(state["selected_feature_ids"]))
    elif mutation == "schema_names": state["input_schema_names"].reverse()
    elif mutation == "classcounts": state["class_counts"] = [1, 47]
    elif mutation == "classes": state["class_order"] = state["class_order"][:1]
    elif mutation == "classorder":
        bundle["class_order"].reverse(); state["class_order"] = copy.deepcopy(bundle["class_order"])
    elif mutation == "mixedclasses":
        bundle["class_order"][1] = {"type": "float", "value": 1.}; state["class_order"] = copy.deepcopy(bundle["class_order"])
    elif mutation == "mean_shape": state["mean"] = state["mean"][:-1]
    elif mutation == "scale": state["scale"][0] = 0.
    elif mutation == "classstd": state["class_std"][0][0] = -1.
    elif mutation == "weights": state["weights"][0] += .2
    elif mutation == "midpoints": state["midpoints"][0] += .2
    elif mutation == "selected_weights": state["selected_weights"][0] += .2
    elif mutation == "selected_midpoints": state["selected_midpoints"][0] += .2
    elif mutation == "ranking":
        indices = list(reversed(state["selected_indices"]))
        state["selected_indices"] = indices
        state["selected_feature_ids"] = [state["feature_ids"][i] for i in indices]
        state["selected_weights"] = [state["weights"][i] for i in indices]
        state["selected_midpoints"] = [state["midpoints"][i] for i in indices]
    elif mutation == "threshold": state["rejection_threshold"] = 1.1
    elif mutation == "floor": state["conventions"]["denominator_floor"] = -1.
    elif mutation == "ddof": state["conventions"]["ddof"] = 0
    elif mutation == "tie": state["conventions"]["forced_tie"] = "classes_[1]"
    elif mutation == "summary": state["conventions"]["positive_selected"] += 1
    elif mutation == "boolvalue": state["mean"] = [True]*4
    elif mutation == "mixed_bool_vector": state["mean"][0] = True
    elif mutation == "mixed_bool_matrix": state["class_std"][0][0] = False
    elif mutation == "stringvalue": state["mean"] = ["0"]*4
    else: state["conventions"]["unknown"] = "new convention"
    with pytest.raises(SafeBundleSchemaError): load_safe_dffs_bundle(reseal(bundle))


@pytest.mark.parametrize("mutation", ["v3", "v4", "route", "package", "grouped", "extra", "lrstate"])
def test_resealed_route_kind_and_version_confusion_rejected(mutation):
    components, _, _, _ = fixture()
    bundle = create_safe_dffs_bundle(components)
    if mutation == "v3": bundle["schema_version"] = "3"
    elif mutation == "v4": bundle["schema_version"] = "4"
    elif mutation == "route": bundle["route"]["id"] = "dffs_numeric_median_standard_lr_positional_v3"
    elif mutation == "package": bundle["package"]["codec"] = "dffs_numeric_median_standard_lr_positional_v3"
    elif mutation == "grouped": bundle["config"]["fs_correlation_mode"] = "grouped"
    elif mutation == "extra": bundle["route"]["predict_proba"] = "sigmoid"
    else:
        bundle["model"]["classifier"] = dict(kind="sklearn_logistic_regression_coefficients", solver="lbfgs",
            probability_mode="binary", n_features_in=4, class_order=bundle["class_order"], coef=[[0]*4], intercept=[0])
    with pytest.raises(SafeBundleSchemaError): load_safe_dffs_bundle(reseal(bundle))


def test_subclass_foreign_named_ids_and_grouped_export_rejected():
    class Subclass(GolubWeightedVoteClassifier): pass
    components, _, _, _ = fixture(cls=Subclass)
    with pytest.raises(UnsupportedSafeBundleStateError): create_safe_dffs_bundle(components)


    components, _, _, _ = fixture(named=True)
    model = components.runtime_model.classifier_model
    model.feature_ids_ = tuple("foreign"+str(i) for i in range(4))
    model.selected_feature_ids_ = tuple(model.feature_ids_[i] for i in model.selected_indices_)
    with pytest.raises(UnsupportedSafeBundleStateError): create_safe_dffs_bundle(components)
    _, frame, _, y = fixture()
    estimator = DFFSClassifier(config=config(fs_correlation_mode="grouped", fs_correlation_protected_feature_ids=tuple(frame.columns))).fit(frame, y)
    with pytest.raises(UnsupportedSafeBundleStateError): estimator.to_safe_bundle()


@pytest.mark.parametrize("value,shape", [([np.bool_(True), .1], (2,)), ([[.1, np.bool_(False)]], (1, 2))])
def test_raw_numpy_boolean_leaves_rejected_before_numeric_coercion(value, shape):
    from tabnetics.pipeline.golub_bundle import _real
    with pytest.raises(SafeBundleSchemaError): _real(value, shape, "mixed_boolean")


def test_no_pickle_or_estimator_construction_on_safe_load(monkeypatch):
    import pickle
    components, frame, transformed, _ = fixture()
    bundle = json.dumps(create_safe_dffs_bundle(components))
    expected = components.runtime_model.classifier_model.predict(transformed)
    def forbidden(*args, **kwargs): pytest.fail("safe replay invoked executable deserialization or classifier construction")
    monkeypatch.setattr(pickle, "loads", forbidden)
    monkeypatch.setattr(GolubWeightedVoteClassifier, "__init__", forbidden)
    safe = load_safe_dffs_bundle(bundle)
    np.testing.assert_array_equal(safe.predict(frame), expected)


def test_nonfinite_and_overflow_inference_fail_explicitly():
    components, frame, _, _ = fixture()
    safe = load_safe_dffs_bundle(create_safe_dffs_bundle(components))
    for bad in (np.full(frame.shape, np.inf), np.asarray(frame, dtype=complex), np.ma.array(frame)):
        with pytest.raises((SafeBundleSchemaError, ValueError)): safe.predict(bad)
    extreme = frame.copy()
    extreme[:] = 1e308
    bundle = create_safe_dffs_bundle(components)
    bundle["model"]["scaler"]["scale"] = [1e-308]*6
    tiny_scale = load_safe_dffs_bundle(reseal(bundle))
    with pytest.raises((SafeBundleSchemaError, FloatingPointError)): tiny_scale.decision_function(extreme)


@pytest.mark.parametrize("bad", ["nonfinite", "masked", "missing_snapshot", "selected_dtype", "metadata"])
def test_invalid_fitted_export_state_rejected(bad):
    components, _, _, _ = fixture()
    model = components.runtime_model.classifier_model
    if bad == "nonfinite": model.weights_[0] = np.inf
    elif bad == "masked": model.mean_ = np.ma.array(model.mean_)
    elif bad == "missing_snapshot": del model.requested_n_features_
    elif bad == "selected_dtype": model.selected_indices_ = model.selected_indices_.astype(float)
    else: model.fit_metadata_["ddof"] = True
    with pytest.raises(UnsupportedSafeBundleStateError): create_safe_dffs_bundle(components)
