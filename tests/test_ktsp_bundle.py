"""Positional v6 k-TSP bundle roundtrip and resealed-state rejection witnesses."""
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from tabnetics.classification.ktsp import KTSPClassifier
from tabnetics.datasets.schema import DatasetSchema
from tabnetics.pipeline.balancing import TrainingBalanceConfig
from tabnetics.pipeline.bundle import create_safe_dffs_bundle, load_safe_dffs_bundle, SafeBundleSchemaError, UnsupportedSafeBundleStateError
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig, DFFSReproducibleModel, FittedPipelineComponents, _FixedIndexFeatureSelector
from tabnetics.pipeline.resampling import FitResamplingContext


def fixture(*, named=False, labels="int", constant=False, cls=KTSPClassifier):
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
    model = cls(n_pairs=1, feature_ids=ids).fit(values[:, selected], y)
    runtime = DFFSReproducibleModel(n_input_features=6, imputer=imputer,
        batch_model={"mode": "none", "n_features": 6, "label_to_code": {}},
        face_meta={"face_projection_applied": False}, face_pca=None, face_lda=None,
        ratio_meta={"ratio_features_applied": False, "ratio_pairs": []}, scaler_base=scaler,
        distribution_plan={"apply_cdf_transform": False, "feature_plans": [], "dist_feature_indices": [], "df_stage_position": "after_fs"},
        prefilter_indices=tuple(prefilter), folding_meta={"folding_applied": False}, folding_transformer=None,
        folding_standardize_mean=None, folding_standardize_scale=None,
        selector=_FixedIndexFeatureSelector(np.array(selector)),
        stage2_ratio_meta={"stage2_ratio_features_applied": False, "stage2_ratio_pairs": []},
        classifier_model=model, variance_keep_indices=tuple(variance), metadata={"model_name": "ktsp_classifier"})
    components = FittedPipelineComponents(runtime_model=runtime, classes=model.classes_,
        fit_resampling_context=FitResamplingContext.iid(len(y)),
        config_snapshot={"random_seed": 253, "diakrino_prefilter_enabled": False,
            "training_balance": TrainingBalanceConfig().to_dict(), "training_balance_provenance": {}},
        model_name="ktsp_classifier", source_schema=schema, model_input_schema=schema,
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
def test_json_roundtrip_typed_labels_positional_and_named_lineage(named, labels):
    components, frame, transformed, _ = fixture(named=named, labels=labels)
    model = components.runtime_model.classifier_model
    bundle = create_safe_dffs_bundle(components)
    assert bundle["schema_version"] == "6"
    assert bundle["route"]["id"] == "dffs_numeric_median_standard_ktsp_positional_v6"
    safe = load_safe_dffs_bundle(json.dumps(bundle))
    assert not hasattr(safe, "predict_proba") and not hasattr(safe, "coef_")
    np.testing.assert_array_equal(safe.transform(frame), transformed)
    np.testing.assert_array_equal(safe.decision_function(frame), model.decision_function(transformed))
    np.testing.assert_array_equal(safe.predict(frame), model.predict(transformed))
    record = bundle["model"]["classifier"]
    assert record["requested_n_pairs"] == record["n_pairs"] == 1
    assert record["input_schema_names"] == ["f2", "f5", "f0", "f3"]
    assert record["feature_ids"] == (["f2", "f5", "f0", "f3"] if named else [0, 1, 2, 3])
    assert safe.get_feature_names_out().tolist() == ["f2", "f5", "f0", "f3"]
    with pytest.raises(SafeBundleSchemaError): safe.predict(frame.iloc[:, ::-1])
    np.testing.assert_array_equal(safe.predict(frame.iloc[:, ::-1], alignment="reorder"), safe.predict(frame))
    for name in ("pairs", "less_class_indices", "pair_scores", "secondary_scores", "pair_class_probabilities", "pair_ordering_counts", "class_rank_sums_twice"):
        np.testing.assert_array_equal(getattr(safe, "ktsp_"+name+"_"), getattr(model, name+"_"))
        assert not getattr(safe, "ktsp_"+name+"_").flags.writeable


def config(**kwargs):
    values = dict(random_seed=253, fs_fraction=1., n_final_features=6, enabled_methods=("anova_f",),
        selection_strategy="legacy_voting", use_rank_prefilter=False, apply_cdf_transform=False,
        folding_method="none", stage2_ratio_augmentation_enabled=False, model_candidates=("ktsp_classifier",),
        include_elastic_net_model=False, include_rf_model=False, include_knn_model=False,
        include_svm_linear_model=False, include_dlda_model=False, include_nb_model=False)
    values.update(kwargs)
    return DFFSConfig(**values)


def test_actual_dffs_default_three_pair_json_replay():
    _, frame, _, y = fixture()
    estimator = DFFSClassifier(config=config()).fit(frame, y)
    safe = load_safe_dffs_bundle(json.dumps(estimator.to_safe_bundle()))
    model = estimator.components_.runtime_model.classifier_model
    assert type(model) is KTSPClassifier and model.n_pairs_ == 3
    transformed = estimator.transform(frame)
    np.testing.assert_array_equal(safe.transform(frame), transformed)
    np.testing.assert_array_equal(safe.predict(frame), estimator.predict(frame))
    np.testing.assert_array_equal(safe.decision_function(frame), model.decision_function(transformed))
    duplicate = estimator.to_safe_bundle()
    state = duplicate["model"]["classifier"]
    state["pairs"][1] = state["pairs"][0].copy()
    state["pair_feature_ids"][1] = state["pair_feature_ids"][0].copy()
    with pytest.raises(SafeBundleSchemaError): load_safe_dffs_bundle(reseal(duplicate))


@pytest.mark.parametrize("reverse", [False, True])
def test_strict_equality_and_both_class_orientations_survive_json(reverse):
    components, frame, transformed, y = fixture()
    model = components.runtime_model.classifier_model
    # Refit on exact transformed values with labels chosen by a strict relation.
    labels = transformed[:, 0] < transformed[:, 1]
    if reverse: labels = ~labels
    model.fit(transformed, labels)
    np.testing.assert_array_equal(model.less_class_indices_, [0 if reverse else 1])
    components = FittedPipelineComponents(**{**vars(components), "classes": model.classes_})
    bundle = create_safe_dffs_bundle(components)
    safe = load_safe_dffs_bundle(json.dumps(bundle))
    np.testing.assert_array_equal(safe.predict(frame), model.predict(transformed))
    # Source equal to the scaler means yields all-zero transformed values exactly.
    equal = frame.iloc[[0]].copy()
    equal.iloc[0, :] = components.runtime_model.scaler_base.mean_
    assert np.all(safe.transform(equal) == 0)
    expected = model.classes_[1-model.less_class_indices_[0]]
    assert safe.predict(equal)[0] == expected
    assert bundle["model"]["classifier"]["pair_ordering_counts"] == model.pair_ordering_counts_.tolist()


@pytest.mark.parametrize("value", [1., .1])
def test_zero_information_and_equality_use_otherwise_class(value):
    components, frame, transformed, _ = fixture(constant=value)
    model = components.runtime_model.classifier_model
    safe = load_safe_dffs_bundle(create_safe_dffs_bundle(components))
    np.testing.assert_array_equal(model.less_class_indices_, [1])
    np.testing.assert_array_equal(safe.decision_function(frame), -np.ones(len(frame), dtype=int))
    np.testing.assert_array_equal(safe.predict(frame), model.predict(transformed))


def test_constructor_mutation_does_not_replace_fitted_k():
    components, _, _, _ = fixture()
    components.runtime_model.classifier_model.n_pairs = 99
    record = create_safe_dffs_bundle(components)["model"]["classifier"]
    assert record["requested_n_pairs"] == record["n_pairs"] == 1


@pytest.mark.parametrize("mutation", ["extra", "kind", "width", "even_k", "requested", "pairs_shape", "duplicate",
    "pair_bool", "pair_float", "range", "canonical", "ids", "pair_ids", "schema_names", "classes",
    "classorder", "mixedclasses", "classcounts", "classcounts_bool", "counts_shape", "counts_bool", "counts_float",
    "counts_negative", "counts_exceed", "orientation", "orientation_bool", "probability", "probability_bool",
    "primary", "primary_bool", "secondary", "ranks_shape", "ranks_bool", "ranks_float", "ranks_bound", "ranks_total",
    "convention", "convention_bool", "convention_extra"])
def test_resealed_invalid_classifier_state_rejected(mutation):
    components, _, _, _ = fixture(named=True)
    bundle = create_safe_dffs_bundle(components)
    state = bundle["model"]["classifier"]
    if mutation == "extra": state["execute"] = "forbidden"
    elif mutation == "kind": state["kind"] = "golub_weighted_vote_state"
    elif mutation == "width": state["n_features_in"] += 1
    elif mutation == "even_k": state["n_pairs"] = state["requested_n_pairs"] = 2
    elif mutation == "requested": state["requested_n_pairs"] = 3
    elif mutation == "pairs_shape": state["pairs"][0].append(0)
    elif mutation == "duplicate": state["pairs"][0][1] = state["pairs"][0][0]
    elif mutation == "pair_bool": state["pairs"][0][0] = True
    elif mutation == "pair_float": state["pairs"][0][0] = float(state["pairs"][0][0])
    elif mutation == "range": state["pairs"][0][0] = 999
    elif mutation == "canonical": state["pairs"][0].reverse(); state["pair_feature_ids"][0].reverse()
    elif mutation == "ids": state["feature_ids"].reverse()
    elif mutation == "pair_ids": state["pair_feature_ids"][0][0] = "foreign"
    elif mutation == "schema_names": state["input_schema_names"].reverse()
    elif mutation == "classes": state["class_order"] = state["class_order"][:1]
    elif mutation == "classorder":
        bundle["class_order"].reverse(); state["class_order"] = copy.deepcopy(bundle["class_order"])
    elif mutation == "mixedclasses":
        bundle["class_order"][1] = {"type": "float", "value": 1.}; state["class_order"] = copy.deepcopy(bundle["class_order"])
    elif mutation == "classcounts": state["class_counts"][0] = 1
    elif mutation == "classcounts_bool": state["class_counts"][0] = True
    elif mutation == "counts_shape": state["pair_ordering_counts"][0].pop()
    elif mutation == "counts_bool": state["pair_ordering_counts"][0][0] = True
    elif mutation == "counts_float": state["pair_ordering_counts"][0][0] = float(state["pair_ordering_counts"][0][0])
    elif mutation == "counts_negative": state["pair_ordering_counts"][0][0] = -1
    elif mutation == "counts_exceed": state["pair_ordering_counts"][0][0] = 25
    elif mutation == "orientation": state["less_class_indices"][0] = 1-state["less_class_indices"][0]
    elif mutation == "orientation_bool": state["less_class_indices"][0] = bool(state["less_class_indices"][0])
    elif mutation == "probability": state["pair_class_probabilities"][0][0] += .01
    elif mutation == "probability_bool": state["pair_class_probabilities"][0][0] = True
    elif mutation == "primary": state["pair_scores"][0] += .01
    elif mutation == "primary_bool": state["pair_scores"][0] = False
    elif mutation == "secondary": state["secondary_scores"][0] += .01
    elif mutation == "ranks_shape": state["class_rank_sums_twice"][0].pop()
    elif mutation == "ranks_bool": state["class_rank_sums_twice"][0][0] = True
    elif mutation == "ranks_float": state["class_rank_sums_twice"][0][0] = float(state["class_rank_sums_twice"][0][0])
    elif mutation == "ranks_bound": state["class_rank_sums_twice"][0][0] = 0
    elif mutation == "ranks_total": state["class_rank_sums_twice"][0][0] += 1
    elif mutation == "convention": state["conventions"]["equal_values"] = "half_vote"
    elif mutation == "convention_bool": state["conventions"]["exact_published_protocol"] = 0
    else: state["conventions"]["new"] = "unknown"
    with pytest.raises(SafeBundleSchemaError): load_safe_dffs_bundle(reseal(bundle))


@pytest.mark.parametrize("mutation", ["v2", "v3", "v4", "v5", "route", "package", "grouped", "extra", "lrstate"])
def test_resealed_route_version_kind_confusion_rejected(mutation):
    components, _, _, _ = fixture()
    bundle = create_safe_dffs_bundle(components)
    if mutation.startswith("v"): bundle["schema_version"] = mutation[1:]
    elif mutation == "route": bundle["route"]["id"] = "dffs_numeric_median_standard_golub_positional_v5"
    elif mutation == "package": bundle["package"]["codec"] = "dffs_numeric_median_standard_lr_positional_v3"
    elif mutation == "grouped": bundle["config"]["fs_correlation_mode"] = "grouped"
    elif mutation == "extra": bundle["route"]["predict_proba"] = "sigmoid"
    else:
        bundle["model"]["classifier"] = dict(kind="sklearn_logistic_regression_coefficients", solver="lbfgs",
            probability_mode="binary", n_features_in=4, class_order=bundle["class_order"], coef=[[0]*4], intercept=[0])
    with pytest.raises(SafeBundleSchemaError): load_safe_dffs_bundle(reseal(bundle))


def test_subclass_foreign_names_and_grouped_export_rejected():
    class Subclass(KTSPClassifier): pass
    components, _, _, _ = fixture(cls=Subclass)
    with pytest.raises(UnsupportedSafeBundleStateError): create_safe_dffs_bundle(components)
    components, _, _, _ = fixture(named=True)
    model = components.runtime_model.classifier_model
    model.feature_ids_ = tuple("foreign"+str(i) for i in range(4))
    model.pair_feature_ids_ = tuple(tuple(model.feature_ids_[i] for i in pair) for pair in model.pairs_)
    with pytest.raises(UnsupportedSafeBundleStateError): create_safe_dffs_bundle(components)
    _, frame, _, y = fixture()
    estimator = DFFSClassifier(config=config(fs_correlation_mode="grouped", fs_correlation_protected_feature_ids=tuple(frame.columns))).fit(frame, y)
    with pytest.raises(UnsupportedSafeBundleStateError): estimator.to_safe_bundle()


@pytest.mark.parametrize("bad", ["nonfinite", "masked", "missing_snapshot", "pair_dtype", "counts_bool", "metadata"])
def test_invalid_fitted_export_state_rejected(bad):
    components, _, _, _ = fixture()
    model = components.runtime_model.classifier_model
    if bad == "nonfinite": model.pair_scores_[0] = np.inf
    elif bad == "masked": model.pair_ordering_counts_ = np.ma.array(model.pair_ordering_counts_)
    elif bad == "missing_snapshot": del model.requested_n_pairs_
    elif bad == "pair_dtype": model.pairs_ = model.pairs_.astype(float)
    elif bad == "counts_bool": model.pair_ordering_counts_ = [[True, 2]]
    else: model.fit_metadata_["exact_published_protocol"] = 0
    with pytest.raises(UnsupportedSafeBundleStateError): create_safe_dffs_bundle(components)


def test_no_pickle_or_estimator_construction_during_safe_replay(monkeypatch):
    import pickle
    components, frame, transformed, _ = fixture()
    bundle = json.dumps(create_safe_dffs_bundle(components))
    expected = components.runtime_model.classifier_model.predict(transformed)
    def forbidden(*args, **kwargs): pytest.fail("safe replay invoked executable deserialization or estimator construction")
    monkeypatch.setattr(pickle, "loads", forbidden)
    monkeypatch.setattr(KTSPClassifier, "__init__", forbidden)
    safe = load_safe_dffs_bundle(bundle)
    np.testing.assert_array_equal(safe.predict(frame), expected)


@pytest.mark.parametrize("value,shape,name", [([np.bool_(True), .1], (2,), "pair_scores"), ([[.1, np.bool_(False)]], (1, 2), "pair_class_probabilities"), ([[1, np.bool_(False)]], (1, 2), "pair_ordering_counts")])
def test_raw_numpy_boolean_leaves_rejected_before_coercion(value, shape, name):
    from tabnetics.pipeline.ktsp_bundle import _numeric
    with pytest.raises(SafeBundleSchemaError): _numeric(value, shape, name)


def test_nonfinite_and_overflow_safe_input_rejected():
    components, frame, _, _ = fixture()
    safe = load_safe_dffs_bundle(create_safe_dffs_bundle(components))
    for bad in (np.full(frame.shape, np.inf), np.asarray(frame, dtype=complex), np.ma.array(frame)):
        with pytest.raises((SafeBundleSchemaError, ValueError)): safe.predict(bad)
    bundle = create_safe_dffs_bundle(components)
    bundle["model"]["scaler"]["scale"] = [1e-308]*6
    extreme = frame.copy()
    extreme[:] = 1e308
    with pytest.raises((SafeBundleSchemaError, FloatingPointError)):
        load_safe_dffs_bundle(reseal(bundle)).predict(extreme)
