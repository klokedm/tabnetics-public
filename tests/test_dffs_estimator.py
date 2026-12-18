from __future__ import annotations

import copy
import io
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.utils.estimator_checks import check_estimator
from tabnetics.pipeline import (
    FitResamplingContext,
    ResamplingPolicy,
    UnsupportedSafeBundleStateError,
    load_safe_dffs_bundle,
)
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import (
    DFFSConfig,
    DistributionFeatureSelectionPipeline,
    UnsafeLegacyBundleError,
)
from tabnetics.pipeline.preprocessing import TypedInputCapabilityError


def _dataset(seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=60,
        n_features=11,
        n_informative=5,
        n_redundant=1,
        n_classes=2,
        random_state=seed,
    )
    X = np.asarray(X, dtype=float)
    # This is the historic v1 replay failure shape: the selector is fit after
    # a leading variance-floor removal, so the mask must be replayed too.
    X[:, 0] = 1.0
    return X, np.asarray(y)


def _fast_config(
    seed: int = 17,
    *,
    typed: bool = False,
    apply_cdf_transform: bool = False,
    folding_method: str = "none",
    stage2_ratio_augmentation_enabled: bool = False,
    stage2_ratio_max_features: int = 16,
    n_final_features: int = 4,
) -> DFFSConfig:
    return DFFSConfig(
        random_seed=seed,
        typed_input_enabled=typed,
        fs_fraction=1.0,
        n_final_features=n_final_features,
        enabled_methods=("anova_f",),
        selection_strategy="legacy_voting",
        use_rank_prefilter=False,
        apply_cdf_transform=apply_cdf_transform,
        folding_method=folding_method,
        stage2_ratio_augmentation_enabled=stage2_ratio_augmentation_enabled,
        stage2_ratio_max_features=stage2_ratio_max_features,
        model_candidates=("lr",),
        include_elastic_net_model=False,
        include_rf_model=False,
        include_knn_model=False,
        include_svm_linear_model=False,
        include_dlda_model=False,
        include_nb_model=False,
    )


def test_fit_is_train_only_and_refits_every_supplied_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X, y = _dataset()

    def _evaluation_forbidden(*args, **kwargs):
        raise AssertionError("DFFSClassifier.fit must not invoke evaluation helpers")

    monkeypatch.setattr(
        DistributionFeatureSelectionPipeline, "run", _evaluation_forbidden
    )
    monkeypatch.setattr(
        DistributionFeatureSelectionPipeline,
        "run_pre_split",
        _evaluation_forbidden,
    )
    estimator = DFFSClassifier(config=_fast_config(), random_state=17)
    estimator.fit(X, y)

    provenance = dict(estimator.fit_provenance_)
    assert provenance["training_only"] is True
    assert provenance["evaluation_metrics_emitted"] is False
    assert int(provenance["n_fit_rows"]) == X.shape[0]
    assert estimator.components_.runtime_model.metadata["n_train"] == X.shape[0]
    assert estimator.predict(X[:5]).shape == (5,)
    assert estimator.predict_proba(X[:5]).shape == (5, 2)


def test_fitted_components_replay_variance_floor_map_after_trusted_round_trip() -> None:
    X, y = _dataset(21)
    estimator = DFFSClassifier(config=_fast_config(21), random_state=21).fit(X, y)
    runtime_model = estimator.components_.runtime_model

    assert tuple(runtime_model.variance_keep_indices) == tuple(range(1, X.shape[1]))
    payload = runtime_model.to_json_dict()
    restored = type(runtime_model).from_json_dict(
        payload,
        trusted_legacy_pickle=True,
    )
    np.testing.assert_allclose(
        restored.transform(X[:12]),
        estimator.transform(X[:12]),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_array_equal(restored.predict(X[:12]), estimator.predict(X[:12]))


def test_legacy_bundle_refuses_to_decode_without_explicit_trust() -> None:
    X, y = _dataset(23)
    estimator = DFFSClassifier(config=_fast_config(23), random_state=23).fit(X, y)

    with pytest.raises(UnsafeLegacyBundleError, match="trusted_legacy_pickle=True"):
        type(estimator.components_.runtime_model).from_json_dict(
            estimator.components_.runtime_model.to_json_dict()
        )


@pytest.mark.parametrize("untrusted_value", [False, 0, 1, "true", "false", object()])
def test_legacy_bundle_requires_literal_true_trust_opt_in(
    untrusted_value: object,
) -> None:
    X, y = _dataset(24)
    estimator = DFFSClassifier(config=_fast_config(24), random_state=24).fit(X, y)

    with pytest.raises(UnsafeLegacyBundleError, match="trusted_legacy_pickle=True"):
        type(estimator.components_.runtime_model).from_json_dict(
            estimator.components_.runtime_model.to_json_dict(),
            trusted_legacy_pickle=untrusted_value,  # type: ignore[arg-type]
        )


def test_clone_params_and_feature_names_are_sklearn_compatible() -> None:
    X, y = _dataset(31)
    estimator = DFFSClassifier(config=_fast_config(31), random_state=31)
    cloned = clone(estimator)
    assert cloned.get_params(deep=False)["random_state"] == 31

    estimator.fit(X, y)
    names = estimator.get_feature_names_out()
    assert names.ndim == 1
    assert names.size == estimator.transform(X[:1]).shape[1]
    estimator.set_params(feature_alignment="strict")
    assert estimator.get_params(deep=False)["feature_alignment"] == "strict"


def test_focused_sklearn_check_estimator_passes_for_numeric_route() -> None:
    check_estimator(
        DFFSClassifier(config=_fast_config(37), random_state=37),
        legacy=False,
    )


def test_typed_schema_alignment_is_explicit_and_recorded() -> None:
    rng = np.random.default_rng(41)
    y = np.repeat([0, 1], 30)
    frame = pd.DataFrame(
        {
            "signal": rng.normal(loc=y, scale=0.4),
            "category": pd.Categorical(np.where(y == 1, "case", "control")),
            "text": np.where(y == 1, "positive marker", "negative marker"),
        }
    )
    strict = DFFSClassifier(config=_fast_config(41, typed=True), random_state=41).fit(
        frame, y
    )
    with pytest.raises(Exception, match="reordered"):
        strict.predict(frame[["category", "signal", "text"]])

    reordered = DFFSClassifier(
        config=_fast_config(41, typed=True),
        random_state=41,
        feature_alignment="reorder",
    ).fit(frame, y)
    prediction = reordered.predict(frame[["category", "signal", "text"]])
    assert prediction.shape == (frame.shape[0],)
    report = dict(reordered.components_.last_inference_schema_report)
    assert report["alignment_applied"] is True
    assert report["typed_semantics_verified"] is True


def test_numeric_dataframe_schema_alignment_and_dtype_contract_are_preserved() -> None:
    X, y = _dataset(43)
    frame = pd.DataFrame(
        X, columns=[f"measurement_{index}" for index in range(X.shape[1])]
    )

    strict = DFFSClassifier(config=_fast_config(43), random_state=43).fit(frame, y)
    assert tuple(strict.components_.source_schema.feature_names) == tuple(frame.columns)
    assert tuple(strict.components_.model_input_schema.feature_names) == tuple(
        frame.columns
    )
    with pytest.raises(Exception, match="reordered"):
        strict.predict(frame.loc[:, list(reversed(frame.columns))])
    with pytest.raises(Exception, match="stored_dtype='float64'.*dtype='object'"):
        strict.predict(frame.astype({"measurement_0": object}))

    reordered = DFFSClassifier(
        config=_fast_config(43),
        random_state=43,
        feature_alignment="reorder",
    ).fit(frame, y)
    prediction = reordered.predict(frame.loc[:, list(reversed(frame.columns))])
    assert prediction.shape == (frame.shape[0],)
    report = dict(reordered.last_inference_schema_report_)
    assert report["alignment_applied"] is True
    assert report["typed_semantics_verified"] is True


def test_fitted_components_replay_post_selection_ratio_route() -> None:
    X, y = _dataset(53)
    train_X, test_X = X[:48], X[48:]
    train_y = y[:48]
    test_y = y[48:]
    config = _fast_config(
        53,
        apply_cdf_transform=True,
        folding_method="pls_da",
        stage2_ratio_augmentation_enabled=True,
        stage2_ratio_max_features=2,
    )

    estimator = DFFSClassifier(config=config, random_state=53).fit(train_X, train_y)
    runtime = estimator.components_.runtime_model
    ratio_meta = dict(runtime.stage2_ratio_meta)
    assert ratio_meta["stage2_ratio_features_applied"] is True
    assert int(ratio_meta["stage2_ratio_features_added"]) > 0

    transformed = estimator.transform(test_X)
    assert transformed.shape[1] == runtime.classifier_model.n_features_in_
    names = estimator.get_feature_names_out()
    assert names.size == transformed.shape[1]
    assert all(name.startswith("stage2_ratio_") for name in names[-2:])
    np.testing.assert_array_equal(
        estimator.predict(test_X),
        runtime.classifier_model.predict(transformed),
    )

    restored = type(runtime).from_json_dict(
        runtime.to_json_dict(),
        trusted_legacy_pickle=True,
    )
    np.testing.assert_allclose(
        restored.transform(test_X), transformed, rtol=0.0, atol=0.0
    )
    np.testing.assert_array_equal(restored.predict(test_X), estimator.predict(test_X))

    # Evaluation receives held-out covariates, but they must not alter the
    # train-fitted Stage-2 route or its resulting deployed model.
    evaluation = DistributionFeatureSelectionPipeline(
        _fast_config(
            53,
            apply_cdf_transform=True,
            folding_method="pls_da",
            stage2_ratio_augmentation_enabled=True,
            stage2_ratio_max_features=2,
        )
    ).run_pre_split(
        train_X,
        train_y,
        test_X,
        test_y,
        dataset_name="stage2_ratio_parity",
        seed=53,
        capture_artifacts=True,
    )
    evaluation_runtime = type(runtime).from_json_dict(
        evaluation.model_bundle,
        trusted_legacy_pickle=True,
    )
    np.testing.assert_allclose(
        evaluation_runtime.transform(test_X),
        transformed,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        evaluation_runtime.predict_proba(test_X),
        estimator.predict_proba(test_X),
        rtol=0.0,
        atol=0.0,
    )


def test_fitted_components_replay_feature_cap_route_and_safe_bundle() -> None:
    X, y = _dataset(59)
    config = _fast_config(59, n_final_features=10)
    config.fs_max_selected_features_ratio = 0.04
    config.fs_max_selected_features_cap = 2
    estimator = DFFSClassifier(config=config, random_state=59).fit(X, y)
    runtime = estimator.components_.runtime_model

    assert runtime.classifier_model.n_features_in_ == 2
    transformed = estimator.transform(X[:12])
    assert transformed.shape == (12, 2)
    restored = type(runtime).from_json_dict(
        runtime.to_json_dict(),
        trusted_legacy_pickle=True,
    )
    np.testing.assert_allclose(
        restored.transform(X[:12]), transformed, rtol=0.0, atol=0.0
    )
    np.testing.assert_array_equal(restored.predict(X[:12]), estimator.predict(X[:12]))

    portable = load_safe_dffs_bundle(estimator.to_safe_bundle())
    np.testing.assert_allclose(
        portable.transform(X[:12]), transformed, rtol=0.0, atol=1e-12
    )
    np.testing.assert_array_equal(portable.predict(X[:12]), estimator.predict(X[:12]))


def test_stage2_ratio_admission_is_invariant_to_out_of_support_evaluation_rows() -> (
    None
):
    X, y = _dataset(60)
    train_X, train_y = X[:48], y[:48]
    config = _fast_config(
        60,
        stage2_ratio_augmentation_enabled=True,
        stage2_ratio_max_features=2,
    )
    estimator = DFFSClassifier(config=config, random_state=60).fit(train_X, train_y)
    selected = tuple(estimator.components_.selected_model_input_indices)
    pair = dict(
        estimator.components_.runtime_model.stage2_ratio_meta["stage2_ratio_pairs"][0]
    )
    numerator = selected[int(pair["numerator"])]
    denominator = selected[int(pair["denominator"])]

    # These values lie far outside the train support.  Older evaluation code
    # silently dropped the ratio route when the resulting held-out ratio was
    # non-finite, changing the final model dimensionality.
    adversarial_test = X[48:].copy()
    adversarial_test[:, numerator] = -1e12
    adversarial_test[:, denominator] = 1e12
    evaluation = DistributionFeatureSelectionPipeline(
        _fast_config(
            60,
            stage2_ratio_augmentation_enabled=True,
            stage2_ratio_max_features=2,
        )
    ).run_pre_split(
        train_X,
        train_y,
        adversarial_test,
        y[48:],
        dataset_name="stage2_ratio_train_only_admission",
        seed=60,
        capture_artifacts=True,
    )
    evaluation_runtime = type(estimator.components_.runtime_model).from_json_dict(
        evaluation.model_bundle,
        trusted_legacy_pickle=True,
    )

    assert evaluation_runtime.classifier_model.n_features_in_ == (
        estimator.components_.runtime_model.classifier_model.n_features_in_
    )
    np.testing.assert_allclose(
        evaluation_runtime.transform(adversarial_test),
        estimator.transform(adversarial_test),
        rtol=0.0,
        atol=0.0,
    )


def test_fitted_components_replay_low_p_over_n_bypass_route() -> None:
    X, y = _dataset(61)
    config = _fast_config(61)
    config.regime_gating_enabled = True
    config.regime_gating_low_p_over_n_threshold = 1.0
    config.regime_gating_low_p_over_n_mode = "fast_univariate_filter"
    config.regime_gating_low_p_over_n_filter_max_k = 3
    estimator = DFFSClassifier(config=config, random_state=61).fit(X, y)
    runtime = estimator.components_.runtime_model

    assert runtime.classifier_model.n_features_in_ == 3
    transformed = estimator.transform(X[:12])
    assert transformed.shape == (12, 3)
    restored = type(runtime).from_json_dict(
        runtime.to_json_dict(),
        trusted_legacy_pickle=True,
    )
    np.testing.assert_allclose(
        restored.transform(X[:12]), transformed, rtol=0.0, atol=0.0
    )
    np.testing.assert_array_equal(restored.predict(X[:12]), estimator.predict(X[:12]))

    portable = load_safe_dffs_bundle(estimator.to_safe_bundle())
    np.testing.assert_allclose(
        portable.transform(X[:12]), transformed, rtol=0.0, atol=1e-12
    )
    np.testing.assert_array_equal(portable.predict(X[:12]), estimator.predict(X[:12]))


def test_numeric_estimator_imputes_missing_values_before_prediction() -> None:
    X, y = _dataset(63)
    X[0, 1] = np.nan
    X[7, 4] = np.nan
    estimator = DFFSClassifier(config=_fast_config(63), random_state=63).fit(X, y)

    probabilities = estimator.predict_proba(X[:12])
    assert probabilities.shape == (12, 2)
    assert np.all(np.isfinite(probabilities))
    portable = load_safe_dffs_bundle(estimator.to_safe_bundle())
    np.testing.assert_allclose(
        portable.predict_proba(X[:12]), probabilities, rtol=0.0, atol=1e-12
    )


def test_fit_consumes_structured_resampling_context() -> None:
    X, y = _dataset(65)
    groups = tuple(f"group_{index // 3}" for index in range(X.shape[0]))
    context = FitResamplingContext(
        n_rows=X.shape[0],
        groups=groups,
        batch_ids=tuple(f"assay_{i % 2}" for i in range(len(y))),
        policy=ResamplingPolicy(
            kind="stratified_group",
            enforced_boundaries=("groups",),
        ),
    )
    estimator = DFFSClassifier(config=_fast_config(65), random_state=65).fit(
        X,
        y,
        resampling_context=context,
    )

    provenance = dict(estimator.fit_provenance_)
    assert provenance["fit_context_fingerprint"] == context.fingerprint
    assert provenance["batch_resampling"] == {
        "batch_labels_present": True, "split_policy": "stratified_group",
        "enforced_boundaries": ["groups"], "batch_is_split_boundary": False,
    }
    selection = dict(provenance["classifier_selection"])
    assert selection["model_cv_structured_resampling_policy"] == "stratified_group"
    budget = estimator.config_snapshot_["feature_budget"]
    assert budget["augmentation_reason"] == "unsupported_resampling_policy"
    assert budget["augmentation_resampling_policy"] == "stratified_group"
    assert budget["admitted_indices_fs_input"] == []


def test_fit_consumes_explicit_weighted_resampling_context() -> None:
    X, y = _dataset(47)
    weights = np.linspace(0.7, 1.3, num=X.shape[0])
    context = FitResamplingContext.iid(X.shape[0], sample_weights=weights)
    estimator = DFFSClassifier(config=_fast_config(47), random_state=47).fit(
        X,
        y,
        sample_weight=weights,
        resampling_context=context,
    )

    provenance = dict(estimator.fit_provenance_)
    assert provenance["fit_context_fingerprint"] == context.fingerprint
    weights_meta = dict(provenance["sample_weight_provenance"])
    assert weights_meta["sample_weight_requested"] is True
    assert weights_meta["sample_weight_stage2_fit_consumed"] is True


@pytest.mark.parametrize("cap,admit", [(2, True), (10, True), (10, False)])
def test_classical_budget_tracks_admissions_through_cap(monkeypatch, cap, admit):
    from tabnetics.feature_selection import selection_augmentation

    def controlled_slot(X, y, core, **options):
        additions = tuple(i for i in range(X.shape[1]) if i not in core)[:2] if admit else ()
        return additions, {"applied": True, "n_added": len(additions), "n_proposals": len(additions)}

    monkeypatch.setattr(selection_augmentation, "augment_selection", controlled_slot)
    X, y = _dataset(59)
    config = _fast_config(59, n_final_features=3)
    config.fs_max_selected_features_cap = cap
    pipeline = DistributionFeatureSelectionPipeline(config)
    result = pipeline.run_pre_split(X[:48], y[:48], X[48:], y[48:], seed=59)
    budget = result.config_snapshot["feature_budget"]
    assert result.selector_time_sec >= 0
    assert "selector_seconds" not in budget
    n_added = 2 if admit else 0
    assert budget["requested_core"] == budget["realized_core"] == 3
    assert len(budget["admitted_indices_fs_input"]) == n_added
    assert budget["post_cap_width"] == budget["classifier_input_width"] == min(cap, 3 + n_added)
    assert budget["retained_indices_original"] == list(result.selected_feature_indices_original)
    assert result.config_snapshot["fs_cap_applied"] == (cap < 3 + n_added)
    assert result.config_snapshot["fs_cap_meta"]["max_allowed"] == cap
    assert budget["fs_rows"] == sum(budget["fs_class_counts"].values()) == 48
    assert budget["augmentation_reason"] == ("added" if admit else "no_additions")
    # Column zero was removed by the variance floor before the selector ran.
    admitted_original = {index + 1 for index in budget["admitted_indices_fs_input"]}
    assert set(budget["retained_additions_original"]) == admitted_original.intersection(result.selected_feature_indices_original)


def test_mint_inductive_uses_study_key_independently_of_assay_batch():
    X, y = _dataset(41)
    batches = ("one-assay",) * len(y)
    sites = ("north",) * 24 + ("south",) * 24 + ("held-out-site",) * 12
    config = _fast_config(41)
    config.multiomics_adapter = "metadata_blocks"
    config.multiomics_feature_blocks = {"view_a": tuple(range(1, 5)), "view_b": tuple(range(5, 11))}
    config.multiomics_integrator = "mint_inductive"
    config.multiomics_study_key = "site_ids"
    result = DistributionFeatureSelectionPipeline(config).run_pre_split(
        X[:48], y[:48], X[48:], y[48:], dataset_name="study-and-assay", seed=41,
        split_indices_train=np.arange(48), split_indices_test=np.arange(48, 60),
        batch_labels_train=batches[:48], batch_labels_test=batches[48:],
        resampling_context=FitResamplingContext(n_rows=60, site_ids=sites, batch_ids=batches),
    )
    snap = result.config_snapshot
    assert snap["multiomics_adapter_applied"] and snap["multiomics_study_key"] == "site_ids"
    assert snap["multiomics_unseen_study_mode"] == "inductive"
    assert snap["batch_resampling"]["split_policy"] == "iid"


@pytest.mark.parametrize("ranking,cap", [("pair_coverage", 3), ("pair_coverage", 500), ("importance", 3)])
def test_pair_cap_fits_only_selection_rows_and_replays(monkeypatch, ranking, cap):
    from tabnetics.feature_selection import PairCoverageSelector

    X, y = make_classification(n_samples=90, n_features=16, n_classes=3, n_informative=6, random_state=393)
    config = _fast_config(393, n_final_features=9)
    config.fs_fraction = 0.6
    config.fs_max_selected_features_cap = cap
    config.fs_cap_ranking = ranking
    seen = []
    fit = PairCoverageSelector.fit

    def trace(self, matrix, labels):
        seen.append((np.asarray(labels).copy(), fit(self, matrix, labels)))
        return self

    monkeypatch.setattr(PairCoverageSelector, "fit", trace)
    estimator = DFFSClassifier(config=config, random_state=393).fit(X, y)
    snapshot = estimator.config_snapshot_
    meta = snapshot["fs_cap_meta"]
    if ranking == "pair_coverage" and cap == 3:
        assert len(seen) == 1
        labels, fitted = seen[0]
        rows = DistributionFeatureSelectionPipeline._sample_fs_indices(
            y, config.fs_fraction, 393, config.use_balanced_fs_subsample, config.fs_min_per_class
        )
        assert meta["fit_rows"] == len(rows) < len(y)
        np.testing.assert_array_equal(labels, y[rows])
        assert meta["greedy_positions_pre_cap"] == fitted.selection_order_.tolist()
        assert meta["coverage"] == fitted.coverage_ <= meta["coverage_upper_bound"]
        assert snapshot["feature_budget"]["post_cap_width"] == 3
    else:
        assert not seen
        assert "coverage" not in meta
    portable = load_safe_dffs_bundle(estimator.to_safe_bundle())
    np.testing.assert_allclose(portable.transform(X), estimator.transform(X), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(portable.predict(X), estimator.predict(X))
