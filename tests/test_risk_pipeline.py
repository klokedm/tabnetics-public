"""End-to-end calibration, separation, overlap and safe inference checks."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from tabnetics.pipeline import (
    DFFSClassifier,
    DFFSConfig,
    DFFSSafeBundleError,
    FitResamplingContext,
    ResamplingPolicy,
    RiskControlledDFFSClassifier,
    RiskPolicy,
    load_safe_risk_bundle,
)
from tabnetics.pipeline.bundle import _add_integrity, _sha256_json


def _model(**kwargs):
    config = DFFSConfig(
        random_seed=11,
        fs_fraction=1.0,
        n_final_features=4,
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
    )
    return RiskControlledDFFSClassifier(
        DFFSClassifier(config=config), policy=RiskPolicy(**kwargs)
    )


def _data():
    return make_classification(
        n_samples=540,
        n_features=8,
        n_informative=6,
        n_redundant=0,
        class_sep=2,
        n_classes=3,
        weights=[0.55, 0.3, 0.15],
        random_state=42,
    )


def test_calibration_precedes_complete_fit_and_evaluation_cannot_change_model():
    X, y = _data()
    model = _model(
        mode="prediction_set", alpha=0.25, min_stratum_size=2, assume_iid=True
    )
    X = pd.DataFrame(X, columns=list("abcdefgh"))
    y = np.array(["fox", "hare", "wolf"])[y]
    fit = X.iloc[:480]
    split = model.calibration_split(fit, y[:480])
    model.fit(fit, y[:480])
    assert not hasattr(model.estimator, "components_")
    original = model.to_safe_bundle()
    assert model.calibration_["guarantee_status"] == "iid_mondrian_coverage"
    assert (
        model.calibration_["split"]["training_rows_sha256"]
        == split.training_rows_sha256
    )
    assert (
        model.calibration_["split"]["calibration_rows_sha256"]
        == split.calibration_rows_sha256
    )
    assert original["child"]["config"]["fit_context"]["n_rows"] == 360
    expected = np.median(fit.iloc[list(split.train_indices)], axis=0)
    np.testing.assert_allclose(
        original["child"]["model"]["imputer"]["statistics"], expected
    )
    noisy = fit.copy()
    noisy.iloc[list(split.calibration_indices)] = 5000
    noisy_y = y[:480].copy()
    noisy_y[list(split.calibration_indices)] = np.roll(
        noisy_y[list(split.calibration_indices)], 1
    )
    refit = clone(model).fit(noisy, noisy_y)
    assert refit.to_safe_bundle()["child"] == original["child"]
    assert refit.calibration_["strata"] != model.calibration_["strata"]
    report = model.evaluate(X.iloc[480:], y[480:])
    changed = model.evaluate(X.iloc[480:] * -1, np.roll(y[480:], 2))
    assert report["marginal"] != changed["marginal"]
    assert report["calibration"] == changed["calibration"]
    assert original == model.to_safe_bundle()
    assert (
        0 < report["marginal"]["set_coverage_lcb"] <= report["marginal"]["set_coverage"]
    )
    assert all("coverage_lcb" in r and "mean_set_size" in r for r in report["strata"])
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError):
        model.predict(X[["b", "a", "c", "d", "e", "f", "g", "h"]])


def _context(n, start=0):
    return FitResamplingContext(
        n_rows=n,
        row_ids=tuple(f"private-row-{i}" for i in range(start, start + n)),
        patient_ids=tuple(f"private-patient-{i // 2}" for i in range(start, start + n)),
        site_ids=tuple(f"private-site-{i % 2}" for i in range(start, start + n)),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)),
    )


def test_patient_boundary_and_site_policy_are_distinct():
    X, y = _data()
    model = _model(
        mode="prediction_set",
        group_axis="site_ids",
        min_stratum_size=2,
        calibration_fraction=0.4,
        assume_iid=True,
    )
    ctx = _context(480)
    split = model.calibration_split(X[:480], y[:480], resampling_context=ctx)
    patients = {ctx.patient_ids[i] for i in split.train_indices}
    assert patients.isdisjoint(ctx.patient_ids[i] for i in split.calibration_indices)
    model.fit(X[:480], y[:480], resampling_context=ctx)
    assert model.calibration_["guarantee_status"] == "empirical_only"
    assert len(model.calibration_["strata"]) == 6
    assert "private-" not in json.dumps(model.to_safe_bundle())
    changed = X.copy()
    changed[list(split.calibration_indices)] *= 100
    refit = clone(model).fit(changed[:480], y[:480], resampling_context=ctx)
    assert model.to_safe_bundle()["child"] == refit.to_safe_bundle()["child"]
    query = model.predict_selective(X[480:483], groups=[ctx.site_ids[0], None, "other"])
    assert query.applied.tolist() == [True, False, False]
    assert query.reasons[1:] == ("missing_group", "unknown_group")
    np.testing.assert_array_equal(query.labels[1:], model.predict(X[481:483]))
    assert not query.abstained[1:].any()
    with pytest.raises(ValueError, match="evaluation_context"):
        model.evaluate(X[480:], y[480:])
    with pytest.raises(ValueError, match="row_ids"):
        model.evaluate(X[480:], y[480:], evaluation_context=_context(60))
    test_ctx = _context(60, start=480)
    with pytest.raises(ValueError, match="patient_ids"):
        model.evaluate(
            X[480:],
            y[480:],
            evaluation_context=replace(test_ctx, patient_ids=ctx.patient_ids[:60]),
        )
    report = model.evaluate(X[480:], y[480:], evaluation_context=test_ctx)
    assert report["evaluation_rows_sha256"] == test_ctx.row_ids_fingerprint
    assert len(report["strata"]) == 6
    assert "private-" not in json.dumps(report)
    missing = replace(
        test_ctx,
        patient_ids=(None,) + test_ctx.patient_ids[1:],
        policy=ResamplingPolicy(),
    )
    with pytest.raises(ValueError, match="patient_ids"):
        model.evaluate(X[480:], y[480:], evaluation_context=missing)
    with pytest.raises(ValueError, match="serving stratum"):
        model.calibration_split(
            X[:480],
            y[:480],
            resampling_context=replace(
                ctx,
                policy=ResamplingPolicy(
                    kind="group", enforced_boundaries=("site_ids", "patient_ids")
                ),
            ),
        )
    with pytest.raises(ValueError, match="repeated patients"):
        model.calibration_split(
            X[:480], y[:480], resampling_context=replace(ctx, policy=ResamplingPolicy())
        )


def test_stratified_holdout_is_empirical_and_small_strata_fall_back():
    X, y = _data()
    context = FitResamplingContext(len(y), policy=ResamplingPolicy(kind="stratified"))
    model = _model(assume_iid=True, min_stratum_size=1, target_risk=0.9)
    model.fit(X, y, resampling_context=context)
    assert model.calibration_["guarantee_status"] == "empirical_only"
    assert all(r["risk_upper"] is None for r in model.calibration_["strata"])
    sparse = _model(mode="prediction_set", min_stratum_size=200).fit(X, y)
    result = sparse.predict_selective(X[:3])
    np.testing.assert_array_equal(result.labels, sparse.predict(X[:3]))
    assert not result.applied.any() and not result.abstained.any()
    assert sparse.calibration_["guarantee_status"] == "not_available"


def _ratio(split, ratios, **kwargs):
    return split.bind_ratios(
        ratios,
        estimator_sha256="b" * 64,
        trained_without_labels=True,
        trained_without_evaluation_rows=True,
        minimum_effective_sample_size=2,
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["prediction_set", "selective"])
def test_covariate_shift_and_clipping_support(mode):
    rng = np.random.default_rng(42)
    X = rng.standard_normal((540, 8))
    X[480:, 0] += 0.25
    y = (X[:, 0] + X[:, 1] + 0.3 * rng.standard_normal(len(X)) > 0).astype(int)
    model = _model(
        mode=mode,
        min_stratum_size=3,
        assume_iid=True,
        target_risk=0.95,
        threshold_grid=(0.0,),
        alpha=0.25,
        calibration_fraction=0.4,
    )
    split = model.calibration_split(X[:480], y[:480])
    # Gaussian location shift in the first covariate with unchanged conditional labels.
    raw = np.exp(0.25 * X[list(split.calibration_indices), 0] - 0.25**2 / 2)
    ratio = _ratio(split, raw, clip_min=0.5, clip_max=1.5)
    model.fit(X[:480], y[:480], density_ratio=ratio)
    evidence = model.calibration_
    assert evidence["guarantee_status"] == "empirical_only"
    assert evidence["density_ratio"]["clipped_fraction"] > 0
    assert 2 < evidence["density_ratio"]["effective_sample_size"] < len(raw)
    assert "ratios" not in evidence["density_ratio"]
    assert all(r["risk_upper"] is None for r in evidence["strata"])
    loaded = load_safe_risk_bundle(json.dumps(model.to_safe_bundle()))
    np.testing.assert_array_equal(
        loaded.predict_selective(X[480:]).labels,
        model.predict_selective(X[480:]).labels,
    )
    failed = _ratio(split, np.full_like(raw, 100.0))
    model.fit(X[:480], y[:480], density_ratio=failed)
    assert model.calibration_["density_ratio"]["overlap_fraction"] == 0
    assert model.calibration_["guarantee_status"] == "not_available"
    assert set(model.predict_selective(X[480:]).reasons) == {
        "density_ratio_overlap_failure"
    }


@pytest.mark.parametrize(
    "change",
    [
        {"training_rows_sha256": "a" * 64},
        {"feature_schema_sha256": "a" * 64},
        {"ratio_sha256": "1" * 64},
        {"context_fingerprint": "1" * 64},
        {"trained_without_labels": False},
        {"trained_without_evaluation_rows": "yes"},
        {"minimum_overlap": np.nan},
        {"clip_min": 0},
        {"clip_max": np.inf},
    ],
)
def test_bad_provenance_fails_closed(change):
    X, y = _data()
    model = _model()
    split = model.calibration_split(X, y)
    ratio = _ratio(split, np.ones(len(split.calibration_indices)))
    with pytest.raises(ValueError, match="density_ratio"):
        model.fit(X, y, density_ratio=replace(ratio, **change))


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf, True, "1"])
def test_bad_weight(bad):
    X, y = _data()
    split = _model().calibration_split(X, y)
    ratios = [1.0] * len(split.calibration_indices)
    ratios[0] = bad
    with pytest.raises(ValueError):
        _ratio(split, ratios)


@pytest.fixture(scope="module")
def calibrated():
    X, y = _data()
    model = _model(
        assume_iid=True,
        min_stratum_size=5,
        target_risk=0.8,
        threshold_grid=(0.65, 0.8),
        calibration_fraction=0.4,
    ).fit(X[:480], y[:480])
    assert model.calibration_["guarantee_status"] == "iid_selective_risk"
    return model, X[480:], y[480:]


def test_safe_round_trip_and_failed_refit(calibrated):
    fit, X, y = calibrated
    payload = json.dumps(fit.to_safe_bundle(), allow_nan=False)
    expected = fit.to_safe_bundle()["integrity"]["sha256"]
    loaded = load_safe_risk_bundle(payload.encode(), expected_sha256=expected)
    with pytest.raises(DFFSSafeBundleError, match="trusted digest"):
        load_safe_risk_bundle(payload, expected_sha256="b" * 64)
    np.testing.assert_array_equal(loaded.predict_proba(X), fit.predict_proba(X))
    np.testing.assert_array_equal(loaded.predict(X), fit.predict(X))
    assert loaded.predict_selective(X).reasons == fit.predict_selective(X).reasons
    assert loaded.evaluate(X, y)["marginal"] == fit.evaluate(X, y)["marginal"]
    loaded.calibration_["strata"].clear()
    assert loaded.calibration_ == fit.calibration_
    with pytest.raises(ValueError, match="typed class order"):
        loaded.evaluate(X, y.astype(float))
    model = clone(fit).fit(*_data())
    with pytest.raises(ValueError):
        model.fit(X, y[:-1])
    with pytest.raises(NotFittedError):
        model.predict(X)


def _seal(payload):
    return _add_integrity({k: v for k, v in payload.items() if k != "integrity"})


@pytest.mark.parametrize(
    "path,value",
    [
        (("split", "split_fingerprint"), "b" * 64),
        (("split", "training_rows_sha256"), "b" * 64),
        (("split", "feature_schema_sha256"), "b" * 64),
        (("score", "source"), "hard_label_proxy"),
        (("score", "class_order", 0, "value"), "7"),
        (("policy", "min_stratum_size"), 0),
        (("strata", 0, "threshold"), 0.07),
        (("strata", 0, "risk_upper"), -0.1),
        (("guarantee_status",), "empirical_only"),
    ],
)
def test_resigned_tampering(calibrated, path, value):
    fit, _, _ = calibrated
    payload = fit.to_safe_bundle()
    field = payload["calibration"]
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    payload["calibration_sha256"] = _sha256_json(payload["calibration"])
    with pytest.raises(DFFSSafeBundleError):
        load_safe_risk_bundle(_seal(payload))


def test_child_substitution_and_malformed_json(calibrated):
    fit, _, _ = calibrated
    bundle = fit.to_safe_bundle()
    child = bundle["child"]
    child["model"]["classifier"]["coef"][0][0] += 1.0
    child["hashes"]["model_sha256"] = _sha256_json(child["model"])
    bundle["child"] = _seal(child)
    with pytest.raises(DFFSSafeBundleError):
        load_safe_risk_bundle(_seal(bundle))
    with pytest.raises(DFFSSafeBundleError):
        load_safe_risk_bundle('{"a":1,"a":2}')
    recursive = {}
    recursive["loop"] = recursive
    with pytest.raises(DFFSSafeBundleError):
        load_safe_risk_bundle(recursive)


def test_reject_proxy_classifier_on_fit(monkeypatch):
    from tabnetics.pipeline import risk

    inspect = risk.inspect_fitted_classifier

    def proxy(*args, **kwargs):
        descriptor = inspect(*args, **kwargs)
        return replace(
            descriptor,
            fitted_probability_kind=type(
                descriptor.fitted_probability_kind
            ).HARD_LABEL_PROXY,
        )

    monkeypatch.setattr(risk, "inspect_fitted_classifier", proxy)
    with pytest.raises(ValueError, match="genuine fitted"):
        _model().fit(*_data())


def test_calibration_row_order_invalidates_ratio_binding():
    X, y = _data()
    context = FitResamplingContext.iid(len(y))
    model = _model()
    split = model.calibration_split(X, y, resampling_context=context)
    source = _ratio(split, np.ones(len(split.calibration_indices)))
    order = np.arange(len(y))
    first, second = split.calibration_indices[:2]
    order[first], order[second] = order[second], order[first]
    with pytest.raises(ValueError, match="density_ratio_provenance_mismatch"):
        model.fit(
            X[order],
            y[order],
            resampling_context=context.take(order),
            density_ratio=source,
        )


@pytest.mark.parametrize("axis", ["groups", "cohort_ids", "batch_ids"])
def test_declared_serving_axes(axis):
    X, y = _data()
    field = "groups" if axis == "cohort_ids" else axis
    groups = tuple(f"private-domain-{i % 2}" for i in range(len(y)))
    context = FitResamplingContext(n_rows=len(y), **{field: groups})
    model = _model(
        group_axis=axis, min_stratum_size=1, target_risk=0.99, threshold_grid=(0.0,)
    )
    model.fit(X, y, resampling_context=context)
    assert len(model.calibration_["strata"]) == 6
    assert "private-domain" not in json.dumps(model.to_safe_bundle())
    assert model.predict_selective(X[:3], groups=groups[:3]).applied.all()


def test_no_threshold_qualified_falls_back():
    X, y = _data()
    model = _model(assume_iid=True, target_risk=0.001, min_stratum_size=1).fit(X, y)
    prediction = model.predict_selective(X[:3])
    assert not prediction.applied.any() and not prediction.abstained.any()
    np.testing.assert_array_equal(prediction.labels, model.predict(X[:3]))
    assert set(prediction.reasons) == {"no_risk_qualified_threshold"}


def test_typed_labeled_rows_guard_split_ratios_and_evaluation():
    X, y = _data()
    training = _context(480)
    held = _context(60, start=480)
    ids = training.row_ids + held.row_ids
    frame = pd.DataFrame(X, columns=list("abcdefgh"), index=ids)
    labels = pd.Series(y, index=ids)
    train, proper = frame.iloc[:480], labels.iloc[:480]
    model = _model(mode="prediction_set", min_stratum_size=1, group_axis="site_ids")
    split = model.calibration_split(train, proper, resampling_context=training)
    order = np.arange(480)
    a, b = split.train_indices[0], split.calibration_indices[0]
    order[a], order[b] = b, a
    for x, target in (
        (train.iloc[order], proper.iloc[order]),
        (train.iloc[order], proper),
        (train, proper.iloc[order]),
        (train.to_numpy(), proper.iloc[order]),
    ):
        with pytest.raises(ValueError, match="row_ids"):
            model.fit(x, target, resampling_context=training)
    ratio = pd.Series(1.0, index=train.index[list(split.calibration_indices)])
    with pytest.raises(ValueError, match="density_ratio_index"):
        _ratio(split, ratio.iloc[::-1])
    model.fit(
        train, proper, resampling_context=training, density_ratio=_ratio(split, ratio)
    )
    test, target = frame.iloc[480:], labels.iloc[480:]
    model.evaluate(test, target, evaluation_context=held)
    for x, response in ((train.iloc[:60], proper.iloc[:60]), (test, target.iloc[::-1])):
        with pytest.raises(ValueError, match="row_ids"):
            model.evaluate(x, response, evaluation_context=held)
    groups = pd.Series(held.site_ids, index=test.index)
    scorer = load_safe_risk_bundle(model.to_safe_bundle())
    for fitted in (model, scorer):
        with pytest.raises(ValueError, match="row_ids"):
            fitted.predict_selective(test, groups=groups.iloc[::-1])
        fitted.predict_selective(test, groups=groups)
    with pytest.raises(ValueError, match="row_ids"):
        scorer.evaluate(test, target.iloc[::-1], groups=groups)


def test_implicit_context_binds_labeled_ids_before_coercion():
    X, y = _data()
    model = _model()
    frame = pd.DataFrame(X, columns=list("abcdefgh"))
    labels = pd.Series(y)
    with pytest.raises(ValueError, match="row_ids"):
        model.fit(frame, labels.iloc[::-1])
    with pytest.raises(ValueError, match="row_ids"):
        model.fit(frame, labels.set_axis(frame.index.astype(float)))
    split = model.calibration_split(frame, labels)
    source = _ratio(split, np.ones(len(split.calibration_indices)))
    with pytest.raises(ValueError, match="density_ratio_provenance_mismatch"):
        model.fit(frame.iloc[::-1], labels.iloc[::-1], density_ratio=source)


def test_unsupported_context_weights_rejected_before_calibration(calibrated):
    fit, test, response = calibrated
    X, y = _data()
    split = fit.calibration_split(X, y)
    weights = np.ones(len(y))
    weights[list(split.calibration_indices)] = 0
    context = FitResamplingContext.iid(len(y), sample_weights=weights)
    with pytest.raises(ValueError, match="sample weights"):
        clone(fit).fit(X, y, resampling_context=context)
    weighted = FitResamplingContext.iid(len(test), sample_weights=np.ones(len(test)))
    with pytest.raises(ValueError, match="sample weights"):
        fit.evaluate(test, response, evaluation_context=weighted)
    bundle = fit.to_safe_bundle()
    child = bundle["child"]
    child["config"]["fit_context"]["sample_weights_present"] = True
    child["hashes"]["config_sha256"] = _sha256_json(child["config"])
    payload = _seal(child)
    bundle["child"] = payload
    bundle["calibration"]["score"]["child_sha256"] = payload["integrity"]["sha256"]
    bundle["calibration_sha256"] = _sha256_json(bundle["calibration"])
    with pytest.raises(DFFSSafeBundleError, match="training and split provenance"):
        load_safe_risk_bundle(_seal(bundle))


def test_masked_inputs_and_responses_rejected_on_every_risk_path(calibrated):
    model, X, y = calibrated
    masked = np.ma.masked_array(X, mask=False)
    masked.mask[0, :] = True
    masked.data[0, :] = 1e6
    response = np.ma.masked_array(y, mask=np.arange(len(y)) == 1)
    with pytest.raises(ValueError, match="masked"):
        clone(model).fit(X, response)
    with pytest.raises(ValueError, match="masked"):
        clone(model).fit(masked, y)
    for scorer in (model, load_safe_risk_bundle(model.to_safe_bundle())):
        for method in (scorer.predict, scorer.predict_proba, scorer.predict_selective):
            with pytest.raises(ValueError, match="masked"):
                method(masked)
        with pytest.raises(ValueError, match="masked"):
            scorer.evaluate(X, response)
        with pytest.raises(ValueError, match="masked"):
            scorer.evaluate(masked, y)
        with pytest.raises(ValueError, match="masked"):
            scorer.predict_selective(X, groups=response)


def test_implicit_indexed_fit_rejects_reuse_with_or_without_evaluation_context():
    X, y = _data()
    ids = tuple(f"private-row-{i}" for i in range(len(X)))
    frame = pd.DataFrame(X, columns=list("abcdefgh"), index=ids)
    labels = pd.Series(y, index=ids)
    model = _model().fit(frame.iloc[:480], labels.iloc[:480])
    overlapping = FitResamplingContext.iid(60, row_ids=ids[1:61])
    for context in (None, overlapping):
        with pytest.raises(ValueError, match="overlapping evaluation row_ids"):
            model.evaluate(
                frame.iloc[1:61], labels.iloc[1:61], evaluation_context=context
            )
    held = FitResamplingContext.iid(60, row_ids=ids[480:])
    report = model.evaluate(frame.iloc[480:], labels.iloc[480:])
    assert report["evaluation_rows_sha256"] == held.row_ids_fingerprint
    assert report == model.evaluate(
        frame.iloc[480:], labels.iloc[480:], evaluation_context=held
    )
    assert "private-row" not in json.dumps(model.to_safe_bundle())
