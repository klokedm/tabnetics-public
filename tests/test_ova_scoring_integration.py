"""Real protected OVA callers; reliability is conditional training-set evidence."""
from dataclasses import replace
import multiprocessing as mp
import os

import numpy as np
import pytest

from tabnetics.feature_selection import FeatureSelector, method_execution
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection.scoring_plans import (
    require_matching_scoring_labels, scoring_child_context,
)
from tabnetics.pipeline.pipeline import (
    ClassificationConfig, DFFSConfig, DistributionFeatureSelectionPipeline,
    DistributionFitterConfig,
)
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, capture_raw_fold_config
from tabnetics.pipeline.resampling import (
    FitResamplingContext, ResamplingPolicy, ResamplingContractError,
    resolve_cv, materialize_scoring_plan,
)

METHOD = "ova_ensemble"
PURPOSE = "ova_calibration_cv"
BACKENDS = ("linear_svm_l1", "elastic_net_lr")


def case(groups=24, features=8, label_type="str"):
    values = {"str": ["cold", "hot", "warm"], "int": [11, 23, 47],
              "float": [11.0, 23.0, 47.0]}[label_type]
    y = np.tile(np.array(values), groups)
    X = np.random.default_rng(353).normal(size=(len(y), features))
    for index, value in enumerate(values):
        X[:, index] += (y == value) * 1.5
    context = FitResamplingContext(
        n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i // 3}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)),
    )
    return X, y, context


def provider_for(context, labels, calls=None, calibration_cv=3):
    """Independent source-identity witness; only OVA uses binary plan labels."""
    def provider(**request):
        purpose, rows = request["purpose"], request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        original_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], original_y, purpose)
        if purpose == PURPOSE:
            assert rows is not None
            positive = request["positive_class"]
            # A three-class original target must never be replaced by binary y.
            assert type(positive.item() if isinstance(positive, np.generic) else positive) is type(original_y[0].item())
            binary = np.asarray(request["binary_y"])
            assert binary.dtype.kind in "iu" and set(binary.tolist()) == {0, 1}
            np.testing.assert_array_equal(binary, (original_y == positive).astype(int))
            assert request["n_splits"] == min(calibration_cv, int(binary.sum()), int((binary == 0).sum()))
            assert request["n_repeats"] == 1
            assert request["stratified"] is True and request["shuffle"] is True
            plan_y = binary
        else:
            assert purpose == "iterative_pruning_cv"
            plan_y = original_y
        resolved = resolve_cv(
            child, plan_y, purpose=purpose, seed=request["seed"],
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request["shuffle"],
        )
        plan = materialize_scoring_plan(
            child, y=plan_y, purpose=purpose, index_pairs=resolved.index_pairs(),
            expected_n_splits=request["n_splits"] * request["n_repeats"],
        )
        if calls is not None:
            snapshot = {key: value.copy() if isinstance(value, np.ndarray) else value
                        for key, value in request.items()}
            calls.append((child, snapshot, plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def instance(backend=BACKENDS[0], cls=FeatureSelector, **changes):
    options = dict(
        enabled_methods=(METHOD,), selection_strategy="legacy_voting", random_state=353,
        n_bootstrap_iterations=1, method_timeout_seconds=0, method_max_rss_mb=0,
        parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_diversity_oracle=False, use_conformal_efficiency=False,
        diversity_oracle_mode="categorical", inner_cv_splits=3, inner_cv_repeats=1,
        eval_models_enabled=False, ova_min_classes=3, ova_min_pos_samples=2,
        ova_negative_ratio=10., ova_linear_backend=backend, ova_enable_calibration=True,
        ova_calibration_cv=3,
    )
    options.update(changes)
    return cls(**options)


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(
        X, y, 2, resampling_context=context, resampling_policy=context.policy.kind,
        resampling_plan_provider=provider or provider_for(context, y, calibration_cv=selector.ova_calibration_cv),
    )


def config(backend=BACKENDS[0], **changes):
    options = dict(
        random_seed=353, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=(METHOD,), selection_strategy="legacy_voting", fs_correlation_threshold=1.,
        fs_inner_cv_splits=3, fs_inner_cv_repeats=1, use_rank_prefilter=False,
        prefilter_union_enabled=False, screening_enabled=False, folding_method="none",
        apply_cdf_transform=False, max_dist_features=8, multimodal_fallback="none",
        eval_models_enabled=False, use_stability_oracle=False, use_complexity_oracle=False,
        use_robust_oracle=False, use_diversity_oracle=False, fs_use_conformal_efficiency=False,
        fs_ova_min_classes=3, fs_ova_min_pos_samples=2, fs_ova_negative_ratio=10.,
        fs_ova_linear_backend=backend, fs_ova_enable_calibration=True, fs_ova_calibration_cv=3,
        classification=ClassificationConfig(
            model_candidates=("lr",), include_elastic_net_model=False, include_rf_model=False,
            include_knn_model=False, include_svm_linear_model=False, include_dlda_model=False,
            include_nb_model=False, runtime_containment_enabled=False,
            stage2_ratio_augmentation_enabled=False, conformal_enabled=False,
        ),
        dist_config=DistributionFitterConfig(use_lrt=False, use_cv=False, compute_dip=False),
    )
    options.update(changes)
    return DFFSConfig(**options)


def assert_requests(calls, labels, context, seed, ratio=10.):
    """Reconstruct exact unchanged sampling RNG independently of production code."""
    rng = np.random.default_rng(seed)
    assert len(calls) == 3
    for (child, request, plan), positive in zip(calls, np.unique(labels)):
        positives = np.flatnonzero(labels == positive)
        negatives = np.flatnonzero(labels != positive)
        cap = max(len(positives), round(len(positives) * ratio))
        if len(negatives) > cap:
            negatives = rng.choice(negatives, size=cap, replace=False)
        expected = np.concatenate([positives, negatives])
        rng.shuffle(expected)
        np.testing.assert_array_equal(request["source_row_indices"], expected)
        np.testing.assert_array_equal(request["y"], labels[expected])
        np.testing.assert_array_equal(request["binary_y"], (labels[expected] == positive).astype(int))
        assert request["positive_class"] == positive and request["seed"] == seed
        assert child.row_ids == context.take(expected).row_ids
        assert plan.resolved_plan.context_fingerprint == child.fingerprint
        for train, validation in plan.index_pairs():
            assert set(np.asarray(request["binary_y"])[list(train)]) == {0, 1}
            assert set(np.asarray(request["binary_y"])[list(validation)]) == {0, 1}
            assert not set(np.array(child.patient_ids)[list(train)]) & set(np.array(child.patient_ids)[list(validation)])


def complete(payload, backend, calibrated=True, expected_k=3):
    evidence = payload["ova_scoring"]
    assert evidence["status"] == "complete" and evidence["selection_completed"]
    assert evidence["conditioning_scope"] == "opaque_full_fit_class_relevance_and_full_subset_scaling"
    assert evidence["reliability_scope"] == "training_class_subset_predictions_not_oof"
    assert evidence["completed_classes"] == 3
    assert evidence["completed_calibrations"] == (3 if calibrated else 0)
    assert len(evidence["class_records"]) == 3
    for record in evidence["class_records"]:
        assert record["status"] == "complete"
        if calibrated:
            assert record["calibrator_fit_attempted"] and record["calibrator_fit_returned"]
            assert record["validated_members"] == expected_k
            assert record["internally_completed_folds"] == expected_k
            assert record["prediction_attempted"] and record["prediction_returned"] and record["prediction_validated"]
            assert record["scaler_attempted"] == record["scaler_returned"] == (backend == "elastic_net_lr")
            assert record["plan"]["expected_n_splits"] == expected_k
            assert record["raw_reliability"] == pytest.approx(max(0., 1. - min(1., record["brier"] / .25)))
            assert record["effective_reliability"] == pytest.approx(max(.15, record["raw_reliability"]))
        else:
            assert record["request"] is None and record["plan"] is None
            assert not record["scaler_attempted"] and not record["calibrator_fit_attempted"]
            assert not record["prediction_attempted"] and record["validated_members"] == 0
    return evidence


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
@pytest.mark.parametrize("calibrated", [False, True])
def test_actual_pipeline_calibration_modes_and_method_seed(monkeypatch, backend, execution, calibrated):
    X, y, context = case(groups=30)
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(
        backend, fs_ova_enable_calibration=calibrated,
        fs_method_timeout_seconds=0 if execution == "sequential" else 60,
    ))
    built, original = [], owner._build_feature_selector
    def build(**kwargs):
        selector = original(**kwargs)
        built.append(selector)
        return selector
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    owner.run(X, y, dataset_name="ova-caller", seed=353,
              resampling_context=context, capture_diagnostics=True)
    selector = next(s for s in built if getattr(s, "selection_result_", None) is not None)
    payload = selector.selection_result_.method_results[METHOD]
    evidence = complete(payload, backend, calibrated)
    assert METHOD not in selector.resampling_diagnostics_["excluded_methods"]
    if calibrated:
        seed = selector._derive_method_seed(METHOD)
        assert seed != selector.random_state
        for record in evidence["class_records"]:
            assert record["request"]["seed"] == seed
            child = selector._resampling_context.take(record["subset_positions"])
            assert record["plan"]["context_fingerprint"] == child.fingerprint
    if execution != "sequential":
        assert payload["execution_provenance"]["backend"] == "process"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("label_type", ["str", "int", "float"])
def test_actual_class_sampling_preserves_original_and_derived_targets(backend, label_type):
    X, y, context = case(label_type=label_type)
    # Unequal class populations, each class still spans many protected groups.
    keep = np.flatnonzero((np.arange(len(y)) % 3 != 2) | (np.arange(len(y)) < 30))
    X, y, context = X[keep], y[keep], context.take(keep)
    selector = instance(backend, ova_negative_ratio=1.)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    complete(result.method_results[METHOD], backend)
    assert_requests(calls, y, context, selector._derive_method_seed(METHOD), ratio=1.)
    assert any(len(request["y"]) < len(y) for _, request, _ in calls)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("calibrated", [False, True])
def test_fractional_classification_targets_rejected_before_calibration(monkeypatch, backend, calibrated):
    from sklearn.calibration import CalibratedClassifierCV
    X, y, context = case(label_type="float")
    y = y + .25
    calls = []
    def forbidden(*args, **kwargs):
        pytest.fail("fractional classification target reached calibrator")
    monkeypatch.setattr(CalibratedClassifierCV, "fit", forbidden)
    with pytest.raises(ResamplingContractError, match="binary or multiclass classification target") as caught:
        fit(instance(backend, ova_enable_calibration=calibrated), X, y, context,
            provider_for(context, y, calls))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert calls == []


class ObservedOvaSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        import sklearn.calibration as calibration
        original_sigmoid_fit = calibration._SigmoidCalibration.fit
        in_worker = method_name == METHOD and os.getpid() != getattr(self, "parent_pid", os.getpid())
        mutation = getattr(self, "worker_mutation", "") if in_worker else ""
        if mutation == "context":
            del self._resampling_context
        elif mutation == "provider":
            del self._resampling_plan_provider
        elif mutation == "labels":
            y = np.roll(y, 1)
        elif mutation == "options":
            self.ova_calibration_cv = True
        elif mutation in {"provider_error", "plan"}:
            original_provider = self._resampling_plan_provider
            def broken_provider(**request):
                if mutation == "provider_error":
                    raise RuntimeError("worker-ova-provider-origin")
                return replace(original_provider(**request), fingerprint="worker-forgery")
            broken_provider.supports_source_row_indices = True
            self._resampling_plan_provider = broken_provider
        elif mutation == "calibrator":
            self.test_sigmoid_calls = 0
            def broken_sigmoid(estimator, *args, **kwargs):
                self.test_sigmoid_calls += 1
                if self.test_sigmoid_calls == 4:
                    raise RuntimeError("worker-ova-sigmoid-origin")
                return original_sigmoid_fit(estimator, *args, **kwargs)
            calibration._SigmoidCalibration.fit = broken_sigmoid
        try:
            return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)
        finally:
            calibration._SigmoidCalibration.fit = original_sigmoid_fit

    def _ova_ensemble_selection(self, *args, **kwargs):
        result, scores = super()._ova_ensemble_selection(*args, **kwargs)
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_worker_returns_class_evidence_and_reaps_child(monkeypatch, backend, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(backend, ObservedOvaSelector, method_timeout_seconds=60)
    selector.parent_pid = os.getpid()
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results[METHOD]
    complete(payload, backend)
    assert calls == [] and payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    assert not any(c.pid == payload["test_worker_pid"] for c in mp.active_children())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "labels", "options", "provider_error", "plan", "calibrator"])
def test_worker_only_failure_propagates_without_reliability_fallback(monkeypatch, backend, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(backend, ObservedOvaSelector, method_timeout_seconds=60)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    children_before = {c.pid for c in mp.active_children()}
    with pytest.raises(ResamplingContractError) as caught:
        fit(selector, X, y, context)
    diagnostics = caught.value.diagnostics
    assert diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None and callable(selector._resampling_plan_provider)
    assert selector.ova_calibration_cv == 3
    assert {c.pid for c in mp.active_children()} <= children_before
    if mutation == "calibrator":
        assert diagnostics["exception_type"] == "RuntimeError"
        assert diagnostics["message"] == "worker-ova-sigmoid-origin"
        evidence = diagnostics["ova_scoring"]
        assert evidence["completed_calibrations"] == 1
        prior, failed = evidence["class_records"]
        assert prior["prediction_validated"] and prior["validated_members"] == 3
        assert failed["calibrator_fit_attempted"] and not failed["calibrator_fit_returned"]
        assert failed["internally_completed_folds"] is None
        assert not failed["prediction_attempted"] and failed["raw_reliability"] is None
        assert not evidence["selection_completed"]
    if mutation == "provider_error":
        assert diagnostics["exception_type"] == "RuntimeError"
        assert diagnostics["message"] == "worker-ova-provider-origin"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("input_mode", ["numeric", "raw", "raw_grouped"])
def test_actual_nested_factory_maps_binary_plans_and_ignores_heldout_labels(backend, input_mode):
    X, y, context = case(groups=24)
    rows, train, validation = np.arange(60)[::-1], np.arange(45)[::-1], np.arange(45, 60)
    grouped = input_mode == "raw_grouped"
    names = tuple(f"f{i}" for i in range(X.shape[1]))
    cfg = config(backend, selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical", fs_correlation_mode="grouped" if grouped else "legacy")
    def factory_for(labels, calls, scope_rows=rows, parent_provider=None):
        raw = None
        if input_mode != "numeric":
            raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, labels, seed=353,
                context=context, feature_names=names, dataset_name="ova-raw").bind(scope_rows)
        selector = raw.new_selector() if raw is not None else instance(backend)
        return FoldCandidateFactory(selector, X[scope_rows], labels[scope_rows], 2,
            feature_ids=names if grouped else None, input_provider=raw,
            resampling_context=context.take(scope_rows), resampling_policy="group",
            resampling_plan_provider=parent_provider or provider_for(context.take(rows), labels[rows], calls))
    calls = []
    factory = factory_for(y, calls)
    prepared, _, _, upstream = factory._library(train, validation)
    assert (upstream is not None) == (input_mode != "numeric")
    payload = prepared.method_results[METHOD][0]
    evidence = complete(payload, backend)
    assert len(calls) == 3
    for record, (child, request, plan) in zip(evidence["class_records"], calls):
        mapped = train[list(record["subset_positions"])]
        np.testing.assert_array_equal(request["source_row_indices"], mapped)
        np.testing.assert_array_equal(request["y"], y[rows[mapped]])
        assert child.row_ids == context.take(rows[mapped]).row_ids
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
    # A second real factory performs a child fit in two complete patient groups:
    # requested calibration K becomes 2, independently for all three classes.
    local, local_validation = np.arange(6)[::-1], np.arange(6, len(train))
    nested = factory_for(y, calls, rows[train], factory._fold_provider(train))
    nested_prepared, _, _, _ = nested._library(local, local_validation)
    nested_evidence = complete(nested_prepared.method_results[METHOD][0], backend, expected_k=2)
    assert len(calls) == 6
    for record, (child, request, plan) in zip(nested_evidence["class_records"], calls[3:]):
        mapped = train[local[list(record["subset_positions"])]]
        np.testing.assert_array_equal(request["source_row_indices"], mapped)
        np.testing.assert_array_equal(request["y"], y[rows[mapped]])
        assert child.row_ids == context.take(rows[mapped]).row_ids
        assert request["n_splits"] == 2 and request["n_repeats"] == 1
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
    changed = y.copy()
    heldout = np.setdiff1d(np.arange(len(y)), rows[train])
    changed[heldout] = np.roll(changed[heldout], 1)
    assert np.any(changed[heldout] != y[heldout])
    other_calls = []
    other, _, _, _ = factory_for(changed, other_calls)._library(train, validation)
    other_payload = other.method_results[METHOD][0]
    np.testing.assert_array_equal(other_payload["selected_indices"], payload["selected_indices"])
    assert [plan.fingerprint for _, _, plan in other_calls] == [plan.fingerprint for _, _, plan in calls[:3]]
    assert other_payload["ova_class_calibration_reliability"] == payload["ova_class_calibration_reliability"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad", ["rows", "labels", "context", "options"])
def test_raw_boundary_rejected_before_upstream_fit(monkeypatch, backend, bad):
    X, y, context = case()
    cfg = config(backend, selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical")
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=353, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="ova-bad").bind(np.arange(len(y)))
    selector = raw.new_selector()
    raw_type, original_new = type(raw), type(raw).new_selector
    def forbidden_fit(*args, **kwargs):
        pytest.fail("invalid OVA raw contract reached upstream fit")
    monkeypatch.setattr(raw_type, "fit", forbidden_fit)
    if bad == "options":
        def invalid_new(self):
            child = original_new(self)
            child.ova_calibration_cv = True
            return child
        monkeypatch.setattr(raw_type, "new_selector", invalid_new)
    with pytest.raises(ResamplingContractError) as caught:
        factory = FoldCandidateFactory(selector, X, np.roll(y, 1) if bad == "labels" else y, 2,
            resampling_context=replace(context, row_ids=tuple(reversed(context.row_ids))) if bad == "context" else context,
            resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(context, y))
        factory._library([0., 2.] if bad == "rows" else np.arange(54), np.arange(54, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_infeasible_class_calibration_survives_portfolio_and_maqc(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    context = replace(context, patient_ids=tuple(f"p{i // 36}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(X.shape[1]))
                  for name in (METHOD, "legacy_consensus")}
    train, validation = np.arange(54), np.arange(54, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *a, **k: pytest.fail("infeasible OVA child reached classifier"),
        fold_candidate_factory=factory)
    with pytest.raises(ResamplingContractError) as caught:
        if path == "racing":
            runtime_race_candidates(X, y, candidates, **callbacks, runtime_racing_enabled=True,
                runtime_racing_mode="single_stage", runtime_racing_proxy_splits=1, runtime_racing_keep_fraction=1,
                runtime_racing_min_candidates=1, runtime_racing_runtime_weight=0, runtime_racing_stages=1,
                runtime_racing_confidence_bound="none", runtime_racing_delta=.1)
        elif path == "main":
            evaluate_candidate_library(X, y, candidates, **callbacks, augment_training_data_fn=None,
                use_robust_oracle=False, complexity_use_runtime_penalty=False)
        else:
            owner = DistributionFeatureSelectionPipeline(config(enable_maqc_pairing=True,
                maqc_pairing_method_sets=((METHOD,), ("anova_f",)), maqc_pairing_method_set_names=(METHOD, "must-not-hide")))
            observed = []
            def evaluate(**kwargs):
                observed.append(kwargs["candidate_name"])
                return factory._library(train, validation)
            monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
            try:
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=353,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally:
                assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("bad", [[True, 2], [0., 2.], ["0", "2"], [0, 0], [-1, 2]])
def test_numeric_factory_rejects_invalid_maps_before_provider(role, bad):
    X, y, context = case()
    calls = []
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y, calls))
    with pytest.raises(ResamplingContractError) as caught:
        if role == "nested":
            factory._fold_provider(np.arange(54))(
                y=y[:2], binary_y=(1, 0), positive_class=y[0], purpose=PURPOSE,
                n_splits=2, n_repeats=1, stratified=True, shuffle=True, seed=353,
                source_row_indices=bad,
            )
        else:
            factory._library(bad if role == "train" else np.arange(54),
                             bad if role == "validation" else np.arange(54, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert calls == []


@pytest.mark.parametrize("corruption", ["original", "binary", "positive", "positive_type", "rows"])
def test_two_level_provider_rejects_dual_target_corruption_before_root(corruption):
    X, y, context = case(label_type="int")
    calls = []
    rows = np.arange(60)[::-1]
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y, calls))
    child = FoldCandidateFactory(instance(), X[rows], y[rows], 2, resampling_context=context.take(rows),
        resampling_policy="group", resampling_plan_provider=factory._fold_provider(rows))
    local = np.arange(12)[::-1]
    request = dict(y=tuple(y[rows[local]]), binary_y=tuple(int(v == 11) for v in y[rows[local]]),
        positive_class=11, source_row_indices=local, purpose=PURPOSE, seed=353,
        n_splits=3, n_repeats=1, stratified=True, shuffle=True)
    if corruption == "original":
        request["y"] = tuple(np.roll(request["y"], 1))
    elif corruption == "binary":
        request["binary_y"] = tuple(1 - v for v in request["binary_y"])
    elif corruption == "positive":
        request["positive_class"] = 23
    elif corruption == "positive_type":
        request["positive_class"] = 11.0
    else:
        request["source_row_indices"] = np.roll(local, 1)
    with pytest.raises(ResamplingContractError) as caught:
        child._fold_provider(np.arange(len(rows)))(**request)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert calls == []


def test_mixed_original_label_and_ova_binary_plan_routing():
    X, y, context = case()
    selector = instance(enabled_methods=(METHOD, "iterative_redundancy_pruning"),
        iterative_pruning_max_rounds=1, iterative_pruning_class_pareto_prefilter_enabled=False)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    complete(result.method_results[METHOD], BACKENDS[0])
    ova_calls = [item for item in calls if item[1]["purpose"] == PURPOSE]
    other = [item for item in calls if item[1]["purpose"] != PURPOSE]
    assert_requests(ova_calls, y, context, selector._derive_method_seed(METHOD))
    assert len(other) == 1 and "binary_y" not in other[0][1]
    np.testing.assert_array_equal(other[0][1]["y"], y)
    assert other[0][1]["seed"] == selector._derive_method_seed("iterative_redundancy_pruning")
    assert other[0][1]["seed"] != ova_calls[0][1]["seed"]
    assert result.method_results["iterative_redundancy_pruning"]["iterative_scoring"]["selection_completed"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("calibrated", [False, True])
def test_failed_protected_then_iid_refit_resets_class_evidence(backend, calibrated):
    X, y, context = case(label_type="int")
    selector = instance(backend, ova_enable_calibration=calibrated)
    _, protected = fit(selector, X, y, context)
    complete(protected.method_results[METHOD], backend, calibrated)
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 2, resampling_policy="group",
                               resampling_plan_provider=provider_for(context, y))
    _, reset = selector.fit_transform(X, y, 2)
    _, fresh = instance(backend, ova_enable_calibration=calibrated).fit_transform(X, y, 2)
    assert not selector._ova_scoring_required
    assert "ova_scoring" not in reset.method_results[METHOD]
    np.testing.assert_array_equal(reset.method_results[METHOD]["selected_indices"],
                                  fresh.method_results[METHOD]["selected_indices"])
    assert reset.method_results[METHOD]["ova_class_calibration_reliability"] == fresh.method_results[METHOD]["ova_class_calibration_reliability"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_disabled_calibration_does_not_request_plan_or_fit_calibrator(monkeypatch, backend):
    from sklearn.calibration import CalibratedClassifierCV
    X, y, context = case()
    def forbidden(*args, **kwargs):
        pytest.fail("disabled OVA calibration performed calibration work")
    forbidden.supports_source_row_indices = True
    monkeypatch.setattr(CalibratedClassifierCV, "fit", forbidden)
    _, result = fit(instance(backend, ova_enable_calibration=False), X, y, context, forbidden)
    complete(result.method_results[METHOD], backend, calibrated=False)
