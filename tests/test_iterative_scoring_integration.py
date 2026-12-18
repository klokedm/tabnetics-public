"""Actual iterative caller/worker witnesses; full-fit conditioning remains opaque."""
from dataclasses import replace
import multiprocessing as mp
import os

import numpy as np
import pytest

from tabnetics.feature_selection import FeatureSelector, method_execution
from tabnetics.feature_selection import cv as scoring_cv
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection.scoring_plans import (
    ITERATIVE_METHOD_PURPOSES, require_iterative_request,
    require_matching_scoring_labels, scoring_child_context, require_joint_auc_request,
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

METHODS = tuple(ITERATIVE_METHOD_PURPOSES)


def case(groups=24, features=8):
    y = np.tile(np.array(["cold", "hot"]), groups)
    X = np.random.default_rng(352).normal(size=(len(y), features))
    X[:, 0] += (y == "hot") * 1.5
    context = FitResamplingContext(
        n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i // 2}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)),
    )
    return X, y, context


def provider_for(context, labels, calls=None, repeats=1):
    def provider(**request):
        purpose, rows = request["purpose"], request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        child_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], child_y, purpose)
        if purpose in ITERATIVE_METHOD_PURPOSES.values():
            require_iterative_request(request, "classification", 3, repeats)
        else:
            assert purpose == "joint_auc_tuning_cv"
            require_joint_auc_request(request)
        resolved = resolve_cv(
            child, request["y"], purpose=purpose, seed=request["seed"],
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request["shuffle"],
        )
        plan = materialize_scoring_plan(
            child, y=request["y"], purpose=purpose, index_pairs=resolved.index_pairs(),
            expected_n_splits=request["n_splits"] * request["n_repeats"],
        )
        if calls is not None:
            calls.append((child, dict(request), plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def instance(method, cls=FeatureSelector, **changes):
    options = dict(
        enabled_methods=(method,), selection_strategy="legacy_voting", random_state=352,
        n_bootstrap_iterations=1, method_timeout_seconds=0, method_max_rss_mb=0,
        parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_diversity_oracle=False, use_conformal_efficiency=False,
        diversity_oracle_mode="categorical", inner_cv_splits=3, inner_cv_repeats=1,
        eval_models_enabled=False, iterative_pruning_max_rounds=1,
        iterative_pruning_bounded_max_evaluations=2,
        iterative_pruning_bounded_use_cpss_overlay=False,
        iterative_pruning_class_pareto_prefilter_enabled=False,
    )
    options.update(changes)
    return cls(**options)


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(
        X, y, 2, resampling_context=context, resampling_policy=context.policy.kind,
        resampling_plan_provider=provider or provider_for(context, y, repeats=selector.inner_cv_repeats),
    )


def config(method, **changes):
    options = dict(
        random_seed=352, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=(method,), selection_strategy="legacy_voting", fs_correlation_threshold=1.,
        fs_inner_cv_splits=3, fs_inner_cv_repeats=1, use_rank_prefilter=False,
        prefilter_union_enabled=False, screening_enabled=False, folding_method="none",
        apply_cdf_transform=False, max_dist_features=8, multimodal_fallback="none",
        eval_models_enabled=False, use_stability_oracle=False, use_complexity_oracle=False,
        use_robust_oracle=False, use_diversity_oracle=False, fs_use_conformal_efficiency=False,
        fs_iterative_pruning_max_rounds=1, fs_iterative_pruning_bounded_max_evaluations=2,
        fs_iterative_pruning_bounded_use_cpss_overlay=False,
        fs_iterative_pruning_class_pareto_prefilter_enabled=False,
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


def complete(payload, method, expected_assignments, plan=None):
    e = payload["iterative_scoring"]
    assert e["method"] == method and e["purpose"] == ITERATIVE_METHOD_PURPOSES[method]
    assert e["status"] == "complete" and e["selection_completed"]
    assert e["attempted_subsets"] == e["completed_subsets"] > 0
    expected = e["completed_subsets"] * expected_assignments
    assert e["fold_callback_attempts"] == e["fold_callback_returns"] == e["validated_fold_scores"] == expected
    assert not e["conformal_diagnostic_executed"] and not e["multimodel_executed"]
    if plan is not None:
        assert e["plan"]["plan_fingerprint"] == plan.fingerprint
    for record in e["evaluated_subsets"]:
        assert record["completed"] and len(record["folds"]) == expected_assignments
        assert all(f["attempted"] and f["returned"] and f["validated"] for f in record["folds"])
        assert record["score"] == pytest.approx(np.mean([f["score"] for f in record["folds"]]))
        if plan is not None:
            assert [f["split_fingerprint"] for f in record["folds"]] == [s.fingerprint for s in plan.resolved_plan.splits]
    if not e["final_selection_scored"]:
        assert e["final_selection_score"] is None
    return e


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
def test_actual_pipeline_rows_seed_and_complete_scoring(monkeypatch, method, execution):
    X, y, context = case(groups=30)
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(
        method, fs_method_timeout_seconds=0 if execution == "sequential" else 60,
    ))
    built, original = [], owner._build_feature_selector
    def build(**kwargs):
        selector = original(**kwargs)
        built.append(selector)
        return selector
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    owner.run(X, y, dataset_name="iterative-caller", seed=352,
              resampling_context=context, capture_diagnostics=True)
    selector = next(s for s in built if getattr(s, "selection_result_", None) is not None)
    payload = selector.selection_result_.method_results[method]
    e = complete(payload, method, 3)
    assert e["request"]["seed"] == selector._derive_method_seed(method) != selector.random_state
    assert e["plan"]["context_fingerprint"] == selector._resampling_context.fingerprint
    assert method not in selector.resampling_diagnostics_["excluded_methods"]
    if execution != "sequential":
        assert payload["execution_provenance"]["backend"] == "process"


class ObservedIterativeSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        if method_name in METHODS and os.getpid() != getattr(self, "parent_pid", os.getpid()):
            mutation = getattr(self, "worker_mutation", "")
            if mutation == "context":
                del self._resampling_context
            elif mutation == "provider":
                del self._resampling_plan_provider
            elif mutation == "labels":
                y = y[::-1].copy()
            elif mutation == "options":
                self.inner_cv_repeats = True
            elif mutation == "plan":
                original = self._resampling_plan_provider
                def bad(**request):
                    return replace(original(**request), fingerprint="worker-forgery")
                self._resampling_plan_provider = bad
        return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)

    def _strict_iterative_fold_score(self, *args):
        self.test_fold_calls = getattr(self, "test_fold_calls", 0) + 1
        corrupt = (getattr(self, "worker_mutation", "") == "scorer"
                   and os.getpid() != self.parent_pid and self.test_fold_calls == 2)
        original = scoring_cv.roc_auc_score
        def broken_auc(*a, **kwargs):
            raise RuntimeError("worker-iterative-auc-origin")
        if corrupt:
            scoring_cv.roc_auc_score = broken_auc
        try:
            return super()._strict_iterative_fold_score(*args)
        finally:
            scoring_cv.roc_auc_score = original

    def _iterative_redundancy_pruning_core(self, *args, **kwargs):
        result, scores = super()._iterative_redundancy_pruning_core(*args, **kwargs)
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_worker_returns_complete_evidence(monkeypatch, method, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(method, ObservedIterativeSelector, method_timeout_seconds=60)
    selector.parent_pid = os.getpid()
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results[method]
    assert calls == [] and payload["test_worker_pid"] != os.getpid()
    plan = provider_for(context, y)(**dict(payload["iterative_scoring"]["request"], y=y))
    complete(payload, method, 3, plan)
    assert payload["execution_provenance"]["backend"] == "process"
    assert not any(c.pid == payload["test_worker_pid"] for c in mp.active_children())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "labels", "options", "plan", "scorer"])
def test_process_only_corruption_reaches_parent(monkeypatch, method, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(method, ObservedIterativeSelector, method_timeout_seconds=60)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    children_before = {c.pid for c in mp.active_children()}
    with pytest.raises(ResamplingContractError) as caught:
        fit(selector, X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == ITERATIVE_METHOD_PURPOSES[method]
    assert selector._resampling_context is not None and callable(selector._resampling_plan_provider)
    assert selector.inner_cv_repeats == 1
    np.testing.assert_array_equal(y, case()[1])
    assert {c.pid for c in mp.active_children()} <= children_before
    if mutation == "scorer":
        d = caught.value.diagnostics
        assert d["exception_type"] == "RuntimeError" and d["message"] == "worker-iterative-auc-origin"
        e = d["iterative_scoring"]
        assert e["fold_callback_attempts"] == 2
        assert e["fold_callback_returns"] == e["validated_fold_scores"] == 1
        assert e["completed_subsets"] == 0
        assert e["evaluated_subsets"][0]["score"] is None
        assert not e["evaluated_subsets"][0]["folds"][-1]["returned"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("raw_input", [False, True])
def test_actual_factory_nested_rows_repeats_and_heldout_labels(method, raw_input):
    X, y, context = case(groups=30)
    rows, train, validation = np.arange(52)[::-1], np.arange(40)[::-1], np.arange(40, 52)
    cfg = config(method, selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical", fs_inner_cv_repeats=2)
    def factory_for(labels, calls):
        raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, labels, seed=352, context=context,
            feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="iterative-raw").bind(rows) if raw_input else None
        selector = raw.new_selector() if raw_input else instance(method, inner_cv_repeats=2)
        return FoldCandidateFactory(selector, X[rows], labels[rows], 2,
            resampling_context=context.take(rows), resampling_policy="group", input_provider=raw,
            resampling_plan_provider=provider_for(context.take(rows), labels[rows], calls, repeats=2))
    calls = []
    factory = factory_for(y, calls)
    prepared, _, _, upstream = factory._library(train, validation)
    assert (upstream is not None) == raw_input
    assert len(calls) == 1 and calls[0][0].row_ids == context.take(rows[train]).row_ids
    payload = prepared.method_results[method][0]
    complete(payload, method, 6, calls[0][2])
    assert calls[0][1]["n_splits"] == 3 and calls[0][1]["n_repeats"] == 2
    local = np.arange(4)[::-1]
    nested_rows = rows[train[local]]
    nested_selector = instance(method, inner_cv_repeats=2)
    nested_provider = factory._fold_provider(train)
    def request_nested(**request):
        return nested_provider(**request, source_row_indices=local)
    _, nested_result = fit(nested_selector, X[nested_rows], y[nested_rows], context.take(nested_rows), request_nested)
    assert calls[-1][0].row_ids == context.take(nested_rows).row_ids
    assert calls[-1][1]["n_splits"] == 2 and calls[-1][1]["n_repeats"] == 2
    complete(nested_result.method_results[method], method, 4, calls[-1][2])
    changed = y.copy()
    heldout = np.setdiff1d(np.arange(len(y)), rows[train])
    changed[heldout] = np.where(changed[heldout] == "hot", "cold", "hot")
    other_calls = []
    other, _, _, _ = factory_for(changed, other_calls)._library(train, validation)
    assert other_calls[0][2].fingerprint == calls[0][2].fingerprint
    np.testing.assert_array_equal(other.method_results[method][0]["selected_indices"], payload["selected_indices"])
    assert [r["score"] for r in other.method_results[method][0]["iterative_scoring"]["evaluated_subsets"]] == [r["score"] for r in payload["iterative_scoring"]["evaluated_subsets"]]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bad", ["rows", "labels", "context", "options"])
def test_raw_boundary_rejected_before_upstream_fit(monkeypatch, method, bad):
    X, y, context = case()
    cfg = config(method, selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical")
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=352, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="iterative-bad").bind(np.arange(len(y)))
    selector = raw.new_selector()
    raw_type, original_new = type(raw), type(raw).new_selector
    def forbidden_fit(*args, **kwargs):
        pytest.fail("invalid raw contract reached upstream fit")
    monkeypatch.setattr(raw_type, "fit", forbidden_fit)
    if bad == "options":
        def invalid_new(self):
            selector = original_new(self)
            selector.inner_cv_repeats = True
            return selector
        monkeypatch.setattr(raw_type, "new_selector", invalid_new)
    with pytest.raises(ResamplingContractError) as caught:
        factory = FoldCandidateFactory(selector, X, y[::-1] if bad == "labels" else y, 2,
            resampling_context=replace(context, row_ids=tuple(reversed(context.row_ids))) if bad == "context" else context,
            resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(context, y))
        factory._library([0., 2.] if bad == "rows" else np.arange(36), np.arange(36, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == ITERATIVE_METHOD_PURPOSES[method]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_infeasible_child_error_survives_portfolio_and_maqc(monkeypatch, method, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    context = replace(context, patient_ids=tuple(f"p{i // 24}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(method), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(X.shape[1]))
                  for name in (method, "legacy_consensus")}
    train, validation = np.arange(36), np.arange(36, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *a, **k: pytest.fail("infeasible child reached classifier"),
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
            owner = DistributionFeatureSelectionPipeline(config(method, enable_maqc_pairing=True,
                maqc_pairing_method_sets=((method,), ("anova_f",)), maqc_pairing_method_set_names=(method, "must-not-hide")))
            observed = []
            def evaluate(**kwargs):
                observed.append(kwargs["candidate_name"])
                return factory._library(train, validation)
            monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
            try:
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=352,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally:
                assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == ITERATIVE_METHOD_PURPOSES[method]


def test_mixed_variants_and_joint_adapter_keep_separate_seeds_and_sessions():
    X, y, context = case()
    selector = instance(METHODS[0], enabled_methods=(*METHODS, "joint_auc_l1"))
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    assert len(calls) == 3
    plans = {request["purpose"]: plan for _, request, plan in calls}
    assert set(plans) == {*ITERATIVE_METHOD_PURPOSES.values(), "joint_auc_tuning_cv"}
    evidence = []
    for method in METHODS:
        e = complete(result.method_results[method], method, 3, plans[ITERATIVE_METHOD_PURPOSES[method]])
        assert e["request"]["seed"] == selector._derive_method_seed(method)
        evidence.append(e)
    assert evidence[0]["request"]["seed"] != evidence[1]["request"]["seed"]
    assert evidence[0]["plan"]["plan_fingerprint"] != evidence[1]["plan"]["plan_fingerprint"]
    assert result.method_results["joint_auc_l1"]["joint_auc_scoring"]["completed_candidates"] == 6


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("bad", [[True, 2], [0., 2.], ["0", "2"], [0, 0], [-1, 2]])
def test_numeric_factory_rejects_lossy_or_invalid_row_maps(method, role, bad):
    X, y, context = case()
    calls = []
    factory = FoldCandidateFactory(instance(method), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y, calls))
    with pytest.raises(ResamplingContractError) as caught:
        if role == "nested":
            factory._fold_provider(np.arange(36))(
                y=y[:2], purpose=ITERATIVE_METHOD_PURPOSES[method], n_splits=2,
                n_repeats=1, stratified=True, shuffle=True, seed=352, source_row_indices=bad,
            )
        else:
            factory._library(bad if role == "train" else np.arange(36),
                             bad if role == "validation" else np.arange(36, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == ITERATIVE_METHOD_PURPOSES[method]
    assert calls == []


@pytest.mark.parametrize("method", METHODS)
def test_failed_then_iid_refit_clears_required_scoring_state(method):
    X, y, context = case()
    y = (y == "hot").astype(int)  # Legacy score path has numeric-label assumptions.
    selector = instance(method)
    _, protected = fit(selector, X, y, context)
    complete(protected.method_results[method], method, 3)
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 2, resampling_policy="group",
                               resampling_plan_provider=provider_for(context, y))
    _, reset = selector.fit_transform(X, y, 2)
    _, fresh = instance(method).fit_transform(X, y, 2)
    assert not selector._iterative_scoring_required
    assert "iterative_scoring" not in reset.method_results[method]
    np.testing.assert_array_equal(reset.method_results[method]["selected_indices"],
                                  fresh.method_results[method]["selected_indices"])
