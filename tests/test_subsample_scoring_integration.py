"""Actual protected subsample holdout callers; training draws remain row sampling."""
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
    resolve_cv, materialize_scoring_plan, resolve_holdout, materialize_scoring_holdout,
)

from tabnetics.feature_selection import stability_base, cv as scoring_cv

METHOD = "stability_subsample"
PURPOSE = "subsample_loss_holdout"
DELEGATED = "subspace_stability"
NATIVE = {"tigress_stability": stability_base.TigressStability,
          "decorrelated_stability": stability_base.DecorrelatedStability,
          "cluster_stability": stability_base.ClusterStability}


def config(method="stability_subsample", **changes):
    options = dict(
        random_seed=355, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=(method,), selection_strategy="legacy_voting", fs_correlation_threshold=1.,
        fs_inner_cv_splits=3, fs_inner_cv_repeats=1, use_rank_prefilter=False,
        prefilter_union_enabled=False, screening_enabled=False, folding_method="none",
        apply_cdf_transform=False, max_dist_features=8, multimodal_fallback="none",
        eval_models_enabled=False, use_stability_oracle=False, use_complexity_oracle=False,
        use_robust_oracle=False, use_diversity_oracle=False, fs_use_conformal_efficiency=False,
        fs_stability_use_loss_guided_validation=True, fs_stability_validation_fraction=.3,
        fs_stability_validation_min_samples=2,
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



def case(groups=80, features=8):
    y = np.tile(np.array([0, 1]), groups)
    X = np.random.default_rng(355).normal(size=(len(y), features))
    X[:, 0] += y * 2.
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i // 2}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def instance(method=METHOD, cls=FeatureSelector, **changes):
    options = dict(enabled_methods=(method,), selection_strategy="legacy_voting", random_state=355,
        n_bootstrap_iterations=2, method_timeout_seconds=0, method_max_rss_mb=0,
        parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_diversity_oracle=False, use_conformal_efficiency=False,
        diversity_oracle_mode="categorical", inner_cv_splits=3, inner_cv_repeats=1,
        eval_models_enabled=False, stability_use_loss_guided_validation=True,
        stability_validation_fraction=.3, stability_validation_min_samples=2)
    options.update(changes)
    return cls(**options)


def provider_for(context, labels, calls=None):
    def provider(**request):
        purpose, rows = request["purpose"], request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        original_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], original_y, purpose)
        if purpose == PURPOSE:
            assert rows is not None and len(rows) == len(set(rows))
            assert request["expected_n_splits"] == 1
            assert "n_repeats" not in request
            assert request["origin_method"] in {METHOD, DELEGATED, *NATIVE}
            shift = 2 * request["round_index"] + request["half_index"]
            assert request["sparse_seed"] == (request["method_seed"] + shift) % (2**32)
            assert request["holdout_seed"] == request["seed"] == (request["method_seed"] + 101 + shift) % (2**32)
            assert request["scorer_seed"] == request["method_seed"]
            n_val = min(max(1, max(request["validation_min_samples"], round(request["validation_fraction"] * len(rows)))), len(rows) - 2)
            assert request["requested_n_validation"] == n_val
            resolved = resolve_holdout(child, original_y, purpose=purpose,
                seed=request["seed"], test_size=n_val / len(rows))
            plan = materialize_scoring_holdout(child, y=original_y, purpose=purpose,
                index_pairs=resolved.index_pairs())
        else:
            assert purpose == "iterative_pruning_cv"
            resolved = resolve_cv(child, original_y, purpose=purpose, seed=request["seed"],
                n_splits=request["n_splits"], n_repeats=request["n_repeats"],
                stratified=request["stratified"], shuffle=request["shuffle"])
            plan = materialize_scoring_plan(child, y=original_y, purpose=purpose,
                index_pairs=resolved.index_pairs(), expected_n_splits=request["n_splits"] * request["n_repeats"])
        if calls is not None:
            calls.append((child, dict(request), plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(X, y, 2, resampling_context=context,
        resampling_policy=context.policy.kind, resampling_plan_provider=provider or provider_for(context, y))


def complete(payload, context, y, method, seed, rounds=2, calls=None):
    evidence = payload["subsample_scoring"]
    assert evidence["origin_method"] == method and evidence["method_seed"] == seed
    assert evidence["status"] == "completed" and evidence["selection_completed"]
    assert evidence["path"] == "protected_subsample"
    assert evidence["scheduled_tasks"] == evidence["completed_sparse_fits"] == evidence["completed_scores"] == 2 * rounds
    records = evidence["half_records"]
    assert len(records) == 2 * rounds
    rng = np.random.default_rng(seed)
    for ordinal, record in enumerate(records):
        i, j = divmod(ordinal, 2)
        if j == 0:
            subset = rng.choice(np.arange(len(y)), size=round(.5 * len(y)), replace=False)
            remaining = np.ones(len(y), dtype=bool)
            remaining[subset] = False
            halves = (subset, np.flatnonzero(remaining))
        rows = halves[j]
        assert record["round_index"] == i and record["half_index"] == j
        np.testing.assert_array_equal(record["source_row_indices"], rows)
        np.testing.assert_array_equal(record["original_labels"], y[rows])
        assert record["sparse_fit_attempted"] and record["sparse_fit_returned"] and record["sparse_fit_validated"]
        assert record["score_attempted"] and record["score_returned"] and record["score_validated"]
        assert np.isfinite(record["validation_score"])
        request = record["request"]
        assert request["origin_method"] == method and request["method_seed"] == seed
        plan = provider_for(context, y)(**request) if calls is None else calls[ordinal][2]
        assert plan.expected_n_splits == 1
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
        assert record["plan"]["context_fingerprint"] == context.take(rows).fingerprint
        (train, valid), = plan.index_pairs()
        expected_train, expected_valid = rows[list(train)], rows[list(valid)]
        np.testing.assert_array_equal(record["fit_indices"], expected_train)
        np.testing.assert_array_equal(record["validation_indices"], expected_valid)
        assert len(expected_train) >= 3 and len(expected_valid) >= 2
        assert not set(np.array(context.patient_ids)[expected_train]) & set(np.array(context.patient_ids)[expected_valid])
    return evidence


@pytest.mark.parametrize("method", [METHOD, DELEGATED])
@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
def test_actual_pipeline_resolves_single_half_scope_holdouts(monkeypatch, method, execution):
    X, y, context = case()
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(method,
        fs_method_timeout_seconds=0 if execution == "sequential" else 60))
    built, original = [], owner._build_feature_selector
    def build(**kwargs):
        selector = original(**kwargs)
        built.append(selector)
        return selector
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    owner.run(X, y, dataset_name="subsample-caller", seed=355,
              resampling_context=context, capture_diagnostics=True)
    selector = next(s for s in built if getattr(s, "selection_result_", None) is not None)
    payload = selector.selection_result_.method_results[method]
    child = selector._resampling_context
    child_y = y[[int(row[1:]) for row in child.row_ids]]
    complete(payload, child, child_y, method, selector._derive_method_seed(method), rounds=max(2, selector.n_bootstrap_iterations))
    assert method not in selector.resampling_diagnostics_["excluded_methods"]
    assert selector._derive_method_seed(method) != selector.random_state
    if execution != "sequential":
        assert payload["execution_provenance"]["backend"] == "process"


@pytest.mark.parametrize("method", NATIVE)
def test_actual_native_paths_are_admitted_with_explicit_no_holdout_work(method):
    X, y, context = case()
    X[:, 1] = X[:, 0] + .01 * X[:, 1]
    calls = []
    selector = instance(method)
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results[method]
    evidence = payload["subsample_scoring"]
    assert evidence["origin_method"] == method
    assert evidence["method_seed"] == selector._derive_method_seed(method)
    assert evidence["path"] == "native_training_only"
    assert evidence["completed_scores"] == 0 and evidence["half_records"] == []
    assert calls == []
    assert len(payload["selected_indices"]) > 0
    assert method not in selector.resampling_diagnostics_["excluded_methods"]


@pytest.mark.parametrize("method", NATIVE)
def test_actual_public_wrapper_fallback_retains_origin_seed_and_scores(monkeypatch, method):
    X, y, context = case()
    native_calls = []
    def empty_native(self, *args, **kwargs):
        native_calls.append(self.random_state)
        return {}, {}
    monkeypatch.setattr(NATIVE[method], "run", empty_native)
    selector = instance(method)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    seed = selector._derive_method_seed(method)
    assert native_calls == [seed]
    assert seed != selector._derive_method_seed(METHOD)
    complete(result.method_results[method], context, y, method, seed, calls=calls)
    assert len(calls) == 4


class ObservedSubsampleSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        original_auc = scoring_cv.roc_auc_score
        child = method_name in {METHOD, DELEGATED} and os.getpid() != getattr(self, "parent_pid", os.getpid())
        mutation = getattr(self, "worker_mutation", "") if child else ""
        if mutation == "context":
            del self._resampling_context
        elif mutation == "provider":
            del self._resampling_plan_provider
        elif mutation == "plan":
            original_provider = self._resampling_plan_provider
            def corrupt(**request):
                return replace(original_provider(**request), fingerprint="worker-forgery")
            corrupt.supports_source_row_indices = True
            self._resampling_plan_provider = corrupt
        elif mutation == "score":
            self.test_auc_calls = 0
            def broken_auc(*args, **kwargs):
                self.test_auc_calls += 1
                if self.test_auc_calls == 2:
                    raise RuntimeError("worker-subsample-auc-origin")
                return original_auc(*args, **kwargs)
            scoring_cv.roc_auc_score = broken_auc
        try:
            return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)
        finally:
            scoring_cv.roc_auc_score = original_auc

    def _stability_subsample_selection(self, *args, **kwargs):
        result, scores = super()._stability_subsample_selection(*args, **kwargs)
        result["test_worker_pid"] = os.getpid()
        return result, scores

    def _subspace_stability_selection(self, *args, **kwargs):
        result, scores = super()._subspace_stability_selection(*args, **kwargs)
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("method", [METHOD, DELEGATED])
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_worker_returns_scores_lineage_and_reaps_child(monkeypatch, method, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(method, ObservedSubsampleSelector, method_timeout_seconds=60)
    selector.parent_pid = os.getpid()
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results[method]
    complete(payload, context, y, method, selector._derive_method_seed(method))
    assert calls == [] and payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    assert not any(c.pid == payload["test_worker_pid"] for c in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "plan", "score"])
def test_worker_only_failure_is_explicit_at_parent(monkeypatch, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(METHOD, ObservedSubsampleSelector, method_timeout_seconds=60)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    children_before = {c.pid for c in mp.active_children()}
    with pytest.raises(ResamplingContractError) as caught:
        fit(selector, X, y, context)
    diagnostics = caught.value.diagnostics
    assert diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None
    assert callable(selector._resampling_plan_provider)
    assert {c.pid for c in mp.active_children()} <= children_before
    if mutation == "score":
        assert diagnostics["exception_type"] == "RuntimeError"
        assert diagnostics["message"] == "worker-subsample-auc-origin"
        evidence = diagnostics["subsample_scoring"]
        assert evidence["completed_scores"] == 1
        records = evidence["half_records"]
        assert records[0]["score_validated"]
        assert records[1]["sparse_fit_validated"] and records[1]["score_attempted"]
        assert not records[1]["score_returned"] and not records[1]["score_validated"]
        assert not evidence["selection_completed"]
    if mutation == "plan":
        evidence = diagnostics["subsample_scoring"]
        assert evidence["completed_sparse_fits"] == evidence["completed_scores"] == 0
        assert not any(record["sparse_fit_attempted"] for record in evidence["half_records"])


@pytest.mark.parametrize("input_mode", ["numeric", "raw", "raw_grouped"])
def test_actual_nested_factories_preserve_half_ancestry_and_heldout_independence(input_mode):
    X, y, context = case()
    rows, train, validation = np.arange(144)[::-1], np.arange(112)[::-1], np.arange(112, 144)
    grouped = input_mode == "raw_grouped"
    names = tuple(f"f{i}" for i in range(X.shape[1]))
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
        fs_diversity_oracle_mode="categorical", fs_correlation_mode="grouped" if grouped else "legacy")
    def factory_for(labels, calls, scope_rows=rows, parent_provider=None):
        raw = None
        if input_mode != "numeric":
            raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, labels, seed=355,
                context=context, feature_names=names, dataset_name="subsample-raw").bind(scope_rows)
        selector = raw.new_selector() if raw is not None else instance(n_bootstrap_iterations=3)
        return FoldCandidateFactory(selector, X[scope_rows], labels[scope_rows], 2,
            feature_ids=names if grouped else None, input_provider=raw,
            resampling_context=context.take(scope_rows), resampling_policy="group",
            resampling_plan_provider=parent_provider or provider_for(context.take(rows), labels[rows], calls))
    calls = []
    factory = factory_for(y, calls)
    prepared, _, _, upstream = factory._library(train, validation)
    assert (upstream is not None) == (input_mode != "numeric")
    payload = prepared.method_results[METHOD][0]
    seed = payload["subsample_scoring"]["method_seed"]
    evidence = complete(payload, context.take(rows[train]), y[rows[train]], METHOD, seed, rounds=3, calls=calls)
    assert len(calls) == 6
    for record, (child, request, plan) in zip(evidence["half_records"], calls):
        mapped = train[list(record["source_row_indices"])]
        np.testing.assert_array_equal(request["source_row_indices"], mapped)
        np.testing.assert_array_equal(request["y"], y[rows[mapped]])
        assert child.row_ids == context.take(rows[mapped]).row_ids
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
    local, local_validation = np.arange(80)[::-1], np.arange(80, len(train))
    nested = factory_for(y, calls, rows[train], factory._fold_provider(train))
    nested_prepared, _, _, _ = nested._library(local, local_validation)
    nested_payload = nested_prepared.method_results[METHOD][0]
    nested_seed = nested_payload["subsample_scoring"]["method_seed"]
    nested_rows = rows[train[local]]
    nested_evidence = complete(nested_payload, context.take(nested_rows), y[nested_rows], METHOD,
        nested_seed, rounds=3, calls=calls[6:])
    assert len(calls) == 12
    for record, (child, request, _) in zip(nested_evidence["half_records"], calls[6:]):
        mapped = train[local[list(record["source_row_indices"])]]
        np.testing.assert_array_equal(request["source_row_indices"], mapped)
        np.testing.assert_array_equal(request["y"], y[rows[mapped]])
        assert child.row_ids == context.take(rows[mapped]).row_ids
    changed = y.copy()
    heldout = np.setdiff1d(np.arange(len(y)), rows[train])
    changed[heldout] = 1 - changed[heldout]
    other_calls = []
    other, _, _, _ = factory_for(changed, other_calls)._library(train, validation)
    other_payload = other.method_results[METHOD][0]
    np.testing.assert_array_equal(other_payload["selected_indices"], payload["selected_indices"])
    np.testing.assert_array_equal(other_payload["selection_frequency"], payload["selection_frequency"])
    assert [plan.fingerprint for _, _, plan in other_calls] == [plan.fingerprint for _, _, plan in calls[:6]]
    assert [record["validation_score"] for record in other_payload["subsample_scoring"]["half_records"]] == [record["validation_score"] for record in evidence["half_records"]]


@pytest.mark.parametrize("bad", ["rows", "labels", "context", "options"])
def test_raw_contract_errors_precede_upstream_fit(monkeypatch, bad):
    X, y, context = case()
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical")
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=355, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="subsample-bad").bind(np.arange(len(y)))
    selector = raw.new_selector()
    raw_type, original_new = type(raw), type(raw).new_selector
    def forbidden_fit(*args, **kwargs):
        pytest.fail("invalid subsample contract reached upstream fit")
    monkeypatch.setattr(raw_type, "fit", forbidden_fit)
    if bad == "options":
        def invalid_new(self):
            child = original_new(self)
            child.stability_validation_min_samples = True
            return child
        monkeypatch.setattr(raw_type, "new_selector", invalid_new)
    with pytest.raises(ResamplingContractError) as caught:
        factory = FoldCandidateFactory(selector, X, 1 - y if bad == "labels" else y, 2,
            resampling_context=replace(context, row_ids=tuple(reversed(context.row_ids))) if bad == "context" else context,
            resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(context, y))
        factory._library([0., 2.] if bad == "rows" else np.arange(112), np.arange(112, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("reason", ["disabled", "small_half"])
def test_actual_training_only_halves_never_demand_a_holdout(reason):
    X, y, context = case(groups=5 if reason == "small_half" else 80)
    def forbidden(**request):
        pytest.fail("training-only half requested a holdout")
    forbidden.supports_source_row_indices = True
    selector = instance(stability_use_loss_guided_validation=reason != "disabled")
    _, result = fit(selector, X, y, context, forbidden)
    evidence = result.method_results[METHOD]["subsample_scoring"]
    assert evidence["selection_completed"]
    assert evidence["completed_sparse_fits"] > 0 and evidence["completed_scores"] == 0
    for record in evidence["half_records"]:
        assert not record["score_attempted"] and record.get("plan") is None
        assert record.get("unscored_reason") or record.get("skip_reason")


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_infeasible_holdout_propagates_through_portfolio_and_maqc(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    context = replace(context, patient_ids=("one-patient",) * len(y))
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(X.shape[1]))
                  for name in (METHOD, "legacy_consensus")}
    train, validation = np.arange(112), np.arange(112, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *a, **k: pytest.fail("infeasible half reached classifier"),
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
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=355,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally:
                assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


def test_mixed_holdout_and_repeated_cv_routing_keeps_distinct_origins():
    X, y, context = case()
    selector = instance(enabled_methods=(METHOD, "iterative_redundancy_pruning"),
        iterative_pruning_max_rounds=1, iterative_pruning_class_pareto_prefilter_enabled=False)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    holdouts = [item for item in calls if item[1]["purpose"] == PURPOSE]
    other = [item for item in calls if item[1]["purpose"] != PURPOSE]
    complete(result.method_results[METHOD], context, y, METHOD, selector._derive_method_seed(METHOD), calls=holdouts)
    assert len(holdouts) == 4 and len(other) == 1
    assert other[0][2].expected_n_splits == 3 and "round_index" not in other[0][1]
    assert other[0][1]["seed"] == selector._derive_method_seed("iterative_redundancy_pruning")
    assert result.method_results["iterative_redundancy_pruning"]["iterative_scoring"]["selection_completed"]


@pytest.mark.parametrize("method", [METHOD, DELEGATED])
def test_failed_protected_then_iid_refit_resets_family_evidence(method):
    X, y, context = case()
    selector = instance(method)
    _, protected = fit(selector, X, y, context)
    complete(protected.method_results[method], context, y, method, selector._derive_method_seed(method))
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 2, resampling_policy="group",
                               resampling_plan_provider=provider_for(context, y))
    _, reset = selector.fit_transform(X, y, 2)
    _, fresh = instance(method).fit_transform(X, y, 2)
    assert not selector._subsample_scoring_required
    assert "subsample_scoring" not in reset.method_results[method]
    np.testing.assert_array_equal(reset.method_results[method]["selected_indices"], fresh.method_results[method]["selected_indices"])
    np.testing.assert_array_equal(reset.method_results[method]["selection_frequency"], fresh.method_results[method]["selection_frequency"])
