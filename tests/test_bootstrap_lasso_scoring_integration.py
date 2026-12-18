"""Actual bootstrap-Lasso callers; source copies stay together in protected CV."""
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

METHOD = "stability_lasso"
PURPOSE = "bootstrap_lasso_cv"


def config(**changes):
    options = dict(
        random_seed=354, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=(METHOD,), selection_strategy="legacy_voting", fs_correlation_threshold=1.,
        fs_inner_cv_splits=3, fs_inner_cv_repeats=1, use_rank_prefilter=False,
        prefilter_union_enabled=False, screening_enabled=False, folding_method="none",
        apply_cdf_transform=False, max_dist_features=8, multimodal_fallback="none",
        eval_models_enabled=False, use_stability_oracle=False, use_complexity_oracle=False,
        use_robust_oracle=False, use_diversity_oracle=False, fs_use_conformal_efficiency=False,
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



def case(groups=60, features=8, target="int"):
    y = np.tile(np.array([0, 1]), groups)
    X = np.random.default_rng(354).normal(size=(len(y), features))
    X[:, 0] += y * 1.5
    if target == "bool":
        y = y.astype(bool)
    elif target == "float":
        y = y.astype(float)
    elif target == "regression":
        y = X[:, 0] * .8 + X[:, 1] * .2
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i // 2}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def instance(cls=FeatureSelector, **changes):
    options = dict(enabled_methods=(METHOD,), selection_strategy="legacy_voting", random_state=354,
        n_bootstrap_iterations=2, method_timeout_seconds=0, method_max_rss_mb=0,
        parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_diversity_oracle=False, use_conformal_efficiency=False,
        diversity_oracle_mode="categorical", inner_cv_splits=3, inner_cv_repeats=1,
        eval_models_enabled=False)
    options.update(changes)
    return cls(**options)


def provider_for(context, labels, calls=None):
    def provider(**request):
        purpose, rows = request["purpose"], request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        original_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], original_y, purpose)
        if purpose == PURPOSE:
            assert rows is not None and len(set(rows)) == len(rows)
            assert request["seed"] == request["method_seed"] + request["bootstrap_iteration"]
            assert request["shuffle"] is True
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
        resampling_policy=context.policy.kind,
        resampling_plan_provider=provider or provider_for(context, y))


@pytest.mark.parametrize("policy", ["strict", "skip_nominal"])
def test_iid_nominal_classes_do_not_contribute_failed_lasso_votes(policy):
    X, numeric, _ = case()
    labels = np.where(numeric, "Other", "Uterus")
    selector = instance(enabled_methods=(METHOD, "anova_f"), selection_strategy="mnpo_portfolio",
                        grouped_lasso_policy=policy)
    _, result = selector.fit_transform(X, labels, 2)
    lasso = result.method_results[METHOD]
    assert len(lasso["selected_indices"]) == 0
    assert lasso["scores"] == {}
    assert lasso["execution_status"] == "failed"
    assert lasso["stop_reason"] == "no_completed_bootstrap_draws"
    assert len(result.method_results["anova_f"]["selected_indices"]) > 0


def test_iid_lasso_with_only_single_class_draws_returns_no_selection():
    X, numeric, _ = case()
    payload, scores = instance()._stability_selection_lasso(X, np.zeros_like(numeric), 2)
    assert len(payload["selected_indices"]) == 0
    assert payload["scores"] == scores == {}
    assert payload["stop_reason"] == "no_completed_bootstrap_draws"


def complete(payload, context, y, method_seed, bootstraps=2, repeats=1, calls=None):
    evidence = payload["bootstrap_lasso_scoring"]
    assert evidence["status"] == "completed" and evidence["selection_completed"]
    assert evidence["conditioning_scope"] == "full_fit_matrix_and_full_bootstrap_automatic_alpha_grid"
    assert evidence["requested_draws"] == evidence["completed_draws"] == bootstraps
    assert evidence["skipped_draws"] == 0 and len(evidence["draw_records"]) == bootstraps
    for iteration, record in enumerate(evidence["draw_records"]):
        draw = np.random.default_rng(method_seed + iteration).choice(len(y), size=int(len(y) * .8), replace=True)
        unique, inverse = np.unique(draw, return_inverse=True)
        np.testing.assert_array_equal(record["draw_positions"], draw)
        np.testing.assert_array_equal(record["unique_positions"], unique)
        np.testing.assert_array_equal(record["inverse_positions"], inverse)
        np.testing.assert_array_equal(record["multiplicities"], np.bincount(inverse))
        assert len(draw) > len(unique)  # Actual replacement duplicates, not a weights surrogate.
        np.testing.assert_array_equal(record["original_labels"], y[unique])
        np.testing.assert_array_equal(record["expanded_labels"], y[draw])
        assert record["bootstrap_iteration"] == iteration
        assert record["draw_seed"] == method_seed + iteration
        assert record["request"]["seed"] == method_seed + iteration
        assert record["request"]["method_seed"] == method_seed
        assert record["request"]["bootstrap_iteration"] == iteration
        assert record["request"]["n_repeats"] == repeats
        child = context.take(unique)
        assert tuple(record["source_row_ids"]) == child.row_ids
        assert record["plan"]["context_fingerprint"] == child.fingerprint
        assert record["plan_requested"] and record["plan_validated"]
        assert record["fit_attempted"] and record["fit_returned"]
        assert record["public_path_validated"] and record["public_refit_state_validated"]
        assert record["contribution_completed"]
        assert record["internally_completed_alpha_fold_fits"] is None
        plan = (provider_for(context, y)(**record["request"]) if calls is None else calls[iteration][2])
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
        assert len(record["expanded_splits"]) == plan.expected_n_splits == 3 * repeats
        for (train, valid), expanded in zip(plan.index_pairs(), record["expanded_splits"]):
            np.testing.assert_array_equal(expanded["source_train"], train)
            np.testing.assert_array_equal(expanded["source_test"], valid)
            expected_train = np.flatnonzero(np.isin(inverse, train))
            expected_valid = np.flatnonzero(np.isin(inverse, valid))
            np.testing.assert_array_equal(expanded["train_indices"], expected_train)
            np.testing.assert_array_equal(expanded["test_indices"], expected_valid)
            assert not set(draw[expected_train]) & set(draw[expected_valid])
            assert not set(np.array(context.patient_ids)[draw[expected_train]]) & set(np.array(context.patient_ids)[draw[expected_valid]])
            for source in unique[list(train)]:
                assert np.count_nonzero(draw[expected_train] == source) == np.count_nonzero(draw == source)
            for source in unique[list(valid)]:
                assert np.count_nonzero(draw[expected_valid] == source) == np.count_nonzero(draw == source)
    coefficients = np.abs(np.asarray([record["coefficients"] for record in evidence["draw_records"]]))
    selected = coefficients > 1e-5
    counts = selected.sum(axis=0)
    scores = np.divide(np.where(selected, coefficients, 0.).sum(axis=0), counts,
                       out=np.zeros(coefficients.shape[1]), where=counts > 0)
    np.testing.assert_array_equal(payload["selection_frequency"], counts / bootstraps)
    np.testing.assert_array_equal(payload["selected_indices"], np.argsort(scores)[::-1][:len(payload["selected_indices"])])
    for index, score in payload["scores"].items():
        assert score == pytest.approx(scores[index])
    return evidence


@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
def test_actual_pipeline_uses_method_and_draw_seeds(monkeypatch, execution):
    X, y, context = case()
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(fs_method_timeout_seconds=0 if execution == "sequential" else 60))
    built, original = [], owner._build_feature_selector
    def build(**kwargs):
        selector = original(**kwargs)
        built.append(selector)
        return selector
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    owner.run(X, y, dataset_name="lasso-caller", seed=354, resampling_context=context, capture_diagnostics=True)
    selector = next(s for s in built if getattr(s, "selection_result_", None) is not None)
    payload = selector.selection_result_.method_results[METHOD]
    child = selector._resampling_context
    child_y = y[[int(row[1:]) for row in child.row_ids]]
    complete(payload, child, child_y, selector._derive_method_seed(METHOD), selector.n_bootstrap_iterations)
    assert selector._derive_method_seed(METHOD) != selector.random_state
    assert METHOD not in selector.resampling_diagnostics_["excluded_methods"]
    if execution != "sequential":
        assert payload["execution_provenance"]["backend"] == "process"


@pytest.mark.parametrize("target", ["int", "bool", "float", "regression"])
def test_actual_selector_preserves_numeric_targets_and_repeated_source_plans(target):
    X, y, context = case(target=target)
    selector = instance(problem_type="regression" if target == "regression" else "classification", inner_cv_repeats=2)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    complete(result.method_results[METHOD], context, y, selector._derive_method_seed(METHOD), repeats=2, calls=calls)
    assert len(calls) == 2
    for _, request, _ in calls:
        assert request["stratified"] == (target != "regression")
        expected = y[list(request["source_row_indices"])]
        assert type(request["y"][0]) is type(expected[0].item())


class ObservedLassoSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        from sklearn.linear_model import LassoCV
        original_path = LassoCV.path
        in_worker = method_name == METHOD and os.getpid() != getattr(self, "parent_pid", os.getpid())
        mutation = getattr(self, "worker_mutation", "") if in_worker else ""
        if mutation == "context":
            del self._resampling_context
        elif mutation == "provider":
            del self._resampling_plan_provider
        elif mutation == "labels":
            y = 1 - y
        elif mutation == "options":
            self.inner_cv_repeats = True
        elif mutation in {"provider_error", "plan"}:
            original_provider = self._resampling_plan_provider
            def broken_provider(**request):
                if mutation == "provider_error":
                    raise RuntimeError("worker-lasso-provider-origin")
                return replace(original_provider(**request), fingerprint="worker-forgery")
            broken_provider.supports_source_row_indices = True
            self._resampling_plan_provider = broken_provider
        elif mutation == "path":
            self.test_path_calls = 0
            def broken_path(*args, **kwargs):
                self.test_path_calls += 1
                if self.test_path_calls == 4:
                    raise RuntimeError("worker-lasso-path-origin")
                return original_path(*args, **kwargs)
            LassoCV.path = staticmethod(broken_path)
        try:
            return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)
        finally:
            LassoCV.path = staticmethod(original_path)

    def _stability_selection_lasso(self, *args, **kwargs):
        result, scores = super()._stability_selection_lasso(*args, **kwargs)
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_worker_returns_ancestry_and_reaps_child(monkeypatch, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedLassoSelector, method_timeout_seconds=60)
    selector.parent_pid = os.getpid()
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results[METHOD]
    complete(payload, context, y, selector._derive_method_seed(METHOD))
    assert calls == [] and payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    assert not any(c.pid == payload["test_worker_pid"] for c in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "labels", "options", "provider_error", "plan", "path"])
def test_worker_only_failure_preserves_prior_draw_and_unknown_internal_work(monkeypatch, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedLassoSelector, method_timeout_seconds=60)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    children_before = {c.pid for c in mp.active_children()}
    with pytest.raises(ResamplingContractError) as caught:
        fit(selector, X, y, context)
    diagnostics = caught.value.diagnostics
    assert diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None and callable(selector._resampling_plan_provider)
    assert selector.inner_cv_repeats == 1
    assert {c.pid for c in mp.active_children()} <= children_before
    if mutation == "path":
        assert diagnostics["exception_type"] == "RuntimeError"
        assert diagnostics["message"] == "worker-lasso-path-origin"
        evidence = diagnostics["bootstrap_lasso_scoring"]
        assert evidence["completed_draws"] == 1
        prior, failed = evidence["draw_records"]
        assert prior["contribution_completed"] and prior["public_path_validated"]
        assert failed["fit_attempted"] and not failed["fit_returned"]
        assert failed["internally_completed_alpha_fold_fits"] is None
        assert not failed["public_path_validated"] and not failed["contribution_completed"]
        assert not evidence["selection_completed"]
    elif mutation == "provider_error":
        assert diagnostics["exception_type"] == "RuntimeError"
        assert diagnostics["message"] == "worker-lasso-provider-origin"


@pytest.mark.parametrize("input_mode", ["numeric", "raw", "raw_grouped"])
def test_actual_nested_factories_compose_unique_sources_and_ignore_heldout_labels(input_mode):
    X, y, context = case()
    rows, train, validation = np.arange(108)[::-1], np.arange(84)[::-1], np.arange(84, 108)
    grouped = input_mode == "raw_grouped"
    names = tuple(f"f{i}" for i in range(X.shape[1]))
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
        fs_diversity_oracle_mode="categorical", fs_inner_cv_repeats=2,
        fs_correlation_mode="grouped" if grouped else "legacy")
    def factory_for(labels, calls, scope_rows=rows, parent_provider=None):
        raw = None
        if input_mode != "numeric":
            raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, labels, seed=354,
                context=context, feature_names=names, dataset_name="lasso-raw").bind(scope_rows)
        selector = raw.new_selector() if raw is not None else instance(n_bootstrap_iterations=3, inner_cv_repeats=2)
        return FoldCandidateFactory(selector, X[scope_rows], labels[scope_rows], 2,
            feature_ids=names if grouped else None, input_provider=raw,
            resampling_context=context.take(scope_rows), resampling_policy="group",
            resampling_plan_provider=parent_provider or provider_for(context.take(rows), labels[rows], calls))
    calls = []
    factory = factory_for(y, calls)
    prepared, _, _, upstream = factory._library(train, validation)
    assert (upstream is not None) == (input_mode != "numeric")
    payload = prepared.method_results[METHOD][0]
    seed = payload["bootstrap_lasso_scoring"]["draw_records"][0]["request"]["method_seed"]
    evidence = complete(payload, context.take(rows[train]), y[rows[train]], seed, bootstraps=3, repeats=2, calls=calls)
    assert len(calls) == 3
    for record, (child, request, plan) in zip(evidence["draw_records"], calls):
        mapped = train[list(record["unique_positions"])]
        np.testing.assert_array_equal(request["source_row_indices"], mapped)
        np.testing.assert_array_equal(request["y"], y[rows[mapped]])
        assert child.row_ids == context.take(rows[mapped]).row_ids
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
    local, local_validation = np.arange(36)[::-1], np.arange(36, len(train))
    nested = factory_for(y, calls, rows[train], factory._fold_provider(train))
    nested_prepared, _, _, _ = nested._library(local, local_validation)
    nested_payload = nested_prepared.method_results[METHOD][0]
    nested_seed = nested_payload["bootstrap_lasso_scoring"]["draw_records"][0]["request"]["method_seed"]
    nested_rows = rows[train[local]]
    nested_evidence = complete(nested_payload, context.take(nested_rows), y[nested_rows], nested_seed,
        bootstraps=3, repeats=2, calls=calls[3:])
    assert len(calls) == 6
    for record, (child, request, plan) in zip(nested_evidence["draw_records"], calls[3:]):
        mapped = train[local[list(record["unique_positions"])]]
        np.testing.assert_array_equal(request["source_row_indices"], mapped)
        np.testing.assert_array_equal(request["y"], y[rows[mapped]])
        assert child.row_ids == context.take(rows[mapped]).row_ids
        assert record["plan"]["plan_fingerprint"] == plan.fingerprint
    changed = y.copy()
    heldout = np.setdiff1d(np.arange(len(y)), rows[train])
    changed[heldout] = 1 - changed[heldout]
    other_calls = []
    other, _, _, _ = factory_for(changed, other_calls)._library(train, validation)
    other_payload = other.method_results[METHOD][0]
    np.testing.assert_array_equal(other_payload["selected_indices"], payload["selected_indices"])
    np.testing.assert_array_equal(other_payload["selection_frequency"], payload["selection_frequency"])
    assert other_payload["scores"] == payload["scores"]
    assert [plan.fingerprint for _, _, plan in other_calls] == [plan.fingerprint for _, _, plan in calls[:3]]


@pytest.mark.parametrize("bad", ["rows", "labels", "context", "options", "seed"])
def test_raw_contract_errors_precede_upstream_preprocessing(monkeypatch, bad):
    X, y, context = case()
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical")
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=354, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="lasso-bad").bind(np.arange(len(y)))
    selector = raw.new_selector()
    raw_type, original_new = type(raw), type(raw).new_selector
    def forbidden_fit(*args, **kwargs):
        pytest.fail("invalid Lasso raw contract reached upstream fit")
    monkeypatch.setattr(raw_type, "fit", forbidden_fit)
    if bad in {"options", "seed"}:
        def invalid_new(self):
            child = original_new(self)
            if bad == "options":
                child.inner_cv_repeats = True
            else:
                child._derive_method_seed = lambda method: 2**32 - 1
            return child
        monkeypatch.setattr(raw_type, "new_selector", invalid_new)
    with pytest.raises(ResamplingContractError) as caught:
        factory = FoldCandidateFactory(selector, X, 1 - y if bad == "labels" else y, 2,
            resampling_context=replace(context, row_ids=tuple(reversed(context.row_ids))) if bad == "context" else context,
            resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(context, y))
        factory._library([0., 2.] if bad == "rows" else np.arange(84), np.arange(84, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_infeasible_unique_source_policy_survives_portfolio_and_maqc(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    context = replace(context, patient_ids=tuple(f"p{i // 60}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(X.shape[1]))
                  for name in (METHOD, "legacy_consensus")}
    train, validation = np.arange(84), np.arange(84, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *a, **k: pytest.fail("infeasible Lasso child reached classifier"),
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
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=354,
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
            factory._fold_provider(np.arange(84))(
                y=y[:2], purpose=PURPOSE, n_splits=2, n_repeats=1, stratified=True, shuffle=True,
                seed=354, method_seed=354, bootstrap_iteration=0, source_row_indices=bad)
        else:
            factory._library(bad if role == "train" else np.arange(84),
                             bad if role == "validation" else np.arange(84, len(y)))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert calls == []


@pytest.mark.parametrize("bad", ["labels", "rows", "method_seed", "draw_seed", "iteration", "repeats"])
def test_nested_provider_rejects_changed_source_or_draw_provenance(bad):
    X, y, context = case()
    calls = []
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y, calls))
    parent_rows = np.arange(84)[::-1]
    local = np.arange(24)
    request = dict(y=tuple(y[parent_rows[local]]), purpose=PURPOSE, n_splits=3, n_repeats=1,
        stratified=True, shuffle=True, seed=354, method_seed=354, bootstrap_iteration=0,
        source_row_indices=local)
    if bad == "labels":
        request["y"] = tuple(1 - value for value in request["y"])
    elif bad == "rows":
        request["source_row_indices"] = np.roll(local, 1)
    elif bad == "method_seed":
        request["method_seed"] = 355
    elif bad == "draw_seed":
        request["seed"] = 355
    elif bad == "iteration":
        request["bootstrap_iteration"] = 2
        request["seed"] = 356
    else:
        request["n_repeats"] = 2
    with pytest.raises(ResamplingContractError) as caught:
        factory._fold_provider(parent_rows)(**request)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert calls == []


def test_mixed_unique_source_and_full_source_adapter_routing():
    X, y, context = case()
    selector = instance(enabled_methods=(METHOD, "iterative_redundancy_pruning"),
        iterative_pruning_max_rounds=1, iterative_pruning_class_pareto_prefilter_enabled=False)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    lasso_calls = [item for item in calls if item[1]["purpose"] == PURPOSE]
    other = [item for item in calls if item[1]["purpose"] != PURPOSE]
    complete(result.method_results[METHOD], context, y, selector._derive_method_seed(METHOD), calls=lasso_calls)
    assert len(lasso_calls) == 2 and len(other) == 1
    assert "bootstrap_iteration" not in other[0][1]
    np.testing.assert_array_equal(other[0][1]["y"], y)
    assert other[0][1]["seed"] == selector._derive_method_seed("iterative_redundancy_pruning")
    assert result.method_results["iterative_redundancy_pruning"]["iterative_scoring"]["selection_completed"]


def test_protected_failure_then_iid_refit_resets_draw_evidence():
    X, y, context = case()
    selector = instance()
    _, protected = fit(selector, X, y, context)
    complete(protected.method_results[METHOD], context, y, selector._derive_method_seed(METHOD))
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 2, resampling_policy="group",
                               resampling_plan_provider=provider_for(context, y))
    _, reset = selector.fit_transform(X, y, 2)
    _, fresh = instance().fit_transform(X, y, 2)
    assert not selector._bootstrap_lasso_scoring_required
    assert "bootstrap_lasso_scoring" not in reset.method_results[METHOD]
    np.testing.assert_array_equal(reset.method_results[METHOD]["selected_indices"], fresh.method_results[METHOD]["selected_indices"])
    np.testing.assert_array_equal(reset.method_results[METHOD]["selection_frequency"], fresh.method_results[METHOD]["selection_frequency"])
    assert reset.method_results[METHOD]["scores"] == fresh.method_results[METHOD]["scores"]


@pytest.mark.parametrize("n_classes,fit_mode", [(2, "fixed_subset"), (3, "fold_local")])
def test_opt_in_nominal_grouped_portfolio_preserves_classes_and_replay(n_classes, fit_mode):
    from tabnetics.pipeline import DFFSClassifier

    X, _, context = case(groups=42)
    groups = np.repeat(np.arange(42), 2)
    target = groups % n_classes
    X[:, :n_classes] += (target[:, None] == np.arange(n_classes)) * 3
    train, test = np.flatnonzero(groups < 30), np.flatnonzero(groups >= 30)
    assert set(groups[train]).isdisjoint(groups[test])
    cfg = config(selection_strategy="mnpo_portfolio", fs_grouped_lasso_policy="skip_nominal",
                 fs_diversity_oracle_mode="categorical", fs_oracle_fit_mode=fit_mode,
                 enabled_methods=(METHOD, "anova_f", "ipss"))
    predictions = []
    for names in (np.array(["A", "B", "C"]), np.array(["zebra", "owl", "ant"])):
        model = DFFSClassifier(config=cfg).fit(X[train], names[target[train]], resampling_context=context.take(train))
        selector = model.components_.runtime_model.selector
        selector = getattr(selector, "base_selector", None) or selector
        diagnostics = selector.resampling_diagnostics_
        assert diagnostics["effective_methods"] == ["anova_f"]
        assert diagnostics["method_exclusion_reasons"] == {
            "ipss": "non_iid_internal_resampling_unsupported", METHOD: "bootstrap_lasso_requires_numeric_response",
        }
        assert METHOD not in selector.selection_result_.method_results
        assert set(model.classes_) == set(names[:n_classes])
        probabilities = model.predict_proba(X[test])
        assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
        predictions.append([list(names).index(label) for label in model.predict(X[test])])
    np.testing.assert_array_equal(*predictions)


@pytest.mark.parametrize("selection,methods,policy,expected", [
    ("mnpo_portfolio", (METHOD, "anova_f"), "strict", "numeric/Boolean"),
    ("mnpo_portfolio", (METHOD,), "skip_nominal", "numeric/Boolean"),
    ("legacy_voting", (METHOD, "anova_f"), "skip_nominal", "numeric/Boolean"),
    ("mnpo_portfolio", (METHOD, "ipss"), "skip_nominal", "no_eligible_feature_selection_methods"),
])
def test_grouped_nominal_portfolio_preserves_strict_and_empty_requests(selection, methods, policy, expected):
    X, y, context = case(groups=20)
    labels = np.where(y, "case", "control")
    selector = instance(enabled_methods=methods, selection_strategy=selection, grouped_lasso_policy=policy)
    with pytest.raises(ValueError, match=expected):
        selector.fit_transform(X, labels, 2, resampling_context=context, resampling_policy=context.policy.kind,
                               resampling_plan_provider=provider_for(context, labels))
    if expected == "no_eligible_feature_selection_methods":
        assert selector.resampling_diagnostics_["effective_methods"] == []
        assert selector.resampling_diagnostics_["excluded_methods"] == ["ipss", METHOD]


def test_numeric_grouped_portfolio_still_fits_the_same_lasso():
    X, y, context = case(groups=25)
    results = []
    for policy in ("strict", "skip_nominal"):
        selector = instance(enabled_methods=(METHOD, "anova_f"), selection_strategy="mnpo_portfolio",
                            grouped_lasso_policy=policy)
        prepared = selector._prepare_candidate_methods(X, y, 2, resampling_context=context,
            resampling_policy=context.policy.kind, resampling_plan_provider=provider_for(context, y))
        assert METHOD in selector.resampling_diagnostics_["effective_methods"]
        results.append(prepared.method_results[METHOD][0])
    np.testing.assert_array_equal(results[0]["selected_indices"], results[1]["selected_indices"])
    np.testing.assert_array_equal(results[0]["selection_frequency"], results[1]["selection_frequency"])


def test_nominal_portfolio_keeps_group_support_and_probability_failures_separate():
    from tabnetics.pipeline import DFFSClassifier

    X, y, context = case(groups=30)
    labels = np.where(y, "case", "control")
    cfg = config(selection_strategy="mnpo_portfolio", enabled_methods=(METHOD, "anova_f"),
                 fs_grouped_lasso_policy="skip_nominal", fs_diversity_oracle_mode="categorical")
    with pytest.raises(ResamplingContractError) as error:
        DFFSClassifier(config=cfg).fit(X, labels,
            resampling_context=replace(context, patient_ids=("only-patient",) * len(labels)))
    assert "component" in error.value.code or "group" in error.value.code
    model = DFFSClassifier(config=cfg).fit(X, labels, resampling_context=context)
    # Independently fail the fitted probability admission receipt after successful selection.
    descriptor = model.components_.runtime_model.metadata["classification_final_fitted_descriptor"]
    descriptor["matrix_observation"] = "failed"
    assert model.predict(X[:3]).shape == (3,)
    with pytest.raises(AttributeError, match="probability matrix"):
        model.predict_proba(X[:3])


def test_nominal_policy_configuration_and_default_portfolio_admission():
    from tabnetics.benchmarks.runner import build_arg_parser
    from tabnetics.feature_selection.config import FeatureSelectorConfig, MNPOConfig
    from tabnetics.feature_selection.scoring_plans import exclude_nominal_portfolio_lasso

    assert build_arg_parser().parse_args([]).fs_grouped_lasso_policy == "strict"
    args = build_arg_parser().parse_args(["--fs-grouped-lasso-policy", "skip_nominal"])
    settings = FeatureSelectorConfig(selection_strategy="mnpo_portfolio",
                                     mnpo=MNPOConfig(grouped_lasso_policy=args.fs_grouped_lasso_policy))
    selector = FeatureSelector.from_config(settings)
    assert selector.enabled_methods is None
    X, numeric, context = case(groups=12)
    labels = np.where(numeric, "case", "control").astype(object)
    assert exclude_nominal_portfolio_lasso(selector, X, labels, context, provider_for(context, labels))
    with pytest.raises(ResamplingContractError, match="object targets"):
        exclude_nominal_portfolio_lasso(selector, X, numeric.astype(object), context, provider_for(context, numeric))


def test_opt_in_grouped_numeric_draw_policy_reaches_pipeline():
    from tabnetics.benchmarks.runner import build_arg_parser
    from tabnetics.pipeline import DFFSClassifier

    options = build_arg_parser().parse_args(["--fs-grouped-lasso-policy", "skip_unsupported_draws"])
    cfg = config(random_seed=11, enabled_methods=(METHOD, "anova_f"),
                 fs_grouped_lasso_policy=options.fs_grouped_lasso_policy)
    n_rows = 17
    bad_draw = np.random.default_rng(1148330715).choice(n_rows, size=13, replace=True)
    y = np.zeros(n_rows, dtype=int)
    y[np.unique(bad_draw)[1:]] = 1
    X = np.random.default_rng(354).normal(size=(n_rows, 8))
    X[:, 0] += 1.5 * y
    context = FitResamplingContext(n_rows=n_rows, groups=tuple(range(n_rows)),
                                  policy=ResamplingPolicy(kind="group", enforced_boundaries=("groups",)))

    model = DFFSClassifier(config=cfg, random_state=11).fit(X, y, resampling_context=context)
    selector = model.components_.runtime_model.selector
    selector = getattr(selector, "base_selector", None) or selector
    results = selector.selection_result_.method_results
    lasso = results[METHOD]["bootstrap_lasso_scoring"]
    assert [record["status"] for record in lasso["draw_records"]] == ["completed", "skipped", "completed"]
    assert results["anova_f"]["selected_indices"].size
    assert np.allclose(model.predict_proba(X[:2]).sum(axis=1), 1)
