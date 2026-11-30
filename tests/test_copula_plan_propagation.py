"""Caller/lineage/isolation witnesses; no grouped inference or SOTA claim."""

from dataclasses import replace
import multiprocessing as mp
import os

import numpy as np
import pytest
from sklearn.linear_model import LassoCV

from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection import copula, method_execution
from tabnetics.feature_selection.scoring_plans import (
    copula_child_context, request_copula_plan, require_copula_request,
    require_matching_copula_labels,
)
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, capture_raw_fold_config
from tabnetics.pipeline.pipeline import (
    ClassificationConfig, DFFSConfig, DistributionFeatureSelectionPipeline,
    DistributionFitterConfig,
)
from tabnetics.pipeline.resampling import (
    FitResamplingContext, ResamplingContractError, ResamplingPolicy,
    ScoringSplitPlan, materialize_scoring_plan, resolve_cv,
)


def case(groups=12):
    y = np.tile([0, 1], groups)
    X = np.random.default_rng(347).normal(size=(len(y), 3))
    context = FitResamplingContext(
        n_rows=len(y), row_ids=tuple(f"row-{i}" for i in range(len(y))),
        patient_ids=tuple(f"patient-{i // 2}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)),
    )
    return X, y, context


def provider_for(context, original_y, calls=None):
    def provider(**request):
        rows = request.get("source_row_indices")
        child = context if rows is None else copula_child_context(context, rows)
        labels = original_y if rows is None else original_y[list(rows)]
        if request["purpose"] == "copula_lcd_cv":
            require_copula_request(request)
            require_matching_copula_labels(request["y"], labels)
        if calls is not None:
            calls.append((child, dict(request)))
        resolved = resolve_cv(
            child, request["y"], purpose=request["purpose"],
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            seed=347, stratified=request["stratified"], shuffle=request.get("shuffle", True),
        )
        if request["purpose"] == "copula_lcd_cv":
            return materialize_scoring_plan(child, y=request["y"], purpose=request["purpose"],
                index_pairs=resolved.index_pairs(), expected_n_splits=5)
        return resolved
    provider.supports_source_row_indices = True
    return provider


def selector(cls=FeatureSelector, **changes):
    options = dict(enabled_methods=("copula_knockoff",), selection_strategy="legacy_voting",
        copula_generator="deepdrk", copula_knockoff_draws=2, copula_derandomize_runs=2,
        copula_lasso_max_iter=100, copula_lasso_n_jobs=1, random_state=347,
        method_timeout_seconds=0, method_max_rss_mb=0, parallel_n_jobs=1,
        use_robust_oracle=False, use_diversity_oracle=False, use_conformal_efficiency=False,
        diversity_oracle_mode="categorical", correlation_threshold=1.0, variance_threshold=0.0,
        inner_cv_splits=2, inner_cv_repeats=1)
    options.update(changes)
    return cls(**options)


def config(**changes):
    options = dict(random_seed=347, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=("copula_knockoff",), selection_strategy="legacy_voting",
        fs_copula_generator="deepdrk", fs_copula_knockoff_draws=2,
        fs_copula_derandomize_runs=2,
        fs_correlation_threshold=1.0, fs_inner_cv_splits=2, fs_inner_cv_repeats=1,
        use_rank_prefilter=False, prefilter_union_enabled=False, screening_enabled=False,
        folding_method="none", apply_cdf_transform=False, max_dist_features=3,
        multimodal_fallback="none", eval_models_enabled=False, use_stability_oracle=False,
        use_complexity_oracle=False, use_robust_oracle=False, use_diversity_oracle=False,
        fs_use_conformal_efficiency=False,
        classification=ClassificationConfig(model_candidates=("lr",),
            include_elastic_net_model=False, include_rf_model=False, include_knn_model=False,
            include_svm_linear_model=False, include_dlda_model=False, include_nb_model=False,
            runtime_containment_enabled=False, stage2_ratio_augmentation_enabled=False,
            conformal_enabled=False),
        dist_config=DistributionFitterConfig(use_lrt=False, use_cv=False, compute_dip=False))
    options.update(changes)
    return DFFSConfig(**options)


def fit(instance, X, y, context, provider=None):
    return instance.fit_transform(X, y, 2, resampling_context=context,
        resampling_policy=context.policy.kind,
        resampling_plan_provider=provider or provider_for(context, y))


def copula_result(result):
    return result.method_results["copula_knockoff"]


def assert_execution(result, plan, runs=2, draws=2):
    assert result["copula_scoring_plan"]["plan_fingerprint"] == plan.fingerprint
    assert result["copula_attempted_outer_runs"] == result["copula_completed_outer_runs"] == runs
    assert len(result["copula_run_diagnostics"]) == runs
    for ordinal, run in enumerate(result["copula_run_diagnostics"]):
        assert run["run_ordinal"] == ordinal
        evidence = run["scoring_plan"]
        assert evidence["plan_fingerprint"] == plan.fingerprint
        assert evidence["context_fingerprint"] == plan.context_fingerprint
        assert evidence["labels_fingerprint"] == plan.labels_fingerprint
        assert evidence["resolved_plan"] == plan.resolved_plan.to_metadata()
        assert evidence["attempted_lcd_draws"] == evidence["completed_lcd_draws"] == draws
        assert evidence["executed_draws"] == [
            {"draw_ordinal": i, "plan_fingerprint": plan.fingerprint} for i in range(draws)
        ]


def test_actual_pipeline_caller_resolves_once_and_real_lasso_consumes_every_fold(monkeypatch):
    X, y, context = case(18)
    owner = DistributionFeatureSelectionPipeline(config())
    built, requests, seen = [], [], []
    original_build = owner._build_feature_selector
    original_resolve = owner._resolve_inner_split_plan
    def build(**kwargs):
        instance = original_build(**kwargs)
        built.append(instance)
        return instance
    def resolve(ctx, labels, **kwargs):
        if kwargs["purpose"] == "copula_lcd_cv":
            requests.append((ctx, np.asarray(labels).copy(), dict(kwargs)))
        return original_resolve(ctx, labels, **kwargs)
    def lasso(**kwargs):
        estimator = LassoCV(**kwargs)
        original_fit = estimator.fit
        def real_fit(matrix, labels):
            fitted = original_fit(matrix, labels)
            seen.append((kwargs["cv"], fitted.mse_path_.shape[1]))
            return fitted
        estimator.fit = real_fit
        return estimator
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    monkeypatch.setattr(owner, "_resolve_inner_split_plan", resolve)
    monkeypatch.setattr(copula, "LassoCV", lasso)
    owner.run(X, y, dataset_name="copula-caller-fixture", seed=347,
        resampling_context=context, capture_diagnostics=True)
    assert len(requests) == 1
    ctx, labels, request = requests[0]
    assert (request["n_splits"], request["n_repeats"], request["stratified"], request["shuffle"]) == (5, 1, False, False)
    fitted = next(instance for instance in built if getattr(instance, "_copula_scoring_plan", None) is not None)
    plan = fitted._copula_scoring_plan
    assert ctx.row_ids == fitted._resampling_context.row_ids
    assert set(ctx.row_ids).issubset(context.row_ids)
    assert len(seen) == 4
    for pairs, folds in seen:
        assert folds == 5
        for (train, test), (expected_train, expected_test) in zip(pairs, plan.index_pairs()):
            np.testing.assert_array_equal(train, expected_train)
            np.testing.assert_array_equal(test, expected_test)
            assert not train.flags.writeable and not test.flags.writeable
            assert not set(ctx.patient_ids[i] for i in train) & set(ctx.patient_ids[i] for i in test)
    assert seen[0][0] is seen[1][0] and seen[2][0] is seen[3][0]
    assert_execution(copula_result(fitted.selection_result_), plan)


def test_child_reorder_nested_provider_and_factory_run_preserve_original_rows():
    X, y, context = case(14)
    calls = []
    factory = FoldCandidateFactory(selector(), X, y, 2,
        resampling_context=context, resampling_policy="group",
        resampling_plan_provider=provider_for(context, y, calls))
    train = np.arange(22)[::-1]
    prepared, _, _, _ = factory._library(train, np.arange(22, 28))
    result = prepared.method_results["copula_knockoff"][0]
    child = context.take(train)
    expected = request_copula_plan(provider_for(child, y[train]), child, y[train])
    assert_execution(result, expected)
    assert calls[0][0].row_ids == child.row_ids
    nested = np.arange(20)[::-1]
    request = dict(y=y[train[nested]], purpose="copula_lcd_cv", n_splits=5,
                   n_repeats=1, stratified=False, shuffle=False, source_row_indices=nested)
    nested_plan = factory._fold_provider(train)(**request)
    assert isinstance(nested_plan, ScoringSplitPlan)
    assert calls[-1][0].row_ids == context.take(train[nested]).row_ids
    assert nested_plan.context_fingerprint != expected.context_fingerprint
    from tabnetics.feature_selection.scoring_plans import validate_copula_plan
    with pytest.raises(ResamplingContractError):
        validate_copula_plan(nested_plan, child, y[train])


def test_raw_fold_input_uses_same_reordered_scope_and_rejects_foreign_context():
    X, y, context = case(14)
    cfg = config(fs_oracle_fit_mode="fold_local", fs_copula_knockoff_draws=1,
                 fs_copula_derandomize_runs=1, selection_strategy="mnpo_portfolio",
                 fs_diversity_oracle_mode="categorical", fs_skip_infeasible_grouped_copula=True)
    rows = np.arange(24)[::-1]
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=347,
        context=context, feature_names=("a", "b", "c"), dataset_name="raw-copula").bind(rows)
    child = context.take(rows)
    kwargs = dict(resampling_context=child, resampling_policy="group",
        resampling_plan_provider=provider_for(child, y[rows]), input_provider=raw)
    factory = FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 2, **kwargs)
    train = np.arange(20)[::-1]
    prepared, _, _, upstream = factory._library(train, np.arange(20, 24))
    actual_context = context.take(rows[train])
    expected = request_copula_plan(provider_for(actual_context, y[rows[train]]), actual_context, y[rows[train]])
    assert upstream is not None
    assert_execution(prepared.method_results["copula_knockoff"][0], expected, runs=1, draws=1)
    kwargs["resampling_context"] = replace(child, row_ids=tuple(reversed(child.row_ids)))
    with pytest.raises(ResamplingContractError, match="raw input row scope"):
        FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 2, **kwargs)


@pytest.mark.parametrize("skip_infeasible", [False, True])
def test_raw_fold_copula_handles_infeasible_nested_patient_groups(skip_infeasible):
    X, y, context = case(5)
    cfg = config(fs_oracle_fit_mode="fold_local", selection_strategy="mnpo_portfolio",
                 fs_diversity_oracle_mode="categorical", enabled_methods=("copula_knockoff", "anova_f"),
                 fs_skip_infeasible_grouped_copula=skip_infeasible)
    rows = np.arange(len(y))
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=347, context=context,
                             feature_names=("a", "b", "c"), dataset_name="raw-copula-small").bind(rows)
    calls = []
    factory = FoldCandidateFactory(
        raw.new_selector(), X, y, 2, resampling_context=context, resampling_policy="group",
        resampling_plan_provider=provider_for(context, y, calls), input_provider=raw,
    )
    train, validation = rows[:6], rows[6:]
    if skip_infeasible:
        assert factory.for_candidate("copula_knockoff", train, validation) is None
        assert factory.for_candidate("anova_f", train, validation) is not None
        exclusion, = factory.diagnostics()["copula_group_exclusions"].values()
        assert exclusion == {"n_splits": 5, "n_components": 3}
    else:
        with pytest.raises(ResamplingContractError) as exc:
            factory._library(train, validation)
        assert exc.value.code == "group_cv_impossible"
        assert exc.value.diagnostics["scoring_consumer"] == "copula_lcd_cv"
        assert exc.value.diagnostics["n_splits"] == 5
        assert exc.value.diagnostics["n_components"] == 3
    child, _ = next((scope, request) for scope, request in calls if request["purpose"] == "copula_lcd_cv")
    assert child.row_ids == context.take(train).row_ids
    assert set(child.patient_ids).isdisjoint(context.take(validation).patient_ids)


def test_opt_in_does_not_hide_unrelated_copula_plan_failure():
    X, y, context = case()
    instance = selector(enabled_methods=("copula_knockoff", "anova_f"), skip_infeasible_grouped_copula=True)

    def invalid_plan(**request):
        raise ResamplingContractError("Unrelated failure", code="copula_scoring_split_count")

    with pytest.raises(ResamplingContractError, match="Unrelated failure") as exc:
        fit(instance, X, y, context, invalid_plan)
    assert exc.value.code == "copula_scoring_split_count"


def test_estimator_records_nested_copula_exclusions_with_opt_in():
    X, y, context = case()
    cfg = config(
        fs_fraction=.4, fs_oracle_fit_mode="fold_local", selection_strategy="mnpo_portfolio",
        enabled_methods=("copula_knockoff", "anova_f"), fs_skip_infeasible_grouped_copula=True,
        fs_copula_knockoff_draws=1, fs_copula_derandomize_runs=1,
    )
    fitted = DFFSClassifier(config=cfg).fit(X, y, resampling_context=context)
    coverage = fitted.fit_provenance_["feature_selection"]["copula_group_exclusions"]
    assert coverage["selector_input"] is None
    assert coverage["fold_candidates"]
    assert all(item["n_components"] < item["n_splits"] == 5
               for item in coverage["fold_candidates"].values())
    assert fitted.predict(X[:2]).shape == (2,)


class ObservedSelector(FeatureSelector):
    def _copula_knockoff_selection(self, X, y, n_target_features):
        if getattr(self, "corrupt_in_worker", False) and os.getpid() != self.parent_pid:
            self._copula_scoring_plan = (None if self.corrupt_in_worker == "missing" else
                replace(self._copula_scoring_plan, fingerprint="worker-forgery"))
        result, scores = super()._copula_knockoff_selection(X, y, n_target_features)
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_real_isolated_execution_returns_run_and_draw_identity(monkeypatch, start_method):
    if start_method not in mp.get_all_start_methods():
        pytest.skip(f"{start_method} is unavailable")
    if start_method == "spawn":
        pytest.importorskip("cloudpickle")
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    instance = selector(ObservedSelector, method_timeout_seconds=30)
    _, result = fit(instance, X, y, context)
    payload = copula_result(result)
    assert payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    assert payload["execution_status"] == "completed"
    assert_execution(payload, instance._copula_scoring_plan)
    assert not any(child.pid == payload["test_worker_pid"] for child in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("corruption", ["fingerprint", "missing"])
def test_worker_contract_failure_reaches_parent_without_portfolio_fallback(monkeypatch, start_method, corruption):
    if start_method not in mp.get_all_start_methods():
        pytest.skip(f"{start_method} is unavailable")
    if start_method == "spawn":
        pytest.importorskip("cloudpickle")
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    instance = selector(ObservedSelector, method_timeout_seconds=30,
                        enabled_methods=("copula_knockoff", "anova_f"))
    instance.parent_pid = os.getpid()
    instance.corrupt_in_worker = corruption
    with pytest.raises(ResamplingContractError) as caught:
        fit(instance, X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == "copula_lcd_cv"
    assert instance._copula_scoring_plan.fingerprint != "worker-forgery"


@pytest.mark.parametrize("bad", ["context", "provider", "policy", "foreign", "labels", "pairs", "count", "fingerprint", "typed", "few_groups", "supplied"])
def test_invalid_contracts_fail_before_generation(monkeypatch, bad):
    X, y, context = case()
    instance = selector()
    provider = provider_for(context, y)
    kwargs = dict(resampling_context=context, resampling_policy="group", resampling_plan_provider=provider)
    if bad == "context":
        kwargs["resampling_context"] = None
    elif bad == "provider":
        kwargs["resampling_plan_provider"] = None
    elif bad == "policy":
        kwargs["resampling_policy"] = "stratified_group"
    elif bad == "foreign":
        kwargs["resampling_context"] = replace(context, row_ids=tuple(reversed(context.row_ids)))
    elif bad == "labels":
        y = 1 - y
    elif bad in {"pairs", "count", "fingerprint"}:
        plan = request_copula_plan(provider, context, y)
        if bad == "pairs":
            value = plan.index_pairs()
        elif bad == "fingerprint":
            value = replace(plan, fingerprint="bad")
        else:
            value = materialize_scoring_plan(context, y=y, purpose="copula_lcd_cv",
                index_pairs=plan.index_pairs()[:4], expected_n_splits=4)
        kwargs["resampling_plan_provider"] = lambda **request: value
    elif bad == "typed":
        y = [True, *y[1:].tolist()]
    elif bad == "few_groups":
        X, y, context = case(4)
        kwargs.update(resampling_context=context, resampling_plan_provider=provider_for(context, y))
    else:
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)))
        kwargs.update(resampling_context=context, resampling_policy="supplied",
                      resampling_plan_provider=provider_for(context, y))
    def forbidden(*args, **kwargs):
        pytest.fail("invalid contract reached copula generation")
    monkeypatch.setattr(copula.CopulaKnockoffSelector, "_deepdrk_generate_knockoffs", forbidden)
    with pytest.raises(ResamplingContractError) as caught:
        instance.fit_transform(X, y, 2, **kwargs)
    assert caught.value.diagnostics["scoring_consumer"] == "copula_lcd_cv"
    assert instance._copula_scoring_plan is None


@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("invalid", [[True, 2], [0.0, 2], ["0", "2"], [0, 0], [-1, 2]])
def test_nested_indices_reject_before_coercion(role, invalid):
    X, y, context = case()
    factory = FoldCandidateFactory(selector(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    with pytest.raises(ResamplingContractError):
        if role == "nested":
            factory._fold_provider(np.arange(20))(y=y[:2], purpose="copula_lcd_cv",
                n_splits=5, n_repeats=1, stratified=False, shuffle=False,
                source_row_indices=invalid)
        else:
            factory.for_candidate("copula_knockoff", invalid if role == "train" else np.arange(20),
                                  invalid if role == "validation" else np.arange(20, 24))


def test_refit_resets_plan_and_iid_uses_exact_legacy_lcd_path(monkeypatch):
    X, y, context = case()
    instance = selector()
    _, structured = fit(instance, X, y, context)
    assert copula_result(structured)["copula_scoring_plan"]["source"] == "validated_plan"
    with pytest.raises(ResamplingContractError):
        instance.fit_transform(X, y, 2, resampling_policy="group", resampling_context=None,
                               resampling_plan_provider=provider_for(context, y))
    assert instance._copula_scoring_plan is None and instance._resampling_context is None
    assert instance.resampling_diagnostics_ == {}
    calls = []
    original = copula._lcd_stat
    def legacy_call(X, Xk, y, cv_kwargs):
        calls.append(dict(cv_kwargs))
        return original(X, Xk, y, cv_kwargs)
    monkeypatch.setattr(copula, "_lcd_stat", legacy_call)
    _, iid = instance.fit_transform(X, y, 2)
    _, explicit_iid = selector().fit_transform(X, y, 2,
        resampling_context=FitResamplingContext.iid(len(y)))
    first, second = copula_result(iid), copula_result(explicit_iid)
    assert len(calls) == 8
    assert first["copula_scoring_plan"] == second["copula_scoring_plan"] == {"source": "legacy_cv5"}
    assert first["copula_run_diagnostics"] == second["copula_run_diagnostics"]
    np.testing.assert_array_equal(first["selected_indices"], second["selected_indices"])
    np.testing.assert_array_equal(first["copula_derandomized_e_values"], second["copula_derandomized_e_values"])


def wrapper_kwargs():
    return dict(CopulaKnockoffSelectorClass=copula.CopulaKnockoffSelector,
        copula_knockoff_draws=2, copula_alpha_kn=.1, copula_alpha_ebh=.2,
        copula_truncation_level=None, copula_generator="deepdrk",
        copula_deepdrk_latent_fraction=.35, copula_deepdrk_noise_scale=1.,
        copula_derandomize_runs=2, copula_stabilizer_runs=1,
        copula_stabilizer_use_ebh=False, copula_stabilizer_seed_stride=997,
        random_state=347, copula_lasso_max_iter=100)


@pytest.mark.parametrize("missing_dependency", [False, True])
def test_wrapper_checks_matrix_scope_before_dependency_or_zero_run_budget(monkeypatch, missing_dependency):
    from tabnetics.feature_selection.methods import knockoff
    X, y, context = case()
    plan = request_copula_plan(provider_for(context, y), context, y)
    kwargs = wrapper_kwargs()
    if missing_dependency:
        kwargs["CopulaKnockoffSelectorClass"] = None
    ticks = iter([0., 2.])
    monkeypatch.setattr(knockoff.time, "monotonic", lambda: next(ticks))
    with pytest.raises(ResamplingContractError, match="shape"):
        knockoff.copula_knockoff_selection(X[:-1], y, 2, **kwargs,
            scoring_plan=plan, resampling_context=context, copula_time_budget_seconds=1.)


def test_wrapper_zero_run_budget_and_dependency_gap_never_claim_executed_draws(monkeypatch):
    from tabnetics.feature_selection.methods import knockoff
    X, y, context = case()
    plan = request_copula_plan(provider_for(context, y), context, y)
    kwargs = wrapper_kwargs()
    ticks = iter([0., 2.])
    monkeypatch.setattr(knockoff.time, "monotonic", lambda: next(ticks))
    result, _ = knockoff.copula_knockoff_selection(X, y, 2, **kwargs,
        scoring_plan=plan, resampling_context=context, copula_time_budget_seconds=1.)
    assert result["copula_scoring_plan"]["plan_fingerprint"] == plan.fingerprint
    assert result["copula_outer_budget_exhausted"]
    assert result["copula_attempted_outer_runs"] == result["copula_completed_outer_runs"] == 0
    assert result["copula_run_diagnostics"] == []
    kwargs["CopulaKnockoffSelectorClass"] = None
    unavailable, _ = knockoff.copula_knockoff_selection(X, y, 2, **kwargs,
        scoring_plan=plan, resampling_context=context)
    assert unavailable["execution_status"] == "failed"
    assert unavailable["stop_reason"] == "copula_dependency_unavailable"
    assert unavailable["copula_run_diagnostics"] == []
    assert unavailable["copula_attempted_outer_runs"] == unavailable["copula_completed_outer_runs"] == 0


@pytest.mark.parametrize("path", ["racing", "main"])
def test_actual_infeasible_child_contract_propagates_through_mnpo(path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    factory = FoldCandidateFactory(selector(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: {"selected_indices": np.array([0]), "score_vector": np.ones(3)}
                  for name in ("copula_knockoff", "legacy_consensus")}
    kwargs = dict(get_inner_cv_splits_fn=lambda X, y: [(np.arange(8), np.arange(8, 24))],
        fit_and_score_fold_fn=lambda *args, **kwargs: pytest.fail("infeasible child reached scoring"),
        fold_candidate_factory=factory)
    with pytest.raises(ResamplingContractError) as caught:
        if path == "racing":
            runtime_race_candidates(X, y, candidates, **kwargs,
                runtime_racing_enabled=True, runtime_racing_mode="single_stage",
                runtime_racing_proxy_splits=1, runtime_racing_keep_fraction=1,
                runtime_racing_min_candidates=1, runtime_racing_runtime_weight=0,
                runtime_racing_stages=1, runtime_racing_confidence_bound="none", runtime_racing_delta=.1)
        else:
            evaluate_candidate_library(X, y, candidates, **kwargs, augment_training_data_fn=None,
                use_robust_oracle=False, complexity_use_runtime_penalty=False)
    assert caught.value.diagnostics["scoring_consumer"] == "copula_lcd_cv"


@pytest.mark.parametrize("failure", ["few_groups", "missing_supplied", "provider_capability"])
def test_real_nested_failure_reaches_maqc_without_candidate_retry(monkeypatch, failure):
    X, y, context = case()
    if failure == "missing_supplied":
        resolved = resolve_cv(context, y, purpose="copula_lcd_cv", n_splits=5,
                              seed=347, stratified=False, shuffle=False)
        context = replace(context, policy=replace(context.policy, kind="supplied"),
            supplied_splits=tuple(replace(split.assignment, parent_context_fingerprint=None)
                                  for split in resolved.splits))
    provider = provider_for(context, y)
    if failure == "provider_capability":
        provider.supports_source_row_indices = False
    calls = []
    owner = DistributionFeatureSelectionPipeline(config(enable_maqc_pairing=True,
        maqc_pairing_method_sets=(("copula_knockoff",), ("anova_f",)),
        maqc_pairing_method_set_names=("first", "would-hide-failure")))
    def evaluate(**kwargs):
        calls.append(kwargs["candidate_name"])
        factory = FoldCandidateFactory(selector(), X, y, 2,
            resampling_context=context, resampling_policy=context.policy.kind,
            resampling_plan_provider=provider)
        # Real child preparation/resolution fails; no preconstructed tagged exception.
        stop = 8 if failure == "few_groups" else 20
        return factory._library(np.arange(stop), np.arange(stop, len(y)))
    monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
    with pytest.raises(ResamplingContractError) as caught:
        owner._choose_selector_candidate(X, y, X, X[:2], y, seed=347,
            fit_resampling_context=context, fs_resampling_context=context)
    assert caught.value.diagnostics["scoring_consumer"] == "copula_lcd_cv"
    assert len(calls) == 1


def test_pipeline_provider_rejects_raw_coercible_source_map_and_missing_fs_context(monkeypatch):
    X, y, context = case()
    owner = DistributionFeatureSelectionPipeline(config())
    owner._active_fit_resampling_context = context
    owner._active_fs_resampling_context = context
    captured = {}
    class Captured(Exception):
        pass
    def capture(self, X, y, **kwargs):
        captured.update(kwargs)
        raise Captured()
    monkeypatch.setattr(FeatureSelector, "fit_transform", capture)
    with pytest.raises(Captured):
        owner._evaluate_selector_candidate(X, y, X, X[:2], y, 347,
            ("copula_knockoff",), "capture")
    actual_provider = captured["resampling_plan_provider"]
    assert captured["resampling_context"] is context
    with pytest.raises(ResamplingContractError):
        actual_provider(y=y[:2], purpose="copula_lcd_cv", n_splits=5, n_repeats=1,
                        stratified=False, shuffle=False, source_row_indices=[True, 2])
    owner._active_fs_resampling_context = None
    with pytest.raises(ResamplingContractError, match="row context"):
        owner._evaluate_selector_candidate(X, y, X, X[:2], y, 347,
            ("copula_knockoff",), "missing-context")
