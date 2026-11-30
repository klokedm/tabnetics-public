"""Protected Joint-AUC tuning, conditional on the opaque full-fit prefilter."""
from dataclasses import replace
import multiprocessing as mp
import os

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from tabnetics.core.compat import make_logistic_regression, normalize_logistic_regression_kwargs
from tabnetics.feature_selection import FeatureSelector, method_execution
from tabnetics.feature_selection.methods import embedded
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection.scoring_plans import (
    require_joint_auc_request, require_matching_scoring_labels, scoring_child_context,
    require_oaenet_request, require_nsc_request, require_rfecv_request, require_copula_request,
)
from tabnetics.pipeline.pipeline import ClassificationConfig, DFFSConfig, DistributionFeatureSelectionPipeline, DistributionFitterConfig
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, capture_raw_fold_config
from tabnetics.pipeline.resampling import FitResamplingContext, ResamplingPolicy, ResamplingContractError, resolve_cv, materialize_scoring_plan

PURPOSE = "joint_auc_tuning_cv"


def case(groups=30, features=6):
    y = np.tile(np.array(["cold", "hot"]), groups)
    X = np.random.default_rng(351).normal(size=(len(y), features))
    if features: X[:, 0] += (y == "hot") * 1.5
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i//2}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def provider_for(context, labels, calls=None):
    def provider(**request):
        purpose, rows = request["purpose"], request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        child_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], child_y, purpose)
        if purpose == PURPOSE: require_joint_auc_request(request)
        elif purpose == "oaenet_tuning_cv": require_oaenet_request(request)
        elif purpose == "nsc_proxy_cv": require_nsc_request(request)
        elif purpose == "rfecv_tuning_cv": require_rfecv_request(request, "classification", 3, 1)
        else: require_copula_request(request)
        resolved = resolve_cv(child, request["y"], purpose=purpose, seed=request.get("seed", 351),
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request.get("shuffle", True))
        plan = materialize_scoring_plan(child, y=request["y"], purpose=purpose, index_pairs=resolved.index_pairs(),
            expected_n_splits=request["n_splits"] * request["n_repeats"])
        if calls is not None: calls.append((child, dict(request), plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def pool_all(X, y, max_features): return np.arange(min(X.shape[1], max_features))


def run(X, y, context, provider=None, prefilter=pool_all, **changes):
    options = dict(n_target_features=3, problem_type="classification", random_state=351)
    options.update(changes)
    return embedded.joint_auc_l1_selection(X, y, prefilter_fn=prefilter,
        resampling_context=context, scoring_plan_provider=provider or provider_for(context, y), **options)


def instance(cls=FeatureSelector, **changes):
    options = dict(enabled_methods=("joint_auc_l1",), selection_strategy="legacy_voting",
        n_bootstrap_iterations=1, random_state=351, method_timeout_seconds=0, method_max_rss_mb=0,
        parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1., use_robust_oracle=False,
        use_conformal_efficiency=False, use_diversity_oracle=False, inner_cv_splits=3, inner_cv_repeats=1,
        diversity_oracle_mode="categorical", oaenet_c_grid_size=3, nsc_shrinkage_grid_size=2,
        nsc_deep_shrinkage_search=False, nsc_min_classes=2, copula_generator="deepdrk", copula_knockoff_draws=1,
        copula_derandomize_runs=1)
    options.update(changes)
    return cls(**options)


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(X, y, 3, resampling_context=context, resampling_policy=context.policy.kind,
        resampling_plan_provider=provider or provider_for(context, y))


def config(**changes):
    options = dict(random_seed=351, test_size=.2, fs_fraction=1., n_final_features=3,
        enabled_methods=("joint_auc_l1",), selection_strategy="legacy_voting", fs_correlation_threshold=1.,
        fs_inner_cv_splits=3, fs_inner_cv_repeats=1, use_rank_prefilter=False, prefilter_union_enabled=False,
        screening_enabled=False, folding_method="none", apply_cdf_transform=False, max_dist_features=3,
        multimodal_fallback="none", eval_models_enabled=False, use_stability_oracle=False,
        use_complexity_oracle=False, use_robust_oracle=False, use_diversity_oracle=False, fs_use_conformal_efficiency=False,
        classification=ClassificationConfig(model_candidates=("lr",), include_elastic_net_model=False,
            include_rf_model=False, include_knn_model=False, include_svm_linear_model=False,
            include_dlda_model=False, include_nb_model=False, runtime_containment_enabled=False,
            stage2_ratio_augmentation_enabled=False, conformal_enabled=False),
        dist_config=DistributionFitterConfig(use_lrt=False, use_cv=False, compute_dip=False))
    options.update(changes)
    return DFFSConfig(**options)


def estimator(c, iterations=5000, seed=351):
    return make_pipeline(StandardScaler(), make_logistic_regression(solver="saga", penalty="l1", C=float(c),
        max_iter=iterations, class_weight="balanced", random_state=seed, n_jobs=1))


def complete(result, plan):
    e = result["joint_auc_scoring"]
    assert e["status"] == "completed" and e["completed_candidates"] == e["attempted_candidates"] == 6
    assert e["completed_fold_scores"] == e["known_completed_fold_scores"] == 6 * plan.expected_n_splits
    assert e["plan"]["plan_fingerprint"] == plan.fingerprint
    assert e["final_fit_attempted"] and e["final_fit_returned"] and e["final_state_validated"] and e["selection_completed"]
    assert not e["prefilter"]["hidden_fallbacks_observable"]


@pytest.mark.parametrize("features", [6, 70])
def test_independent_fold_auc_scaling_final_coefficients_and_real_pool(monkeypatch, features):
    X, y, context = case(features=features)
    X[:2] += 10  # Held-out outliers separate train-only scaling from a full-fit scaler.
    selector = instance()
    calls, pools = [], []
    def prefilter(matrix, labels, max_features):
        pool = selector._prefilter_feature_pool(matrix, labels, max_features)
        pools.append(pool.copy())
        return pool
    scaler_fits, original_fit = [], StandardScaler.fit
    def fit_scaler(self, matrix, labels=None, **kwargs):
        result = original_fit(self, matrix, labels, **kwargs)
        scaler_fits.append((len(matrix), self.mean_.copy()))
        return result
    monkeypatch.setattr(StandardScaler, "fit", fit_scaler)
    result, all_scores = run(X, y, context, provider_for(context, y, calls), prefilter)
    monkeypatch.setattr(StandardScaler, "fit", original_fit)
    plan = calls[0][2]
    complete(result, plan)
    assert len(calls) == len(pools) == 1 and len(pools[0]) == min(features, 64)
    np.testing.assert_array_equal(calls[0][1]["y"], y)
    mapped, pool = (y == "hot").astype(int), pools[0]
    assert len(scaler_fits) == 31
    for i, (train, _) in enumerate(plan.index_pairs()):
        train = list(train)  # Plans expose tuples; NumPy tuples index multiple axes.
        assert scaler_fits[i][0] == len(train)
        np.testing.assert_allclose(scaler_fits[i][1], np.mean(X[train][:, pool], axis=0))
    assert any(not np.allclose(mean, np.mean(X[:, pool], axis=0)) for _, mean in scaler_fits[:-1])
    traces = []
    for record in result["joint_auc_scoring"]["candidates"]:
        scores = []
        for train, test in plan.index_pairs():
            train, test = list(train), list(test)
            model = estimator(record["c"])
            model.fit(X[train][:, pool], mapped[train])
            np.testing.assert_allclose(model[0].mean_, np.mean(X[train][:, pool], axis=0))
            scores.append(roc_auc_score(mapped[test], model.decision_function(X[test][:, pool])))
        np.testing.assert_allclose(record["scores"], scores, atol=1e-12)
        traces.append(np.mean(scores))
    chosen = int(np.argmax(traces))
    assert result["best_c"] == np.logspace(-2., 1.5, 6)[chosen]
    final = estimator(result["best_c"], 8000).fit(X[:, pool], mapped)
    absolute = np.abs(final[-1].coef_[0])
    local = np.argsort(absolute)[::-1][:3]
    np.testing.assert_array_equal(result["selected_indices"], pool[local])
    for i, j in zip(pool[local], local): assert result["scores"][i] == pytest.approx(absolute[j])
    expected = np.zeros(features)
    expected[pool[local]] = absolute[local]
    if expected.max(): expected /= expected.max()
    np.testing.assert_allclose(list(all_scores.values()), expected)


@pytest.mark.parametrize("kind", ["bool", "integer", "float", "unicode", "object"])
def test_original_typed_labels_remain_bound_before_binary_mapping(kind):
    X, y, context = case()
    binary = (y == "hot").astype(int)
    y = {"bool": binary.astype(bool), "integer": binary+4, "float": binary.astype(float)+4,
         "unicode": y, "object": y.astype(object)}[kind]
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls))
    complete(result, calls[0][2])
    np.testing.assert_array_equal(calls[0][1]["y"], y)
    assert result["joint_auc_scoring"]["label_mapping"][1]["binary"] == 1
    if kind != "bool":
        def wrong(**request):
            return materialize_scoring_plan(context, y=binary, purpose=PURPOSE,
                index_pairs=calls[0][2].index_pairs(), expected_n_splits=5)
        with pytest.raises(ResamplingContractError): run(X, y, context, wrong)


@pytest.mark.parametrize("bad", ["mixed", "continuous", "bytes", "missing", "multioutput", "nonfinite"])
def test_invalid_targets_fail_before_prefilter(bad):
    X, y, context = case()
    if bad == "mixed": y = np.array([0, "hot"] * 30, dtype=object)
    elif bad == "continuous": y = np.linspace(0., 1., len(y))
    elif bad == "bytes": y = y.astype("S")
    elif bad == "missing": y = y.astype(object); y[0] = None
    elif bad == "multioutput": y = np.column_stack([y, y])
    else: y = np.zeros(len(y)); y[0] = np.inf
    with pytest.raises(ResamplingContractError):
        run(X, y, context, prefilter=lambda *a, **k: pytest.fail("invalid labels reached prefilter"))


@pytest.mark.parametrize("reason", ["not_classification", "no_features", "requires_binary_classes", "insufficient_class_count", "empty_prefilter_pool"])
def test_honest_no_execution(reason):
    X, y, context = case()
    problem, prefilter = "classification", pool_all
    if reason == "not_classification": problem = "regression"; y = np.arange(len(y), dtype=float)
    elif reason == "no_features": X = X[:, :0]
    elif reason == "requires_binary_classes": y = np.zeros(len(y), dtype=int)
    elif reason == "insufficient_class_count": y[:] = "cold"; y[0] = "hot"
    else: prefilter = lambda *a, **k: np.array([], dtype=int)
    calls = []
    result, scores = run(X, y, context, provider_for(context, y, calls), prefilter, problem_type=problem)
    e = result["joint_auc_scoring"]
    assert e["reason"] == reason and e["attempted_candidates"] == 0 and not scores
    assert len(calls) == (1 if reason == "empty_prefilter_pool" else 0)
    assert not e["final_fit_attempted"]


@pytest.mark.parametrize("pool", [np.array([0., 1.]), np.array([True]), np.array([[0]]), np.array([0, 0]),
    np.array([-1]), np.array([6]), np.array([0j]), np.array([0], dtype=object), np.ma.array([0])])
def test_malformed_pool_is_not_coerced(pool):
    X, y, context = case()
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, prefilter=lambda *a, **k: pool)
    assert caught.value.diagnostics["stage"] == "prefilter"
    assert caught.value.diagnostics["joint_auc_scoring"]["attempted_candidates"] == 0


@pytest.mark.parametrize("cached", [False, True])
def test_actual_prefilter_cache_constants_and_opaque_fallback_limit(monkeypatch, cached):
    from tabnetics.feature_selection.scoring import _FeatureScoreCache
    X, y, context = case(features=66)
    X[:, 0] = 1.
    X[:, 1] = (y == "hot").astype(float)
    selector = instance()
    if cached: selector._score_cache = _FeatureScoreCache(X, y, 351)
    else:
        def bad(*args, **kwargs): raise RuntimeError("hidden-legacy-mi-fallback")
        selector.mi_scorer = bad
        selector.f_scorer = bad
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls), selector._prefilter_feature_pool)
    complete(result, calls[0][2])
    assert result["joint_auc_scoring"]["prefilter"]["internal_validation"] == "opaque_legacy_prefilter"


def test_prefilter_escaping_exception_and_bypass(monkeypatch):
    X, y, context = case()
    selector = instance()
    selector.mi_scorer = lambda *a, **k: pytest.fail("small pool computed MI")
    run(X, y, context, prefilter=selector._prefilter_feature_pool)
    def bad(*a, **k): raise LookupError("prefilter-origin")
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, prefilter=bad)
    assert caught.value.diagnostics["message"] == "prefilter-origin"


@pytest.mark.parametrize("failed", [0, 2])
def test_actual_roc_scorer_failure_retains_prior_candidates(monkeypatch, failed):
    X, y, context = case()
    cls = type(make_logistic_regression())
    original = cls.decision_function
    c = np.logspace(-2., 1.5, 6)[failed]
    def decision_function(self, matrix):
        if self.C == c and self.max_iter == 5000: raise RuntimeError("roc-origin")
        return original(self, matrix)
    monkeypatch.setattr(cls, "decision_function", decision_function)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["joint_auc_scoring"]
    assert caught.value.diagnostics["message"] == "roc-origin"
    assert e["completed_candidates"] == failed and e["known_completed_fold_scores"] == 5*failed
    assert e["completed_fold_scores"] is None and not e["final_fit_attempted"]
    assert not e["candidates"][-1]["cv_returned"]


@pytest.mark.parametrize("value", [np.ones(4), np.ones((5, 1)), np.full(5, np.nan), np.full(5, np.inf),
    np.full(5, -0.1), np.full(5, 1.1), np.ones(5, dtype=complex)])
def test_bad_public_score_vectors_fail(monkeypatch, value):
    X, y, context = case()
    monkeypatch.setattr(embedded, "cross_val_score", lambda *a, **k: value)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["joint_auc_scoring"]["completed_fold_scores"] is None
    assert caught.value.diagnostics["stage"] == "candidate_scores"
    assert caught.value.diagnostics["joint_auc_scoring"]["candidates"][0]["cv_returned"]


def test_mean_failure_preserves_actual_complete_vector(monkeypatch):
    X, y, context = case()
    original_cv, original_mean = embedded.cross_val_score, np.mean
    def cv(*a, **k):
        scores = original_cv(*a, **k)
        def mean(value, *args, **kwargs):
            if np.shape(value) == (5,): raise ArithmeticError("mean-origin")
            return original_mean(value, *args, **kwargs)
        monkeypatch.setattr(np, "mean", mean)
        return scores
    monkeypatch.setattr(embedded, "cross_val_score", cv)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["joint_auc_scoring"]
    assert caught.value.diagnostics["stage"] == "candidate_mean"
    assert e["completed_fold_scores"] == 5 and e["completed_candidates"] == 0
    assert len(e["candidates"][0]["scores"]) == 5


def test_candidate_constructor_failure_has_known_zero_work(monkeypatch):
    X, y, context = case()
    def bad(**kwargs): raise RuntimeError("constructor-origin")
    monkeypatch.setattr(embedded, "make_logistic_regression", bad)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["joint_auc_scoring"]["completed_fold_scores"] == 0


@pytest.mark.parametrize("stage", ["scaler", "logistic"])
def test_actual_final_fit_failure_retains_all_cv(monkeypatch, stage):
    X, y, context = case()
    cls = StandardScaler if stage == "scaler" else type(make_logistic_regression())
    original = cls.fit
    def fit(self, matrix, labels=None, **kwargs):
        if len(matrix) == len(y): raise RuntimeError("final-origin")
        return original(self, matrix, labels, **kwargs)
    monkeypatch.setattr(cls, "fit", fit)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["joint_auc_scoring"]
    assert caught.value.diagnostics["message"] == "final-origin"
    assert e["completed_candidates"] == 6 and e["completed_fold_scores"] == 30
    assert e["final_fit_attempted"] and not e["final_fit_returned"] and not e["final_state_validated"]


@pytest.mark.parametrize("bad", ["mean", "variance", "scale", "count", "width", "classes", "coef", "intercept",
    "complex_coef", "complex_mean", "iterations", "effective_option", "steps", "transform"])
def test_returned_final_state_must_validate(monkeypatch, bad):
    X, y, context = case()
    original = embedded._joint_auc_final_coefficients
    def validate(model, matrix, kwargs):
        scaler, lr = model[0], model[-1]
        if bad == "mean": scaler.mean_ = np.full(matrix.shape[1], np.nan)
        elif bad == "variance": scaler.var_[0] = -1
        elif bad == "scale": scaler.scale_[0] = 0
        elif bad == "count": scaler.n_samples_seen_ = np.array([len(matrix)])
        elif bad == "width": lr.n_features_in_ += 1
        elif bad == "classes": lr.classes_ = np.array([1, 2])
        elif bad == "coef": lr.coef_ = np.zeros(matrix.shape[1])
        elif bad == "intercept": lr.intercept_ = np.array([np.inf])
        elif bad == "complex_coef": lr.coef_ = lr.coef_.astype(complex)
        elif bad == "complex_mean": scaler.mean_ = scaler.mean_.astype(complex)
        elif bad == "iterations": lr.n_iter_ = np.array([0])
        elif bad == "effective_option":
            effective = normalize_logistic_regression_kwargs(dict(penalty="l1"))
            lr.set_params(**({"l1_ratio": .5} if "l1_ratio" in effective else {"penalty": "l2"}))
        elif bad == "steps": model.steps = list(reversed(model.steps))
        else: scaler.transform = lambda value: np.full(value.shape, np.inf)
        return original(model, matrix, kwargs)
    monkeypatch.setattr(embedded, "_joint_auc_final_coefficients", validate)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["joint_auc_scoring"]
    assert e["completed_candidates"] == 6 and e["final_fit_returned"] and not e["final_state_validated"]


def test_same_readonly_pairs_effective_options_and_zero_ties(monkeypatch):
    X, y, context = case()
    X[:] = 0
    original, seen = embedded.cross_val_score, []
    def cv(model, matrix, labels, **kwargs):
        seen.append(kwargs["cv"])
        for pair in kwargs["cv"]:
            for indices in pair: assert not indices.flags.writeable
        expected = normalize_logistic_regression_kwargs(dict(solver="saga", penalty="l1", random_state=351, max_iter=5000))
        for key, value in expected.items(): assert model[-1].get_params()[key] == value
        assert kwargs["scoring"] == "roc_auc" and kwargs["error_score"] == "raise"
        return original(model, matrix, labels, **kwargs)
    monkeypatch.setattr(embedded, "cross_val_score", cv)
    result, scores = run(X, y, context)
    assert all(pairs is seen[0] for pairs in seen)
    assert result["best_c"] == .01 and set(scores.values()) == {0.}
    np.testing.assert_array_equal(result["selected_indices"], np.arange(X.shape[1])[::-1][:3])


def test_malformed_final_ranking_fails_after_verified_fit(monkeypatch):
    X, y, context = case()
    original = embedded._joint_auc_final_coefficients
    def validate(*args):
        result = original(*args)
        monkeypatch.setattr(np, "argsort", lambda values: np.zeros(len(values), dtype=int))
        return result
    monkeypatch.setattr(embedded, "_joint_auc_final_coefficients", validate)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["joint_auc_scoring"]
    assert e["final_state_validated"] and not e["selection_completed"]


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_real_policy_scoring(policy):
    X, y, context = case()
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(i//2 for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, require_full_coverage=False))
    elif policy == "supplied":
        resolved = resolve_cv(context, y, purpose=PURPOSE, seed=351, n_splits=5, stratified=True)
        context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(replace(s.assignment, parent_context_fingerprint=None) for s in resolved.splits))
    else: context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)))
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls))
    complete(result, calls[0][2])


@pytest.mark.parametrize("bad", ["pairs", "fingerprint", "count", "purpose", "labels", "support", "groups",
    "missing_context", "missing_provider", "supplied_scope", "stale_parent", "provider_error"])
def test_invalid_plans_and_half_contracts(bad):
    X, y, context = case()
    resolved = resolve_cv(context, y, purpose=PURPOSE, seed=351, n_splits=5, stratified=True)
    plan = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=resolved.index_pairs(), expected_n_splits=5)
    provider = provider_for(context, y)
    if bad == "pairs": provider = lambda **r: plan.index_pairs()
    elif bad == "fingerprint": provider = lambda **r: replace(plan, fingerprint="forged")
    elif bad == "count":
        short = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=plan.index_pairs()[:4], expected_n_splits=4)
        provider = lambda **r: short
    elif bad == "purpose": provider = lambda **r: replace(plan, purpose="method_internal")
    elif bad == "labels": provider = provider_for(context, y[::-1])
    elif bad == "support":
        context = replace(context, policy=ResamplingPolicy(kind="supplied"))
        pairs = tuple((tuple(np.flatnonzero(y == "cold")), tuple(np.flatnonzero(y == "hot"))) for _ in range(5))
        unsupported = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=5)
        provider = lambda **r: unsupported
    elif bad == "missing_context": context = None
    elif bad == "missing_provider": provider = None
    elif bad == "groups":
        context = replace(context, patient_ids=("one",)*len(y)); provider = provider_for(context, y)
    elif bad in {"supplied_scope", "stale_parent"}:
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(s.assignment for s in resolved.splits) if bad == "stale_parent" else ())
        provider = provider_for(context, y)
    else:
        def provider(**request): raise LookupError("provider-origin")
    with pytest.raises(ResamplingContractError) as caught:
        embedded.joint_auc_l1_selection(X, y, 3, "classification", 351, pool_all,
            resampling_context=context, scoring_plan_provider=provider)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    if bad == "provider_error": assert caught.value.diagnostics["message"] == "provider-origin"


@pytest.mark.parametrize("name,bad", [("n_splits", 4), ("n_repeats", 2), ("stratified", False),
    ("shuffle", False), ("seed", None), ("purpose", "method_internal")])
def test_request_contract(name, bad):
    _, y, _ = case()
    request = dict(y=y, purpose=PURPOSE, n_splits=5, n_repeats=1, stratified=True, shuffle=True, seed=351)
    request[name] = bad
    with pytest.raises(ResamplingContractError): require_joint_auc_request(request)


@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
def test_actual_pipeline_method_seed_and_context(monkeypatch, execution):
    X, y, context = case(groups=36)
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(fs_method_timeout_seconds=0 if execution == "sequential" else 60))
    built, original = [], owner._build_feature_selector
    def build(**kwargs):
        selector = original(**kwargs); built.append(selector); return selector
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    owner.run(X, y, dataset_name="joint-auc-caller", seed=351, resampling_context=context, capture_diagnostics=True)
    selector = next(item for item in built if getattr(item, "selection_result_", None) is not None)
    result = selector.selection_result_.method_results["joint_auc_l1"]
    evidence = result["joint_auc_scoring"]
    assert evidence["status"] == "completed" and evidence["completed_candidates"] == 6
    assert evidence["request"]["seed"] == selector._derive_method_seed("joint_auc_l1") != selector.random_state
    assert evidence["plan"]["context_fingerprint"] == selector._resampling_context.fingerprint
    assert "joint_auc_l1" not in selector.resampling_diagnostics_["excluded_methods"]
    if execution != "sequential": assert result["execution_provenance"]["backend"] == "process"


def test_actual_raw_nested_scopes_and_heldout_perturbation():
    X, y, context = case(groups=36)
    rows = np.arange(64)[::-1]
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local", fs_diversity_oracle_mode="categorical")
    def raw_for(labels):
        return RawNumericFitScope(capture_raw_fold_config(cfg), X, labels, seed=351, context=context,
            feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="joint-auc-raw").bind(rows)
    raw, child, calls = raw_for(y), context.take(rows), []
    factory = FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 3, resampling_context=child,
        resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(child, y[rows], calls))
    train, validation = np.arange(48)[::-1], np.arange(48, 64)
    prepared, _, _, upstream = factory._library(train, validation)
    assert upstream is not None and calls[0][0].row_ids == context.take(rows[train]).row_ids
    complete(prepared.method_results["joint_auc_l1"][0], calls[0][2])
    local = np.arange(4)[::-1]
    nested_y, nested_context = y[rows[train[local]]], context.take(rows[train[local]])
    nested = factory._fold_provider(train)(y=nested_y, purpose=PURPOSE, n_splits=2,
        n_repeats=1, stratified=True, shuffle=True, seed=351, source_row_indices=local)
    tiny, _ = run(X[rows[train[local]]], nested_y, nested_context, lambda **r: nested)
    complete(tiny, nested)
    changed = y.copy(); changed[64:] = np.where(changed[64:] == "hot", "cold", "hot")
    other_raw, other_calls = raw_for(changed), []
    other = FoldCandidateFactory(other_raw.new_selector(), X[rows], changed[rows], 3, resampling_context=child,
        resampling_policy="group", input_provider=other_raw, resampling_plan_provider=provider_for(child, changed[rows], other_calls))
    other_prepared, _, _, _ = other._library(train, validation)
    assert other_calls[0][2].fingerprint == calls[0][2].fingerprint
    np.testing.assert_array_equal(other_prepared.method_results["joint_auc_l1"][0]["selected_indices"],
        prepared.method_results["joint_auc_l1"][0]["selected_indices"])
    with pytest.raises(ResamplingContractError):
        FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 3, resampling_context=replace(child, row_ids=tuple(reversed(child.row_ids))),
            resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(child, y[rows]))


class ObservedJointSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        if method_name == "joint_auc_l1" and os.getpid() != getattr(self, "parent_pid", os.getpid()):
            mutation = getattr(self, "worker_mutation", "")
            if mutation == "context": del self._resampling_context
            elif mutation == "provider": del self._resampling_plan_provider
            elif mutation == "target": y = np.asarray([object()]*len(y), dtype=object)
            elif mutation == "plan":
                original = self._resampling_plan_provider
                def bad(**request): return replace(original(**request), fingerprint="forged-worker")
                self._resampling_plan_provider = bad
            elif mutation == "provider_error":
                def bad(**request): raise LookupError("isolated-provider-origin")
                self._resampling_plan_provider = bad
        return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)

    def _joint_auc_l1_selection(self, X, y, n_target_features):
        mutation = getattr(self, "worker_mutation", "")
        altered = mutation in {"scorer", "final_fit", "final_state"} and os.getpid() != self.parent_pid
        if altered:
            cls = type(make_logistic_regression())
            original_decision, original_fit = cls.decision_function, cls.fit
            def decision_function(model, matrix):
                if mutation == "scorer": raise RuntimeError("isolated-roc-origin")
                return original_decision(model, matrix)
            def fit(model, matrix, labels, **kwargs):
                if mutation == "final_fit" and model.max_iter == 8000: raise RuntimeError("isolated-final-origin")
                result = original_fit(model, matrix, labels, **kwargs)
                if mutation == "final_state" and model.max_iter == 8000: model.coef_ = np.full_like(model.coef_, np.inf)
                return result
            cls.decision_function, cls.fit = decision_function, fit
        try: result, scores = super()._joint_auc_l1_selection(X, y, n_target_features)
        finally:
            if altered: cls.decision_function, cls.fit = original_decision, original_fit
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_worker_complete_evidence(monkeypatch, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedJointSelector, method_timeout_seconds=60)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results["joint_auc_l1"]
    assert calls == [] and payload["test_worker_pid"] != os.getpid()
    plan = provider_for(context, y)(**dict(payload["joint_auc_scoring"]["request"], y=y))
    complete(payload, plan)
    assert not any(child.pid == payload["test_worker_pid"] for child in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "target", "plan", "provider_error", "scorer", "final_fit", "final_state"])
def test_worker_only_failures_reach_parent(monkeypatch, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedJointSelector, method_timeout_seconds=60)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    with pytest.raises(ResamplingContractError) as caught: fit(selector, X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None
    if mutation in {"scorer", "final_fit"}:
        assert caught.value.diagnostics["exception_type"] == "RuntimeError"
        assert caught.value.diagnostics["message"] == ("isolated-roc-origin" if mutation == "scorer" else "isolated-final-origin")
        assert caught.value.diagnostics["joint_auc_scoring"]["completed_candidates"] == (0 if mutation == "scorer" else 6)
    if mutation == "provider_error": assert caught.value.diagnostics["message"] == "isolated-provider-origin"


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_actual_mnpo_maqc_infeasible_children_propagate(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    context = replace(context, patient_ids=tuple(f"p{i//30}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(), X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(6)) for name in ("joint_auc_l1", "legacy_consensus")}
    train, validation = np.arange(44), np.arange(44, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *a, **k: pytest.fail("infeasible child reached classifier"), fold_candidate_factory=factory)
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
                maqc_pairing_method_sets=(("joint_auc_l1",), ("anova_f",)),
                maqc_pairing_method_set_names=("joint_auc_l1", "must-not-hide")))
            observed = []
            def evaluate(**kwargs): observed.append(kwargs["candidate_name"]); return factory._library(train, validation)
            monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
            try:
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=351,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally: assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("bad", [[True, 2], [0., 2.], ["0", "2"], [0, 0], [-1, 2]])
def test_strict_row_maps(role, bad):
    X, y, context = case()
    factory = FoldCandidateFactory(instance(), X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    with pytest.raises(ResamplingContractError):
        if role == "nested":
            factory._fold_provider(np.arange(48))(y=y[:2], purpose=PURPOSE, n_splits=2, n_repeats=1,
                stratified=True, shuffle=True, seed=351, source_row_indices=bad)
        else: factory.for_candidate("joint_auc_l1", bad if role == "train" else np.arange(48), bad if role == "validation" else np.arange(48, 60))


def test_mixed_five_adapters_keep_purpose_identity():
    X, y, context = case()
    calls = []
    selector = instance(enabled_methods=("joint_auc_l1", "oaenet", "rfecv", "nearest_shrunken_centroid", "copula_knockoff"))
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    plans = {request["purpose"]: plan for _, request, plan in calls}
    # Production NSC is multiclass-only even when its configurable minimum is two.
    assert set(plans) == {PURPOSE, "oaenet_tuning_cv", "rfecv_tuning_cv", "copula_lcd_cv"}
    assert result.method_results["nearest_shrunken_centroid"]["skipped_by_contract"]
    assert result.method_results["nearest_shrunken_centroid"]["nsc_scoring"]["reason"] == "requires_multiclass"
    complete(result.method_results["joint_auc_l1"], plans[PURPOSE])


def test_iid_literal_path_parity_and_failed_refit_reset():
    X, y, context = case()
    y = np.where(y == "hot", 9, 4)
    iid = FitResamplingContext.iid(len(y))
    pairs = tuple(StratifiedKFold(5, shuffle=True, random_state=351).split(X, y))
    plan = materialize_scoring_plan(iid, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=5)
    protected, protected_scores = run(X, y, iid, lambda **r: plan)
    legacy, legacy_scores = embedded.joint_auc_l1_selection(X, y, 3, "classification", 351, pool_all)
    assert protected_scores == legacy_scores and protected["best_c"] == legacy["best_c"]
    np.testing.assert_array_equal(protected["selected_indices"], legacy["selected_indices"])
    selector = instance()
    fit(selector, X, y, context)
    with pytest.raises(ResamplingContractError): selector.fit_transform(X, y, 3, resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    _, result = selector.fit_transform(X, y, 3)
    assert not selector._joint_auc_scoring_required and "joint_auc_scoring" not in result.method_results["joint_auc_l1"]


def test_iid_unicode_labels_match_ordered_numeric_labels():
    X, y, _ = case()
    _, encoded = np.unique(y, return_inverse=True)
    expected, expected_scores = embedded.joint_auc_l1_selection(X, encoded, 3, "classification", 351, pool_all)
    actual, actual_scores = embedded.joint_auc_l1_selection(X, y, 3, "classification", 351, pool_all)
    assert actual_scores == expected_scores and actual["best_c"] == expected["best_c"]
    np.testing.assert_array_equal(actual["selected_indices"], expected["selected_indices"])


def test_builtin_target_normalization_and_custom_contract():
    from tabnetics.feature_selection.contracts import build_default_method_contracts
    X, y, context = case()
    selector = instance()
    selector._joint_auc_scoring_required = True
    selector._resampling_context, selector._resampling_plan_provider = context, provider_for(context, y)
    contract = build_default_method_contracts(selector)["joint_auc_l1"]
    result, _ = selector._dispatch_method("joint_auc_l1", selector._joint_auc_l1_selection, contract, X, y, 0, None)
    assert len(result["selected_indices"]) == 1
    class Rejected:
        estimated_runtime_class = "fast"
        def supports_dataset(self, **kwargs): return False
        def compute(self, *args): pytest.fail("custom rejection bypassed")
    rejected, _ = selector._dispatch_method("joint_auc_l1", selector._joint_auc_l1_selection, Rejected(), X, y, 3, None)
    assert rejected["skipped_by_contract"] and "joint_auc_scoring" not in rejected


@pytest.mark.parametrize("bad", ["complex", "nan", "inf", "object", "masked", "shape", "target", "seed", "problem"])
def test_invalid_input_and_arguments_fail(bad):
    X, y, context = case()
    kwargs = {}
    if bad == "complex": X = X.astype(complex)
    elif bad == "nan": X[0, 0] = np.nan
    elif bad == "inf": X[0, 0] = np.inf
    elif bad == "object": X = X.astype(object)
    elif bad == "masked": X = np.ma.array(X)
    elif bad == "shape": X = X.ravel()
    elif bad == "target": kwargs["n_target_features"] = 0
    elif bad == "seed": kwargs["random_state"] = True
    else: kwargs["problem_type"] = "unknown"
    with pytest.raises(ResamplingContractError): run(X, y, context, **kwargs)


def test_multiclass_and_oversize_pool_boundary():
    X, y, context = case(features=70)
    y[0] = "third"
    skipped, _ = run(X, y, context)
    assert skipped["joint_auc_scoring"]["reason"] == "requires_binary_classes"
    y[0] = "cold"
    with pytest.raises(ResamplingContractError): run(X, y, context, prefilter=lambda *a, **k: np.arange(65))


def test_actual_cache_exception_propagates(monkeypatch):
    from tabnetics.feature_selection.scoring import _FeatureScoreCache
    X, y, context = case(features=66)
    selector = instance()
    selector._score_cache = _FeatureScoreCache(X, y, 351)
    def bad(self): raise RuntimeError("cache-origin")
    monkeypatch.setattr(_FeatureScoreCache, "mi_scores", property(bad))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, prefilter=selector._prefilter_feature_pool)
    assert caught.value.diagnostics["stage"] == "prefilter"
    assert caught.value.diagnostics["message"] == "cache-origin"


def test_actual_configured_rna_union_prefilter_remains_conditioning():
    X, y, context = case(features=66)
    X = np.floor(np.abs(X)*5)
    selector = instance(prefilter_union_enabled=True, prefilter_strategies=("mi_ftest_blend", "wsnr"),
        prefilter_rnaseq_transform_enabled=True, prefilter_rnaseq_transform_force=True, prefilter_data_domain="rnaseq")
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls), selector._prefilter_feature_pool)
    complete(result, calls[0][2])
    assert result["pool_size"] <= 64
