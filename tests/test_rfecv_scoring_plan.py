"""Structured RFECV engineering witnesses; not campaign efficacy evidence."""
from dataclasses import replace
import hashlib
import multiprocessing as mp
import os

import numpy as np
import pytest
from sklearn.feature_selection import RFE, RFECV
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold

from tabnetics.core.compat import make_logistic_regression
from tabnetics.feature_selection import FeatureSelector, method_execution
from tabnetics.feature_selection.methods import embedded
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection.scoring_plans import (
    require_rfecv_request, require_nsc_request, require_copula_request,
    require_matching_scoring_labels, scoring_child_context, validate_rfecv_config,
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

PURPOSE = "rfecv_tuning_cv"


def case(groups=8, features=7, regression=False):
    y = np.tile(np.arange(3), groups)
    X = np.random.default_rng(349).normal(size=(len(y), features))
    X[:, 0] += y * 2
    if regression:
        y = 2 * X[:, 0] + .3 * X[:, 1]
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i // 3}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def provider_for(context, labels, calls=None, problem_type="classification", splits=3, repeats=1):
    def provider(**request):
        purpose = request["purpose"]
        rows = request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        child_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], child_y, purpose)
        if purpose == PURPOSE:
            require_rfecv_request(request, problem_type, splits, repeats)
        elif purpose == "nsc_proxy_cv":
            require_nsc_request(request)
        elif purpose == "copula_lcd_cv":
            require_copula_request(request)
        resolved = resolve_cv(child, request["y"], purpose=purpose, seed=request.get("seed", 349),
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request.get("shuffle", True))
        plan = materialize_scoring_plan(child, y=request["y"], purpose=purpose,
            index_pairs=resolved.index_pairs(), expected_n_splits=request["n_splits"] * request["n_repeats"])
        if calls is not None:
            calls.append((child, dict(request), plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def run(X, y, context, provider=None, **changes):
    options = dict(n_target_features=3, n_bootstrap_iterations=1, problem_type="classification",
        random_state=349, cv_splitter_fn=lambda _: pytest.fail("legacy callback reached"),
        resampling_context=context, inner_cv_splits=3, inner_cv_repeats=1)
    options.update(changes)
    options["scoring_plan_provider"] = provider or provider_for(context, y,
        problem_type=options["problem_type"], splits=options["inner_cv_splits"], repeats=options["inner_cv_repeats"])
    return embedded.rfe_cv_selection(X, y, **options)


def instance(cls=FeatureSelector, **changes):
    options = dict(enabled_methods=("rfecv",), selection_strategy="legacy_voting",
        n_bootstrap_iterations=1, random_state=349, method_timeout_seconds=0,
        method_max_rss_mb=0, parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_conformal_efficiency=False, use_diversity_oracle=False,
        inner_cv_splits=3, inner_cv_repeats=1, diversity_oracle_mode="categorical",
        nsc_shrinkage_grid_size=2, nsc_deep_shrinkage_search=False,
        copula_generator="deepdrk", copula_knockoff_draws=1, copula_derandomize_runs=1)
    options.update(changes)
    return cls(**options)


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(X, y, 3, resampling_context=context,
        resampling_policy=context.policy.kind, resampling_plan_provider=provider or provider_for(context, y,
            problem_type=selector.problem_type, splits=selector.inner_cv_splits, repeats=selector.inner_cv_repeats))


def config(**changes):
    options = dict(random_seed=348, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=("rfecv",), selection_strategy="legacy_voting",
        fs_nsc_min_classes=3, fs_nsc_shrinkage_grid_size=2, fs_nsc_thresholding_mode="auto",
        fs_nsc_deep_shrinkage_search=False, fs_correlation_threshold=1.,
        fs_inner_cv_splits=3, fs_inner_cv_repeats=1, use_rank_prefilter=False,
        prefilter_union_enabled=False, screening_enabled=False, folding_method="none",
        apply_cdf_transform=False, max_dist_features=3, multimodal_fallback="none",
        eval_models_enabled=False, use_stability_oracle=False, use_complexity_oracle=False,
        use_robust_oracle=False, use_diversity_oracle=False, fs_use_conformal_efficiency=False,
        classification=ClassificationConfig(model_candidates=("lr",),
            include_elastic_net_model=False, include_rf_model=False, include_knn_model=False,
            include_svm_linear_model=False, include_dlda_model=False, include_nb_model=False,
            runtime_containment_enabled=False, stage2_ratio_augmentation_enabled=False,
            conformal_enabled=False),
        dist_config=DistributionFitterConfig(use_lrt=False, use_cv=False, compute_dip=False))
    options.update(changes)
    return DFFSConfig(**options)


def estimator(problem_type, seed):
    return (make_logistic_regression(solver="saga", penalty="l1", C=.1, max_iter=1000,
        random_state=seed, n_jobs=1) if problem_type == "classification"
        else Lasso(alpha=.01, random_state=seed, max_iter=1000))


def assert_complete(result, plan, iterations=1):
    evidence = result["rfecv_scoring"]
    assert evidence["status"] == "completed"
    assert evidence["plan"]["plan_fingerprint"] == plan.fingerprint
    assert evidence["completed_iterations"] == evidence["attempted_iterations"] == iterations
    assert evidence["requested_fold_scores"] == evidence["completed_fold_scores"]
    for record in evidence["iterations"]:
        assert record["plan_fingerprint"] == plan.fingerprint
        assert record["final_refit_completed"] and record["accepted"]
        assert record["partial_execution_known"]
        assert [fold["split_fingerprint"] for fold in record["folds"]] == [s.fingerprint for s in plan.resolved_plan.splits]


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
@pytest.mark.parametrize("features,repeats,iterations", [(4, 1, 1), (7, 2, 2), (22, 1, 1)])
def test_actual_rfecv_matches_public_results_and_independent_fold_rfe(problem_type, features, repeats, iterations):
    X, y, context = case(features=features, regression=problem_type == "regression")
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls, problem_type, repeats=repeats),
        problem_type=problem_type, inner_cv_repeats=repeats, n_bootstrap_iterations=iterations)
    assert len(calls) == 1
    plan = calls[0][2]
    assert plan.expected_n_splits == 3 * repeats
    assert_complete(result, plan, iterations)
    rankings, supports = [], []
    for i, record in enumerate(result["rfecv_scoring"]["iterations"]):
        model = estimator(problem_type, 349 + i)
        reference = RFECV(model, step=.1, min_features_to_select=min(5, features),
            cv=list(plan.index_pairs()), n_jobs=1).fit(X, y)
        rankings.append(reference.ranking_)
        supports.append(reference.support_)
        grid = reference.cv_results_["n_features"]
        assert record["candidate_feature_counts"] == grid.tolist()
        assert record["estimator_seed"] == 349 + i
        assert record["final_ranking"] == reference.ranking_.tolist()
        assert record["final_support"] == reference.support_.tolist()
        for j, (train, test) in enumerate(plan.index_pairs()):
            fold = record["folds"][j]
            independent = [RFE(estimator(problem_type, 349 + i), step=.1,
                n_features_to_select=int(k)).fit(X[list(train)], y[list(train)]).score(X[list(test)], y[list(test)]) for k in grid]
            np.testing.assert_allclose(fold["scores"], independent)
            np.testing.assert_allclose(fold["scores"], reference.cv_results_[f"split{j}_test_score"])
            expected = hashlib.sha256(np.ascontiguousarray(reference.cv_results_[f"split{j}_support"], dtype=np.uint8).tobytes()).hexdigest()
            assert fold["support_sha256"] == expected
            expected = hashlib.sha256(np.ascontiguousarray(reference.cv_results_[f"split{j}_ranking"], dtype="<i8").tobytes()).hexdigest()
            assert fold["ranking_sha256"] == expected
    np.testing.assert_allclose(result["avg_rankings"], np.mean(rankings, axis=0))
    np.testing.assert_allclose(result["selection_frequency"], np.mean(supports, axis=0))
    assert result["rfecv_scoring"]["score_name"] == ("accuracy" if problem_type == "classification" else "r2")


@pytest.mark.parametrize("kind", ["bool", "integer", "unicode", "float", "object"])
def test_supported_classification_labels(kind):
    X, y, context = case(features=4)
    y = (y % 2).astype(bool) if kind == "bool" else y.astype({"integer": int, "unicode": str, "float": float, "object": object}[kind])
    # Each patient must contain all labels for strict all-class fold support.
    result, _ = run(X, y, context)
    assert result["rfecv_scoring"]["status"] == "completed"


@pytest.mark.parametrize("problem_type,bad", [
    ("classification", [0.1, .2, .3]), ("classification", [b"a", b"b", b"c"]),
    ("classification", [1, "1", 2]), ("classification", [2**100, 2**100+1, 2**100+2]),
    ("regression", [True, False, True]), ("regression", ["1", "2", "3"]),
    ("regression", [1, 2., 3]), ("regression", [1j, 2j, 3j]),
    ("regression", [1., np.nan, 3.]), ("other", [0, 1, 2])])
def test_invalid_targets_before_estimator(monkeypatch, problem_type, bad):
    X, y, context = case()
    y = np.asarray(bad * (len(y)//3), dtype=object)
    monkeypatch.setattr(embedded, "RFECV", lambda **kwargs: pytest.fail("invalid target reached estimator"))
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context, problem_type=problem_type)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("iterations,seed", [(True, 1), (-1, 1), (1.5, 1), (1, None),
    (1, True), (1, -1), (1, 2**32), (2, np.uint32(2**32-1)),
    (np.int64(2**63-1), 349), (1, np.uint64(2**64-1)), (np.uint64(2**64-1), 349)])
def test_config_bounds_fail_without_numpy_overflow(iterations, seed):
    with pytest.raises(ResamplingContractError):
        validate_rfecv_config(iterations, seed)


def test_valid_unsigned_boundary_config():
    validate_rfecv_config(np.int64(1), np.uint32(2**32-1))


@pytest.mark.parametrize("branch", ["zero_iterations", "one_feature", "no_features", "one_class"])
def test_no_plan_branches(branch):
    X, y, context = case()
    changes = {}
    if branch == "zero_iterations":
        changes["n_bootstrap_iterations"] = 0
    elif branch == "one_class":
        y = np.zeros(len(y), dtype=int)
    else:
        X = X[:, :1] if branch == "one_feature" else X[:, :0]
    result, scores = run(X, y, context, lambda **kwargs: pytest.fail("unneeded plan requested"), **changes)
    evidence = result["rfecv_scoring"]
    assert evidence["attempted_iterations"] == 0 and evidence["plan"] is None
    assert result["selected_indices"].size == 0 and scores == {}


def test_canonical_small_context_and_nonfinite_inputs():
    with pytest.raises(ResamplingContractError):
        FitResamplingContext.iid(1)
    X, y, context = case()
    X[0, 0] = np.inf
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    assert caught.value.diagnostics["stage"] == "input"


@pytest.mark.parametrize("fail_iteration", [0, 1])
def test_failed_fit_has_unknown_partial_counts_and_keeps_prior_iterations(monkeypatch, fail_iteration):
    X, y, context = case(features=4)
    original = embedded.RFECV
    class BrokenRFECV(original):
        def fit(self, *args, **kwargs):
            if self.estimator.random_state == 349 + fail_iteration:
                raise LookupError("actual-iteration-origin")
            return super().fit(*args, **kwargs)
    monkeypatch.setattr(embedded, "RFECV", BrokenRFECV)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context, n_bootstrap_iterations=2)
    evidence = caught.value.diagnostics["rfecv_scoring"]
    assert evidence["completed_iterations"] == fail_iteration
    assert evidence["attempted_iterations"] == fail_iteration + 1
    assert evidence["completed_fold_scores"] is None
    assert evidence["known_completed_fold_scores"] == 3 * fail_iteration
    assert evidence["iterations"][-1]["final_refit_completed"] is None
    assert evidence["iterations"][-1]["completed_candidates"] is None
    assert caught.value.diagnostics["exception_type"] == "LookupError"


def test_actual_final_refit_failure_reports_unknown_work(monkeypatch):
    X, y, context = case(features=4)
    original = embedded.make_logistic_regression
    model_type = type(original(solver="saga", penalty="l1", C=.1, random_state=349))
    original_fit = model_type.fit
    full_fits = []
    def fit_or_fail(self, matrix, labels, *args, **kwargs):
        if len(labels) == len(y):
            full_fits.append(matrix.shape[1])
            if len(full_fits) == 2:
                raise RuntimeError("full-data-refit-origin")
        return original_fit(self, matrix, labels, *args, **kwargs)
    monkeypatch.setattr(model_type, "fit", fit_or_fail)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    record = caught.value.diagnostics["rfecv_scoring"]["iterations"][0]
    assert not record["fit_returned"] and record["final_refit_completed"] is None
    assert record["completed_fold_scores"] is None
    assert caught.value.diagnostics["message"] == "full-data-refit-origin"
    assert full_fits == [4, 4]  # Full-data RFE succeeded before the final estimator refit failed.


@pytest.mark.parametrize("corruption", ["nan", "inf", "truncated", "extra", "grid", "support", "ranking",
    "mean", "chosen", "coef_empty", "coef_nonfinite", "intercept_shape", "classes", "estimator_features", "huge_rank"])
def test_malformed_success_results_are_fatal_and_preserve_observed_refit(monkeypatch, corruption):
    X, y, context = case(features=7)
    original = embedded.RFECV
    class CorruptRFECV(original):
        def fit(self, *args, **kwargs):
            super().fit(*args, **kwargs)
            if corruption in {"nan", "inf"}: self.cv_results_["split0_test_score"][0] = float(corruption)
            elif corruption == "truncated": self.cv_results_["split0_test_score"] = self.cv_results_["split0_test_score"][:-1]
            elif corruption == "extra": self.cv_results_["split3_test_score"] = self.cv_results_["split0_test_score"]
            elif corruption == "grid": self.cv_results_["n_features"][0] += 1
            elif corruption == "support": self.cv_results_["split0_support"][0, :] = False
            elif corruption == "ranking": self.cv_results_["split0_ranking"][0, 0] = 0
            elif corruption == "huge_rank": self.cv_results_["split0_ranking"] = np.full(self.cv_results_["split0_ranking"].shape, np.uint64(2**64-1), dtype=np.uint64)
            elif corruption == "mean": self.cv_results_["mean_test_score"][0] += .25
            elif corruption == "chosen": self.n_features_ = 1
            elif corruption == "coef_empty": self.estimator_.coef_ = np.array([])
            elif corruption == "coef_nonfinite": self.estimator_.coef_[0, 0] = np.inf
            elif corruption == "intercept_shape": self.estimator_.intercept_ = np.array([])
            elif corruption == "classes": self.estimator_.classes_ = np.array([99])
            elif corruption == "estimator_features": self.estimator_.n_features_in_ += 1
            return self
    monkeypatch.setattr(embedded, "RFECV", CorruptRFECV)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    evidence = caught.value.diagnostics["rfecv_scoring"]
    assert evidence["completed_iterations"] == 0
    assert evidence["iterations"][0]["fit_returned"]
    assert evidence["iterations"][0]["final_refit_completed"]
    assert evidence["iterations"][0]["completed_fold_scores"] is None


def test_accumulation_failure_retains_validated_execution(monkeypatch):
    X, y, context = case(features=4)
    original = embedded._rfecv_result_record
    def checked_then_overflow(*args):
        record, ranking, support = original(*args)
        return record, np.full(ranking.shape, np.inf), support
    monkeypatch.setattr(embedded, "_rfecv_result_record", checked_then_overflow)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    evidence = caught.value.diagnostics["rfecv_scoring"]
    assert evidence["completed_iterations"] == 0
    assert evidence["known_completed_fold_scores"] == evidence["completed_fold_scores"] == 3
    record = evidence["iterations"][0]
    assert record["final_refit_completed"] and record["partial_execution_known"]
    assert not record["accepted"] and record["completed_candidates"] == 1


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_supported_policy_execution(policy):
    X, y, context = case(groups=12, features=4)
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(i//3 for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, require_full_coverage=False))
    elif policy == "supplied":
        original = resolve_cv(context, y, n_splits=3, seed=349, purpose=PURPOSE, stratified=True)
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(replace(s.assignment, parent_context_fingerprint=None) for s in original.splits))
    else:
        context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)))
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls))
    assert_complete(result, calls[0][2])


@pytest.mark.parametrize("bad", ["pairs", "foreign", "count", "support", "scope", "groups", "temporal_repeats",
    "missing_context", "missing_provider", "noninteger_rows", "wrong_labels", "provider_error"])
def test_invalid_plan_or_provider_is_fatal(bad):
    X, y, context = case(features=4)
    good = provider_for(context, y)(y=y, purpose=PURPOSE, n_splits=3, n_repeats=1,
        stratified=True, shuffle=True, seed=349)
    changes = {}
    provider = provider_for(context, y)
    if bad == "pairs": provider = lambda **request: good.index_pairs()
    elif bad == "foreign": provider = lambda **request: replace(good, fingerprint="forged")
    elif bad == "count":
        short = materialize_scoring_plan(context, y=y, purpose=PURPOSE,
            index_pairs=good.index_pairs()[:2], expected_n_splits=2)
        provider = lambda **request: short
    elif bad == "support":
        pairs = tuple((tuple(np.flatnonzero(y != k)), tuple(np.flatnonzero(y == k))) for k in range(3))
        context = replace(context, policy=ResamplingPolicy(kind="supplied"))
        unsupported = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=3)
        provider = lambda **request: unsupported
    elif bad == "scope":
        context = replace(context, policy=ResamplingPolicy(kind="supplied"))
        provider = provider_for(context, y)
    elif bad == "groups":
        context = replace(context, patient_ids=("single",) * len(y))
        provider = provider_for(context, y)
    elif bad == "temporal_repeats":
        context = replace(context, timestamps=tuple(i//3 for i in range(len(y))),
            policy=ResamplingPolicy(kind="blocked_temporal", require_full_coverage=False))
        provider = provider_for(context, y, repeats=2)
        changes["inner_cv_repeats"] = 2
    elif bad == "missing_context": context = None
    elif bad == "missing_provider": provider = None
    elif bad == "noninteger_rows":
        def provider(**request):
            pairs = [(np.asarray(a, dtype=float), b) for a, b in good.index_pairs()]
            return materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=3)
    elif bad == "wrong_labels":
        provider = provider_for(context, y[::-1])
    else:
        def provider(**request): raise LookupError("provider-origin")
    with pytest.raises(ResamplingContractError) as caught:
        embedded.rfe_cv_selection(X, y, 3, 1, "classification", 349, lambda _: None,
            resampling_context=context, scoring_plan_provider=provider, **changes)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    if bad == "provider_error":
        assert caught.value.diagnostics["exception_type"] == "LookupError"
        assert caught.value.diagnostics["message"] == "provider-origin"


def test_regression_singleton_test_and_class_coverage_fail_explicitly():
    X, y, context = case(features=4, regression=True)
    rows = tuple(range(len(y)))
    pairs = tuple((tuple(i for i in rows if i != k), (k,)) for k in range(3))
    context = replace(context, policy=ResamplingPolicy(kind="supplied"))
    plan = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=3)
    with pytest.raises(ResamplingContractError, match="regression rows"):
        run(X, y, context, lambda **request: plan, problem_type="regression")
    context = replace(context, policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("patient_ids",), require_class_coverage=True))
    with pytest.raises(ResamplingContractError):
        run(X, y, context, problem_type="regression")


@pytest.mark.parametrize("name,bad", [("n_splits", 2), ("n_repeats", True), ("shuffle", False),
    ("stratified", False), ("purpose", "method_internal"), ("seed", None)])
def test_requests_are_exact(name, bad):
    _, y, _ = case()
    request = dict(y=y, purpose=PURPOSE, n_splits=3, n_repeats=1, stratified=True, shuffle=True, seed=349)
    request[name] = bad
    with pytest.raises(ResamplingContractError):
        require_rfecv_request(request, "classification", 3, 1)


@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
def test_actual_pipeline_uses_method_seed_and_returns_iteration_evidence(monkeypatch, execution):
    X, y, context = case(groups=12, features=7)
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(fs_method_timeout_seconds=0 if execution == "sequential" else 30))
    built, requests = [], []
    original_build, original_resolve = owner._build_feature_selector, owner._resolve_inner_split_plan
    def build(**options):
        selector = original_build(**options)
        built.append(selector)
        return selector
    def resolve(ctx, labels, **request):
        if request["purpose"] == PURPOSE: requests.append((ctx, dict(request)))
        return original_resolve(ctx, labels, **request)
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    monkeypatch.setattr(owner, "_resolve_inner_split_plan", resolve)
    owner.run(X, y, dataset_name="rfecv-caller-fixture", seed=349, resampling_context=context, capture_diagnostics=True)
    selector = next(item for item in built if getattr(item, "selection_result_", None) is not None)
    result = selector.selection_result_.method_results["rfecv"]
    evidence = result["rfecv_scoring"]
    assert evidence["request"]["seed"] == selector._derive_method_seed("rfecv") != selector.random_state
    assert evidence["plan"]["context_fingerprint"] == selector._resampling_context.fingerprint
    if execution == "sequential":
        assert len(requests) == 1
        assert requests[0][1]["seed"] == evidence["request"]["seed"]
    else:
        assert requests == []
        assert result["execution_provenance"]["backend"] == "process"
    assert evidence["completed_iterations"] == selector.n_bootstrap_iterations
    assert "rfecv" not in selector.resampling_diagnostics_["excluded_methods"]


def test_actual_raw_nested_reordering_and_child_fold_recalculation():
    X, y, context = case(groups=12)
    rows = np.arange(30)[::-1]
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical", fs_inner_cv_repeats=2)
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=349, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="rfecv-raw").bind(rows)
    child = context.take(rows)
    calls = []
    factory = FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 2,
        resampling_context=child, resampling_policy="group", input_provider=raw,
        resampling_plan_provider=provider_for(child, y[rows], calls, repeats=2))
    train, validation = np.arange(24)[::-1], np.arange(24, 30)
    prepared, _, _, upstream = factory._library(train, validation)
    assert upstream is not None
    assert calls[0][0].row_ids == context.take(rows[train]).row_ids
    assert calls[0][2].expected_n_splits == 6
    result = prepared.method_results["rfecv"][0]
    assert_complete(result, calls[0][2], result["rfecv_scoring"]["requested_iterations"])
    local = np.arange(6)[::-1]
    nested_y = y[rows[train[local]]]
    nested = factory._fold_provider(train)(y=nested_y, purpose=PURPOSE, n_splits=2,
        n_repeats=2, stratified=True, shuffle=True, seed=349, source_row_indices=local)
    assert nested.expected_n_splits == 4
    assert calls[-1][0].row_ids == context.take(rows[train[local]]).row_ids
    modified = y.copy()
    modified[30:] = (modified[30:] + 1) % 3
    other_raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, modified, seed=349, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="rfecv-raw").bind(rows)
    other_calls = []
    other = FoldCandidateFactory(other_raw.new_selector(), X[rows], modified[rows], 2,
        resampling_context=child, resampling_policy="group", input_provider=other_raw,
        resampling_plan_provider=provider_for(child, modified[rows], other_calls, repeats=2))
    other_prepared, _, _, _ = other._library(train, validation)
    assert other_calls[0][2].fingerprint == calls[0][2].fingerprint
    np.testing.assert_array_equal(other_prepared.method_results["rfecv"][0]["avg_rankings"], result["avg_rankings"])
    with pytest.raises(ResamplingContractError):
        FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 2,
            resampling_context=replace(child, row_ids=tuple(reversed(child.row_ids))),
            resampling_policy="group", resampling_plan_provider=provider_for(child, y[rows], repeats=2), input_provider=raw)


def test_mixed_adapter_plans_remain_distinct():
    X, y, context = case(features=4)
    calls = []
    selector = instance(enabled_methods=("rfecv", "copula_knockoff", "nearest_shrunken_centroid"))
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    plans = {request["purpose"]: plan for _, request, plan in calls}
    assert set(plans) == {PURPOSE, "copula_lcd_cv", "nsc_proxy_cv"}
    assert [plans[key].expected_n_splits for key in (PURPOSE, "copula_lcd_cv", "nsc_proxy_cv")] == [3, 5, 3]
    assert len({plan.fingerprint for plan in plans.values()}) == 3
    assert_complete(result.method_results["rfecv"], plans[PURPOSE])


class ObservedRFECVSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        if method_name == "rfecv" and os.getpid() != getattr(self, "parent_pid", os.getpid()):
            mutation = getattr(self, "worker_mutation", "")
            if mutation == "context": del self._resampling_context
            elif mutation == "provider": del self._resampling_plan_provider
            elif mutation == "target": y = np.asarray([object()] * len(y), dtype=object)
            elif mutation == "provider_error":
                def broken(**request): raise LookupError("isolated-provider-origin")
                self._resampling_plan_provider = broken
            elif mutation == "plan":
                original = self._resampling_plan_provider
                def broken(**request): return replace(original(**request), fingerprint="isolated-forgery")
                self._resampling_plan_provider = broken
        return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)

    def _rfe_cv_selection(self, X, y, n_target_features):
        original = embedded.RFECV
        mutation = getattr(self, "worker_mutation", "")
        if mutation in {"fit_failure", "nonfinite"} and os.getpid() != self.parent_pid:
            class Broken(original):
                def fit(self, *args, **kwargs):
                    if mutation == "fit_failure": raise RuntimeError("isolated-fit-origin")
                    super().fit(*args, **kwargs)
                    self.cv_results_["split0_test_score"][0] = np.nan
                    return self
            embedded.RFECV = Broken
        try:
            result, scores = super()._rfe_cv_selection(X, y, n_target_features)
        finally:
            embedded.RFECV = original
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_isolated_workers_return_rfecv_evidence(monkeypatch, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case(features=4)
    selector = instance(ObservedRFECVSelector, method_timeout_seconds=30)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    assert calls == []
    payload = result.method_results["rfecv"]
    assert payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    expected = provider_for(context, y)(**dict(payload["rfecv_scoring"]["request"], y=y))
    assert_complete(payload, expected)
    assert not any(child.pid == payload["test_worker_pid"] for child in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "target", "provider_error", "plan", "fit_failure", "nonfinite"])
def test_worker_only_failures_reach_parent(monkeypatch, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case(features=4)
    selector = instance(ObservedRFECVSelector, method_timeout_seconds=30)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    with pytest.raises(ResamplingContractError) as caught:
        fit(selector, X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None and selector._resampling_plan_provider is not None
    if mutation == "provider_error":
        assert caught.value.diagnostics["exception_type"] == "LookupError"
    if mutation in {"fit_failure", "nonfinite"}:
        evidence = caught.value.diagnostics["rfecv_scoring"]
        assert evidence["attempted_iterations"] == 1 and evidence["completed_iterations"] == 0
        assert evidence["completed_fold_scores"] is None


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_genuine_child_infeasibility_cannot_be_dropped(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case(groups=6, features=4)
    context = replace(context, patient_ids=tuple(f"p{i//9}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(), X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(4))
                  for name in ("rfecv", "legacy_consensus")}
    train, validation = np.arange(12), np.arange(12, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *args, **kwargs: pytest.fail("infeasible child reached classifier"),
        fold_candidate_factory=factory)
    with pytest.raises(ResamplingContractError) as caught:
        if path == "racing":
            runtime_race_candidates(X, y, candidates, **callbacks, runtime_racing_enabled=True,
                runtime_racing_mode="single_stage", runtime_racing_proxy_splits=1,
                runtime_racing_keep_fraction=1, runtime_racing_min_candidates=1,
                runtime_racing_runtime_weight=0, runtime_racing_stages=1,
                runtime_racing_confidence_bound="none", runtime_racing_delta=.1)
        elif path == "main":
            evaluate_candidate_library(X, y, candidates, **callbacks, augment_training_data_fn=None,
                use_robust_oracle=False, complexity_use_runtime_penalty=False)
        else:
            owner = DistributionFeatureSelectionPipeline(config(enable_maqc_pairing=True,
                maqc_pairing_method_sets=(("rfecv",), ("anova_f",)),
                maqc_pairing_method_set_names=("rfecv", "must-not-hide-failure")))
            observed = []
            def evaluate(**kwargs):
                observed.append(kwargs["candidate_name"])
                return factory._library(train, validation)
            monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
            try:
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=349,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally:
                assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("bad", [[True, 2], [0., 2.], ["0", "2"], [0, 0], [-1, 2]])
def test_rfecv_only_row_maps_reject_coercion(role, bad):
    X, y, context = case(features=4)
    factory = FoldCandidateFactory(instance(), X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    with pytest.raises(ResamplingContractError) as caught:
        if role == "nested":
            factory._fold_provider(np.arange(18))(y=y[:2], purpose=PURPOSE, n_splits=2,
                n_repeats=1, stratified=True, shuffle=True, seed=349, source_row_indices=bad)
        else:
            factory.for_candidate("rfecv", bad if role == "train" else np.arange(18),
                                  bad if role == "validation" else np.arange(18, 24))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


def test_iid_literal_reference_and_failed_refit_reset():
    X, y, context = case(features=7)
    pairs = list(KFold(3, shuffle=True, random_state=349).split(X))
    result, scores = embedded.rfe_cv_selection(X, y, 3, 2, "classification", 349, lambda _: pairs)
    references = [RFECV(estimator("classification", 349+i), step=.1, min_features_to_select=5,
        cv=pairs, n_jobs=1).fit(X, y) for i in range(2)]
    avg = np.mean([item.ranking_ for item in references], axis=0)
    np.testing.assert_allclose(result["avg_rankings"], avg)
    np.testing.assert_array_equal(result["selected_indices"], np.argsort(avg)[:3])
    np.testing.assert_allclose(list(scores.values()), 1./(avg+1))
    assert "rfecv_scoring" not in result
    selector = instance()
    fit(selector, X, y, context)
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 3, resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    _, legacy = selector.fit_transform(X, y, 3)
    _, iid = instance().fit_transform(X, y, 3, resampling_context=FitResamplingContext.iid(len(y)))
    assert not selector._rfecv_scoring_required
    first, second = legacy.method_results["rfecv"], iid.method_results["rfecv"]
    assert "rfecv_scoring" not in first and "rfecv_scoring" not in second
    np.testing.assert_array_equal(first["avg_rankings"], second["avg_rankings"])


def test_actual_scorer_failure_cannot_be_accepted(monkeypatch):
    X, y, context = case(features=4)
    model_type = type(estimator("classification", 349))
    observed = []
    def predict(self, values):
        observed.append(values.shape[0])
        raise RuntimeError("actual-scorer-origin")
    monkeypatch.setattr(model_type, "predict", predict)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    assert observed
    evidence = caught.value.diagnostics["rfecv_scoring"]
    assert evidence["completed_iterations"] == 0
    assert evidence["iterations"][0]["status"] == "failed"
    assert caught.value.diagnostics["exception_type"] == "RuntimeError"
    assert caught.value.diagnostics["message"] == "actual-scorer-origin"
    assert evidence["iterations"][0]["completed_fold_scores"] is None


def test_rfecv_receives_same_immutable_plan_and_estimator_options_each_iteration(monkeypatch):
    X, y, context = case(features=4)
    original = embedded.RFECV
    observed = []
    class Observed(original):
        def fit(self, *args, **kwargs):
            observed.append((self.cv, self.estimator.get_params(), self.n_jobs, self.scoring))
            for pair in self.cv:
                for indices in pair:
                    assert not indices.flags.writeable
                    with pytest.raises(ValueError): indices.setflags(write=True)
            return super().fit(*args, **kwargs)
    monkeypatch.setattr(embedded, "RFECV", Observed)
    run(X, y, context, n_bootstrap_iterations=2)
    assert observed[0][0] is observed[1][0]
    for i, (_, params, n_jobs, scoring) in enumerate(observed):
        assert params["solver"] == "saga" and params["C"] == .1 and params["max_iter"] == 1000
        assert params["random_state"] == 349 + i
        assert n_jobs == 1 and scoring is None


def test_exact_tied_scores_choose_smallest_feature_count():
    X, y, context = case(features=7)
    X[:] = 0.
    result, _ = run(X, y, context)
    record = result["rfecv_scoring"]["iterations"][0]
    assert record["candidate_feature_counts"] == [5, 6, 7]
    assert record["selected_feature_count"] == 5
    for fold in record["folds"]:
        assert len(set(fold["scores"])) == 1


@pytest.mark.parametrize("bad", ["multioutput", "missing"])
def test_rfecv_target_shape_and_missing_values_rejected(bad):
    X, y, context = case(features=4)
    if bad == "multioutput": y = np.column_stack([y, y])
    else:
        y = y.astype(object)
        y[0] = None
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


def test_regression_integral_target_is_supported():
    X, y, context = case(features=4, regression=True)
    y = np.rint(y).astype(int)
    result, _ = run(X, y, context, problem_type="regression")
    assert result["rfecv_scoring"]["status"] == "completed"


@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_structured_dispatch_preserves_method_applicability_for_constant_targets(problem_type):
    X, y, context = case(features=4)
    y = np.zeros(len(y), dtype=int)
    selector = instance(problem_type=problem_type)
    selector._rfecv_scoring_required = True
    selector._resampling_context = context
    selector._resampling_plan_provider = provider_for(context, y, problem_type=problem_type)
    from tabnetics.feature_selection.contracts import build_default_method_contracts
    contract = build_default_method_contracts(selector)["rfecv"]
    result, _ = selector._dispatch_method("rfecv", selector._rfe_cv_selection, contract, X, y, 3, None)
    if problem_type == "classification":
        assert result["rfecv_scoring"]["status"] == "not_applicable"
        assert result["rfecv_scoring"]["attempted_iterations"] == 0
    else:
        assert result["rfecv_scoring"]["status"] == "completed"
        assert result["rfecv_scoring"]["score_name"] == "r2"


def test_builtin_dispatch_retains_target_normalization_and_custom_contract_gate():
    from tabnetics.feature_selection.contracts import build_default_method_contracts
    X, y, context = case(features=4)
    selector = instance()
    selector._rfecv_scoring_required = True
    selector._resampling_context = context
    selector._resampling_plan_provider = provider_for(context, y)
    contract = build_default_method_contracts(selector)["rfecv"]
    result, _ = selector._dispatch_method("rfecv", selector._rfe_cv_selection, contract, X, y, 0, None)
    assert len(result["selected_indices"]) == 1
    no_features, _ = selector._dispatch_method("rfecv", selector._rfe_cv_selection, contract, X[:, :1], y, 3, None)
    assert no_features["rfecv_scoring"]["reason"] == "fewer_than_two_features"
    class RejectingContract:
        estimated_runtime_class = "fast"
        def supports_dataset(self, **kwargs): return False
        def compute(self, *args): pytest.fail("custom rejection bypassed")
    rejected, _ = selector._dispatch_method("rfecv", selector._rfe_cv_selection, RejectingContract(), X, y, 3, None)
    assert rejected["skipped_by_contract"] and "rfecv_scoring" not in rejected


def test_supplied_assignments_with_stale_parent_are_rejected():
    X, y, context = case(groups=12, features=4)
    original = resolve_cv(context, y, n_splits=3, seed=349, purpose=PURPOSE, stratified=True)
    stale = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
        supplied_splits=tuple(split.assignment for split in original.splits))
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, stale)
    assert caught.value.code == "split_parent_scope_mismatch"
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert caught.value.diagnostics["rfecv_scoring"]["attempted_iterations"] == 0
