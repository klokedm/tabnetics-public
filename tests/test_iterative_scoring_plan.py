"""Protected iterative subset scoring: mathematical, failure and budget witnesses."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score

from tabnetics.core.compat import make_logistic_regression
from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection import cv
from tabnetics.feature_selection.methods import wrapper
from tabnetics.feature_selection.mnpo.consensus import IterativeScoringSession, wrapper_refine_subset_score
from tabnetics.feature_selection.scoring_plans import (ITERATIVE_METHOD_PURPOSES, iterative_selector_options,
    validate_iterative_options, require_iterative_request, require_matching_scoring_labels)
from tabnetics.pipeline.resampling import (FitResamplingContext, ResamplingPolicy, ResamplingContractError,
    resolve_cv, materialize_scoring_plan)

METHODS = tuple(ITERATIVE_METHOD_PURPOSES)


def case(kind="binary", features=5):
    classes = 3 if kind == "multiclass" else 2
    y = np.tile(np.array(["c"+str(i) for i in range(classes)]), 12)
    X = np.random.default_rng(352).normal(size=(len(y), features))
    if features: X[:, 0] += np.tile(np.arange(classes), 12)
    if kind == "regression": y = X[:, 0]*.7+np.arange(len(y))*.02
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"g{i//classes}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def selector(method=METHODS[0], **changes):
    options = dict(enabled_methods=(method,), random_state=352, n_bootstrap_iterations=1,
        parallel_n_jobs=1, inner_cv_splits=3, inner_cv_repeats=1, method_timeout_seconds=0,
        method_max_rss_mb=0, iterative_pruning_max_rounds=1, iterative_pruning_min_improvement=-.1,
        iterative_pruning_max_cumulative_loss=.5, performance_balanced_weight=.7,
        performance_macro_f1_weight=.3, performance_use_adaptive_imbalance=False,
        use_conformal_efficiency=False, eval_models_enabled=False)
    options.update(changes)
    out = FeatureSelector(**options)
    out._fit_use_conformal_efficiency = False
    out._prefilter_feature_pool = lambda X, y, max_features: np.arange(min(max_features, X.shape[1]))
    return out


def provider(context, y, problem_type="classification", repeats=1, calls=None):
    def make(**request):
        require_matching_scoring_labels(request["y"], y, request["purpose"])
        require_iterative_request(request, problem_type, 3, repeats)
        resolved = resolve_cv(context, request["y"], purpose=request["purpose"], n_splits=request["n_splits"],
            n_repeats=request["n_repeats"], stratified=request["stratified"], shuffle=request["shuffle"], seed=request["seed"])
        plan = materialize_scoring_plan(context, y=request["y"], purpose=request["purpose"],
            index_pairs=resolved.index_pairs(), expected_n_splits=request["n_splits"]*request["n_repeats"])
        if calls is not None: calls.append((request, plan))
        return plan
    return make


def prepare(s, X, y, context, plan_provider=None):
    s._iterative_scoring_required = True
    s._resampling_context = context
    s._resampling_plan_provider = plan_provider or provider(context, y, s.problem_type, s.inner_cv_repeats)
    p = X.shape[1]
    s._score_cache = SimpleNamespace(mi_scores=np.arange(p, dtype=float)+1,
                                    f_scores=(np.arange(p, dtype=float)[::-1]+1, np.ones(p)))
    return s


def run(s, X, y, target=2):
    bounded = METHODS[1] in s.enabled_methods
    return s._iterative_redundancy_pruning_core(X, y, target, runtime_bounded=bounded)


def reference_fold(X_train, y_train, X_test, y_test, regression=False, seed=352):
    if regression:
        pred = Ridge(alpha=1., random_state=seed).fit(X_train, y_train).predict(X_test)
        denominator = np.std(y_train)+1e-8
        return -(.6*np.sqrt(mean_squared_error(y_test, pred))+.4*mean_absolute_error(y_test, pred))/denominator+.1*r2_score(y_test, pred, force_finite=True)
    model = make_logistic_regression(solver="lbfgs", penalty="l2", C=1., max_iter=2000,
        class_weight="balanced", random_state=seed).fit(X_train, y_train)
    preds = model.predict(X_test)
    result = .7*balanced_accuracy_score(y_test, preds)+.3*f1_score(y_test, preds, average="macro", zero_division=0)
    if len(model.classes_) == 2: result = .8*result+.2*roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return result


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("repeats", [1, 2])
def test_independent_complete_fold_reference_and_pruning_trajectory(method, kind, repeats):
    X, y, context = case(kind)
    problem = "regression" if kind == "regression" else "classification"
    calls = []
    s = prepare(selector(method, problem_type=problem, inner_cv_repeats=repeats), X, y, context,
        provider(context, y, problem, repeats, calls))
    result, _ = run(s, X, y)
    evidence = result["iterative_scoring"]
    assert len(calls) == 1 and evidence["completed_subsets"] == evidence["attempted_subsets"]
    plan = calls[0][1]
    for record in evidence["evaluated_subsets"]:
        columns = record["original_columns"]
        scores = [reference_fold(X[list(train)][:, columns], y[list(train)], X[list(test)][:, columns], y[list(test)],
            regression=problem == "regression") for train, test in plan.index_pairs()]
        np.testing.assert_allclose([fold["score"] for fold in record["folds"]], scores, rtol=1e-12, atol=1e-12)
        assert record["score"] == pytest.approx(np.mean(scores))
    assert evidence["validated_fold_scores"] == len(plan.index_pairs())*evidence["completed_subsets"]
    legacy = prepare(selector(method, problem_type=problem, inner_cv_repeats=repeats), X, y, context)
    legacy._iterative_scoring_required = False
    legacy._wrapper_refine_subset_score = lambda values, labels, subset: np.mean([
        reference_fold(values[list(a)][:, sorted(subset)], labels[list(a)], values[list(b)][:, sorted(subset)], labels[list(b)],
            regression=problem == "regression") for a, b in plan.index_pairs()])
    old, _ = run(legacy, X, y)
    np.testing.assert_array_equal(result["selected_indices"], old["selected_indices"])
    assert result["iterative_pruning_removed_features"] == old["iterative_pruning_removed_features"]
    assert "iterative_scoring" not in old


def session(X, y, context, *, method=METHODS[0], callback=None, plan_provider=None, **changes):
    s = selector(method, **changes)
    return IterativeScoringSession(X, y, 2, method=method, context=context,
        provider=plan_provider or provider(context, y, s.problem_type, s.inner_cv_repeats),
        options=iterative_selector_options(s), seed=352, problem_type=s.problem_type,
        fold_fn=callback or s._strict_iterative_fold_score)


def test_immutable_pairs_identity_and_single_plan_reuse():
    X, y, context = case()
    calls = []
    active = session(X, y, context, plan_provider=provider(context, y, calls=calls))
    active.bind_pool(np.arange(X.shape[1]), X.shape[1])
    active.score(X, y, [2, 0, 1])
    pairs = active.pairs
    active.score(X, y, [1, 0])
    assert active.pairs is pairs and len(calls) == 1
    assert all(not index.flags.writeable for pair in pairs for index in pair)
    for pair in pairs:
        for index in pair:
            with pytest.raises(ValueError): index.setflags(write=True)
    assert active.evidence["evaluated_subsets"][0]["requested_subset"] == [2, 0, 1]
    assert active.evidence["evaluated_subsets"][0]["canonical_subset"] == [0, 1, 2]


@pytest.mark.parametrize("features,empty", [(0, False), (1, False), (5, True)])
def test_no_scoring_paths_have_no_plan_or_callback(features, empty):
    X, y, context = case(features=features)
    def forbidden(*args, **kwargs): pytest.fail("No-scoring path executed scoring")
    s = prepare(selector(), X, y, context, forbidden)
    if empty: s._prefilter_feature_pool = lambda *args, **kwargs: np.array([], dtype=int)
    s._strict_iterative_fold_score = forbidden
    result, _ = run(s, X, y)
    e = result["iterative_scoring"]
    assert e["selection_completed"] and e["status"] == "not_executed"
    assert e["plan"] is None and e["fold_callback_attempts"] == 0 and not e["final_selection_scored"]


@pytest.mark.parametrize("mutation", ["missing", "raises", "purpose", "labels", "count", "indices", "foreign_context"])
def test_invalid_plan_fails_before_any_fold(mutation):
    X, y, context = case()
    def make(**request):
        if mutation == "missing": return None
        if mutation == "raises": raise RuntimeError("provider failed")
        plan = provider(context, y)(**request)
        if mutation == "purpose": return replace(plan, purpose="joint_auc_tuning_cv")
        if mutation == "labels": return replace(plan, labels_fingerprint="invalid")
        if mutation == "count": return replace(plan, expected_n_splits=2)
        if mutation == "foreign_context": return replace(plan, context_fingerprint="foreign")
        split = plan.resolved_plan.splits[0]
        bad = replace(split, assignment=replace(split.assignment, train_indices=(True,)+split.assignment.train_indices[1:]))
        return replace(plan, resolved_plan=replace(plan.resolved_plan, splits=(bad,)+plan.resolved_plan.splits[1:]))
    active = session(X, y, context, plan_provider=make, callback=lambda *args: pytest.fail("Unexpected fold"))
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError) as caught: active.score(X, y, [0, 1])
    assert caught.value.diagnostics["iterative_scoring"]["fold_callback_attempts"] == 0


@pytest.mark.parametrize("failure_call", [1, 2, 4, 5])
@pytest.mark.parametrize("failure", ["raise", "nan", "bool", "complex", "string", "masked", "signal", "overflow"])
def test_failed_callback_accounting_never_averages_partial_scores(failure_call, failure):
    X, y, context = case()
    counter = [0]
    def callback(*args):
        counter[0] += 1
        if counter[0] != failure_call: return .5
        if failure == "raise": raise RuntimeError("fold internal failure")
        if failure == "signal": return .5, np.zeros(1)
        return dict(nan=np.nan, bool=True, complex=.5+0j, string=".5", masked=np.ma.array(.5), overflow=np.longdouble("1e400"))[failure]
    active = session(X, y, context, callback=callback)
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError) as caught:
        active.score(X, y, [0, 1, 2])
        active.score(X, y, [0, 1])
    e = caught.value.diagnostics["iterative_scoring"]
    assert e["fold_callback_attempts"] == failure_call
    assert e["fold_callback_returns"] == failure_call-(failure == "raise")
    assert e["validated_fold_scores"] == failure_call-1
    assert e["completed_subsets"] == (failure_call-1)//3
    assert e["evaluated_subsets"][-1]["score"] is None
    assert e["evaluated_subsets"][-1]["folds"][-1]["internal_work"] == "unknown"


@pytest.mark.parametrize("failure", ["fit", "predict", "proba", "auc", "r2"])
def test_actual_estimator_or_metric_failure_is_fatal(monkeypatch, failure):
    kind = "regression" if failure == "r2" else "binary"
    X, y, context = case(kind)
    def fail(*args, **kwargs): raise RuntimeError("actual "+failure)
    if failure == "auc": monkeypatch.setattr(cv, "roc_auc_score", fail)
    elif failure == "r2": monkeypatch.setattr(cv, "r2_score", fail)
    else:
        original = cv.make_logistic_regression
        def model(*args, **kwargs):
            result = original(*args, **kwargs)
            setattr(result, {"fit": "fit", "predict": "predict", "proba": "predict_proba"}[failure], fail)
            return result
        monkeypatch.setattr(cv, "make_logistic_regression", model)
    active = session(X, y, context, problem_type="regression" if failure == "r2" else "classification")
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError) as caught: active.score(X, y, [0, 1])
    e = caught.value.diagnostics["iterative_scoring"]
    assert e["fold_callback_attempts"] == 1 and e["fold_callback_returns"] == 0
    assert e["exception_type"] == "RuntimeError" and e["exception_message"] == "actual "+failure


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_evaluation_budget_preserves_legacy_trim_without_claiming_old_score(cap):
    X, y, context = case(features=5)
    s = prepare(selector(METHODS[1], iterative_pruning_bounded_max_evaluations=cap), X, y, context)
    s._strict_iterative_fold_score = lambda a, b, c, d: 1./a.shape[1]
    result, _ = run(s, X, y, target=2)
    e = result["iterative_scoring"]
    assert e["attempted_subsets"] == e["completed_subsets"] == cap
    assert e["validated_fold_scores"] == cap*3
    assert e["heuristic_trim_applied"] and not e["final_selection_scored"]
    assert e["final_selection_score"] is None and np.isnan(result["iterative_pruning_best_score_final"])
    assert e["last_accepted_score"] == pytest.approx(.2)
    assert all(record.get("discard_reason") == "budget_exit" for record in e["evaluated_subsets"][1:])
    old = prepare(selector(METHODS[1], iterative_pruning_bounded_max_evaluations=cap), X, y, context)
    old._iterative_scoring_required = False
    old._wrapper_refine_subset_score = lambda a, b, cols: 1./len(cols)
    old_result, _ = run(old, X, y, target=2)
    np.testing.assert_array_equal(result["selected_indices"], old_result["selected_indices"])


def test_runtime_budget_only_stops_between_complete_subsets(monkeypatch):
    X, y, context = case()
    clock = [0.]
    monkeypatch.setattr(wrapper, "perf_counter", lambda: clock[0])
    s = prepare(selector(METHODS[1], iterative_pruning_bounded_max_runtime_seconds=1.), X, y, context)
    def score(*args): clock[0] += .6; return .5
    s._strict_iterative_fold_score = score
    result, _ = run(s, X, y)
    e = result["iterative_scoring"]
    assert e["completed_subsets"] == 1 and e["validated_fold_scores"] == 3
    assert e["stop_reason"] == "runtime_budget_exhausted" and e["runtime_overshoot_seconds"] == pytest.approx(.8)
    assert not e["final_selection_scored"]


def test_exact_final_subset_has_only_its_own_score():
    X, y, context = case(features=3)
    s = prepare(selector(), X, y, context)
    s._strict_iterative_fold_score = lambda a, *args: 1./a.shape[1]
    result, _ = run(s, X, y)
    e = result["iterative_scoring"]
    assert e["final_selection_scored"] and e["final_selection_score"] == pytest.approx(.5)
    record = e["evaluated_subsets"][e["final_evaluation_ordinal"]]
    assert sorted(record["original_columns"]) == sorted(result["selected_indices"])
    assert result["iterative_pruning_best_score_final"] == pytest.approx(.5)


@pytest.mark.parametrize("option,value,method", [
    ("eval_models_enabled", True, METHODS[0]),
    ("iterative_pruning_bounded_use_cpss_overlay", True, METHODS[1]),
    ("inner_cv_repeats", True, METHODS[0]), ("inner_cv_splits", 1, METHODS[0]),
    ("iterative_pruning_pool_factor", float("nan"), METHODS[0]),
    ("iterative_pruning_class_pareto_prefilter_enabled", np.array([True, False]), METHODS[0]),
    ("performance_balanced_weight", 10**400, METHODS[0]),
    ("iterative_pruning_bounded_max_runtime_seconds", float("inf"), METHODS[1])])
def test_invalid_effective_options_fail_before_prefilter(option, value, method):
    X, y, context = case()
    s = prepare(selector(method), X, y, context)
    setattr(s, option, value)
    s._prefilter_feature_pool = lambda *args, **kwargs: pytest.fail("Invalid options reached prefilter")
    with pytest.raises(ResamplingContractError) as caught: run(s, X, y)
    assert caught.value.diagnostics["scoring_consumer"] == ITERATIVE_METHOD_PURPOSES[method]


def test_active_pareto_stability_rejected_but_dormant_flags_allowed():
    X, y, context = case()
    s = prepare(selector(iterative_pruning_class_pareto_prefilter_enabled=True,
        iterative_pruning_class_pareto_stability_gate_enabled=True), X, y, context)
    s._class_dominance_pareto_prefilter = lambda *args, **kwargs: pytest.fail("Forbidden resampling")
    with pytest.raises(ResamplingContractError): run(s, X, y)
    s.iterative_pruning_class_pareto_prefilter_enabled = False
    s.iterative_pruning_bounded_use_cpss_overlay = True
    result, _ = run(s, X, y)
    assert result["iterative_scoring"]["selection_completed"]


def test_plain_pareto_and_effective_conformal_boundary():
    X, y, context = case("multiclass")
    s = prepare(selector(iterative_pruning_class_pareto_prefilter_enabled=True, use_conformal_efficiency=True), X, y, context)
    s._compute_fold_conformal_efficiency = lambda *args: pytest.fail("Conformal callback executed")
    result, _ = run(s, X, y)
    assert not result["iterative_scoring"]["conformal_diagnostic_executed"]
    s._fit_use_conformal_efficiency = True
    with pytest.raises(ResamplingContractError): run(s, X, y)


@pytest.mark.parametrize("pool", [[True, 1], [1, 1], [-1, 0], [0, 99], [0., 1.], np.ma.array([0, 1])])
def test_malformed_prefilter_pool_rejected(pool):
    X, y, context = case()
    s = prepare(selector(), X, y, context)
    s._prefilter_feature_pool = lambda *args, **kwargs: pool
    with pytest.raises(ResamplingContractError): run(s, X, y)


@pytest.mark.parametrize("subset", [[True, 1], [0, 0], [-1, 0], [0, 99], [0., 1.], np.ma.array([0, 1]), []])
def test_invalid_subset_types_and_indices(subset):
    X, y, context = case()
    active = session(X, y, context)
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError): active.score(X, y, subset)
    assert active.evidence["fold_callback_attempts"] == 0


def test_matrix_alias_and_label_reordering_are_not_accepted():
    X, y, context = case()
    active = session(X, y, context)
    active.bind_pool(np.arange(5), 5)
    X[0, 0] += 1
    with pytest.raises(ResamplingContractError): active.score(X, y, [0, 1])
    assert not active.X.flags.writeable
    with pytest.raises(ResamplingContractError): active.score(active.X, y[::-1], [0, 1])


def test_mean_failure_preserves_validated_folds_and_no_subset_score(monkeypatch):
    X, y, context = case()
    active = session(X, y, context, callback=lambda *args: .5)
    active.bind_pool(np.arange(5), 5)
    original = np.mean
    def bad(value, *args, **kwargs):
        if isinstance(value, list) and value == [.5, .5, .5]: return np.inf
        return original(value, *args, **kwargs)
    monkeypatch.setattr(np, "mean", bad)
    with pytest.raises(ResamplingContractError) as caught: active.score(X, y, [0, 1])
    e = caught.value.diagnostics["iterative_scoring"]
    assert e["failure_stage"] == "mean" and e["validated_fold_scores"] == 3 and e["completed_subsets"] == 0


def test_effective_options_cannot_change_after_snapshot():
    X, y, context = case()
    s = prepare(selector(), X, y, context)
    calls = [0]
    def changed(*args):
        calls[0] += 1
        s.performance_balanced_weight = .1
        return .5
    s._strict_iterative_fold_score = changed
    with pytest.raises(ResamplingContractError) as caught: run(s, X, y)
    e = caught.value.diagnostics["iterative_scoring"]
    assert calls[0] == 1 and e["validated_fold_scores"] == 0


def test_final_indices_and_scores_fail_closed(monkeypatch):
    X, y, context = case()
    s = prepare(selector(), X, y, context)
    def bad(*args, scoring_session, **kwargs):
        scoring_session.bind_pool(np.arange(5), 5)
        return {"selected_indices": [True, 2]}, {1: .5, 2: .5}
    monkeypatch.setattr(wrapper, "_iterative_redundancy_pruning_core", bad)
    with pytest.raises(ResamplingContractError): run(s, X, y)


def test_legacy_wrapper_retains_partial_fold_behavior():
    X, y, _ = case()
    calls = [0]
    def scorer(*args):
        calls[0] += 1
        if calls[0] == 1: raise ValueError("legacy skip")
        return .5
    splits = lambda *args: [(np.arange(12), np.arange(12, 24))]*2
    assert wrapper_refine_subset_score(X, y, [0, 1], splits, scorer) == .5


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_exact_protected_policy_plans(policy):
    X, y, context = case()
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(i//2 for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, require_full_coverage=False))
    elif policy == "supplied":
        initial = resolve_cv(context, y, purpose=ITERATIVE_METHOD_PURPOSES[METHODS[0]],
            n_splits=3, n_repeats=1, seed=352)
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(replace(s.assignment, parent_context_fingerprint=None) for s in initial.splits))
    else:
        context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)))
    active = session(X, y, context)
    active.bind_pool(np.arange(5), 5)
    assert np.isfinite(active.score(X, y, [0, 1]))
    assert active.evidence["validated_fold_scores"] == 3


def test_regression_plan_rejects_single_validation_row_before_fit():
    X = np.arange(20, dtype=float).reshape(4, 5)
    y = np.arange(4, dtype=float)
    context = FitResamplingContext.iid(4)
    def make(**request):
        return materialize_scoring_plan(context, y=y, purpose=request["purpose"],
            index_pairs=[([1, 2, 3], [0]), ([0, 2, 3], [1]), ([0, 1], [2, 3])], expected_n_splits=3)
    active = session(X, y, context, problem_type="regression", plan_provider=make,
        callback=lambda *args: pytest.fail("Singleton validation reached regression fit"))
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError): active.score(X, y, [0, 1])
    assert active.evidence["fold_callback_attempts"] == 0


def test_missing_class_support_never_falls_back_to_single_class_score():
    X, y, context = case()
    y[:] = "one"
    active = session(X, y, context, callback=lambda *args: pytest.fail("One-class fold reached fit"))
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError): active.score(X, y, [0, 1])
    assert active.evidence["fold_callback_attempts"] == 0
    assert active.evidence["validated_fold_scores"] == 0


@pytest.mark.parametrize("failure", ["shape", "nan", "negative", "sum", "bool", "mixedbool", "masked", "classes", "predictions"])
def test_malformed_actual_prediction_state_rejected(monkeypatch, failure):
    X, y, context = case()
    original = cv.make_logistic_regression
    def factory(*args, **kwargs):
        model = original(*args, **kwargs)
        oldfit, oldproba, oldpredict = model.fit, model.predict_proba, model.predict
        def fit(*args, **kwargs):
            oldfit(*args, **kwargs)
            if failure == "classes": model.classes_ = model.classes_[::-1]
            return model
        def proba(matrix):
            result = oldproba(matrix)
            if failure == "shape": return result[:, :1]
            if failure == "nan": result[0, 0] = np.nan
            if failure == "negative": result[0, 0] = -.1
            if failure == "sum": result[0] = [.8, .8]
            if failure == "bool": return result.astype(bool)
            if failure == "mixedbool":
                result = result.tolist(); result[0][0] = True
            if failure == "masked": return np.ma.array(result)
            return result
        model.fit, model.predict_proba = fit, proba
        if failure == "predictions": model.predict = lambda matrix: np.full(len(matrix), "unknown")
        return model
    monkeypatch.setattr(cv, "make_logistic_regression", factory)
    active = session(X, y, context)
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError): active.score(X, y, [0, 1])
    assert active.evidence["fold_callback_returns"] == active.evidence["validated_fold_scores"] == 0


def test_regression_float_conversion_overflow_not_counted_as_valid_fold():
    X, y, context = case("regression")
    active = session(X, y, context, problem_type="regression", callback=lambda *args: np.longdouble("1e400"))
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError): active.score(X, y, [0, 1])
    assert active.evidence["fold_callback_returns"] == 1 and active.evidence["validated_fold_scores"] == 0


def test_constant_regression_r2_convention_is_explicit():
    X, y, context = case("regression")
    y[:] = 2.
    active = session(X, y, context, problem_type="regression")
    active.bind_pool(np.arange(5), 5)
    active.score(X, y, [0, 1])
    assert all(fold["metric_metadata"]["constant_target_r2"] == "sklearn_force_finite_true"
        for fold in active.evidence["evaluated_subsets"][0]["folds"])


def test_uncached_sanitized_kernels_and_covariance_fallback_remain_opaque(monkeypatch):
    X, y, context = case()
    s = prepare(selector(), X, y, context)
    s._score_cache = None
    def broken(*args, **kwargs): raise RuntimeError("opaque legacy kernel")
    s.mi_scorer = broken
    s.f_scorer = broken
    result, _ = run(s, X, y)
    assert result["iterative_scoring"]["selection_completed"]
    assert result["iterative_scoring"]["conditioning_scope"].startswith("opaque_full_fit")
    # p > n/2 activates the shrinkage branch; its legacy fallback remains opaque.
    X, y, context = case(features=20)
    s = prepare(selector(), X, y, context)
    monkeypatch.setattr(wrapper.LedoitWolf, "fit", broken)
    result, _ = run(s, X, y)
    assert result["iterative_pruning_corr_estimator"] == "corrcoef_fallback"


def test_escaping_prefilter_or_cache_error_is_tagged_with_zero_folds():
    X, y, context = case()
    s = prepare(selector(), X, y, context)
    def broken(*args, **kwargs): raise RuntimeError("prefilter origin")
    s._prefilter_feature_pool = broken
    with pytest.raises(ResamplingContractError) as caught: run(s, X, y)
    e = caught.value.diagnostics["iterative_scoring"]
    assert e["fold_callback_attempts"] == 0 and e["exception_message"] == "prefilter origin"


@pytest.mark.parametrize("stop", ["min_improvement", "cumulative_loss", "max_rounds"])
def test_nonbudget_pruning_stops_preserve_unscored_trim_semantics(stop):
    X, y, context = case()
    changes = dict(iterative_pruning_max_rounds=1)
    if stop == "min_improvement": changes["iterative_pruning_min_improvement"] = .05
    if stop == "cumulative_loss": changes["iterative_pruning_max_cumulative_loss"] = .01
    s = prepare(selector(**changes), X, y, context)
    def score(a, *args):
        if stop == "max_rounds": return 1./a.shape[1]
        return .5 if a.shape[1] == 5 else .45
    s._strict_iterative_fold_score = score
    result, _ = run(s, X, y)
    expected = dict(min_improvement="min_improvement_not_met", cumulative_loss="cumulative_loss_budget_exhausted", max_rounds="max_rounds_reached")[stop]
    assert result["iterative_pruning_stop_reason"] == expected
    assert not result["iterative_scoring"]["final_selection_scored"]
    assert np.isnan(result["iterative_pruning_best_score_final"])


@pytest.mark.parametrize("boolean", [True, np.bool_(True)])
def test_mixed_boolean_signal_is_rejected_before_coercion(boolean):
    X, y, context = case()
    def callback(a, b, c, d):
        signal = [[.5, .5] for _ in d]
        signal[0] = [boolean, 0.]
        return .5, signal
    active = session(X, y, context, callback=callback)
    active.bind_pool(np.arange(5), 5)
    with pytest.raises(ResamplingContractError): active.score(X, y, [0, 1])
    assert active.evidence["fold_callback_returns"] == 1 and active.evidence["validated_fold_scores"] == 0


def test_strict_callback_only_is_a_rejected_half_contract():
    X, y, _ = case()
    with pytest.raises(ResamplingContractError):
        wrapper.iterative_redundancy_pruning_core(X, y, 2, strict_fold_fn=lambda *args: .5,
            problem_type="classification", random_state=352)


@pytest.mark.parametrize("bad", ["nan", "inf", "masked", "complex", "object", "shape", "labels", "mixed_labels", "target", "seed"])
def test_direct_protected_input_validation_precedes_applicability(bad):
    X, y, context = case(features=1)
    s = prepare(selector(), X, y, context)
    target = 2
    if bad == "nan": X[0, 0] = np.nan
    elif bad == "inf": X[0, 0] = np.inf
    elif bad == "masked": X = np.ma.array(X)
    elif bad == "complex": X = X.astype(complex)
    elif bad == "object": X = X.astype(object)
    elif bad == "shape": X = X.ravel()
    elif bad == "labels": y = y[:, None]
    elif bad == "mixed_labels": y = [0]*(len(y)-1)+["1"]
    elif bad == "target": target = True
    else: s.random_state = True
    with pytest.raises(ResamplingContractError): run(s, X, y, target)


def test_no_scoring_single_class_selection_needs_no_plan():
    X, y, context = case(features=1)
    y[:] = "one"
    s = prepare(selector(), X, y, context, lambda **kwargs: pytest.fail("No score plan needed"))
    result, _ = run(s, X, y)
    assert result["iterative_scoring"]["status"] == "not_executed"


def test_actual_ordinary_prefilter_and_escaping_cache_failure():
    X, y, context = case()
    s = prepare(selector(), X, y, context)
    s._prefilter_feature_pool = FeatureSelector._prefilter_feature_pool.__get__(s)
    result, _ = run(s, X, y)
    assert result["iterative_scoring"]["selection_completed"]
    class BadCache:
        @property
        def mi_scores(self): raise RuntimeError("actual cache origin")
    s._score_cache = BadCache()
    with pytest.raises(ResamplingContractError) as caught: run(s, X, y)
    e = caught.value.diagnostics["iterative_scoring"]
    assert e["fold_callback_attempts"] == 0 and e["exception_message"] == "actual cache origin"


@pytest.mark.parametrize("method", METHODS)
def test_builtin_target_normalization_and_custom_contract_gate(method):
    from tabnetics.feature_selection.contracts import build_default_method_contracts
    X, y, context = case()
    s = prepare(selector(method), X, y, context)
    contract = build_default_method_contracts(s)[method]
    method_fn = s._iterative_redundancy_pruning_selection if method == METHODS[0] else s._iterative_redundancy_pruning_bounded_selection
    result, _ = s._dispatch_method(method, method_fn, contract, X, y, 0, None)
    assert len(result["selected_indices"]) == 1
    class Rejected:
        estimated_runtime_class = "fast"
        def supports_dataset(self, **kwargs): return False
        def compute(self, *args): pytest.fail("Custom contract rejection bypassed")
    rejected, _ = s._dispatch_method(method, method_fn, Rejected(), X, y, 2, None)
    assert rejected["skipped_by_contract"] and "iterative_scoring" not in rejected


def test_only_interrupted_round_trials_are_discarded_by_later_budget_exit():
    X, y, context = case()
    s = prepare(selector(METHODS[1], iterative_pruning_max_rounds=3,
        iterative_pruning_bounded_max_evaluations=6), X, y, context)
    s._strict_iterative_fold_score = lambda a, *args: 1./a.shape[1]
    result, _ = run(s, X, y)
    records = result["iterative_scoring"]["evaluated_subsets"]
    assert len(records) == 6 and sum(record["accepted"] for record in records) == 2
    assert sum(record.get("discard_reason") == "not_accepted" for record in records[1:5]) == 3
    assert records[-1]["discard_reason"] == "budget_exit" and not records[-1]["accepted"]
    assert result["iterative_pruning_stop_reason"] == "evaluation_budget_exhausted"
