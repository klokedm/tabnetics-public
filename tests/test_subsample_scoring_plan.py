"""Protected single holdouts: independent formulas, immutable lineage and failures."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest
from sklearn.linear_model import Lasso, Ridge
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, mean_squared_error, mean_absolute_error, r2_score

from tabnetics.core.compat import make_logistic_regression
from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection import stability_base as methods
from tabnetics.feature_selection import cv as scoring_cv
from tabnetics.feature_selection.scoring_plans import (SUBSAMPLE_SCORING_PURPOSE, SUBSAMPLE_OPTION_MAP,
    require_subsample_request, require_matching_scoring_labels, validate_subsample_plan,
    subsample_split_id, subsample_selector_options)
from tabnetics.pipeline.resampling import (FitResamplingContext, ResamplingPolicy, SplitAssignment,
    ResamplingContractError, resolve_holdout, materialize_scoring_holdout, validate_scoring_holdout,
    materialize_scoring_plan, validate_scoring_plan)

PURPOSE = SUBSAMPLE_SCORING_PURPOSE


def case(problem="classification", label_type="int", n=80, features=5):
    rng = np.random.default_rng(355)
    X = rng.normal(size=(n, features))
    codes = np.arange(n) % 2
    if features: X[:, 0] += codes*2
    y = X[:, 0] + .2*rng.normal(size=n) if problem == "regression" else codes
    if problem == "classification":
        if label_type == "str": y = np.asarray(["a" if c == 0 else "b" for c in codes])
        elif label_type == "float": y = codes.astype(float)*3+2.
        elif label_type == "bool": y = codes.astype(bool)
    context = FitResamplingContext(n_rows=n, row_ids=tuple(f"r{i}" for i in range(n)),
        patient_ids=tuple(f"p{i}" for i in range(n)),
        policy=ResamplingPolicy(kind="stratified_group" if problem == "classification" else "group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def runner(problem="classification", **changes):
    kwargs = dict(subsample_fraction=.5, selection_threshold=.6, n_bootstrap_iterations=2, random_state=355,
        problem_type=problem, linear_svm_max_iter=3000, mrmr_max_features=40,
        use_loss_guided_validation=True, validation_fraction=.25, validation_quantile=.4, validation_min_samples=6,
        parallel_n_jobs=1)
    kwargs.update(changes)
    return methods.SubsampleStability(**kwargs)


def config(engine):
    return {name: getattr(engine, name) for name in SUBSAMPLE_OPTION_MAP}


def strict_score(problem="classification", seed=355):
    return lambda X, y, V, z: scoring_cv.fit_and_score_fold(X, y, V, z, problem, seed,
        .5, .5, False, 3., 3, 2000, strict_scoring=True)


def provider(context, y, engine, calls=None):
    def make(**request):
        require_subsample_request(request, engine.problem_type, config(engine))
        rows = request["source_row_indices"]
        require_matching_scoring_labels(request["y"], np.asarray(y)[list(rows)], PURPOSE)
        child = context.take(rows)
        resolved = resolve_holdout(child, request["y"], purpose=PURPOSE, seed=request["seed"],
            test_size=request["requested_n_validation"]/len(rows),
            supplied_split_id=request["supplied_split_id"] if child.policy.kind == "supplied" else None)
        plan = materialize_scoring_holdout(child, y=request["y"], purpose=PURPOSE, index_pairs=resolved.index_pairs())
        if calls is not None: calls.append((dict(request), plan))
        return plan
    make.supports_source_row_indices = True
    return make


def pool(X, y, max_features):
    # Reordered feature scope makes coefficient-to-source mapping observable.
    return np.arange(X.shape[1]-1, -1, -1, dtype=int)


def run(X, y, context, engine=None, plan_provider=None, score_fn=None, **kwargs):
    engine = runner() if engine is None else engine
    return engine.run(X, y, 3, pool, resampling_context=context,
        scoring_plan_provider=plan_provider or provider(context, y, engine),
        fit_score_fn=score_fn or strict_score(engine.problem_type, engine.random_state), **kwargs)


def failure(call, stage=None):
    with pytest.raises(ResamplingContractError) as caught: call()
    error = caught.value
    assert error.diagnostics["scoring_consumer"] == PURPOSE
    evidence = error.diagnostics.get("subsample_scoring")
    if evidence is not None:
        assert evidence["status"] == "failed" and not evidence["selection_completed"]
        if stage is not None: assert evidence["failure_stage"] == stage
    return error, evidence


def independent_score(X, y, V, z, problem, seed):
    if problem == "classification":
        model = make_logistic_regression(solver="lbfgs", penalty="l2", C=1., max_iter=2000,
            class_weight="balanced", random_state=seed).fit(X, y)
        predictions, probabilities = model.predict(V), model.predict_proba(V)
        score = .5*balanced_accuracy_score(z, predictions)+.5*f1_score(z, predictions, average="macro")
        return .8*score+.2*roc_auc_score(z, probabilities[:, 1])
    model = Ridge(alpha=1., random_state=seed).fit(X, y)
    predictions = model.predict(V)
    return -(.6*np.sqrt(mean_squared_error(z, predictions))+.4*mean_absolute_error(z, predictions))/(np.std(y)+1e-8)+.1*r2_score(z, predictions)


@pytest.mark.parametrize("problem,label_type", [("classification", "int"), ("classification", "str"),
    ("classification", "float"), ("classification", "bool"), ("regression", "float")])
@pytest.mark.parametrize("jobs", [1, 3])
def test_independent_draw_coefficients_metric_quantile_and_ranking(problem, label_type, jobs):
    X, y, context = case(problem, label_type)
    engine = runner(problem, parallel_n_jobs=jobs)
    calls = []
    result, all_scores = run(X, y, context, engine, provider(context, y, engine, calls))
    evidence = result["subsample_scoring"]
    assert evidence["completed_sparse_fits"] == evidence["completed_scores"] == evidence["scheduled_tasks"] == 4
    rng = np.random.default_rng(355)
    half_rows = []
    for _ in range(2):
        chosen = rng.choice(np.arange(len(y)), size=40, replace=False)
        half_rows.extend([chosen, np.asarray([i for i in range(len(y)) if i not in chosen])])
    coefficients, scores = [], []
    columns = np.arange(X.shape[1]-1, -1, -1)
    for ordinal, (record, rows, (request, plan)) in enumerate(zip(evidence["half_records"], half_rows, calls)):
        assert record["source_row_indices"] == tuple(rows)
        assert record["original_labels"] == tuple(y[rows])
        assert request["method_seed"] == request["scorer_seed"] == 355
        assert request["sparse_seed"] == 355+ordinal
        assert request["holdout_seed"] == request["seed"] == 456+ordinal
        assert request["requested_n_validation"] == 10 and request["expected_n_splits"] == 1
        assert "n_repeats" not in request and "n_splits" not in request
        assert request["supplied_split_id"] == f"{PURPOSE}:stability_subsample:seed355:round{ordinal//2}:half{ordinal%2}"
        local_fit, local_validation = plan.index_pairs()[0]
        fit, validation = rows[list(local_fit)], rows[list(local_validation)]
        assert record["fit_indices"] == tuple(fit) and record["validation_indices"] == tuple(validation)
        matrix = X[:, columns]
        model = (LinearSVC(penalty="l1", dual=False, C=.18, random_state=355+ordinal, max_iter=3000)
                 if problem == "classification" else Lasso(alpha=.01, random_state=355+ordinal, max_iter=3000))
        model.fit(matrix[fit], y[fit])
        weights = np.abs(model.coef_)
        if problem == "classification": weights = weights.mean(axis=0)
        coefficients.append(weights)
        chosen = np.flatnonzero(weights > 1e-8)
        if not len(chosen): chosen = np.array([int(np.argmax(weights))])
        score = independent_score(matrix[fit][:, chosen], y[fit], matrix[validation][:, chosen], y[validation], problem, 355)
        scores.append(score)
        np.testing.assert_allclose(record["coefficients"], weights, rtol=1e-11, atol=1e-11)
        assert record["validation_score"] == pytest.approx(score, rel=1e-11, abs=1e-11)
        assert record["internally_completed_fits"] is None and record["status"] == "completed"
    weights, scores = np.asarray(coefficients), np.asarray(scores)
    threshold = np.quantile(scores, .4)
    keep = scores >= threshold
    frequency = (weights[keep] > 1e-8).mean(axis=0)
    average = weights[keep].mean(axis=0)
    normalized = (average-average.min())/(average.max()-average.min()) if average.max()-average.min() >= 1e-12 else np.full_like(average, .5)
    expected_scores = .75*frequency+.25*normalized
    stable = np.flatnonzero(frequency >= .6)
    selected = list(stable[np.argsort(expected_scores[stable])[::-1]])
    selected.extend(int(i) for i in np.argsort(expected_scores)[::-1] if i not in selected)
    np.testing.assert_array_equal(result["selected_indices"], columns[selected[:3]])
    np.testing.assert_allclose(result["selection_frequency"][columns], frequency)
    np.testing.assert_allclose(result["stability_score"][columns], expected_scores)
    np.testing.assert_allclose([all_scores[int(i)] for i in columns], expected_scores)
    assert evidence["keep_mask"] == tuple(keep) and result["n_fits"] == keep.sum()


def test_one_holdout_api_does_not_weaken_cv_minimum():
    X, y, context = case()
    resolved = resolve_holdout(context, y, seed=355, purpose=PURPOSE, test_size=.25)
    pairs = resolved.index_pairs()
    plan = materialize_scoring_holdout(context, y=y, purpose=PURPOSE, index_pairs=pairs)
    assert validate_scoring_holdout(plan, context=context, y=y, purpose=PURPOSE).expected_n_splits == 1
    with pytest.raises(ResamplingContractError): materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=1)
    with pytest.raises(ResamplingContractError): validate_scoring_plan(plan, context=context, y=y, purpose=PURPOSE)
    for wrong in ((), pairs+pairs):
        with pytest.raises(ResamplingContractError): materialize_scoring_holdout(context, y=y, purpose=PURPOSE, index_pairs=wrong)
    cv = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs+pairs, expected_n_splits=2)
    with pytest.raises(ResamplingContractError): validate_scoring_holdout(cv, context=context, y=y, purpose=PURPOSE)


@pytest.mark.parametrize("bad", ["none", "raises", "purpose", "count", "context", "labels", "mutable", "train_small", "val_small"])
def test_bad_plan_pre_generation_launches_no_model_tasks(monkeypatch, bad):
    X, y, context = case()
    engine = runner()
    good = provider(context, y, engine)
    calls = []
    def make(**request):
        calls.append(request)
        if len(calls) == 1: return good(**request)
        if bad == "none": return None
        if bad == "raises": raise ArithmeticError("actual provider origin")
        plan = good(**request)
        if bad == "purpose": return replace(plan, purpose="other")
        if bad == "count": return replace(plan, expected_n_splits=2)
        if bad == "context": return replace(plan, context_fingerprint="other")
        if bad == "labels": return replace(plan, labels_fingerprint="other")
        if bad == "mutable": return list(plan.index_pairs())
        child = context.take(request["source_row_indices"])
        labels = np.asarray(request["y"])
        small = [int(np.flatnonzero(labels == cls)[0]) for cls in np.unique(labels)]
        rest = [i for i in range(len(labels)) if i not in small]
        pair = (small, rest) if bad == "train_small" else (rest, small)
        return materialize_scoring_holdout(child, y=request["y"], purpose=PURPOSE, index_pairs=(pair,))
    make.supports_source_row_indices = True
    monkeypatch.setattr(LinearSVC, "fit", lambda *a, **k: pytest.fail("plan pregen must complete before fits"))
    error, evidence = failure(lambda: run(X, y, context, engine, make), "plans")
    assert evidence["scheduled_tasks"] == evidence["completed_sparse_fits"] == 0
    assert evidence["half_records"][0]["plan_validated"]
    assert evidence["half_records"][1]["status"] == "failed"
    if bad == "raises": assert error.diagnostics["exception_type"] == "ArithmeticError"


@pytest.mark.parametrize("change", [{"seed": 99}, {"sparse_seed": True}, {"holdout_seed": 99}, {"scorer_seed": 99},
    {"round_index": 2}, {"half_index": 2}, {"origin_method": "ipss"}, {"validation_fraction": .5},
    {"validation_min_samples": 3}, {"requested_n_validation": 11}, {"expected_n_splits": True},
    {"n_repeats": 1}, {"supplied_split_id": "wrong"}, {"source_row_indices": tuple([0]*40)}])
def test_request_exact_size_origin_and_seed_contract(change):
    X, y, context = case()
    engine = runner()
    request = dict(y=tuple(y[:40]), source_row_indices=tuple(range(40)), purpose=PURPOSE,
        origin_method="stability_subsample", method_seed=355, round_index=0, half_index=0,
        sparse_seed=355, holdout_seed=456, scorer_seed=355, seed=456, validation_fraction=.25,
        validation_min_samples=6, requested_n_validation=10, expected_n_splits=1,
        supplied_split_id=subsample_split_id("stability_subsample", 355, 0, 0))
    request.update(change)
    failure(lambda: require_subsample_request(request, "classification", config(engine)))


@pytest.mark.parametrize("seam", ["metric_options", "origin_method", "resampling_context", "scoring_plan_provider"])
def test_incomplete_protected_seams_never_execute_iid(monkeypatch, seam):
    X, y, context = case()
    value = {} if seam == "metric_options" else "stability_subsample" if seam == "origin_method" else context if seam == "resampling_context" else provider(context, y, runner())
    monkeypatch.setattr(LinearSVC, "fit", lambda *a, **k: pytest.fail("incomplete seam cannot fit"))
    failure(lambda: runner().run(X, y, 3, pool, **{seam: value}), "preflight")


@pytest.mark.parametrize("bad", ["boolean", "nan", "shape", "mask", "mixed_bool", "classes"])
def test_real_sparse_fit_malformed_state_fails_before_score(monkeypatch, bad):
    X, y, context = case()
    original = LinearSVC.fit
    def corrupt(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if bad == "boolean": self.coef_ = np.ones(self.coef_.shape, dtype=bool)
        elif bad == "nan": self.coef_[0, 0] = np.nan
        elif bad == "shape": self.coef_ = self.coef_.ravel()
        elif bad == "mask": self.coef_ = np.ma.array(self.coef_, mask=False)
        elif bad == "mixed_bool": self.coef_ = self.coef_.tolist(); self.coef_[0][0] = True
        elif bad == "classes": self.classes_ = self.classes_[::-1]
        return result
    monkeypatch.setattr(LinearSVC, "fit", corrupt)
    def forbidden(*args): pytest.fail("bad coefficients must not score")
    _, evidence = failure(lambda: run(X, y, context, score_fn=forbidden), "tasks")
    first = evidence["half_records"][0]
    assert first["sparse_fit_returned"] and not first["sparse_fit_validated"] and not first["score_attempted"]


@pytest.mark.parametrize("bad", ["score_bool", "score_inf", "score_range", "probability_range", "probability_sum", "signal_bool", "signal_mask", "signal_shape"])
def test_malformed_score_or_probability_signal_fails_closed(bad):
    X, y, context = case()
    real = strict_score()
    def wrong(*args):
        score, signal, meta = real(*args)
        if bad == "score_bool": score = True
        elif bad == "score_inf": score = np.inf
        elif bad == "score_range": score = 2.
        elif bad == "probability_range": signal[0] = [-.1, 1.1]
        elif bad == "probability_sum": signal[0] = [.8, .8]
        elif bad == "signal_bool": signal = signal.tolist(); signal[0][0] = True
        elif bad == "signal_mask": signal = np.ma.array(signal, mask=False)
        elif bad == "signal_shape": signal = signal[:, 0]
        return score, signal, meta
    _, evidence = failure(lambda: run(X, y, context, score_fn=wrong), "tasks")
    rec = evidence["half_records"][0]
    assert rec["sparse_fit_validated"] and rec["score_returned"] and not rec["score_validated"]
    assert evidence["completed_scores"] == 0


def test_real_later_auc_failure_preserves_earlier_completed_task(monkeypatch):
    X, y, context = case()
    original = scoring_cv.roc_auc_score
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2: raise ArithmeticError("actual second AUC failure")
        return original(*args, **kwargs)
    monkeypatch.setattr(scoring_cv, "roc_auc_score", fail)
    error, evidence = failure(lambda: run(X, y, context), "tasks")
    assert error.diagnostics["exception_type"] == "ArithmeticError"
    assert evidence["completed_sparse_fits"] == 2 and evidence["completed_scores"] == 1
    assert evidence["scheduled_tasks"] == 2
    first, second = evidence["half_records"][:2]
    assert first["score_validated"] and second["score_attempted"] and not second["score_returned"]
    assert second["internally_completed_fits"] is None
    assert not any(r["scheduled"] for r in evidence["half_records"][2:])


def test_threaded_failure_settles_out_of_order_tasks(monkeypatch):
    X, y, context = case()
    engine = runner(parallel_n_jobs=4, use_loss_guided_validation=False)
    # Delay the task before entering liblinear. Waiting while holding the
    # solver lock would prevent the later task from making progress.
    original = methods._fit_linear_svc
    later_completed = Event()
    order = []
    def fit(self, *args, **kwargs):
        if self.random_state == 356:
            assert later_completed.wait(10)
            order.append(356)
            raise ArithmeticError("second ordinal fails after fourth completes")
        result = original(self, *args, **kwargs)
        order.append(self.random_state)
        if self.random_state == 358: later_completed.set()
        return result
    monkeypatch.setattr(methods, "_fit_linear_svc", fit)
    error, evidence = failure(lambda: run(X, y, context, engine), "tasks")
    assert order.index(358) < order.index(356)
    assert error.diagnostics["exception_type"] == "ArithmeticError"
    assert evidence["scheduled_tasks"] == 4 and evidence["completed_sparse_fits"] == 3
    assert [r["status"] for r in evidence["half_records"]] == ["completed", "failed", "completed", "completed"]
    assert all(r["started"] and r["sparse_fit_attempted"] for r in evidence["half_records"])
    assert evidence["completed_scores"] == 0


def test_executor_submit_failure_keeps_joined_prior_work(monkeypatch):
    X, y, context = case()
    engine = runner(parallel_n_jobs=3)
    original = ThreadPoolExecutor.submit
    submitted = []
    def submit(self, *args, **kwargs):
        if submitted: raise RuntimeError("second executor submit failed")
        future = original(self, *args, **kwargs)
        submitted.append(future)
        return future
    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    error, evidence = failure(lambda: run(X, y, context, engine), "tasks")
    assert error.diagnostics["exception_type"] == "RuntimeError"
    assert submitted[0].done()
    assert evidence["scheduled_tasks"] == evidence["completed_sparse_fits"] == evidence["completed_scores"] == 1
    assert evidence["half_records"][0]["status"] == "completed"
    assert not any(r["scheduled"] or r["started"] for r in evidence["half_records"][1:])


def test_build_failure_does_not_claim_selection_completion(monkeypatch):
    X, y, context = case()
    def fail(*args, **kwargs): raise LookupError("actual result build failure")
    engine = runner()
    monkeypatch.setattr(engine, "_build_result", fail)
    _, evidence = failure(lambda: run(X, y, context, engine), "build_result")
    assert evidence["completed_scores"] == 4 and evidence["completed_sparse_fits"] == 4
    assert not evidence["selection_completed"]


def test_subspace_postprocess_failure_retains_completed_inner_work(monkeypatch):
    X, y, context = case()
    selector = FeatureSelector(enabled_methods=["subspace_stability"], random_state=355,
        n_bootstrap_iterations=2, stability_use_loss_guided_validation=True, stability_validation_min_samples=6)
    selector._subsample_scoring_required = True
    selector._resampling_context = context
    selector._resampling_plan_provider = provider(context, y, runner())
    monkeypatch.setattr(selector, "_prefilter_feature_pool", pool)
    original = methods.SubsampleStability.run
    def complete_then_break(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        # Subspace's postprocessing reads this result after the inner record was saved.
        result[0]["selection_frequency"] = object()
        return result
    monkeypatch.setattr(methods.SubsampleStability, "run", complete_then_break)
    _, evidence = failure(lambda: selector._subspace_stability_selection(X, y, 3), "subspace_postprocessing")
    assert evidence["inner_selection_completed"] and evidence["completed_scores"] == 4


@pytest.mark.parametrize("reason", ["disabled", "small", "one_class", "zero_features", "empty_pool", "small_requested_fit"])
def test_no_score_paths_do_not_request_or_score(monkeypatch, reason):
    X, y, context = case(n=16 if reason == "small_requested_fit" else 12 if reason == "small" else 80)
    engine = runner(use_loss_guided_validation=reason != "disabled")
    if reason == "one_class": y[:] = 1
    if reason == "zero_features": X = X[:, :0]
    if reason == "small_requested_fit": engine.validation_min_samples = 6  # halves8, request6 leaves fit2
    def forbidden(*args, **kwargs): pytest.fail("no-score path must not request/score")
    forbidden.supports_source_row_indices = True
    if reason == "empty_pool": monkeypatch.setattr(engine, "_setup_pool", lambda *a, **k: np.array([], dtype=int))
    result, _ = run(X, y, context, engine, forbidden, forbidden)
    evidence = result["subsample_scoring"]
    assert evidence["completed_scores"] == 0
    assert not any(r["plan_requested"] or r["score_attempted"] for r in evidence["half_records"])
    if reason in {"disabled", "small"}:
        assert evidence["status"] == "completed" and evidence["score_scope"] == "training_only"
        assert evidence["completed_sparse_fits"] > 0
    else:
        assert evidence["status"] == "not_applicable" and evidence["completed_sparse_fits"] == 0


def test_minimum_keep_explicitly_records_retained_unscored_fit(monkeypatch):
    X, y, context = case(n=12)
    y[:] = 0; y[:2] = 1
    engine = runner(n_bootstrap_iterations=7, validation_min_samples=3, subsample_fraction=.75)
    counter = []
    def halves(rng, n, size):
        counter.append(1)
        # One legal mixed large half scores; later large halves are one-class,
        # while their small mixed complements fit without holdout eligibility.
        large = np.arange(9) if len(counter) == 1 else np.arange(3, 12)
        small = np.array([i for i in range(12) if i not in large])
        return large, small
    monkeypatch.setattr(engine, "_complementary_split", halves)
    def exact(**request):
        rows = request["source_row_indices"]
        child = context.take(rows)
        return materialize_scoring_holdout(child, y=request["y"], purpose=PURPOSE,
            index_pairs=(((0, 2, 3, 4, 5, 6), (1, 7, 8)),))
    exact.supports_source_row_indices = True
    result, _ = run(X, y, context, engine, exact)
    evidence = result["subsample_scoring"]
    assert evidence["completed_scores"] == 1 and evidence["completed_sparse_fits"] == 7
    assert result["n_fits"] == 2 and result["loss_guided_validation_fallback"]
    unscored_kept = [r for r in evidence["half_records"] if r["kept"] and not r["score_validated"]]
    assert len(unscored_kept) == 1 and unscored_kept[0]["retention_reason"] == "retained_by_minimum_count"


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal"])
def test_protected_group_and_time_actual_boundaries(policy):
    problem = "classification" if policy == "stratified_group" else "regression"
    X, y, context = case(problem)
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(range(len(y))),
            policy=ResamplingPolicy(kind=policy, temporal_gap=1, require_full_coverage=False))
    else:
        context = replace(context, patient_ids=tuple(f"patient{i//2}" for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)))
    result, _ = run(X, y, context, runner(problem))
    for rec in result["subsample_scoring"]["half_records"]:
        fit, validation = rec["fit_indices"], rec["validation_indices"]
        assert len(fit) >= 3 and len(validation) >= 6
        assert rec["actual_train_count"] == len(fit) and rec["actual_validation_count"] == len(validation)
        if policy == "blocked_temporal":
            assert max(fit) < min(validation)
            assert len(set(rec["source_row_indices"])-set(fit)-set(validation)) >= 1
        else:
            assert not {context.patient_ids[i] for i in fit} & {context.patient_ids[i] for i in validation}


def supplied_case():
    X, y, context = case()
    engine = runner()
    rng = np.random.default_rng(355)
    assignments = []
    for i in range(2):
        a = rng.choice(np.arange(80), 40, replace=False)
        b = np.array([j for j in range(80) if j not in a])
        for j, rows in enumerate((a, b)):
            child = context.take(rows)
            resolved = resolve_holdout(child, y[rows], seed=456+2*i+j, test_size=.25, purpose=PURPOSE)
            train, test = resolved.index_pairs()[0]
            assignments.append(SplitAssignment(scope=PURPOSE, split_id=subsample_split_id("stability_subsample", 355, i, j),
                train_indices=tuple(rows[list(train)].tolist()), test_indices=tuple(rows[list(test)].tolist()),
                allow_unassigned=True))
    assignments.append(replace(assignments[0], split_id=subsample_split_id("tigress_stability", 355, 0, 0)))
    context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",), require_full_coverage=False),
        supplied_splits=tuple(assignments))
    return X, y, context, engine


def test_supplied_draw_ids_choose_exact_assignment_among_survivors():
    X, y, context, engine = supplied_case()
    result, _ = run(X, y, context, engine)
    assert result["subsample_scoring"]["completed_scores"] == 4
    for i, rec in enumerate(result["subsample_scoring"]["half_records"]):
        assert set(rec["fit_indices"]) == set(context.supplied_splits[i].train_indices)
        assert set(rec["validation_indices"]) == set(context.supplied_splits[i].test_indices)


@pytest.mark.parametrize("defect", ["missing", "wrong_method", "wrong_round", "wrong_scope", "not_contained"])
def test_supplied_missing_exact_draw_assignment_has_no_fallback(monkeypatch, defect):
    X, y, context, engine = supplied_case()
    assignments = list(context.supplied_splits)
    if defect == "missing": assignments = assignments[1:]
    elif defect == "wrong_method": assignments[0] = replace(assignments[0], split_id="other-method")
    elif defect == "wrong_round": assignments[0] = replace(assignments[0], split_id="other-round")
    elif defect == "wrong_scope": assignments[0] = replace(assignments[0], scope="other-scope")
    elif defect == "not_contained":
        absent = next(i for i in range(80) if i not in assignments[0].train_indices+assignments[0].test_indices)
        assignments[0] = replace(assignments[0], train_indices=assignments[0].train_indices+(absent,))
    context = replace(context, supplied_splits=tuple(assignments))
    monkeypatch.setattr(LinearSVC, "fit", lambda *a, **k: pytest.fail("bad supplied plan must fail pregen"))
    _, evidence = failure(lambda: run(X, y, context, engine), "plans")
    assert evidence["scheduled_tasks"] == 0


@pytest.mark.parametrize("problem", ["classification", "regression"])
def test_literal_iid_draw_rng_and_numeric_parity(problem):
    from sklearn.model_selection import StratifiedShuffleSplit
    X, y, _ = case(problem)
    engine = runner(problem)
    score = strict_score(problem)
    def legacy_shape(*args): return score(*args)[:2]
    result, all_scores = engine.run(X, y, 3, pool, fit_score_fn=legacy_shape)
    rng = np.random.default_rng(355)
    columns = np.arange(X.shape[1]-1, -1, -1)
    matrix = X[:, columns]
    coefficients, scores = [], []
    for i in range(2):
        chosen = rng.choice(np.arange(len(y)), 40, replace=False)
        complement = np.asarray([j for j in range(len(y)) if j not in chosen])
        for j, rows in enumerate((chosen, complement)):
            if problem == "classification":
                a, b = next(StratifiedShuffleSplit(n_splits=1, test_size=10, random_state=456+2*i+j).split(np.zeros((40, 1)), y[rows]))
            else:
                permutation = rng.permutation(40)
                b, a = permutation[:10], permutation[10:]
            fit, validation = rows[a], rows[b]
            model = (LinearSVC(penalty="l1", dual=False, C=.18, random_state=355+2*i+j, max_iter=3000)
                if problem == "classification" else Lasso(alpha=.01, random_state=355+2*i+j, max_iter=3000))
            model.fit(matrix[fit], y[fit])
            weights = np.abs(model.coef_)
            if weights.ndim == 2: weights = weights.mean(axis=0)
            coefficients.append(weights)
            chosen = np.flatnonzero(weights > 1e-8)
            if not len(chosen): chosen = [int(np.argmax(weights))]
            scores.append(independent_score(matrix[fit][:, chosen], y[fit], matrix[validation][:, chosen], y[validation], problem, 355))
    coefficients, scores = np.asarray(coefficients), np.asarray(scores)
    keep = scores >= np.quantile(scores, .4)
    frequency = (coefficients[keep] > 1e-8).mean(axis=0)
    average = coefficients[keep].mean(axis=0)
    normalized = (average-average.min())/(average.max()-average.min()) if average.max()-average.min() >= 1e-12 else np.full_like(average, .5)
    expected = .75*frequency+.25*normalized
    np.testing.assert_allclose(result["stability_score"][columns], expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(result["selection_frequency"][columns], frequency)
    assert "subsample_scoring" not in result


def test_protected_serial_and_parallel_records_agree():
    _check_parallel_records("regression")


def test_protected_classifier_parallel_coefficients_agree():
    _check_parallel_records("classification")


def _check_parallel_records(problem):
    X, y, context = case(problem)
    a, scores_a = run(X, y, context, runner(problem, parallel_n_jobs=1))
    b, scores_b = run(X, y, context, runner(problem, parallel_n_jobs=3))
    np.testing.assert_array_equal(a["selected_indices"], b["selected_indices"])
    np.testing.assert_allclose(list(scores_a.values()), list(scores_b.values()))
    for left, right in zip(a["subsample_scoring"]["half_records"], b["subsample_scoring"]["half_records"]):
        assert left["source_row_indices"] == right["source_row_indices"]
        assert left["fit_indices"] == right["fit_indices"] and left["validation_indices"] == right["validation_indices"]
        assert left["coefficients"] == right["coefficients"]
        assert left["validation_score"] == pytest.approx(right["validation_score"])
        assert left["status"] == right["status"] == "completed"


def test_uint32_modulo_seeds_preserve_family_convention():
    X, y, context = case()
    engine = runner(random_state=2**32-1)
    result, _ = run(X, y, context, engine)
    evidence = result["subsample_scoring"]
    assert [r["sparse_seed"] for r in evidence["half_records"]] == [2**32-1, 0, 1, 2]
    assert [r["holdout_seed"] for r in evidence["half_records"]] == [100, 101, 102, 103]
    assert all(r["scorer_seed"] == 2**32-1 for r in evidence["half_records"])


def test_immutable_indices_and_source_aliases_cannot_redirect_computation():
    X, y, context = case()
    saved_X, saved_y = X.copy(), y.copy()
    expected, expected_scores = run(saved_X, saved_y, context)
    good = provider(context, saved_y, runner())
    def mutate(**request):
        with pytest.raises(TypeError): request["source_row_indices"][0] = 99
        with pytest.raises(TypeError): request["y"][0] = 99
        X[:] = 1e9; y[:] = 99
        return good(**request)
    mutate.supports_source_row_indices = True
    result, scores = run(X, y, context, plan_provider=mutate)
    assert scores == expected_scores
    np.testing.assert_array_equal(result["selected_indices"], expected["selected_indices"])
    immutable = methods._subsample_indices((2, 0, 3))
    with pytest.raises(ValueError): immutable.setflags(write=True)
    with pytest.raises(ValueError): immutable[0] = 1


@pytest.mark.parametrize("attribute,value", [("problem_type", "regression"), ("random_state", 356),
    ("stability_validation_fraction", .4), ("stability_validation_min_samples", 7),
    ("stability_use_loss_guided_validation", False), ("performance_balanced_weight", .8)])
def test_selector_provider_mutation_rejected_before_any_fit(monkeypatch, attribute, value):
    X, y, context = case()
    selector = FeatureSelector(random_state=355, enabled_methods=["stability_subsample"], n_bootstrap_iterations=2,
        stability_use_loss_guided_validation=True, stability_validation_min_samples=6)
    selector._subsample_scoring_required = True
    selector._resampling_context = context
    # Bind request validation to the selector's actual normalized configuration.
    values = subsample_selector_options(selector)
    engine = runner(subsample_fraction=values["subsample_fraction"], validation_fraction=values["validation_fraction"],
        validation_quantile=values["validation_quantile"])
    good = provider(context, y, engine)
    def mutate(**request):
        plan = good(**request)
        setattr(selector, attribute, value)
        return plan
    mutate.supports_source_row_indices = True
    selector._resampling_plan_provider = mutate
    monkeypatch.setattr(LinearSVC, "fit", lambda *a, **k: pytest.fail("mutated config cannot fit"))
    error, evidence = failure(lambda: selector._stability_subsample_selection(X, y, 3), "plans")
    assert error.code == "subsample_options_changed" and evidence["scheduled_tasks"] == 0


@pytest.mark.parametrize("name,value", [("n_bootstrap_iterations", True), ("validation_fraction", np.nan),
    ("validation_min_samples", 2), ("parallel_n_jobs", 0), ("random_state", -1),
    ("use_loss_guided_validation", 1), ("selection_threshold_method", "unknown")])
def test_malformed_effective_runner_options_fail_before_draw(monkeypatch, name, value):
    X, y, context = case()
    engine = runner()
    setattr(engine, name, value)
    monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: pytest.fail("invalid config cannot draw"))
    failure(lambda: run(X, y, context, engine), "preflight")


@pytest.mark.parametrize("bad", ["nan", "boolean", "duplicate", "out_of_range"])
def test_malformed_pool_rejected_before_draw(monkeypatch, bad):
    X, y, context = case()
    engine = runner()
    wrong = {"nan": [np.nan], "boolean": [True, 0], "duplicate": [0, 0], "out_of_range": [5]}[bad]
    monkeypatch.setattr(engine, "_setup_pool", lambda *a, **k: wrong)
    failure(lambda: run(X, y, context, engine), "pool")


def test_multimodel_rejected_when_demanded_but_dormant_no_score_allowed():
    X, y, context = case()
    metrics = dict(eval_models_enabled=True)
    _, evidence = failure(lambda: run(X, y, context, metric_options=metrics), "plans")
    assert evidence["scheduled_tasks"] == 0
    result, _ = run(X, y, context, runner(use_loss_guided_validation=False), metric_options=metrics)
    assert result["subsample_scoring"]["completed_scores"] == 0


def test_actual_group_class_infeasibility_cannot_use_random_fallback(monkeypatch):
    X, y, context = case()
    context = replace(context, patient_ids=tuple(f"class{v}" for v in y))
    monkeypatch.setattr(LinearSVC, "fit", lambda *a, **k: pytest.fail("infeasible plan cannot fit"))
    _, evidence = failure(lambda: run(X, y, context), "plans")
    assert evidence["scheduled_tasks"] == 0
