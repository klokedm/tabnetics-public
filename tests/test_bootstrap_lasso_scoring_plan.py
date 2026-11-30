"""Exact replacement-bootstrap lineage and public LassoCV numerical witnesses."""
from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import LassoCV, Lasso
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold

from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.methods import embedded as methods
from tabnetics.feature_selection.scoring_plans import (
    BOOTSTRAP_LASSO_SCORING_PURPOSE, require_bootstrap_lasso_request,
    bootstrap_lasso_counts, require_matching_scoring_labels, scoring_child_context,
)
from tabnetics.pipeline.resampling import (FitResamplingContext, ResamplingPolicy,
    ResamplingContractError, resolve_cv, materialize_scoring_plan)

PURPOSE = BOOTSTRAP_LASSO_SCORING_PURPOSE


def case(problem="classification", kind="int", n=80, features=4):
    X = np.random.default_rng(354).normal(size=(n, features))
    y = np.arange(n) % 2
    if problem == "regression": y = .7 * X[:, 0] + np.random.default_rng(89).normal(size=n)*.1
    elif kind == "float": y = y.astype(float)*3.+2.
    elif kind == "bool": y = y.astype(bool)
    if features and problem == "classification": X[:, 0] += y
    context = FitResamplingContext(n_rows=n, row_ids=tuple(f"r{i}" for i in range(n)),
        patient_ids=tuple(f"p{i}" for i in range(n)),
        policy=ResamplingPolicy(kind="stratified_group" if problem == "classification" else "group",
                                enforced_boundaries=("patient_ids",)))
    return X, y, context


def config(B=2, K=3, R=1):
    return dict(n_bootstrap_iterations=B, inner_cv_splits=K, inner_cv_repeats=R)


def provider(context, y, *, problem="classification", options=None, calls=None):
    options = config() if options is None else options
    def make(**request):
        expected = require_bootstrap_lasso_request(request, problem, options)
        rows = request["source_row_indices"]
        require_matching_scoring_labels(request["y"], np.asarray(y)[list(rows)], PURPOSE)
        child = scoring_child_context(context, rows, PURPOSE)
        resolved = resolve_cv(child, request["y"], purpose=PURPOSE, seed=request["seed"],
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request["shuffle"])
        plan = materialize_scoring_plan(child, y=request["y"], purpose=PURPOSE,
            index_pairs=resolved.index_pairs(), expected_n_splits=expected)
        if calls is not None: calls.append((dict(request), plan))
        return plan
    make.supports_source_row_indices = True
    return make


def run(X, y, context, plan_provider=None, *, problem="classification", seed=354, target=2, B=2, K=3, R=1, **kwargs):
    plan_provider = plan_provider if plan_provider is not None else provider(context, y, problem=problem, options=config(B, K, R))
    return methods.stability_selection_lasso(X, y, target, B, problem, seed,
        lambda y: pytest.fail("protected execution must bypass label-only CV"),
        resampling_context=context, resampling_plan_provider=plan_provider,
        inner_cv_splits=K, inner_cv_repeats=R, **kwargs)


def failure(call, stage=None):
    with pytest.raises(ResamplingContractError) as info: call()
    assert info.value.diagnostics["scoring_consumer"] == PURPOSE
    evidence = info.value.diagnostics.get("bootstrap_lasso_scoring")
    if evidence is not None:
        assert evidence["status"] == "failed" and not evidence["selection_completed"]
        if stage is not None: assert evidence["failure_stage"] == stage
    return info.value, evidence


@pytest.mark.parametrize("problem,kind", [("classification", "int"), ("classification", "float"),
    ("classification", "bool"), ("regression", "float")])
@pytest.mark.parametrize("R", [1, 2])
def test_independent_exact_draw_expansion_and_public_lasso_reference(monkeypatch, problem, kind, R):
    X, y, context = case(problem, kind)
    calls, consumed = [], []
    original_fit = LassoCV.fit
    def capture(self, matrix, target, *args, **kwargs):
        consumed.append((matrix.copy(), target.copy(), self.cv, self.get_params(deep=False)))
        for pair in self.cv:
            for side in pair:
                with pytest.raises(ValueError): side.setflags(write=True)
        return original_fit(self, matrix, target, *args, **kwargs)
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    with monkeypatch.context() as patch:
        patch.setattr(LassoCV, "fit", capture)
        result, scores = run(X, y, context, provider(context, y, problem=problem, options=config(R=R), calls=calls), problem=problem, R=R)
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["completed_draws"] == len(calls) == len(consumed) == 2
    assert evidence["skipped_draws"] == 0 and evidence["selection_completed"]
    totals, counts = np.zeros(X.shape[1]), np.zeros(X.shape[1], dtype=int)
    for i, (record, (request, plan), actual) in enumerate(zip(evidence["draw_records"], calls, consumed)):
        # No production helper computes the reference bootstrap/map/expanded positions.
        draw = np.random.default_rng(354+i).choice(len(y), size=int(len(y)*.8), replace=True)
        unique = sorted(set(draw.tolist()))
        inverse = [unique.index(int(row)) for row in draw]
        multiplicities = [sum(value == j for value in inverse) for j in range(len(unique))]
        assert max(multiplicities) > 1
        assert record["draw_positions"] == tuple(draw) and record["unique_positions"] == tuple(unique)
        assert record["inverse_positions"] == tuple(inverse) and record["multiplicities"] == tuple(multiplicities)
        assert record["original_labels"] == tuple(y[unique]) and record["expanded_labels"] == tuple(y[draw])
        assert all(type(a) is type(b.item()) for a, b in zip(record["original_labels"], y[unique]))
        assert request["method_seed"] == 354 and request["seed"] == 354+i and request["bootstrap_iteration"] == i
        assert request["source_row_indices"] == tuple(unique)
        pairs = []
        for j, (train, test) in enumerate(plan.index_pairs()):
            expected_train = np.array([d for d, source in enumerate(inverse) if source in train], dtype=int)
            expected_test = np.array([d for d, source in enumerate(inverse) if source in test], dtype=int)
            assert not set(draw[expected_train]) & set(draw[expected_test])
            pairs.append((expected_train, expected_test))
            assert record["expanded_splits"][j]["train_indices"] == tuple(expected_train)
            assert record["expanded_splits"][j]["test_indices"] == tuple(expected_test)
            np.testing.assert_array_equal(actual[2][j][0], expected_train)
            np.testing.assert_array_equal(actual[2][j][1], expected_test)
        np.testing.assert_array_equal(actual[0], X[draw])
        np.testing.assert_array_equal(actual[1], y[draw].astype(float))
        expected = LassoCV(cv=pairs, random_state=354+i, max_iter=1000, n_jobs=1).fit(X[draw], y[draw].astype(float))
        for key, value in (("alphas", expected.alphas_), ("mse_path", expected.mse_path_),
                            ("alpha", expected.alpha_), ("coefficients", expected.coef_),
                            ("intercept", expected.intercept_), ("dual_gap", expected.dual_gap_)):
            np.testing.assert_allclose(record[key], value, rtol=1e-12, atol=1e-12)
        assert record["fit_attempted"] and record["fit_returned"] and record["public_path_validated"]
        assert record["public_refit_state_validated"] and record["contribution_completed"]
        assert record["internally_completed_alpha_fold_fits"] is None
        assert record["effective_parameters"]["random_state"] == 354+i
        assert record["effective_parameters"]["max_iter"] == 1000
        magnitude = np.abs(expected.coef_)
        selected = magnitude > 1e-5
        totals[selected] += magnitude[selected]
        counts[selected] += 1
    expected_scores = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    np.testing.assert_allclose(list(scores.values()), expected_scores, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(result["selected_indices"], np.argsort(expected_scores)[::-1][:2])
    np.testing.assert_array_equal(result["selection_frequency"], counts/2)


def test_constant_regression_equal_alpha_grid(monkeypatch):
    X, y, context = case("regression")
    y[:] = 4.
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    result, scores = run(X, y, context, problem="regression", B=1)
    rec = result["bootstrap_lasso_scoring"]["draw_records"][0]
    assert len(set(rec["alphas"])) == 1 and rec["public_path_validated"]
    assert all(value == 0 for value in scores.values())
    np.testing.assert_array_equal(result["selection_frequency"], 0)


@pytest.mark.parametrize("change", [{"method_seed": True}, {"seed": 999}, {"bootstrap_iteration": 2},
    {"bootstrap_iteration": -1}, {"n_splits": True}, {"n_splits": 4}, {"n_repeats": 2},
    {"stratified": 1}, {"shuffle": False}, {"purpose": "rfecv_tuning_cv"},
    {"source_row_indices": (0, 0, 2, 3)}, {"source_row_indices": (0., 1., 2., 3.)},
    {"source_row_indices": (False, 1, 2, 3)}, {"source_row_indices": (-1, 1, 2, 3)},
    {"y": (0, 0., 1, 1)}, {"y": ("a", "a", "b", "b")}])
def test_request_rejects_invalid_seed_count_rows_and_numeric_types(change):
    request = dict(y=(0, 0, 1, 1), source_row_indices=(0, 1, 2, 3), purpose=PURPOSE,
        method_seed=354, seed=354, bootstrap_iteration=0, n_splits=2, n_repeats=1, stratified=True, shuffle=True)
    request.update(change)
    failure(lambda: require_bootstrap_lasso_request(request, "classification", config()))


@pytest.mark.parametrize("defect", ["missing", "raises", "purpose", "count", "labels", "context", "indices"])
def test_bad_plan_fails_before_actual_fit(monkeypatch, defect):
    X, y, context = case()
    good = provider(context, y)
    def bad(**request):
        if defect == "missing": return None
        if defect == "raises": raise LookupError("provider failed")
        plan = good(**request)
        if defect == "purpose": return replace(plan, purpose="other")
        if defect == "count": return replace(plan, expected_n_splits=2)
        if defect == "labels": return replace(plan, labels_fingerprint="other")
        if defect == "context": return replace(plan, context_fingerprint="other")
        return [([False], [True])]
    bad.supports_source_row_indices = True
    monkeypatch.setattr(LassoCV, "fit", lambda *args, **kwargs: pytest.fail("fit before valid plan"))
    error, evidence = failure(lambda: run(X, y, context, bad), "plan")
    rec = evidence["draw_records"][0]
    assert rec["plan_requested"] and not rec["plan_validated"] and not rec["fit_attempted"]
    if defect == "raises": assert error.diagnostics["exception_type"] == "LookupError"


@pytest.mark.parametrize("stage", ["path", "refit"])
def test_real_later_internal_fit_failure_keeps_unknown_work(monkeypatch, stage):
    X, y, context = case()
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    called = []
    if stage == "path":
        original = LassoCV.path
        def path(*args, **kwargs):
            called.append(1)
            if len(called) == 5: raise ArithmeticError("actual later path failure")
            return original(*args, **kwargs)
        monkeypatch.setattr(LassoCV, "path", staticmethod(path))
    else:
        original = Lasso.fit
        def refit(self, *args, **kwargs):
            called.append(1)
            if len(called) == 2: raise ArithmeticError("actual later refit failure")
            return original(self, *args, **kwargs)
        monkeypatch.setattr(Lasso, "fit", refit)
    error, evidence = failure(lambda: run(X, y, context), "lasso_fit")
    assert error.diagnostics["exception_type"] == "ArithmeticError"
    assert evidence["completed_draws"] == 1
    first, second = evidence["draw_records"]
    assert first["contribution_completed"] and first["public_path_validated"]
    assert second["fit_attempted"] and not second["fit_returned"] and not second["contribution_completed"]
    assert second["internally_completed_alpha_fold_fits"] is None
    assert len(called) == (5 if stage == "path" else 2)


@pytest.mark.parametrize("defect", ["grid_short", "grid_bool", "grid_mask", "grid_increasing", "grid_zero", "grid_inf",
    "path_short", "path_negative", "path_inf", "path_bool", "path_mask", "alpha_wrong", "alpha_bool",
    "coef_shape", "coef_nan", "coef_mixed_bool", "intercept_bool", "intercept_shape", "gap_nan",
    "iter_bool", "iter_negative", "iter_excess", "features_wrong", "cv_mutation"])
def test_malformed_public_path_or_refit_is_not_aggregated(monkeypatch, defect):
    X, y, context = case()
    original = LassoCV.fit
    def corrupt(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if defect == "grid_short": self.alphas_ = self.alphas_[:-1]
        elif defect == "grid_bool": self.alphas_ = [True] + self.alphas_[1:].tolist()
        elif defect == "grid_mask": self.alphas_ = np.ma.array(self.alphas_, mask=False)
        elif defect == "grid_increasing": self.alphas_ = self.alphas_[::-1]
        elif defect == "grid_zero": self.alphas_[0] = 0
        elif defect == "grid_inf": self.alphas_[0] = np.inf
        elif defect == "path_short": self.mse_path_ = self.mse_path_[:, :-1]
        elif defect == "path_negative": self.mse_path_[0, 0] = -1
        elif defect == "path_inf": self.mse_path_[0, 0] = np.inf
        elif defect == "path_bool":
            self.mse_path_ = self.mse_path_.tolist(); self.mse_path_[0][0] = True
        elif defect == "path_mask": self.mse_path_ = np.ma.array(self.mse_path_, mask=False)
        elif defect == "alpha_wrong": self.alpha_ = float(self.alphas_[0])*2
        elif defect == "alpha_bool": self.alpha_ = True
        elif defect == "coef_shape": self.coef_ = self.coef_[None, :]
        elif defect == "coef_nan": self.coef_[0] = np.nan
        elif defect == "coef_mixed_bool": self.coef_ = [False]+self.coef_[1:].tolist()
        elif defect == "intercept_bool": self.intercept_ = False
        elif defect == "intercept_shape": self.intercept_ = [self.intercept_]
        elif defect == "gap_nan": self.dual_gap_ = np.nan
        elif defect == "iter_bool": self.n_iter_ = True
        elif defect == "iter_negative": self.n_iter_ = -1
        elif defect == "iter_excess": self.n_iter_ = 1001
        elif defect == "features_wrong": self.n_features_in_ += 1
        elif defect == "cv_mutation": self.cv = ((np.array([0]), np.array([1])),)*3
        return result
    monkeypatch.setattr(LassoCV, "fit", corrupt)
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    _, evidence = failure(lambda: run(X, y, context, B=1))
    record = evidence["draw_records"][0]
    assert record["fit_returned"] and not record["contribution_completed"]
    assert evidence["completed_draws"] == 0 and record["internally_completed_alpha_fold_fits"] is None


@pytest.mark.parametrize("change", [{"B": 0}, {"B": True}, {"B": 1.5}, {"K": True}, {"K": 1},
    {"R": 0}, {"R": False}, {"seed": None}, {"seed": True}, {"seed": -1},
    {"seed": 2**32-1, "B": 2}, {"target": True}, {"target": 0}])
def test_options_and_overflow_fail_before_any_draw(monkeypatch, change):
    X, y, context = case()
    monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: pytest.fail("draw before config validation"))
    _, evidence = failure(lambda: run(X, y, context, **change), "preflight")
    assert evidence["draw_records"] == []


@pytest.mark.parametrize("problem,bad", [("classification", "string"), ("classification", "continuous"),
    ("classification", "mixed"), ("classification", "object"), ("classification", "complex"),
    ("regression", "string"), ("regression", "object"), ("regression", "nonfinite"), ("regression", "mixed")])
def test_bad_targets_rejected_without_encoding(monkeypatch, problem, bad):
    X, y, context = case(problem)
    if bad == "string": y = y.astype(str)
    elif bad == "continuous": y = y.astype(float)+.25
    elif bad == "mixed": y = y.tolist(); y[0] = True
    elif bad == "object": y = y.astype(object)
    elif bad == "complex": y = y.astype(complex)
    elif bad == "nonfinite": y[0] = np.inf
    monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: pytest.fail("draw for invalid targets"))
    failure(lambda: run(X, y, context, problem=problem), "preflight")


def test_zero_features_not_applicable_has_zero_work(monkeypatch):
    X, y, context = case()
    X = X[:, :0]
    monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: pytest.fail("inapplicable draw"))
    result, scores = run(X, y, context)
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["status"] == "not_applicable" and evidence["draw_records"] == []
    assert scores == {} and result["selected_indices"].size == 0



def test_one_row_protected_context_rejected_and_literal_iid_empty(monkeypatch):
    X, y = np.ones((1, 4)), np.array([0])
    def forbidden(*args, **kwargs):
        pytest.fail("one-row input must not request a plan, draw or fit")
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(LassoCV, "fit", forbidden)
    with pytest.raises(ResamplingContractError) as caught:
        # Generic context validity is authoritative even for method no-work cases.
        context = FitResamplingContext(n_rows=1, row_ids=("r0",), patient_ids=("p0",),
            policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
        run(X, y, context, forbidden)
    assert caught.value.code == "insufficient_rows"
    assert methods.stability_selection_lasso(X, y, 2, 2, "classification", 354, forbidden) == ({}, {})


def test_all_one_class_draws_keep_legacy_zero_ranking(monkeypatch):
    X, y, context = case()
    y[:] = 4
    def forbidden(**request): pytest.fail("skipped draws need no plan")
    forbidden.supports_source_row_indices = True
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("skipped draws need no fit"))
    result, scores = run(X, y, context, forbidden, B=3)
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["skipped_draws"] == 3 and evidence["completed_draws"] == 0
    assert all(r["draw_created"] and not r["plan_requested"] for r in evidence["draw_records"])
    np.testing.assert_array_equal(result["selected_indices"], [3, 2])
    assert list(scores.values()) == [0.]*4
    np.testing.assert_array_equal(result["selection_frequency"], np.zeros(4))


def test_skipped_draw_stays_in_requested_denominator(monkeypatch):
    X, y, context = case(n=12)
    y[:] = 0; y[:3] = 1
    # Select a deterministic adjacent pair with one skipped and one feasible draw.
    chosen = None
    for seed in range(10000):
        draws = [np.random.default_rng(seed+i).choice(12, size=9, replace=True) for i in (0, 1)]
        unique_classes = [np.unique(y[np.unique(draw)], return_counts=True) for draw in draws]
        if len(unique_classes[0][0]) == 1 and len(unique_classes[1][0]) == 2 and min(unique_classes[1][1]) >= 2:
            chosen = seed; break
    assert chosen is not None
    # A prescribed source partition ensures a feasible small stratified-group assignment.
    def make(**request):
        child = context.take(request["source_row_indices"])
        labels = np.asarray(request["y"])
        sides = [[] for _ in range(2)]
        for cls in np.unique(labels):
            for i, pos in enumerate(np.flatnonzero(labels == cls)): sides[i % 2].append(int(pos))
        return materialize_scoring_plan(child, y=request["y"], purpose=PURPOSE,
            index_pairs=((sides[0], sides[1]), (sides[1], sides[0])), expected_n_splits=2)
    make.supports_source_row_indices = True
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    result, _ = run(X, y, context, make, seed=chosen, K=2)
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["completed_draws"] == evidence["skipped_draws"] == 1
    coefficients = np.asarray(evidence["draw_records"][1]["coefficients"])
    np.testing.assert_array_equal(result["selection_frequency"], (np.abs(coefficients) > 1e-5)/2)


def test_counts_use_distinct_support_and_tiny_sources_fail_before_fit(monkeypatch):
    assert bootstrap_lasso_counts((0, 0, 1, 1), "classification", 9, 2) == (2, 2)
    assert bootstrap_lasso_counts((0., 1., 2.), "regression", 9, 2) == (2, 2)
    assert bootstrap_lasso_counts(tuple(range(6)), "regression", 9, 2) == (5, 2)
    X, y, context = case("regression", n=2)
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("one source cannot fit"))
    _, evidence = failure(lambda: run(X, y, context, problem="regression", B=1), "plan")
    assert len(evidence["draw_records"][0]["unique_positions"]) == 1
    assert not evidence["draw_records"][0]["plan_requested"]


@pytest.mark.parametrize("defect", ["inverse_float", "inverse_bool", "inverse_wrong", "counts_wrong", "unique_missing",
    "draw_bounds", "source_overlap", "source_bool", "source_bounds"])
def test_ancestry_validator_rejects_invalid_exact_maps(defect):
    draw, unique, inverse, counts = (0, 0, 2, 3), (0, 2, 3), (0, 0, 1, 2), (2, 1, 1)
    pairs = (((0,), (1, 2)), ((1, 2), (0,)))
    if defect == "inverse_float": inverse = (0., 0., 1., 2.)
    elif defect == "inverse_bool": inverse = (False, 0, 1, 2)
    elif defect == "inverse_wrong": inverse = (0, 1, 1, 2)
    elif defect == "counts_wrong": counts = (1, 2, 1)
    elif defect == "unique_missing": unique = (0, 2)
    elif defect == "draw_bounds": draw = (0, 0, 2, 5)
    elif defect == "source_overlap": pairs = (((0, 1), (1, 2)),)
    elif defect == "source_bool": pairs = (((False,), (1, 2)),)
    elif defect == "source_bounds": pairs = (((0,), (1, 4)),)
    with pytest.raises((ValueError, ResamplingContractError)):
        methods._bootstrap_lasso_expand(draw, unique, inverse, counts, pairs, 5)


def test_exact_expansion_preserves_excluded_sources_and_is_immutable():
    # Source 1 is a temporal gap: both of its copies stay absent.
    pairs = methods._bootstrap_lasso_expand((0, 1, 1, 3, 3, 4, 5, 5), (0, 1, 3, 4, 5),
        (0, 1, 1, 2, 2, 3, 4, 4), (1, 2, 2, 1, 2), (((0, 2), (3, 4)),), 10)
    np.testing.assert_array_equal(pairs[0][0], [0, 3, 4])
    np.testing.assert_array_equal(pairs[0][1], [5, 6, 7])
    for side in pairs[0]:
        with pytest.raises(ValueError): side.setflags(write=True)
        with pytest.raises(ValueError): side[0] = 4


def test_corrupted_expansion_helper_is_rechecked_before_fit(monkeypatch):
    X, y, context = case()
    original = methods._bootstrap_lasso_expand
    def wrong(*args, **kwargs):
        pairs = list(original(*args, **kwargs))
        pairs[0] = (pairs[0][0][:-1], pairs[0][1])
        return tuple(pairs)
    monkeypatch.setattr(methods, "_bootstrap_lasso_expand", wrong)
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("corrupt expansion fit"))
    failure(lambda: run(X, y, context), "expansion")


def test_source_alias_mutation_cannot_change_snapshotted_fit(monkeypatch):
    X, y, context = case()
    saved_X, saved_y = X.copy(), y.copy()
    expected, expected_scores = run(saved_X, saved_y, context, B=1)
    good = provider(context, saved_y, options=config(B=1))
    def mutate(**request):
        with pytest.raises(TypeError): request["y"][0] = 99
        with pytest.raises(TypeError): request["source_row_indices"][0] = 99
        X[:] = -1e5; y[:] = 99
        return good(**request)
    mutate.supports_source_row_indices = True
    result, scores = run(X, y, context, mutate, B=1)
    assert scores == expected_scores
    np.testing.assert_array_equal(result["selected_indices"], expected["selected_indices"])
    np.testing.assert_array_equal(result["selection_frequency"], expected["selection_frequency"])


@pytest.mark.parametrize("attribute,new_value", [("problem_type", "regression"), ("n_bootstrap_iterations", 3),
    ("inner_cv_splits", 4), ("inner_cv_repeats", 2), ("random_state", 355)])
def test_selector_effective_snapshot_rejects_provider_mutation(monkeypatch, attribute, new_value):
    X, y, context = case()
    selector = FeatureSelector(problem_type="classification", random_state=354, enabled_methods=["stability_lasso"],
        n_bootstrap_iterations=2, inner_cv_splits=3, inner_cv_repeats=1)
    selector._bootstrap_lasso_scoring_required = True
    selector._resampling_context = context
    good = provider(context, y)
    def mutate(**request):
        plan = good(**request)
        setattr(selector, attribute, new_value)
        return plan
    mutate.supports_source_row_indices = True
    selector._resampling_plan_provider = mutate
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("fit after selector mutation"))
    error, evidence = failure(lambda: selector._stability_selection_lasso(X, y, 2), "plan")
    assert error.code == "bootstrap_lasso_options_changed"
    assert evidence["draw_records"][0]["plan_requested"]
    assert not evidence["draw_records"][0]["fit_attempted"]


@pytest.mark.parametrize("missing", ["context", "provider", "row_scope"])
def test_half_contracts_and_unscoped_provider_rejected(missing):
    X, y, context = case()
    make = provider(context, y)
    if missing == "row_scope": del make.supports_source_row_indices
    failure(lambda: methods.stability_selection_lasso(X, y, 2, 2, "classification", 354, None,
        resampling_context=None if missing == "context" else context,
        resampling_plan_provider=None if missing == "provider" else make), "preflight")


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_protected_policies_preserve_replacement_copies(monkeypatch, policy):
    X, y, context = case("regression", n=100)
    if policy in {"group", "stratified_group"}:
        context = replace(context, patient_ids=tuple(f"patient{i//2}" for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",), require_class_coverage=False))
    elif policy == "blocked_temporal":
        context = FitResamplingContext(n_rows=len(y), row_ids=context.row_ids,
            timestamps=tuple(range(len(y))), policy=ResamplingPolicy(kind=policy, temporal_gap=1, require_full_coverage=False))
    else:
        # A provider may supply audited partitions for this exact unique-row scope.
        context = FitResamplingContext(n_rows=len(y), row_ids=context.row_ids,
            policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)), patient_ids=context.patient_ids)
    calls = []
    make = provider(context, y, problem="regression", options=config(B=1), calls=calls)
    if policy == "supplied":
        def make(**request):
            child = context.take(request["source_row_indices"])
            positions = np.arange(len(request["y"]))
            folds = np.array_split(positions, 3)
            pairs = [(np.setdiff1d(positions, fold), fold) for fold in folds]
            plan = materialize_scoring_plan(child, y=request["y"], purpose=PURPOSE, index_pairs=pairs, expected_n_splits=3)
            calls.append((request, plan))
            return plan
        make.supports_source_row_indices = True
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    result, _ = run(X, y, context, make, problem="regression", B=1)
    rec = result["bootstrap_lasso_scoring"]["draw_records"][0]
    draw = np.asarray(rec["draw_positions"])
    for split in rec["expanded_splits"]:
        train_sources = set(draw[list(split["train_indices"])])
        test_sources = set(draw[list(split["test_indices"])])
        assert not train_sources & test_sources
        if policy in {"group", "stratified_group"}:
            assert not {context.patient_ids[i] for i in train_sources} & {context.patient_ids[i] for i in test_sources}
        if policy == "blocked_temporal":
            assert max(train_sources) < min(test_sources)
            assert len(train_sources | test_sources) < len(rec["unique_positions"])


def test_infeasible_group_support_does_not_fallback(monkeypatch):
    X, y, context = case()
    context = replace(context, patient_ids=tuple(f"class{value}" for value in y))
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("infeasible policy fit"))
    _, evidence = failure(lambda: run(X, y, context), "plan")
    assert evidence["draw_records"][0]["plan_requested"]


@pytest.mark.parametrize("problem", ["classification", "regression"])
def test_literal_omitted_seam_iid_numerics_unchanged(monkeypatch, problem):
    X, y, _ = case(problem)
    def cv(labels):
        splitter = (RepeatedStratifiedKFold(n_splits=3, n_repeats=1, random_state=9)
            if problem == "classification" else RepeatedKFold(n_splits=3, n_repeats=1, random_state=9))
        return splitter
    monkeypatch.setattr(methods, "_get_sklearn_n_jobs", lambda: 1)
    result, scores = methods.stability_selection_lasso(X, y, 2, 2, problem, 354, cv)
    totals, counts = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for i in range(2):
        draw = np.random.default_rng(354+i).choice(len(y), size=int(len(y)*.8), replace=True)
        fitted = LassoCV(cv=cv(y[draw]), random_state=354+i, max_iter=1000, n_jobs=1).fit(X[draw], y[draw])
        selected = np.abs(fitted.coef_) > 1e-5
        totals[selected] += np.abs(fitted.coef_)[selected]; counts[selected] += 1
    means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
    np.testing.assert_allclose(list(scores.values()), means)
    np.testing.assert_array_equal(result["selected_indices"], np.argsort(means)[::-1][:2])
    np.testing.assert_array_equal(result["selection_frequency"], counts/2)
    assert "bootstrap_lasso_scoring" not in result


def test_supplied_whole_scope_plan_loss_fails_explicitly(monkeypatch):
    X, y, context = case()
    resolved = resolve_cv(context, y, purpose=PURPOSE, seed=354, n_splits=3, stratified=True)
    context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
        supplied_splits=tuple(replace(split.assignment, parent_context_fingerprint=None) for split in resolved.splits))
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("lost supplied assignments must not fit"))
    error, evidence = failure(lambda: run(X, y, context), "plan")
    assert evidence["draw_records"][0]["plan_requested"]
    assert error.code == "supplied_split_not_found"


def test_boolean_regression_preserves_numeric_responses(monkeypatch):
    X, y, context = case("classification", "bool")
    context = replace(context, policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    original = LassoCV.fit
    seen = []
    def capture(self, matrix, target, *args, **kwargs):
        seen.append(target.copy())
        return original(self, matrix, target, *args, **kwargs)
    monkeypatch.setattr(LassoCV, "fit", capture)
    result, _ = run(X, y, context, problem="regression", B=1)
    draw = result["bootstrap_lasso_scoring"]["draw_records"][0]["draw_positions"]
    np.testing.assert_array_equal(seen[0], y[list(draw)].astype(float))


@pytest.mark.parametrize("bad", ["mixed_bool", "mask", "nonfinite", "complex"])
def test_invalid_matrix_rejected_before_draw(monkeypatch, bad):
    X, y, context = case()
    if bad == "mixed_bool": X = X.tolist(); X[0][0] = True
    elif bad == "mask": X = np.ma.array(X, mask=False)
    elif bad == "nonfinite": X[0, 0] = np.inf
    elif bad == "complex": X = X.astype(complex)
    monkeypatch.setattr(np.random, "default_rng", lambda *a, **k: pytest.fail("invalid matrix must not draw"))
    failure(lambda: run(X, y, context), "preflight")


def test_duplicate_minority_copies_cannot_supply_distinct_class_support(monkeypatch):
    X, y, context = case(n=10)
    y[:] = 0
    y[0] = 1
    chosen = None
    for seed in range(10000):
        draw = np.random.default_rng(seed).choice(len(y), size=int(len(y)*.8), replace=True)
        if np.count_nonzero(draw == 0) >= 2 and len(set(draw.tolist()) - {0}) >= 2:
            chosen = seed
            break
    assert chosen is not None
    # The bootstrap has multiple minority entries, all descended from source 0.
    assert np.count_nonzero(y[draw] == 1) >= 2
    assert np.count_nonzero(y[np.unique(draw)] == 1) == 1
    assert len(np.unique(y[draw])) == 2
    def forbidden(**request):
        pytest.fail("inflated copies cannot demand a protected source plan")
    forbidden.supports_source_row_indices = True
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("one distinct minority source cannot fit"))
    error, evidence = failure(lambda: run(X, y, context, forbidden, seed=chosen, B=1), "plan")
    assert error.code == "bootstrap_lasso_class_support"
    assert evidence["completed_draws"] == evidence["skipped_draws"] == 0
    record = evidence["draw_records"][0]
    assert record["draw_positions"] == tuple(draw)
    assert record["status"] == "failed" and record["draw_created"]
    assert not record["plan_requested"] and not record["fit_attempted"]
    assert record["expanded_labels"].count(1) >= 2
    assert record["original_labels"].count(1) == 1


def test_opt_in_skips_only_unsupported_grouped_draw_and_keeps_frequency_denominator():
    X, y, context = case(n=17)
    seed = 1148330714
    bad_draw = np.random.default_rng(seed + 1).choice(len(y), size=13, replace=True)
    unique = np.unique(bad_draw)
    y[:] = 0
    y[unique[1:]] = 1
    calls = []
    result, _ = run(X, y, context, provider(context, y, options=config(B=3), calls=calls),
                    seed=seed, B=3, skip_unsupported_draws=True)
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["completed_draws"] == 2
    assert evidence["skipped_draws"] == 1
    assert [request["bootstrap_iteration"] for request, _ in calls] == [0, 2]
    assert [request["seed"] for request, _ in calls] == [seed, seed + 2]
    first, skipped, last = evidence["draw_records"]
    assert skipped["status"] == "skipped"
    assert skipped["reason"] == "bootstrap_lasso_class_support"
    assert not skipped["plan_requested"] and not skipped["fit_attempted"]
    coefficients = np.abs(np.asarray([first["coefficients"], last["coefficients"]]))
    np.testing.assert_array_equal(result["selection_frequency"], (coefficients > 1e-5).sum(axis=0) / 3)

    def provider_error(**request):
        raise ResamplingContractError("provider failure", code="bootstrap_lasso_class_support")
    provider_error.supports_source_row_indices = True
    error, evidence = failure(lambda: run(X, y, context, provider_error, seed=seed, B=3,
                                          skip_unsupported_draws=True), "plan")
    assert error.code == "bootstrap_lasso_class_support"
    assert evidence["draw_records"][0]["plan_requested"]
    assert evidence["skipped_draws"] == 0


def test_opt_in_grouped_no_completed_draws_returns_no_features(monkeypatch):
    X, y, context = case(n=17)
    seed = 1148330715
    draw = np.random.default_rng(seed).choice(len(y), size=13, replace=True)
    unique = np.unique(draw)
    y[:] = 0
    y[unique[1:]] = 1

    def forbidden(**request):
        pytest.fail("a skipped draw cannot request a scoring plan")
    forbidden.supports_source_row_indices = True
    monkeypatch.setattr(LassoCV, "fit", lambda *a, **k: pytest.fail("a skipped draw cannot fit"))
    result, scores = run(X, y, context, forbidden, seed=seed, B=1, skip_unsupported_draws=True)
    assert result["execution_status"] == "failed"
    assert result["stop_reason"] == "no_completed_bootstrap_draws"
    assert not result["selected_indices"].size
    assert result["scores"] == scores == {}
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["completed_draws"] == 0
    assert evidence["skipped_draws"] == 1
    assert not evidence["selection_completed"]


def test_opt_in_skips_only_validated_class_incomplete_fold_plan(monkeypatch):
    X, y, context = case()
    context = replace(context, policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    ordinary = provider(context, y, options=config(B=2, K=2))
    fits = []
    real_fit = LassoCV.fit

    def observe_fit(estimator, matrix, labels):
        fits.append(estimator.random_state)
        return real_fit(estimator, matrix, labels)

    def class_incomplete_first_draw(**request):
        if request["bootstrap_iteration"]:
            return ordinary(**request)
        rows = request["source_row_indices"]
        labels = np.asarray(request["y"])
        child = scoring_child_context(context, rows, PURPOSE)
        left = np.flatnonzero(labels == 0)
        right = np.flatnonzero(labels == 1)
        return materialize_scoring_plan(
            child, y=request["y"], purpose=PURPOSE,
            index_pairs=((left, right), (right, left)), expected_n_splits=2,
        )

    class_incomplete_first_draw.supports_source_row_indices = True
    monkeypatch.setattr(LassoCV, "fit", observe_fit)
    strict, _ = failure(lambda: run(X, y, context, class_incomplete_first_draw, K=2), "plan")
    assert strict.code == "bootstrap_lasso_fold_support"
    assert fits == []
    result, _ = run(X, y, context, class_incomplete_first_draw, K=2, skip_unsupported_draws=True)
    evidence = result["bootstrap_lasso_scoring"]
    assert evidence["completed_draws"] == evidence["skipped_draws"] == 1
    rejected, fitted = evidence["draw_records"]
    assert rejected["status"] == "skipped" and rejected["reason"] == "bootstrap_lasso_fold_support"
    assert rejected["plan_structure_validated"] and not rejected["fit_attempted"]
    assert fits == [fitted["draw_seed"]]
    np.testing.assert_equal(result["selection_frequency"], (np.abs(fitted["coefficients"]) > 1e-5) / 2)

    def provider_error(**request):
        raise ResamplingContractError("provider failure", code="bootstrap_lasso_fold_support")

    provider_error.supports_source_row_indices = True
    error, evidence = failure(lambda: run(X, y, context, provider_error, K=2,
                                          skip_unsupported_draws=True), "plan")
    assert error.code == "bootstrap_lasso_fold_support"
    assert evidence["skipped_draws"] == 0
