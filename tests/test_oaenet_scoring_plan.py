"""OAENet protected tuning witnesses, conditional on full-fit prescreen/weights."""
from dataclasses import replace
import hashlib
import multiprocessing as mp
import os

import numpy as np
import pytest
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import balanced_accuracy_score
from sklearn.multiclass import OneVsRestClassifier

from tabnetics.core.compat import make_logistic_regression
from tabnetics.feature_selection import FeatureSelector, method_execution
from tabnetics.feature_selection.methods import embedded
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection.scoring_plans import (
    OAENET_OPTION_NAMES, capture_oaenet_options, validate_oaenet_selector_options,
    require_oaenet_request, require_nsc_request, require_rfecv_request, require_copula_request,
    require_matching_scoring_labels, scoring_child_context,
)
from tabnetics.pipeline.pipeline import (
    ClassificationConfig, DFFSConfig, DistributionFeatureSelectionPipeline, DistributionFitterConfig,
)
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, RawNumericFoldInputProvider, capture_raw_fold_config
from tabnetics.pipeline.resampling import (
    FitResamplingContext, ResamplingPolicy, ResamplingContractError,
    resolve_cv, materialize_scoring_plan,
)

PURPOSE = "oaenet_tuning_cv"


def case(groups=20, classes=3, features=6):
    y = np.tile(np.arange(classes), groups)
    X = np.random.default_rng(350).normal(size=(len(y), features))
    X[:, 0] += y * 1.5
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i//classes}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def provider_for(context, labels, calls=None):
    def provider(**request):
        purpose = request["purpose"]
        rows = request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        child_y = labels if rows is None else labels[list(rows)]
        require_matching_scoring_labels(request["y"], child_y, purpose)
        if purpose == PURPOSE: require_oaenet_request(request)
        elif purpose == "nsc_proxy_cv": require_nsc_request(request)
        elif purpose == "copula_lcd_cv": require_copula_request(request)
        elif purpose == "rfecv_tuning_cv": require_rfecv_request(request, "classification", 3, 1)
        resolved = resolve_cv(child, request["y"], purpose=purpose, seed=request.get("seed", 350),
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request.get("shuffle", True))
        plan = materialize_scoring_plan(child, y=request["y"], purpose=purpose,
            index_pairs=resolved.index_pairs(), expected_n_splits=request["n_splits"] * request["n_repeats"])
        if calls is not None: calls.append((child, dict(request), plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def run(X, y, context, provider=None, **changes):
    options = dict(problem_type="classification", random_state=350, min_samples=40,
                   prescreen_max_features=16, l1_ratio=.5, c_grid_size=3)
    options.update(changes)
    return embedded.oaenet_adaptive_selection(X, y, 3, resampling_context=context,
        scoring_plan_provider=provider or provider_for(context, y), **options)


def instance(cls=FeatureSelector, **changes):
    options = dict(enabled_methods=("oaenet",), selection_strategy="legacy_voting",
        oaenet_min_samples=40, oaenet_c_grid_size=3, oaenet_prescreen_max_features=16,
        n_bootstrap_iterations=1, random_state=350, method_timeout_seconds=0,
        method_max_rss_mb=0, parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_conformal_efficiency=False, use_diversity_oracle=False,
        inner_cv_splits=3, inner_cv_repeats=1, diversity_oracle_mode="categorical",
        nsc_shrinkage_grid_size=2, nsc_deep_shrinkage_search=False,
        copula_generator="deepdrk", copula_knockoff_draws=1, copula_derandomize_runs=1)
    options.update(changes)
    return cls(**options)


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(X, y, 3, resampling_context=context,
        resampling_policy=context.policy.kind, resampling_plan_provider=provider or provider_for(context, y))


def config(**changes):
    options = dict(random_seed=350, test_size=.2, fs_fraction=1., n_final_features=3,
        enabled_methods=("oaenet",), selection_strategy="legacy_voting",
        fs_correlation_threshold=1., fs_inner_cv_splits=3, fs_inner_cv_repeats=1,
        use_rank_prefilter=False, prefilter_union_enabled=False, screening_enabled=False,
        folding_method="none", apply_cdf_transform=False, max_dist_features=3,
        multimodal_fallback="none", eval_models_enabled=False, use_stability_oracle=False,
        use_complexity_oracle=False, use_robust_oracle=False, use_diversity_oracle=False,
        fs_use_conformal_efficiency=False,
        classification=ClassificationConfig(model_candidates=("lr",), include_elastic_net_model=False,
            include_rf_model=False, include_knn_model=False, include_svm_linear_model=False,
            include_dlda_model=False, include_nb_model=False, runtime_containment_enabled=False,
            stage2_ratio_augmentation_enabled=False, conformal_enabled=False),
        dist_config=DistributionFitterConfig(use_lrt=False, use_cv=False, compute_dip=False))
    options.update(changes)
    return DFFSConfig(**options)


def estimator(c, classes, max_iter=6000, seed=350, ratio=.5):
    base = make_logistic_regression(solver="saga", penalty="elasticnet", l1_ratio=ratio,
        C=float(c), max_iter=max_iter, class_weight="balanced", random_state=seed, n_jobs=1)
    return OneVsRestClassifier(base, n_jobs=1) if classes > 2 else base


def normalize(values):
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0., posinf=0., neginf=0.)
    span = np.max(values) - np.min(values)
    return np.zeros_like(values) if span <= 1e-12 else (values - np.min(values)) / span


def reference_prescreen(X, y, cap=16):
    relevance = .5*normalize(mutual_info_classif(X, y, random_state=350)) + .5*normalize(f_classif(X, y)[0])
    indices = np.asarray(sorted(set(np.argsort(relevance)[::-1][:max(16, min(X.shape[1], cap))])), dtype=int)
    weights = 1./np.maximum(1e-6, relevance[indices]+1e-3)
    weights /= max(1e-12, np.median(weights))
    return indices, weights, X[:, indices]/weights, relevance


def assert_complete(result, plan):
    evidence = result["oaenet_scoring"]
    assert evidence["status"] == "completed" and evidence["selection_completed"]
    assert evidence["plan"]["plan_fingerprint"] == plan.fingerprint
    assert evidence["completed_candidates"] == evidence["attempted_candidates"] == evidence["requested_candidates"]
    assert evidence["completed_fold_scores"] == evidence["requested_fold_scores"]
    assert evidence["final_fit_completed"] and evidence["fitted_state_validated"]
    for candidate in evidence["candidates"]:
        assert candidate["status"] == "completed" and candidate["scores_validated"]
        assert [fold["split_fingerprint"] for fold in candidate["folds"]] == [s.fingerprint for s in plan.resolved_plan.splits]


@pytest.mark.parametrize("classes,features", [(2, 6), (3, 20)])
def test_real_candidates_and_final_fit_match_independent_reference(classes, features):
    X, y, context = case(groups=30, classes=classes, features=features)
    calls = []
    result, full = run(X, y, context, provider_for(context, y, calls))
    assert len(calls) == 1
    plan = calls[0][2]
    assert_complete(result, plan)
    indices, weights, weighted, relevance = reference_prescreen(X, y)
    evidence = result["oaenet_scoring"]
    assert evidence["prescreen"]["feature_indices"] == indices.tolist()
    np.testing.assert_allclose(evidence["prescreen"]["weights"], weights)
    assert evidence["prescreen"]["weighted_matrix"]["sha256"] == hashlib.sha256(np.ascontiguousarray(weighted, dtype="<f8").tobytes()).hexdigest()
    means = []
    for candidate in evidence["candidates"]:
        assert candidate["seed"] == 350
        scores = []
        for train, test in plan.index_pairs():
            model = estimator(candidate["c"], classes).fit(weighted[list(train)], y[list(train)])
            scores.append(balanced_accuracy_score(y[list(test)], model.predict(weighted[list(test)])))
        np.testing.assert_allclose([fold["score"] for fold in candidate["folds"]], scores)
        means.append(np.mean(scores))
    best = evidence["candidates"][int(np.argmax(means))]["c"]
    assert result["best_c"] == best
    final = estimator(best, classes, max_iter=8000).fit(weighted, y)
    coefficients = np.vstack([model.coef_ for model in final.estimators_]) if classes > 2 else final.coef_
    scores = np.zeros(features)
    scores[indices] = normalize(np.mean(np.abs(coefficients), axis=0)/np.maximum(1e-8, weights))
    np.testing.assert_allclose(list(full.values()), scores)
    np.testing.assert_array_equal(result["selected_indices"], np.argsort(scores)[::-1][:3])
    assert evidence["coefficient_rows"] == (classes if classes > 2 else 1)
    if features > 16: assert len(indices) == 16


@pytest.mark.parametrize("kind", ["bool", "unicode", "float", "object"])
def test_supported_typed_labels(kind):
    X, y, context = case(groups=25, classes=2)
    y = y.astype({"bool": bool, "unicode": str, "float": float, "object": object}[kind])
    result, _ = run(X, y, context)
    assert result["oaenet_scoring"]["status"] == "completed"


@pytest.mark.parametrize("bad", ["mixed", "continuous", "bytes", "huge", "missing", "multioutput", "nonfinite"])
def test_target_contract_fails_before_prescreen(monkeypatch, bad):
    X, y, context = case()
    if bad == "multioutput": y = np.column_stack([y, y])
    elif bad == "continuous": y = y.astype(float)+np.arange(len(y))*.001
    elif bad == "bytes": y = y.astype("S")
    else:
        y = y.astype(object)
        y[0] = {"mixed": "zero", "huge": 2**100, "missing": None, "nonfinite": np.nan}[bad]
    monkeypatch.setattr("sklearn.feature_selection.mutual_info_classif", lambda *a, **k: pytest.fail("invalid target reached MI"))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("branch", ["min_n_gate", "no_features", "one_class", "regression"])
def test_inapplicability_has_no_plan_or_prescreen(monkeypatch, branch):
    X, y, context = case(groups=10 if branch == "min_n_gate" else 20)
    changes = {}
    if branch == "no_features": X = X[:, :0]
    if branch == "one_class": y = np.zeros(len(y), dtype=int)
    if branch == "regression":
        y = np.linspace(0., 1., len(y))
        changes["problem_type"] = "regression"
    monkeypatch.setattr("sklearn.feature_selection.mutual_info_classif", lambda *a, **k: pytest.fail("inapplicable reached MI"))
    result, scores = run(X, y, context, lambda **r: pytest.fail("inapplicable requested plan"), **changes)
    assert result["oaenet_scoring"]["attempted_candidates"] == 0
    assert result["oaenet_scoring"]["plan"] is None and scores == {}
    if branch == "min_n_gate": assert result["skip_reason"] == "min_n_gate"


@pytest.mark.parametrize("name,bad", [("min_samples", np.nan), ("prescreen_max_features", np.nan),
    ("l1_ratio", np.inf), ("c_grid_size", np.nan), ("random_state", True),
    ("random_state", None), ("random_state", np.uint64(2**64-1))])
def test_direct_options_are_checked_before_normalization(name, bad):
    X, y, context = case()
    with pytest.raises(ResamplingContractError): run(X, y, context, **{name: bad})


@pytest.mark.parametrize("name,bad", [("oaenet_min_samples", np.nan), ("oaenet_prescreen_max_features", np.nan),
    ("oaenet_c_grid_size", np.nan), ("oaenet_l1_ratio", np.inf), ("oaenet_l1_ratio", -np.inf)])
def test_invalid_constructor_provenance_cannot_be_repaired_or_laundered(name, bad):
    X, y, context = case()
    selector = instance(**{name: bad})  # Existing legacy normalization still accepts these inputs.
    original = selector._oaenet_option_provenance
    assert isinstance(original, tuple)
    with pytest.raises(ResamplingContractError, match="construct a new selector"): fit(selector, X, y, context)
    setattr(selector, name, getattr(instance(), name))
    with pytest.raises(ResamplingContractError): fit(selector, X, y, context)
    with pytest.raises(ResamplingContractError):
        FoldCandidateFactory(selector, X, y, 3, resampling_context=context,
            resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    _, legacy = selector.fit_transform(X, y, 3)
    _, fresh_iid = instance().fit_transform(X, y, 3)
    np.testing.assert_array_equal(legacy.method_results["oaenet"]["selected_indices"], fresh_iid.method_results["oaenet"]["selected_indices"])
    assert selector._oaenet_option_provenance is original and not selector._oaenet_scoring_required
    with pytest.raises(ResamplingContractError): fit(selector, X, y, context)
    _, fresh = fit(instance(), X, y, context)
    assert fresh.method_results["oaenet"]["oaenet_scoring"]["status"] == "completed"


@pytest.mark.parametrize("name", OAENET_OPTION_NAMES)
def test_later_invalid_public_mutation_fails_before_factory_capture(name):
    X, y, context = case()
    selector = instance()
    setattr(selector, name, np.nan)
    with pytest.raises(ResamplingContractError): fit(selector, X, y, context)
    with pytest.raises(ResamplingContractError):
        FoldCandidateFactory(selector, X, y, 3, resampling_context=context,
            resampling_policy="group", resampling_plan_provider=provider_for(context, y))


def test_finite_mutation_and_original_provenance_survive_numeric_factory(monkeypatch):
    X, y, context = case(groups=24)
    selector = instance(oaenet_min_samples=2)
    selector.oaenet_min_samples = 40
    selector.oaenet_c_grid_size = 4
    original_provenance = selector._oaenet_option_provenance
    seen = []
    original = FeatureSelector._oaenet_selection
    def observe(self, *args):
        seen.append((self._oaenet_option_provenance, self.oaenet_min_samples, self.oaenet_c_grid_size))
        return original(self, *args)
    monkeypatch.setattr(FeatureSelector, "_oaenet_selection", observe)
    factory = FoldCandidateFactory(selector, X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    prepared, _, _, _ = factory._library(np.arange(60), np.arange(60, 72))
    assert seen == [(original_provenance, 40, 4)]
    assert prepared.method_results["oaenet"][0]["oaenet_scoring"]["completed_candidates"] == 4


def test_constructor_snapshot_does_not_retain_mutable_raw_values():
    raw = np.array(np.nan)
    snapshot = capture_oaenet_options((40, 16, raw, 3))
    raw[...] = .5
    assert snapshot[2][2] is None and snapshot[2][3] is False


@pytest.mark.parametrize("feature_kind", ["global", "within"])
def test_real_structural_f_statistics_are_attested_and_keep_mi_columns(monkeypatch, feature_kind):
    X, y, context = case(groups=25, classes=2)
    X[:, 1] = 0. if feature_kind == "global" else y.astype(float)
    seen = []
    original = mutual_info_classif
    def mi(matrix, labels, **kwargs):
        seen.append(matrix.shape)
        return original(matrix, labels, **kwargs)
    monkeypatch.setattr("sklearn.feature_selection.mutual_info_classif", mi)
    result, _ = run(X, y, context)
    assert seen == [X.shape]
    key = "global_constant_nan_to_zero" if feature_kind == "global" else "within_class_constant_posinf_to_zero"
    assert result["oaenet_scoring"]["prescreen"][key] == 1
    _, weights, _, relevance = reference_prescreen(X, y)
    np.testing.assert_allclose(result["oaenet_scoring"]["prescreen"]["weights"], weights)


@pytest.mark.parametrize("statistic", ["mi", "f"])
@pytest.mark.parametrize("bad", ["exception", "nan", "inf", "negative", "shape", "complex"])
def test_prescreen_failures_do_not_become_zero_relevance(monkeypatch, statistic, bad):
    X, y, context = case()
    def broken(matrix, labels, **kwargs):
        if bad == "exception": raise LookupError("prescreen-origin")
        value = np.ones(X.shape[1], dtype=complex if bad == "complex" else float)
        if bad == "shape": value = value[:, None]
        else: value[0] = {"nan": np.nan, "inf": np.inf, "negative": -1., "complex": 1+2j}[bad]
        return value if statistic == "mi" else (value, np.ones(X.shape[1]))
    monkeypatch.setattr("sklearn.feature_selection."+("mutual_info_classif" if statistic == "mi" else "f_classif"), broken)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["attempted_candidates"] == 0 and not evidence["final_fit_attempted"]
    if bad == "exception": assert caught.value.diagnostics["exception_type"] == "LookupError"


@pytest.mark.parametrize("bad", ["nonfinite", "complex", "finite_overflow"])
def test_input_or_prefit_numerical_failure_cannot_produce_selection(bad):
    X, y, context = case()
    if bad == "nonfinite": X[0, 0] = np.inf
    elif bad == "complex": X = X.astype(complex)+1j
    else: X[:, 0] *= 1e200
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["oaenet_scoring"]["attempted_candidates"] == 0


@pytest.mark.parametrize("failed_candidate", [0, 1])
def test_actual_candidate_scorer_failure_keeps_prior_results_and_unknown_partial_work(monkeypatch, failed_candidate):
    X, y, context = case(groups=25, classes=2)
    model_type = type(estimator(.1, 2))
    original_predict = model_type.predict
    grid = np.logspace(-2., 1.2, 3)
    observed = []
    def predict(self, matrix):
        if self.C == grid[failed_candidate]:
            observed.append(matrix.shape[0])
            raise RuntimeError("actual-oaenet-scorer-origin")
        return original_predict(self, matrix)
    monkeypatch.setattr(model_type, "predict", predict)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert observed
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["completed_candidates"] == failed_candidate
    assert evidence["known_completed_fold_scores"] == failed_candidate*5
    assert evidence["completed_fold_scores"] is None
    assert evidence["candidates"][-1]["completed_fold_scores"] is None
    assert not evidence["final_fit_attempted"]
    assert caught.value.diagnostics["exception_type"] == "RuntimeError"
    assert caught.value.diagnostics["message"] == "actual-oaenet-scorer-origin"


def test_estimator_construction_failure_has_observable_zero_cv_work(monkeypatch):
    X, y, context = case()
    def broken(**kwargs): raise LookupError("construction-origin")
    monkeypatch.setattr(embedded, "make_logistic_regression", broken)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["attempted_candidates"] == 1
    assert evidence["completed_fold_scores"] == 0
    assert not evidence["candidates"][0]["cv_attempted"]
    assert evidence["candidates"][0]["partial_execution_known"]


@pytest.mark.parametrize("bad", ["nan", "inf", "truncated", "rank", "negative", "greater_than_one", "complex"])
def test_malformed_public_cv_vectors_are_fatal(monkeypatch, bad):
    X, y, context = case()
    original = embedded.cross_val_score
    def score(*args, **kwargs):
        values = original(*args, **kwargs)
        if bad == "truncated": return values[:-1]
        if bad == "rank": return values[:, None]
        if bad == "complex": return values.astype(complex)+1j
        values[0] = {"nan": np.nan, "inf": np.inf, "negative": -.1, "greater_than_one": 1.1}[bad]
        return values
    monkeypatch.setattr(embedded, "cross_val_score", score)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["completed_candidates"] == 0 and evidence["candidates"][0]["cv_returned"]
    assert evidence["completed_fold_scores"] is None and not evidence["final_fit_attempted"]


def test_candidate_mean_failure_retains_verified_fold_vector(monkeypatch):
    X, y, context = case()
    original_cv, original_mean = embedded.cross_val_score, np.mean
    armed = []
    def score(*args, **kwargs):
        values = original_cv(*args, **kwargs)
        armed.append(True)
        return values
    def mean(value, *args, **kwargs):
        if armed and np.shape(value) == (5,): raise FloatingPointError("candidate-mean-origin")
        return original_mean(value, *args, **kwargs)
    monkeypatch.setattr(embedded, "cross_val_score", score)
    monkeypatch.setattr(np, "mean", mean)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["completed_candidates"] == 0
    assert evidence["known_completed_fold_scores"] == evidence["completed_fold_scores"] == 5
    candidate = evidence["candidates"][0]
    assert candidate["scores_validated"] and candidate["partial_execution_known"] and len(candidate["folds"]) == 5


@pytest.mark.parametrize("classes", [2, 3])
def test_actual_final_fit_failure_retains_complete_cv_and_unknown_learner_work(monkeypatch, classes):
    X, y, context = case(groups=25, classes=classes)
    model_type = type(estimator(.1, 2))
    original = model_type.fit
    observed = []
    def fit(self, matrix, labels, *args, **kwargs):
        if self.max_iter == 8000:
            observed.append(len(labels))
            raise RuntimeError("final-fit-origin")
        return original(self, matrix, labels, *args, **kwargs)
    monkeypatch.setattr(model_type, "fit", fit)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert observed
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["completed_candidates"] == 3 and evidence["completed_fold_scores"] == 15
    assert evidence["final_fit_attempted"] and not evidence["final_fit_completed"]
    assert evidence["completed_binary_fits"] is None
    assert caught.value.diagnostics["message"] == "final-fit-origin"


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("corruption", ["empty", "shape", "classes", "features", "nonfinite", "complex_coef", "complex_intercept"])
def test_complete_final_learner_state_is_required(monkeypatch, classes, corruption):
    X, y, context = case(groups=25, classes=classes)
    model_type = type(estimator(.1, 2))
    original = model_type.fit
    def fit(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.max_iter == 8000:
            if corruption == "empty": self.coef_ = np.array([])
            elif corruption == "shape": self.intercept_ = np.zeros(2)
            elif corruption == "classes": self.classes_ = np.array([42, 43])
            elif corruption == "features": self.n_features_in_ += 1
            elif corruption == "nonfinite": self.coef_[0, 0] = np.inf
            elif corruption == "complex_coef": self.coef_ = self.coef_.astype(complex)+1j
            elif corruption == "complex_intercept": self.intercept_ = self.intercept_.astype(complex)+1j
        return self
    monkeypatch.setattr(model_type, "fit", fit)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["completed_candidates"] == 3 and evidence["final_fit_completed"]
    assert not evidence["fitted_state_validated"] and not evidence["selection_completed"]
    assert evidence["completed_binary_fits"] is None


@pytest.mark.parametrize("bad", ["missing", "extra", "label_binarizer"])
def test_ovr_cannot_skip_missing_extra_or_foreign_class_learners(monkeypatch, bad):
    X, y, context = case()
    original = OneVsRestClassifier.fit
    def fit(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.estimator.max_iter == 8000:
            if bad == "missing": self.estimators_ = self.estimators_[:-1]
            elif bad == "extra": self.estimators_ = self.estimators_ + self.estimators_[:1]
            else: self.label_binarizer_.classes_ = np.array([0, 1, 99])
        return self
    monkeypatch.setattr(OneVsRestClassifier, "fit", fit)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["oaenet_scoring"]["completed_candidates"] == 3


def test_final_score_arithmetic_failure_keeps_completed_fit_and_cv(monkeypatch):
    X, y, context = case()
    original = embedded._oaenet_fitted_coefficients
    def coefficients(*args):
        valid = original(*args)
        return np.full_like(valid, np.finfo(float).max)
    monkeypatch.setattr(embedded, "_oaenet_fitted_coefficients", coefficients)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    evidence = caught.value.diagnostics["oaenet_scoring"]
    assert evidence["completed_candidates"] == 3 and evidence["final_fit_completed"]
    assert evidence["fitted_state_validated"] and evidence["completed_binary_fits"] == 3
    assert not evidence["selection_completed"]


def test_plan_reuse_estimator_parameters_and_tie_order(monkeypatch):
    X, y, context = case(groups=25, classes=2)
    X[:] = 0.
    original_cv = embedded.cross_val_score
    observed = []
    def score(model, matrix, labels, **kwargs):
        observed.append((kwargs["cv"], model.get_params(), kwargs["scoring"], kwargs["error_score"]))
        for pair in kwargs["cv"]:
            for indices in pair:
                assert not indices.flags.writeable
                with pytest.raises(ValueError): indices.setflags(write=True)
        return original_cv(model, matrix, labels, **kwargs)
    monkeypatch.setattr(embedded, "cross_val_score", score)
    result, _ = run(X, y, context)
    assert len(observed) == 3 and all(item[0] is observed[0][0] for item in observed)
    for _, params, scoring, error_score in observed:
        assert params["solver"] == "saga" and params["class_weight"] == "balanced"
        assert params["max_iter"] == 6000 and params["random_state"] == 350
        assert scoring == "balanced_accuracy" and error_score == "raise"
    means = [item["mean_score"] for item in result["oaenet_scoring"]["candidates"]]
    assert len(set(means)) == 1 and result["best_c"] == np.logspace(-2., 1.2, 3)[0]


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_real_policy_scoring(policy):
    X, y, context = case(groups=24)
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(i//3 for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, require_full_coverage=False))
    elif policy == "supplied":
        original = resolve_cv(context, y, purpose=PURPOSE, seed=350, n_splits=5, stratified=True)
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(replace(s.assignment, parent_context_fingerprint=None) for s in original.splits))
    else:
        context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)))
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls))
    assert_complete(result, calls[0][2])


@pytest.mark.parametrize("bad", ["pairs", "fingerprint", "count", "purpose", "labels", "support",
    "missing_context", "missing_provider", "groups", "supplied_scope", "stale_parent", "provider_error"])
def test_invalid_providers_plans_and_half_contracts_fail(bad):
    X, y, context = case()
    original = resolve_cv(context, y, purpose=PURPOSE, seed=350, n_splits=5, stratified=True)
    plan = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=original.index_pairs(), expected_n_splits=5)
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
        pairs = tuple((tuple(np.flatnonzero(y != k)), tuple(np.flatnonzero(y == k))) for k in [0, 1, 2, 0, 1])
        unsupported = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=5)
        provider = lambda **r: unsupported
    elif bad == "missing_context": context = None
    elif bad == "missing_provider": provider = None
    elif bad == "groups":
        context = replace(context, patient_ids=("single",)*len(y))
        provider = provider_for(context, y)
    elif bad in {"supplied_scope", "stale_parent"}:
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(s.assignment for s in original.splits) if bad == "stale_parent" else ())
        provider = provider_for(context, y)
    else:
        def provider(**request): raise LookupError("provider-origin")
    with pytest.raises(ResamplingContractError) as caught:
        embedded.oaenet_adaptive_selection(X, y, 3, problem_type="classification", random_state=350,
            resampling_context=context, scoring_plan_provider=provider, c_grid_size=3)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    if bad == "stale_parent": assert caught.value.code == "split_parent_scope_mismatch"
    if bad == "provider_error": assert caught.value.diagnostics["message"] == "provider-origin"


@pytest.mark.parametrize("name,bad", [("n_splits", 4), ("n_repeats", 2), ("stratified", False),
    ("shuffle", False), ("seed", None), ("purpose", "method_internal")])
def test_exact_request(name, bad):
    _, y, _ = case()
    request = dict(y=y, purpose=PURPOSE, n_splits=5, n_repeats=1, stratified=True, shuffle=True, seed=350)
    request[name] = bad
    with pytest.raises(ResamplingContractError): require_oaenet_request(request)


@pytest.mark.parametrize("execution", ["sequential", "fork", "spawn"])
def test_actual_pipeline_completes_above_minimum_and_preserves_method_seed(monkeypatch, execution):
    X, y, context = case(groups=36)
    if execution != "sequential":
        assert execution in mp.get_all_start_methods()
        monkeypatch.setattr(method_execution, "_select_start_method", lambda: execution)
    owner = DistributionFeatureSelectionPipeline(config(fs_method_timeout_seconds=0 if execution == "sequential" else 60))
    built = []
    original = owner._build_feature_selector
    def build(**kwargs):
        selector = original(**kwargs)
        built.append(selector)
        return selector
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    owner.run(X, y, dataset_name="oaenet-caller", seed=350, resampling_context=context, capture_diagnostics=True)
    selector = next(item for item in built if getattr(item, "selection_result_", None) is not None)
    result = selector.selection_result_.method_results["oaenet"]
    evidence = result["oaenet_scoring"]
    assert selector._resampling_context.n_rows >= 40
    assert evidence["status"] == "completed" and evidence["completed_candidates"] == selector.oaenet_c_grid_size
    assert evidence["request"]["seed"] == selector._derive_method_seed("oaenet") != selector.random_state
    assert evidence["plan"]["context_fingerprint"] == selector._resampling_context.fingerprint
    assert evidence["final_fit_completed"] and "oaenet" not in selector.resampling_diagnostics_["excluded_methods"]
    if execution != "sequential": assert result["execution_provenance"]["backend"] == "process"


def raw_fixture():
    X, y, context = case(groups=36)
    rows = np.arange(96)[::-1]
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local", fs_diversity_oracle_mode="categorical")
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=350, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="oaenet-raw").bind(rows)
    return X, y, context, rows, cfg, raw


def test_actual_raw_nested_scopes_and_count_reduction():
    X, y, context, rows, cfg, raw = raw_fixture()
    child, calls = context.take(rows), []
    factory = FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 3,
        resampling_context=child, resampling_policy="group", input_provider=raw,
        resampling_plan_provider=provider_for(child, y[rows], calls))
    train, validation = np.arange(72)[::-1], np.arange(72, 96)
    prepared, _, _, upstream = factory._library(train, validation)
    assert upstream is not None and calls[0][0].n_rows >= 40
    assert calls[0][0].row_ids == context.take(rows[train]).row_ids
    assert_complete(prepared.method_results["oaenet"][0], calls[0][2])
    local = np.arange(6)[::-1]
    nested_y = y[rows[train[local]]]
    nested = factory._fold_provider(train)(y=nested_y, purpose=PURPOSE, n_splits=2,
        n_repeats=1, stratified=True, shuffle=True, seed=350, source_row_indices=local)
    assert nested.expected_n_splits == 2
    nested_context = context.take(rows[train[local]])
    assert calls[-1][0].row_ids == nested_context.row_ids
    # Explicit low-minimum direct witness executes this tiny nested scope; default40 test above really fits.
    tiny, _ = run(X[rows[train[local]]], nested_y, nested_context, lambda **r: nested, min_samples=2)
    assert_complete(tiny, nested)
    changed = y.copy()
    changed[96:] = (changed[96:]+1)%3
    other_raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, changed, seed=350, context=context,
        feature_names=tuple(f"f{i}" for i in range(X.shape[1])), dataset_name="oaenet-raw").bind(rows)
    other_calls = []
    other = FoldCandidateFactory(other_raw.new_selector(), X[rows], changed[rows], 3,
        resampling_context=child, resampling_policy="group", input_provider=other_raw,
        resampling_plan_provider=provider_for(child, changed[rows], other_calls))
    other_prepared, _, _, _ = other._library(train, validation)
    assert other_calls[0][2].fingerprint == calls[0][2].fingerprint
    np.testing.assert_array_equal(other_prepared.method_results["oaenet"][0]["selected_indices"], prepared.method_results["oaenet"][0]["selected_indices"])
    with pytest.raises(ResamplingContractError):
        FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 3,
            resampling_context=replace(child, row_ids=tuple(reversed(child.row_ids))),
            resampling_policy="group", input_provider=raw, resampling_plan_provider=provider_for(child, y[rows]))


@pytest.mark.parametrize("where", ["incoming", "raw_constructor", "raw_child"])
def test_raw_options_are_checked_before_upstream_work(monkeypatch, where):
    X, y, context, rows, _, raw = raw_fixture()
    parent, child = raw.new_selector(), context.take(rows)
    kwargs = dict(resampling_context=child, resampling_policy="group", input_provider=raw,
                  resampling_plan_provider=provider_for(child, y[rows]))
    if where == "incoming": parent._oaenet_option_provenance = capture_oaenet_options((np.nan, 512, .5, 6))
    if where == "raw_child": factory = FoldCandidateFactory(parent, X[rows], y[rows], 3, **kwargs)
    original = RawNumericFoldInputProvider.new_selector
    if where != "incoming":
        def new_selector(self):
            selector = original(self)
            selector._oaenet_option_provenance = capture_oaenet_options((np.nan, 512, .5, 6))
            return selector
        monkeypatch.setattr(RawNumericFoldInputProvider, "new_selector", new_selector)
    monkeypatch.setattr(RawNumericFoldInputProvider, "fit", lambda *a, **k: pytest.fail("invalid config reached upstream fit"))
    with pytest.raises(ResamplingContractError, match="construct a new selector"):
        if where == "raw_child": factory._library(np.arange(72), np.arange(72, 96))
        else: FoldCandidateFactory(parent, X[rows], y[rows], 3, **kwargs)


def test_mixed_adapters_have_distinct_plans():
    X, y, context = case()
    calls = []
    selector = instance(enabled_methods=("oaenet", "rfecv", "nearest_shrunken_centroid", "copula_knockoff"))
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    plans = {request["purpose"]: plan for _, request, plan in calls}
    assert set(plans) == {PURPOSE, "rfecv_tuning_cv", "nsc_proxy_cv", "copula_lcd_cv"}
    assert len({plan.fingerprint for plan in plans.values()}) == 4
    assert_complete(result.method_results["oaenet"], plans[PURPOSE])


class ObservedOAENetSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        if method_name == "oaenet" and os.getpid() != getattr(self, "parent_pid", os.getpid()):
            mutation = getattr(self, "worker_mutation", "")
            if mutation == "context": del self._resampling_context
            elif mutation == "provider": del self._resampling_plan_provider
            elif mutation == "target": y = np.asarray([object()]*len(y), dtype=object)
            elif mutation == "provenance": del self._oaenet_option_provenance
            elif mutation == "provenance_tag":
                records = list(self._oaenet_option_provenance)
                records[0] = (records[0][0], "integer:garbage", 40, True)
                self._oaenet_option_provenance = tuple(records)
            elif mutation == "current_option": self.oaenet_l1_ratio = np.inf
            elif mutation == "plan":
                original = self._resampling_plan_provider
                def bad(**request): return replace(original(**request), fingerprint="worker-forgery")
                self._resampling_plan_provider = bad
            elif mutation == "provider_error":
                def bad(**request): raise LookupError("isolated-provider-origin")
                self._resampling_plan_provider = bad
        return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)

    def _oaenet_selection(self, X, y, n_target_features):
        original = embedded.make_logistic_regression
        mutation = getattr(self, "worker_mutation", "")
        if mutation in {"scorer", "final_fit"} and os.getpid() != self.parent_pid:
            model_type = type(original(solver="saga", penalty="elasticnet", l1_ratio=.5))
            # Multiclass scoring calls the OVR wrapper; its binary learners use
            # decision_function/proba internally rather than their predict.
            prediction_type = OneVsRestClassifier if len(np.unique(y)) > 2 else model_type
            original_predict, original_fit = prediction_type.predict, model_type.fit
            def predict(model, matrix):
                if mutation == "scorer": raise RuntimeError("isolated-scorer-origin")
                return original_predict(model, matrix)
            def fit(model, matrix, labels, **kwargs):
                if mutation == "final_fit" and model.max_iter == 8000: raise RuntimeError("isolated-final-fit-origin")
                return original_fit(model, matrix, labels, **kwargs)
            prediction_type.predict, model_type.fit = predict, fit
        try:
            result, scores = super()._oaenet_selection(X, y, n_target_features)
        finally:
            if mutation in {"scorer", "final_fit"} and os.getpid() != self.parent_pid:
                prediction_type.predict, model_type.fit = original_predict, original_fit
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_isolated_complete_evidence(monkeypatch, start_method):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedOAENetSelector, method_timeout_seconds=60)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    payload = result.method_results["oaenet"]
    assert calls == [] and payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    plan = provider_for(context, y)(**dict(payload["oaenet_scoring"]["request"], y=y))
    assert_complete(payload, plan)
    assert not any(child.pid == payload["test_worker_pid"] for child in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "target", "provenance", "provenance_tag",
    "current_option", "plan", "provider_error", "scorer", "final_fit"])
def test_worker_only_failures_reach_parent(monkeypatch, start_method, mutation):
    assert start_method in mp.get_all_start_methods()
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedOAENetSelector, method_timeout_seconds=60)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    with pytest.raises(ResamplingContractError) as caught: fit(selector, X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None
    validate_oaenet_selector_options(selector)
    if mutation in {"scorer", "final_fit"}:
        assert caught.value.diagnostics["exception_type"] == "RuntimeError"
        assert caught.value.diagnostics["message"] == (
            "isolated-scorer-origin" if mutation == "scorer" else "isolated-final-fit-origin")
        evidence = caught.value.diagnostics["oaenet_scoring"]
        assert evidence["completed_candidates"] == (3 if mutation == "final_fit" else 0)
    if mutation == "provider_error": assert caught.value.diagnostics["exception_type"] == "LookupError"


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_actual_child_infeasibility_propagates_without_fallback(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case(groups=24)
    context = replace(context, patient_ids=tuple(f"p{i//36}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(), X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(6))
                  for name in ("oaenet", "legacy_consensus")}
    train, validation = np.arange(54), np.arange(54, len(y))
    callbacks = dict(get_inner_cv_splits_fn=lambda X, y: [(train, validation)],
        fit_and_score_fold_fn=lambda *a, **k: pytest.fail("infeasible child reached classifier"),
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
                maqc_pairing_method_sets=(("oaenet",), ("anova_f",)),
                maqc_pairing_method_set_names=("oaenet", "must-not-hide")))
            observed = []
            def evaluate(**kwargs):
                observed.append(kwargs["candidate_name"])
                return factory._library(train, validation)
            monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
            try:
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=350,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally: assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("bad", [[True, 2], [0., 2.], ["0", "2"], [0, 0], [-1, 2]])
def test_oaenet_row_maps_are_strict(role, bad):
    X, y, context = case()
    factory = FoldCandidateFactory(instance(), X, y, 3, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    with pytest.raises(ResamplingContractError):
        if role == "nested":
            factory._fold_provider(np.arange(48))(y=y[:2], purpose=PURPOSE, n_splits=2,
                n_repeats=1, stratified=True, shuffle=True, seed=350, source_row_indices=bad)
        else:
            factory.for_candidate("oaenet", bad if role == "train" else np.arange(48),
                bad if role == "validation" else np.arange(48, 60))


def test_builtin_applicability_normalization_and_custom_contract_behavior():
    from tabnetics.feature_selection.contracts import build_default_method_contracts
    X, y, context = case()
    selector = instance()
    selector._oaenet_scoring_required = True
    selector._resampling_context = context
    selector._resampling_plan_provider = provider_for(context, y)
    contract = build_default_method_contracts(selector)["oaenet"]
    result, _ = selector._dispatch_method("oaenet", selector._oaenet_selection, contract, X, y, 0, None)
    assert len(result["selected_indices"]) == 1
    no_features, _ = selector._dispatch_method("oaenet", selector._oaenet_selection, contract, X[:, :0], y, 3, None)
    assert no_features["oaenet_scoring"]["reason"] == "no_features"
    singleton = np.zeros(len(y), dtype=int)
    skipped, _ = selector._dispatch_method("oaenet", selector._oaenet_selection, contract, X, singleton, 3, None)
    assert skipped["oaenet_scoring"]["reason"] == "requires_two_classes"
    class Rejected:
        estimated_runtime_class = "fast"
        def supports_dataset(self, **kwargs): return False
        def compute(self, *args): pytest.fail("custom rejection bypassed")
    rejected, _ = selector._dispatch_method("oaenet", selector._oaenet_selection, Rejected(), X, y, 3, None)
    assert rejected["skipped_by_contract"] and "oaenet_scoring" not in rejected


def test_failed_structured_refit_resets_state_and_preserves_iid():
    X, y, context = case()
    selector = instance()
    fit(selector, X, y, context)
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 3, resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    _, legacy = selector.fit_transform(X, y, 3)
    _, explicit = instance().fit_transform(X, y, 3, resampling_context=FitResamplingContext.iid(len(y)))
    assert not selector._oaenet_scoring_required
    first, second = legacy.method_results["oaenet"], explicit.method_results["oaenet"]
    assert "oaenet_scoring" not in first and "oaenet_scoring" not in second
    np.testing.assert_array_equal(first["selected_indices"], second["selected_indices"])
    assert first["scores"] == second["scores"] and first["best_c"] == second["best_c"]


def test_plan_matched_legacy_direct_path_has_same_numeric_results(monkeypatch):
    from sklearn.model_selection import StratifiedKFold
    X, y, context = case()
    pairs = tuple(StratifiedKFold(5, shuffle=True, random_state=350).split(X, y))
    context = replace(context, policy=ResamplingPolicy(kind="supplied"))
    plan = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=5)
    protected, protected_scores = run(X, y, context, lambda **request: plan)
    legacy, legacy_scores = embedded.oaenet_adaptive_selection(X, y, 3, problem_type="classification",
        random_state=350, min_samples=40, prescreen_max_features=16, c_grid_size=3)
    assert protected_scores == legacy_scores
    np.testing.assert_array_equal(protected["selected_indices"], legacy["selected_indices"])
    assert protected["best_c"] == legacy["best_c"]
    assert protected["best_cv_balanced_accuracy"] == legacy["best_cv_balanced_accuracy"]


@pytest.mark.parametrize("kind", ["global", "within"])
def test_inconsistent_finite_f_on_proven_degenerate_column_is_rejected(monkeypatch, kind):
    X, y, context = case()
    X[:, 0] = 0. if kind == "global" else y.astype(float)
    monkeypatch.setattr("sklearn.feature_selection.f_classif", lambda X, y: (np.ones(X.shape[1]), np.ones(X.shape[1])))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["stage"] == "prescreen_f"


def test_weighted_matrix_overflow_is_not_hidden_by_finite_mock_prescreen(monkeypatch):
    X, y, context = case()
    X[:, 0] = np.where(np.arange(len(y))%2, 1e308, -1e308)
    stats = np.zeros(X.shape[1])
    stats[0] = 1.
    monkeypatch.setattr("sklearn.feature_selection.mutual_info_classif", lambda *a, **k: stats.copy())
    monkeypatch.setattr("sklearn.feature_selection.f_classif", lambda *a, **k: (stats.copy(), stats.copy()))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["stage"] == "prescreen_weights"
    assert caught.value.diagnostics["oaenet_scoring"]["attempted_candidates"] == 0


def test_singleton_class_frequency_is_infeasible_not_successful_skip():
    X, y, context = case()
    y[-1] = 99
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    assert caught.value.diagnostics["oaenet_scoring"]["status"] == "failed"
    assert caught.value.diagnostics["oaenet_scoring"]["attempted_candidates"] == 0


def test_canonical_minimum_rows_shape_and_unknown_problem_are_rejected():
    with pytest.raises(ResamplingContractError): FitResamplingContext.iid(1)
    X, y, context = case()
    with pytest.raises(ResamplingContractError): run(X.ravel(), y, context)
    with pytest.raises(ResamplingContractError): run(X, y, context, problem_type="unknown")
