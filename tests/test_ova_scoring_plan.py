"""Protected OVA dual-target lineage, reference mathematics and honest failures."""
from dataclasses import replace

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold

from tabnetics.core.compat import make_logistic_regression
from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.methods import multiclass as methods
from tabnetics.feature_selection.scoring_plans import (OVA_SCORING_PURPOSE, ova_selector_options,
    require_ova_request, require_matching_scoring_labels, scoring_child_context)
from tabnetics.pipeline.resampling import (FitResamplingContext, ResamplingPolicy, ResamplingContractError,
    resolve_cv, materialize_scoring_plan)

PURPOSE = OVA_SCORING_PURPOSE


def case(label_type="str", counts=(8, 12, 16), features=4):
    labels = np.repeat(np.arange(len(counts)), counts)
    X = np.random.default_rng(353).normal(size=(len(labels), features))
    if features: X[:, 0] += labels
    y = labels.astype(float)+.0 if label_type == "float" else labels
    if label_type == "str": y = np.array([f"class{i}" for i in labels])
    if label_type == "bool": y = labels.astype(bool)
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="stratified_group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def normalize(value):
    x = np.asarray(value, dtype=float)
    return (x-x.min())/(x.max()-x.min()) if x.max()-x.min() > 1e-12 else np.zeros_like(x)


def options(**changes):
    values = dict(ova_min_classes=3, ova_min_pos_samples=2, ova_negative_ratio=1.,
        ova_linear_backend="linear_svm_l1", linear_svm_max_iter=2000, ova_enable_calibration=True,
        ova_calibration_cv=3, ova_class_weight_mode="uniform", ova_aggregation_mode="mean", ova_aggregation_p=4.)
    values.update(changes)
    return values


def provider(context, y, calls=None, configured_cv=3):
    def make(**request):
        rows = request["source_row_indices"]
        require_matching_scoring_labels(request["y"], np.asarray(y)[list(rows)], PURPOSE)
        expected, binary = require_ova_request(request, configured_cv)
        child = scoring_child_context(context, rows, PURPOSE)
        resolved = resolve_cv(child, binary, purpose=PURPOSE, n_splits=expected, n_repeats=1,
            stratified=True, shuffle=True, seed=request["seed"])
        plan = materialize_scoring_plan(child, y=binary, purpose=PURPOSE,
            index_pairs=resolved.index_pairs(), expected_n_splits=expected)
        if calls is not None: calls.append((dict(request), plan))
        return plan
    make.supports_source_row_indices = True
    return make


def run(X, y, context, plan_provider=None, **changes):
    problem = changes.pop("problem_type", "classification")
    target, seed = changes.pop("target", 2), changes.pop("seed", 353)
    normalizer = changes.pop("normalize_fn", normalize)
    values = options(**changes)
    return methods.ova_ensemble_selection(X, y, target, problem_type=problem, random_state=seed,
        normalize_fn=normalizer, resampling_context=context,
        scoring_plan_provider=plan_provider or provider(context, y, configured_cv=values["ova_calibration_cv"]), **values)


def estimator(backend):
    if backend == "elastic_net_lr":
        return make_logistic_regression(random_state=353, max_iter=5000, solver="saga", penalty="elasticnet",
            l1_ratio=.5, C=.4, class_weight="balanced")
    return LinearSVC(penalty="l1", dual=False, random_state=353, max_iter=2000, class_weight="balanced")


def independent_relevance(X, binary, backend):
    mi = mutual_info_classif(X, binary, random_state=353)
    f, _ = f_classif(X, binary)
    values = StandardScaler().fit_transform(X) if backend == "elastic_net_lr" else X
    model = estimator(backend).fit(values, binary)
    linear = np.mean(np.abs(model.coef_), axis=0)
    return .45*normalize(mi)+.35*normalize(f)+.2*normalize(linear)


@pytest.mark.parametrize("backend", ["linear_svm_l1", "elastic_net_lr"])
@pytest.mark.parametrize("label_type", ["str", "int", "float"])
@pytest.mark.parametrize("aggregation", ["mean", "p_norm"])
def test_independent_calibration_reliability_rng_and_selection_reference(monkeypatch, backend, label_type, aggregation):
    X, y, context = case(label_type)
    calls, fitted = [], []
    original = methods.CalibratedClassifierCV
    def capture(**kwargs):
        value = original(**kwargs)
        fitted.append(value)
        return value
    monkeypatch.setattr(methods, "CalibratedClassifierCV", capture)
    result, all_scores = run(X, y, context, provider(context, y, calls), ova_linear_backend=backend,
        ova_aggregation_mode=aggregation, ova_class_weight_mode="sqrt_pos")
    evidence = result["ova_scoring"]
    assert evidence["completed_classes"] == evidence["completed_calibrations"] == 3
    rng = np.random.default_rng(353)
    aggregate, weight_sum = np.zeros(X.shape[1]), 0.
    for cls, record, (request, plan), actual in zip(np.unique(y), evidence["class_records"], calls, fitted):
        pos, neg = np.flatnonzero(y == cls), np.flatnonzero(y != cls)
        if len(neg) > len(pos): neg = rng.choice(neg, size=len(pos), replace=False)
        rows = np.concatenate([pos, neg]); rng.shuffle(rows)
        np.testing.assert_array_equal(record["subset_positions"], rows)
        require_matching_scoring_labels(request["y"], y[rows], PURPOSE)
        binary = (y[rows] == cls).astype(int)
        np.testing.assert_array_equal(request["binary_y"], binary)
        assert request["seed"] == 353 and record["plan"]["plan_fingerprint"] == plan.fingerprint
        assert actual.ensemble is True and actual.n_jobs == 1
        for (a, b), (c, d) in zip(actual.cv, plan.index_pairs()):
            np.testing.assert_array_equal(a, c); np.testing.assert_array_equal(b, d)
            with pytest.raises(ValueError): a.setflags(write=True)
        values = StandardScaler().fit_transform(X[rows]) if backend == "elastic_net_lr" else X[rows]
        explicit = tuple((np.array(a), np.array(b)) for a, b in plan.index_pairs())
        reference = CalibratedClassifierCV(estimator=estimator(backend), method="sigmoid", cv=explicit,
            ensemble=True, n_jobs=1).fit(values, binary)
        np.testing.assert_allclose(actual.predict_proba(values), reference.predict_proba(values), rtol=1e-12, atol=1e-12)
        for a, b in zip(actual.calibrated_classifiers_, reference.calibrated_classifiers_):
            np.testing.assert_allclose(a.predict_proba(values), b.predict_proba(values), rtol=1e-12, atol=1e-12)
        p = np.clip(reference.predict_proba(values)[:, 1], 1e-6, 1-1e-6)
        brier = np.mean((p-binary)**2)
        raw = np.clip(1-min(1., brier/.25), 0., 1.)
        effective = np.clip(raw, .15, 1.)
        assert record["brier"] == pytest.approx(brier)
        assert record["raw_reliability"] == pytest.approx(raw) and record["effective_reliability"] == pytest.approx(effective)
        assert record["validated_members"] == record["internally_completed_folds"] == 3
        weight = np.sqrt(len(pos))*effective
        relevance = independent_relevance(X[rows], binary, backend)
        aggregate += weight*(relevance**4 if aggregation == "p_norm" else relevance)
        weight_sum += weight
    expected = aggregate/weight_sum
    if aggregation == "p_norm": expected = expected**.25
    expected = normalize(expected)
    np.testing.assert_allclose([all_scores[i] for i in range(X.shape[1])], expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(result["selected_indices"], np.argsort(expected)[::-1][:2])


@pytest.mark.parametrize("backend", ["linear_svm_l1", "elastic_net_lr"])
def test_controlled_integer_cv_and_explicit_same_pairs_match(backend):
    X, y, _ = case()
    binary = (y == np.unique(y)[0]).astype(int)
    values = StandardScaler().fit_transform(X) if backend == "elastic_net_lr" else X
    pairs = tuple(StratifiedKFold(n_splits=3, shuffle=False).split(values, binary))
    integer = CalibratedClassifierCV(estimator=estimator(backend), method="sigmoid", cv=3, ensemble=True, n_jobs=1).fit(values, binary)
    explicit = CalibratedClassifierCV(estimator=estimator(backend), method="sigmoid", cv=pairs, ensemble=True, n_jobs=1).fit(values, binary)
    np.testing.assert_allclose(integer.predict_proba(values), explicit.predict_proba(values), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("bad", ["positive_type", "positive_absent", "binary_bool", "binary_mixed", "binary_float", "binary_wrong",
    "binary_shape", "y_reordered", "rows_bool", "rows_duplicate", "count", "repeat", "stratified", "seed", "purpose"])
def test_dual_target_request_rejects_lossy_or_inconsistent_content(bad):
    X, y, context = case("int")
    calls = []
    run(X, y, context, provider(context, y, calls))
    request = dict(calls[0][0])
    if bad == "positive_type": request["positive_class"] = float(request["positive_class"])
    elif bad == "positive_absent": request["positive_class"] = 99
    elif bad == "binary_bool": request["binary_y"] = tuple(map(bool, request["binary_y"]))
    elif bad == "binary_mixed": request["binary_y"] = (True,)+request["binary_y"][1:]
    elif bad == "binary_float": request["binary_y"] = tuple(map(float, request["binary_y"]))
    elif bad == "binary_wrong": request["binary_y"] = tuple(1-v for v in request["binary_y"])
    elif bad == "binary_shape": request["binary_y"] = np.array(request["binary_y"])[:, None]
    elif bad == "y_reordered": request["y"] = tuple(sorted(request["y"]))
    elif bad == "rows_bool": request["source_row_indices"] = (True,)+request["source_row_indices"][1:]
    elif bad == "rows_duplicate": request["source_row_indices"] = (request["source_row_indices"][1],)+request["source_row_indices"][1:]
    elif bad == "count": request["n_splits"] = 2
    elif bad == "repeat": request["n_repeats"] = 2
    elif bad == "stratified": request["stratified"] = 1
    elif bad == "seed": request["seed"] = True
    else: request["purpose"] = "nsc_proxy_cv"
    with pytest.raises(ResamplingContractError): require_ova_request(request, 3)


@pytest.mark.parametrize("bad", ["missing", "raising", "purpose", "count", "labels", "context", "indices"])
def test_bad_plan_never_enters_calibration_work(monkeypatch, bad):
    X, y, context = case()
    def make(**request):
        if bad == "missing": return None
        if bad == "raising": raise RuntimeError("provider-origin")
        plan = provider(context, y)(**request)
        if bad == "purpose": return replace(plan, purpose="wrong")
        if bad == "count": return replace(plan, expected_n_splits=2)
        if bad == "labels": return replace(plan, labels_fingerprint="wrong")
        if bad == "context": return replace(plan, context_fingerprint="wrong")
        split = plan.resolved_plan.splits[0]
        corrupt = replace(split, assignment=replace(split.assignment, train_indices=(True,)+split.assignment.train_indices[1:]))
        return replace(plan, resolved_plan=replace(plan.resolved_plan, splits=(corrupt,)+plan.resolved_plan.splits[1:]))
    make.supports_source_row_indices = True
    monkeypatch.setattr(methods, "CalibratedClassifierCV", lambda **kwargs: pytest.fail("Invalid plan entered calibration"))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, make)
    evidence = caught.value.diagnostics["ova_scoring"]
    record = evidence["class_records"][0]
    assert not record["calibrator_fit_attempted"] and not record["scaler_attempted"]
    assert evidence["completed_calibrations"] == 0


@pytest.mark.parametrize("backend", ["linear_svm_l1", "elastic_net_lr"])
def test_later_real_sigmoid_fit_failure_has_unknown_partial_internal_work(monkeypatch, backend):
    from sklearn.calibration import _SigmoidCalibration
    X, y, context = case()
    original, calls = _SigmoidCalibration.fit, [0]
    def fit(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 5: raise RuntimeError("real-later-sigmoid-fit")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(_SigmoidCalibration, "fit", fit)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, ova_linear_backend=backend)
    e = caught.value.diagnostics["ova_scoring"]
    first, failed = e["class_records"]
    assert e["completed_calibrations"] == e["completed_classes"] == 1
    assert first["validated_members"] == first["internally_completed_folds"] == 3
    assert first["calibration_completed"]
    assert failed["calibrator_fit_attempted"] and not failed["calibrator_fit_returned"]
    assert failed["internally_completed_folds"] is None and failed["validated_members"] == 0
    assert failed["raw_reliability"] is None and not failed["prediction_attempted"]
    assert e["exception_type"] == "RuntimeError" and e["message"] == "real-later-sigmoid-fit"


def test_real_estimator_fit_failure_is_not_reliability_one(monkeypatch):
    X, y, context = case()
    original = methods.CalibratedClassifierCV
    oldfit = LinearSVC.fit
    def fail(*args, **kwargs): raise RuntimeError("real-estimator-fit")
    def construction(**kwargs):
        # Relevance has already executed; failure applies to actual calibration folds.
        monkeypatch.setattr(LinearSVC, "fit", fail)
        return original(**kwargs)
    monkeypatch.setattr(methods, "CalibratedClassifierCV", construction)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["ova_scoring"]
    assert e["class_records"][0]["internally_completed_folds"] is None
    assert e["message"] == "real-estimator-fit"


def test_real_calibration_scaler_failure_separate_from_opaque_relevance_scaler(monkeypatch):
    X, y, context = case()
    original, calls = StandardScaler.fit_transform, [0]
    def fit(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 2: raise RuntimeError("real-calibration-scaler")
        return original(self, *args, **kwargs)
    monkeypatch.setattr(StandardScaler, "fit_transform", fit)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, ova_linear_backend="elastic_net_lr")
    record = caught.value.diagnostics["ova_scoring"]["class_records"][0]
    assert record["scaler_attempted"] and not record["scaler_returned"] and not record["calibrator_fit_attempted"]


@pytest.mark.parametrize("bad", ["members", "class_mapping", "member_classes", "coef", "intercept", "features", "sigmoid", "member_prediction", "aggregate_prediction",
    "nan", "bool", "mixedbool", "negative", "sum", "shape", "masked", "mean_mismatch"])
def test_fitted_calibration_state_and_predictions_fail_closed(monkeypatch, bad):
    X, y, context = case()
    original = methods.CalibratedClassifierCV
    def build(**kwargs):
        obj = original(**kwargs)
        oldfit = obj.fit
        def fit(*args, **kwargs):
            oldfit(*args, **kwargs)
            member = obj.calibrated_classifiers_[0]
            if bad == "members": obj.calibrated_classifiers_.pop()
            elif bad == "class_mapping": obj.classes_ = np.array([False, True])
            elif bad == "member_classes": member.estimator.classes_ = np.array([0., 1.])
            elif bad == "coef": member.estimator.coef_[0, 0] = np.nan
            elif bad == "intercept": member.estimator.intercept_ = np.array([True])
            elif bad == "features": member.estimator.n_features_in_ += 1
            elif bad == "sigmoid": member.calibrators[0].a_ = np.inf
            elif bad == "member_prediction":
                def fail(*args, **kwargs): raise RuntimeError("member-prediction-origin")
                member.predict_proba = fail
            else:
                oldpredict = obj.predict_proba
                def predict(matrix):
                    if bad == "aggregate_prediction": raise RuntimeError("aggregate-prediction-origin")
                    result = oldpredict(matrix)
                    if bad == "nan": result[0, 0] = np.nan
                    elif bad == "bool": return result.astype(bool)
                    elif bad == "mixedbool":
                        result = result.tolist(); result[0] = [True, 0.]
                    elif bad == "negative": result[0] = [-.1, 1.1]
                    elif bad == "sum": result[0] = [.8, .8]
                    elif bad == "shape": return result[:, :1]
                    elif bad == "masked": return np.ma.array(result)
                    elif bad == "mean_mismatch": result[:] = [.1, .9]
                    return result
                obj.predict_proba = predict
            return obj
        obj.fit = fit
        return obj
    monkeypatch.setattr(methods, "CalibratedClassifierCV", build)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context)
    e = caught.value.diagnostics["ova_scoring"]
    record = e["class_records"][0]
    assert record["calibrator_fit_returned"] and record["raw_reliability"] is None
    assert e["completed_calibrations"] == 0
    if bad in {"nan", "bool", "mixedbool", "negative", "sum", "shape", "masked", "mean_mismatch", "aggregate_prediction"}:
        assert record["internally_completed_folds"] == record["validated_members"] == 3
        assert record["prediction_attempted"]
        assert record["prediction_returned"] == (bad != "aggregate_prediction")


@pytest.mark.parametrize("backend", ["linear_svm_l1", "elastic_net_lr"])
def test_no_calibration_retains_ordinary_selection_without_plan(monkeypatch, backend):
    X, y, context = case()
    def forbidden(**kwargs): pytest.fail("Disabled calibration requested a plan")
    forbidden.supports_source_row_indices = True
    monkeypatch.setattr(methods, "CalibratedClassifierCV", lambda **kwargs: pytest.fail("Disabled calibration constructed estimator"))
    result, scores = run(X, y, context, forbidden, ova_enable_calibration=False, ova_linear_backend=backend)
    legacy, oldscores = methods.ova_ensemble_selection(X, y, 2, problem_type="classification", random_state=353,
        normalize_fn=normalize, **options(ova_enable_calibration=False, ova_linear_backend=backend))
    np.testing.assert_array_equal(result["selected_indices"], legacy["selected_indices"])
    assert scores == oldscores
    e = result["ova_scoring"]
    assert e["completed_calibrations"] == 0 and e["completed_classes"] == 3
    assert all(not r["plan_requested"] and not r["scaler_attempted"] and not r["calibrator_fit_attempted"] for r in e["class_records"])


@pytest.mark.parametrize("reason", ["regression", "features", "classes", "bool", "no_used"])
def test_applicability_zero_calibration_work(monkeypatch, reason):
    X, y, context = case("bool" if reason == "bool" else "str", features=0 if reason == "features" else 4)
    changes = {}
    if reason == "regression":
        y = np.linspace(.1, .9, len(y)); changes["problem_type"] = "regression"
    if reason == "classes": y[:] = "one"
    if reason == "no_used": changes["ova_min_pos_samples"] = 100
    def forbidden(**kwargs): pytest.fail("Inapplicable OVA requested calibration")
    forbidden.supports_source_row_indices = True
    monkeypatch.setattr(methods, "CalibratedClassifierCV", forbidden)
    result, scores = run(X, y, context, forbidden, **changes)
    e = result["ova_scoring"]
    assert e["status"] == "not_applicable" and e["completed_calibrations"] == 0
    assert not len(result["selected_indices"]) and scores == {}


def test_rare_class_is_recorded_without_changing_remaining_class_rng():
    X, y, context = case()
    result, _ = run(X, y, context, ova_min_pos_samples=10)
    e = result["ova_scoring"]
    assert e["completed_classes"] == e["completed_calibrations"] == 2
    assert e["class_records"][0]["reason"] == "insufficient_positive_or_negative_rows"
    rng = np.random.default_rng(353)
    cls = np.unique(y)[1]
    pos, neg = np.flatnonzero(y == cls), np.flatnonzero(y != cls)
    neg = rng.choice(neg, size=len(pos), replace=False)
    rows = np.concatenate([pos, neg]); rng.shuffle(rows)
    np.testing.assert_array_equal(e["class_records"][1]["subset_positions"], rows)


@pytest.mark.parametrize("bad", ["min_classes", "min_pos", "seed", "target", "max_iter", "cv", "ratio", "p", "backend", "aggregation", "weight", "flag", "nonfinite", "masked", "complex", "mixed_labels", "continuous_labels"])
def test_malformed_inputs_and_effective_options_rejected_even_without_calibration(bad):
    X, y, context = case()
    change = {"ova_enable_calibration": False}
    if bad == "min_classes": change["ova_min_classes"] = True
    elif bad == "min_pos": change["ova_min_pos_samples"] = 1
    elif bad == "seed": change["seed"] = True
    elif bad == "target": change["target"] = 0
    elif bad == "max_iter": change["linear_svm_max_iter"] = 0
    elif bad == "cv": change["ova_calibration_cv"] = 1
    elif bad == "ratio": change["ova_negative_ratio"] = np.inf
    elif bad == "p": change["ova_aggregation_p"] = 10**400
    elif bad == "backend": change["ova_linear_backend"] = "other"
    elif bad == "aggregation": change["ova_aggregation_mode"] = "other"
    elif bad == "weight": change["ova_class_weight_mode"] = "other"
    elif bad == "flag": change["ova_enable_calibration"] = 1
    elif bad == "nonfinite": X[0, 0] = np.nan
    elif bad == "masked": X = np.ma.array(X)
    elif bad == "complex": X = X.astype(complex)
    elif bad == "mixed_labels": y = [0]*(len(y)-1)+[True]
    else: y = np.repeat([1.25, 2.5, 4.75], [8, 12, 16])
    with pytest.raises(ResamplingContractError): run(X, y, context, **change)


@pytest.mark.parametrize("seam", ["context", "provider", "snapshot", "unscoped_provider"])
def test_half_contract_and_unscoped_provider_cannot_choose_iid(seam):
    X, y, context = case()
    kwargs = {}
    if seam == "context": kwargs["resampling_context"] = context
    elif seam == "provider": kwargs["scoring_plan_provider"] = provider(context, y)
    elif seam == "snapshot": kwargs["check_execution_snapshot"] = lambda: None
    else:
        kwargs.update(resampling_context=context, scoring_plan_provider=lambda **request: None)
    with pytest.raises(ResamplingContractError):
        methods.ova_ensemble_selection(X, y, 2, problem_type="classification", random_state=353,
            normalize_fn=normalize, **options(), **kwargs)


@pytest.mark.parametrize("field", ["y", "binary_y", "source_row_indices"])
def test_provider_cannot_mutate_frozen_request_sequences(field):
    X, y, context = case()
    def attack(**request):
        assert isinstance(request[field], tuple)
        request[field][0] = request[field][-1]
    attack.supports_source_row_indices = True
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, attack)
    e = caught.value.diagnostics["ova_scoring"]
    assert e["exception_type"] == "TypeError" and not e["class_records"][0]["calibrator_fit_attempted"]


def test_source_alias_mutation_does_not_change_frozen_computation():
    X, y, context = case()
    source_X, source_y = X.copy(), y.copy()
    authoritative = provider(context, source_y.copy())
    calls = [0]
    def mutate(**request):
        calls[0] += 1
        if calls[0] == 1:
            X[:] = 1000.
            y[:] = "changed"
        return authoritative(**request)
    mutate.supports_source_row_indices = True
    actual, scores = run(X, y, context, mutate)
    expected, reference = run(source_X, source_y, context)
    np.testing.assert_array_equal(actual["selected_indices"], expected["selected_indices"])
    np.testing.assert_allclose(list(scores.values()), list(reference.values()))


def test_selector_effective_option_mutation_is_rejected():
    X, y, context = case()
    s = FeatureSelector(enabled_methods=("ova_ensemble",), random_state=353, ova_enable_calibration=True)
    s._ova_scoring_required = True
    s._resampling_context = context
    s._resampling_plan_provider = provider(context, y)
    def mutate(values):
        s.ova_enable_calibration = False
        return normalize(values)
    s._normalize_vector_01 = mutate
    with pytest.raises(ResamplingContractError) as caught: s._ova_ensemble_selection(X, y, 2)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert caught.value.diagnostics["ova_scoring"]["completed_calibrations"] == 0


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_supported_class_subset_policy_plans_without_negative_sampling(policy):
    X, y, context = case(counts=(12, 12, 12))
    y = np.tile(np.array(["a", "b", "c"]), 12)
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(i//3 for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, require_full_coverage=False))
    elif policy == "supplied":
        resolved = resolve_cv(context, y, purpose=PURPOSE, n_splits=3, n_repeats=1, seed=353, stratified=True)
        context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(replace(split.assignment, parent_context_fingerprint=None) for split in resolved.splits))
    else:
        context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)))
    calls = []
    result, _ = run(X, y, context, provider(context, y, calls), ova_negative_ratio=10.)
    assert result["ova_scoring"]["completed_calibrations"] == 3 and len(calls) == 3
    assert all(len(request["source_row_indices"]) == len(y) for request, _ in calls)


def test_supplied_whole_scope_assignments_cannot_repair_subsampled_class_plans():
    X, y, context = case()
    resolved = resolve_cv(context, y, purpose=PURPOSE, n_splits=3, n_repeats=1, seed=353, stratified=True)
    context = replace(context, policy=ResamplingPolicy(kind="supplied", enforced_boundaries=("patient_ids",)),
        supplied_splits=tuple(replace(split.assignment, parent_context_fingerprint=None) for split in resolved.splits))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, ova_negative_ratio=1.)
    record = caught.value.diagnostics["ova_scoring"]["class_records"][0]
    assert record["plan_requested"] and not record["plan_validated"] and not record["calibrator_fit_attempted"]


def test_binary_support_infeasibility_never_falls_back_to_iid():
    X, y, context = case()
    context = replace(context, patient_ids=tuple(y.tolist()),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, ova_negative_ratio=10.)
    record = caught.value.diagnostics["ova_scoring"]["class_records"][0]
    assert not record["calibrator_fit_attempted"] and record["raw_reliability"] is None


def test_class_frequency_caps_calibration_count_without_reducing_request_after_failure():
    X, y, context = case(counts=(2, 12, 16))
    calls = []
    result, _ = run(X, y, context, provider(context, y, calls))
    assert [request["n_splits"] for request, _ in calls] == [2, 3, 3]
    assert result["ova_scoring"]["class_records"][0]["validated_members"] == 2


@pytest.mark.parametrize("failure", ["relevance", "normalizer", "nonfinite_relevance", "shape", "boolean"])
def test_escaping_feature_boundary_failures_are_explicit(monkeypatch, failure):
    X, y, context = case()
    def fail(*args, **kwargs): raise RuntimeError("opaque-boundary-origin")
    changes = {}
    if failure == "normalizer": changes["normalize_fn"] = fail
    elif failure == "relevance": monkeypatch.setattr(methods, "ecoc_binary_relevance_scores", fail)
    else:
        bad = np.full(X.shape[1], np.inf) if failure == "nonfinite_relevance" else np.zeros(1) if failure == "shape" else [True, .1, .2, .3]
        monkeypatch.setattr(methods, "ecoc_binary_relevance_scores", lambda *args, **kwargs: bad)
    with pytest.raises(ResamplingContractError) as caught: run(X, y, context, **changes)
    e = caught.value.diagnostics["ova_scoring"]
    assert e["completed_calibrations"] == 0 and not e["class_records"][0]["calibrator_fit_attempted"]


def test_hidden_relevance_fallback_remains_explicitly_opaque(monkeypatch):
    X, y, context = case()
    def fail(*args, **kwargs): raise RuntimeError("hidden MI origin")
    monkeypatch.setattr(methods, "mutual_info_classif", fail)
    result, _ = run(X, y, context)
    assert result["ova_scoring"]["completed_calibrations"] == 3
    assert result["ova_scoring"]["conditioning_scope"].startswith("opaque_full_fit")


def test_builtin_applicability_metadata_and_custom_contract():
    from tabnetics.feature_selection.contracts import build_default_method_contracts
    X, y, context = case("bool")
    s = FeatureSelector(enabled_methods=("ova_ensemble",), random_state=353)
    s._ova_scoring_required = True
    s._resampling_context, s._resampling_plan_provider = context, provider(context, y)
    contract = build_default_method_contracts(s)["ova_ensemble"]
    result, _ = s._dispatch_method("ova_ensemble", s._ova_ensemble_selection, contract, X, y, 0, None)
    assert result["ova_scoring"]["reason"] == "below_min_classes"
    class Rejected:
        estimated_runtime_class = "fast"
        def supports_dataset(self, **kwargs): return False
        def compute(self, *args): pytest.fail("Custom contract rejection bypassed")
    result, _ = s._dispatch_method("ova_ensemble", s._ova_ensemble_selection, Rejected(), X, y, 2, None)
    assert result["skipped_by_contract"] and "ova_scoring" not in result
