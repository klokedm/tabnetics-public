"""NSC conditional scoring witnesses, not nested-feature or campaign evidence."""

from dataclasses import replace
import multiprocessing as mp
import os

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from tabnetics.feature_selection import FeatureSelector, method_execution
from tabnetics.feature_selection.methods import multiclass
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory
from tabnetics.feature_selection.mnpo.oracles import normalize_vector_01
from tabnetics.feature_selection.scoring_plans import (
    scoring_child_context, require_matching_scoring_labels,
    require_nsc_request, require_copula_request,
)
from tabnetics.pipeline import DFFSClassifier
from tabnetics.pipeline.fold_inputs import RawNumericFitScope, capture_raw_fold_config
from tabnetics.pipeline.pipeline import (
    ClassificationConfig, DFFSConfig, DistributionFeatureSelectionPipeline,
    DistributionFitterConfig,
)
from tabnetics.pipeline.resampling import (
    FitResamplingContext, ResamplingContractError, ResamplingPolicy,
    materialize_scoring_plan, resolve_cv,
)


PURPOSE = "nsc_proxy_cv"


def case(groups=6, n_classes=3):
    y = np.tile(np.arange(n_classes), groups)
    X = np.random.default_rng(348).normal(size=(len(y), 4))
    X[:, 0] += y * 2
    context = FitResamplingContext(n_rows=len(y), row_ids=tuple(f"r{i}" for i in range(len(y))),
        patient_ids=tuple(f"p{i // n_classes}" for i in range(len(y))),
        policy=ResamplingPolicy(kind="group", enforced_boundaries=("patient_ids",)))
    return X, y, context


def provider_for(context, original_y, calls=None):
    def provider(**request):
        purpose = request["purpose"]
        rows = request.get("source_row_indices")
        child = context if rows is None else scoring_child_context(context, rows, purpose)
        labels = original_y if rows is None else original_y[list(rows)]
        if purpose == PURPOSE:
            require_nsc_request(request)
        elif purpose == "copula_lcd_cv":
            require_copula_request(request)
        require_matching_scoring_labels(request["y"], labels, purpose)
        resolved = resolve_cv(child, request["y"], purpose=purpose, seed=request.get("seed", 348),
            n_splits=request["n_splits"], n_repeats=request["n_repeats"],
            stratified=request["stratified"], shuffle=request.get("shuffle", True))
        plan = (materialize_scoring_plan(child, y=request["y"], purpose=purpose,
                    index_pairs=resolved.index_pairs(), expected_n_splits=request["n_splits"])
                if purpose in {PURPOSE, "copula_lcd_cv"} else resolved)
        if calls is not None:
            calls.append((child, dict(request), plan))
        return plan
    provider.supports_source_row_indices = True
    return provider


def kwargs(**changes):
    options = dict(problem_type="classification", random_state=348, nsc_min_classes=3,
        nsc_shrinkage_grid_size=3, nsc_thresholding_mode="auto", nsc_order_quantile=.8,
        nsc_deep_shrinkage_search=False, per_class_quota_enabled=False,
        per_class_quota_min_per_class=1, per_class_quota_max_fraction=.5,
        normalize_fn=normalize_vector_01)
    options.update(changes)
    return options


def run(X, y, context, provider=None, **changes):
    return multiclass.nearest_shrunken_centroid_selection(X, y, 2,
        resampling_context=context, scoring_plan_provider=provider or provider_for(context, y),
        **kwargs(**changes))


def instance(cls=FeatureSelector, **changes):
    options = dict(enabled_methods=("nearest_shrunken_centroid",), selection_strategy="legacy_voting",
        nsc_min_classes=3, nsc_shrinkage_grid_size=2, nsc_thresholding_mode="auto",
        nsc_deep_shrinkage_search=False, random_state=348, method_timeout_seconds=0,
        method_max_rss_mb=0, parallel_n_jobs=1, variance_threshold=0, correlation_threshold=1.,
        use_robust_oracle=False, use_conformal_efficiency=False, use_diversity_oracle=False,
        inner_cv_splits=2, inner_cv_repeats=1, diversity_oracle_mode="categorical",
        copula_generator="deepdrk", copula_knockoff_draws=1, copula_derandomize_runs=1)
    options.update(changes)
    return cls(**options)


def fit(selector, X, y, context, provider=None):
    return selector.fit_transform(X, y, 2, resampling_context=context,
        resampling_policy=context.policy.kind, resampling_plan_provider=provider or provider_for(context, y))


def config(**changes):
    options = dict(random_seed=348, test_size=.2, fs_fraction=1., n_final_features=2,
        enabled_methods=("nearest_shrunken_centroid",), selection_strategy="legacy_voting",
        fs_nsc_min_classes=3, fs_nsc_shrinkage_grid_size=2, fs_nsc_thresholding_mode="auto",
        fs_nsc_deep_shrinkage_search=False, fs_correlation_threshold=1.,
        fs_inner_cv_splits=2, fs_inner_cv_repeats=1, use_rank_prefilter=False,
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


def assert_complete(result, plan):
    evidence = result["nsc_scoring"]
    rows = result["nsc_path_metadata"]
    assert evidence["scope"] == "conditional_on_full_fit_grid_and_subspace"
    assert evidence["status"] == "completed"
    assert evidence["plan"] == plan.to_metadata()
    assert evidence["requested_candidates"] == evidence["attempted_candidates"] == evidence["completed_candidates"] == len(rows)
    assert evidence["requested_folds"] == evidence["attempted_folds"] == evidence["completed_folds"] == len(rows) * plan.expected_n_splits
    for ordinal, row in enumerate(rows):
        record = row["scoring"]
        assert record == evidence["candidates"][ordinal]
        assert record["candidate_ordinal"] == ordinal
        assert record["plan_fingerprint"] == plan.fingerprint
        assert record["expected_folds"] == record["attempted_folds"] == record["completed_folds"] == plan.expected_n_splits
        assert [fold["split_fingerprint"] for fold in record["folds"]] == [split.fingerprint for split in plan.resolved_plan.splits]
        assert row["proxy_balanced_accuracy"] == pytest.approx(np.mean([fold["score"] for fold in record["folds"]]))


@pytest.mark.parametrize("groups", [2, 6])
@pytest.mark.parametrize("deep", [False, True])
def test_actual_centroids_reuse_one_plan_and_match_independent_fold_scores(monkeypatch, groups, deep):
    X, y, context = case(groups)
    calls = []
    def forbidden(*args, **kwargs):
        pytest.fail("structured NSC constructed its private IID splitter")
    monkeypatch.setattr(multiclass, "StratifiedKFold", forbidden)
    result, _ = run(X, y, context, provider_for(context, y, calls), nsc_deep_shrinkage_search=deep)
    assert len(calls) == 1
    _, request, plan = calls[0]
    assert request["n_splits"] == min(3, groups)
    assert (request["n_repeats"], request["stratified"], request["shuffle"], request["seed"]) == (1, True, True, 348)
    assert {row["mode"] for row in result["nsc_path_metadata"]} == {"soft", "hard", "quantile_hard"}
    assert_complete(result, plan)
    for row in result["nsc_path_metadata"]:
        selected = row["scoring"]["selected_indices"]
        for record, (train, test) in zip(row["scoring"]["folds"], plan.index_pairs()):
            centroids = np.stack([X[list(train)][:, selected][y[list(train)] == cls].mean(axis=0) for cls in np.unique(y)])
            distances = ((X[list(test)][:, selected, None] - centroids.T[None, :, :]) ** 2).sum(axis=1)
            predictions = np.unique(y)[distances.argmin(axis=1)]
            assert record["score"] == pytest.approx(balanced_accuracy_score(y[list(test)], predictions))


@pytest.mark.parametrize("label_kind", ["int", "bool", "unicode", "integral_float", "object_int"])
def test_preserved_classification_target_types(label_kind):
    X, y, context = case(n_classes=2 if label_kind == "bool" else 3)
    if label_kind == "bool":
        y = y.astype(bool)
    elif label_kind == "unicode":
        y = np.asarray([f"class-{i}" for i in y])
    elif label_kind == "integral_float":
        y = y.astype(float)
    elif label_kind == "object_int":
        y = y.astype(object)
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls), nsc_min_classes=2)
    assert calls[0][1]["y"].dtype == y.dtype
    assert_complete(result, calls[0][2])
    if label_kind == "object_int":
        ordinary, ordinary_scores = run(X, y.astype(int), context, nsc_min_classes=2)
        assert result["scores"] == ordinary["scores"]
        assert result["nsc_path_metadata"] == ordinary["nsc_path_metadata"]


@pytest.mark.parametrize("bad", ["continuous", "bytes", "large_int", "mixed"])
def test_target_rejection_precedes_applicability_and_statistics(monkeypatch, bad):
    X, y, context = case(2)
    if bad == "continuous":
        y = y.astype(float) + .25
    elif bad == "bytes":
        y = np.asarray([str(value).encode() for value in y])
    elif bad == "large_int":
        y = np.asarray([10**80 + int(value) for value in y], dtype=object)
    else:
        y = np.asarray([True, 1, 1., True, 1, 1.], dtype=object)
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported target reached fitting/provider")
    monkeypatch.setattr(multiclass.np, "mean", forbidden)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context, forbidden)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("stage", ["class_mean", "residual_sum", "standardized_contrast"])
def test_large_finite_intermediates_cannot_become_zero_signal(stage):
    _, y, context = case(2)
    if stage == "class_mean":
        X = np.full((len(y), 1), 1e308)
    elif stage == "residual_sum":
        X = np.asarray([1e200] * 3 + [-1e200] * 3)[:, None]
    else:
        X = np.asarray([1e307, -1e307, 0.] * 2)[:, None]
    assert np.isfinite(X).all()
    def forbidden(**request):
        pytest.fail("overflow reached split resolution")
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context, forbidden)
    assert caught.value.code == "nsc_nonfinite_intermediate"
    assert caught.value.diagnostics["stage"] == stage
    assert caught.value.diagnostics["nsc_scoring"]["attempted_folds"] == 0


def test_zero_signal_needs_no_scoring_plan_even_when_groups_are_infeasible():
    _, y, context = case(2)
    context = replace(context, patient_ids=("one-patient",) * len(y))
    def forbidden(**request):
        pytest.fail("zero signal requested scoring partitions")
    result, _ = run(np.zeros((len(y), 2)), y, context, forbidden)
    evidence = result["nsc_scoring"]
    assert evidence["status"] == "not_needed_zero_signal"
    assert evidence["plan"] is None and evidence["attempted_folds"] == 0
    with pytest.raises(ResamplingContractError):
        run(np.full((len(y), 2), np.inf), y, context, forbidden)


@pytest.mark.parametrize("reason", ["requires_multiclass", "below_min_classes", "insufficient_class_frequency", "not_classification"])
def test_production_applicability_does_not_request_impossible_plan(reason):
    X, y, context = case(n_classes=2 if reason == "requires_multiclass" else 3)
    options = {}
    if reason == "below_min_classes":
        options["nsc_min_classes"] = 4
    elif reason == "insufficient_class_frequency":
        X, y, context = case(1)
    elif reason == "not_classification":
        options["problem_type"] = "regression"
    else:
        options["nsc_min_classes"] = 2
    def forbidden(**request):
        pytest.fail("inapplicable NSC requested scoring partitions")
    _, result = fit(instance(**options), X, y, context, forbidden)
    payload = result.method_results["nearest_shrunken_centroid"]
    assert payload["skipped_by_contract"]
    assert payload["nsc_scoring"]["reason"] == reason
    assert payload["nsc_scoring"]["requested_folds"] == 0


def test_direct_no_features_is_explicitly_inapplicable():
    X, y, context = case()
    result, _ = run(X[:, :0], y, context, lambda **request: pytest.fail("unexpected plan"))
    assert result["nsc_scoring"]["reason"] == "no_features"


@pytest.mark.parametrize("fail_at", [1, 4])
@pytest.mark.parametrize("failure", ["exception", "nonfinite"])
def test_partial_fold_and_later_candidate_failures_preserve_exact_accounting(monkeypatch, fail_at, failure):
    X, y, context = case()
    calls = []
    original = multiclass.safe_balanced_accuracy
    def score(true, pred):
        ordinal = len(calls)
        calls.append(ordinal)
        if ordinal == fail_at:
            if failure == "exception":
                raise RuntimeError("injected-centroid-score")
            return float("nan")
        return original(true, pred)
    monkeypatch.setattr(multiclass, "safe_balanced_accuracy", score)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context)
    evidence = caught.value.diagnostics["nsc_scoring"]
    assert evidence["status"] == "failed"
    assert evidence["attempted_folds"] == fail_at + 1 and evidence["completed_folds"] == fail_at
    assert evidence["attempted_candidates"] == fail_at // 3 + 1
    assert evidence["completed_candidates"] == fail_at // 3
    assert evidence["candidates"][-1]["failed_fold_ordinal"] == fail_at % 3
    assert caught.value.diagnostics["exception_type"] == ("RuntimeError" if failure == "exception" else "FloatingPointError")


@pytest.mark.parametrize("mode", ["soft", "hard", "order", "auto"])
@pytest.mark.parametrize("deep", [False, True])
def test_legacy_pairs_give_exact_existing_numerical_fields(mode, deep):
    X, y, context = case()
    options = kwargs(nsc_thresholding_mode=mode, nsc_deep_shrinkage_search=deep,
                     per_class_quota_enabled=True)
    legacy, legacy_scores = multiclass.nearest_shrunken_centroid_selection(X, y, 2, **options)
    context = replace(context, policy=ResamplingPolicy(kind="supplied"))
    pairs = tuple(StratifiedKFold(3, shuffle=True, random_state=348).split(X, y))
    plan = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=3)
    explicit, explicit_scores = multiclass.nearest_shrunken_centroid_selection(X, y, 2, **options,
        resampling_context=context, scoring_plan_provider=lambda **request: plan)
    assert_complete(explicit, plan)
    assert explicit_scores == legacy_scores
    for key, value in legacy.items():
        if key == "nsc_path_metadata":
            stripped = [{name: item for name, item in row.items() if name != "scoring"}
                        for row in explicit[key]]
            assert stripped == value
        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(explicit[key], value)
        else:
            assert explicit[key] == value


def test_provider_origin_and_threshold_failure_accounting(monkeypatch):
    X, y, context = case()
    def failed_provider(**request):
        raise LookupError("provider-origin")
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context, failed_provider)
    assert caught.value.diagnostics["exception_type"] == "LookupError"
    assert caught.value.diagnostics["message"] == "provider-origin"
    assert caught.value.diagnostics["nsc_scoring"]["attempted_candidates"] == 0
    original = np.quantile
    def nonfinite_threshold(values, q, *args, **kwargs):
        if kwargs.get("axis") == 1:
            return np.full((values.shape[0], 1), np.inf)
        return original(values, q, *args, **kwargs)
    monkeypatch.setattr(multiclass.np, "quantile", nonfinite_threshold)
    with pytest.raises(ResamplingContractError) as caught:
        run(X, y, context, nsc_shrinkage_grid_size=2)
    evidence = caught.value.diagnostics["nsc_scoring"]
    assert evidence["attempted_candidates"] == 5 and evidence["completed_candidates"] == 4
    last = evidence["candidates"][-1]
    assert last["mode"] == "quantile_hard" and last["status"] == "failed"
    assert last["attempted_folds"] == last["completed_folds"] == 0
    assert evidence["attempted_folds"] == evidence["completed_folds"] == 12
    assert caught.value.diagnostics["origin_stage"] == "class_threshold"


@pytest.mark.parametrize("policy", ["stratified_group", "blocked_temporal", "supplied"])
def test_other_declared_policies_use_validated_class_complete_plans(policy):
    X, y, context = case(8)
    if policy == "blocked_temporal":
        context = replace(context, timestamps=tuple(i // 3 for i in range(len(y))),
            policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",), require_full_coverage=False))
    elif policy == "supplied":
        resolved = resolve_cv(context, y, purpose=PURPOSE, n_splits=3, seed=348, stratified=True)
        context = replace(context, policy=ResamplingPolicy(kind=policy, enforced_boundaries=("patient_ids",)),
            supplied_splits=tuple(replace(split.assignment, parent_context_fingerprint=None) for split in resolved.splits))
    else:
        context = replace(context, policy=replace(context.policy, kind=policy))
    calls = []
    result, _ = run(X, y, context, provider_for(context, y, calls))
    assert_complete(result, calls[0][2])
    for split in calls[0][2].resolved_plan.splits:
        assert split.audit.class_support_ok
        if policy == "blocked_temporal":
            assert max(context.timestamps[i] for i in split.train_indices) < min(context.timestamps[i] for i in split.test_indices)


@pytest.mark.parametrize("bad", ["pairs", "fingerprint", "foreign", "count", "class_support", "missing_scope", "few_groups", "few_times", "seed", "missing_context", "missing_provider"])
def test_invalid_structured_scoring_contracts_do_not_become_nan_proxies(bad):
    X, y, context = case()
    provider = provider_for(context, y)
    changes = {}
    if bad in {"pairs", "fingerprint", "foreign", "count", "class_support"}:
        req = dict(y=y, purpose=PURPOSE, n_splits=3, n_repeats=1, stratified=True, shuffle=True, seed=348)
        plan = provider(**req)
        if bad == "pairs":
            value = plan.index_pairs()
        elif bad == "fingerprint":
            value = replace(plan, fingerprint="forged")
        elif bad == "foreign":
            value = plan
            context = replace(context, row_ids=tuple(reversed(context.row_ids)))
        elif bad == "count":
            value = materialize_scoring_plan(context, y=y, purpose=PURPOSE,
                index_pairs=plan.index_pairs()[:2], expected_n_splits=2)
        else:
            context = replace(context, policy=ResamplingPolicy(kind="supplied", require_class_coverage=False))
            pairs = tuple((tuple(np.flatnonzero(y != cls)), tuple(np.flatnonzero(y == cls))) for cls in range(3))
            value = materialize_scoring_plan(context, y=y, purpose=PURPOSE, index_pairs=pairs, expected_n_splits=3)
        provider = lambda **request: value
    elif bad == "missing_scope":
        context = replace(context, policy=ResamplingPolicy(kind="supplied"))
        provider = provider_for(context, y)
    elif bad == "few_groups":
        context = replace(context, patient_ids=("only-one",) * len(y))
        provider = provider_for(context, y)
    elif bad == "few_times":
        context = replace(context, timestamps=(0,) * len(y), policy=ResamplingPolicy(kind="blocked_temporal", require_full_coverage=False))
        provider = provider_for(context, y)
    elif bad == "seed":
        changes["random_state"] = None
    elif bad == "missing_context":
        context = None
    else:
        provider = None
    with pytest.raises(ResamplingContractError) as caught:
        multiclass.nearest_shrunken_centroid_selection(X, y, 2, **kwargs(**changes),
            resampling_context=context, scoring_plan_provider=provider)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


def test_actual_pipeline_seed_and_returned_scoring_provenance(monkeypatch):
    X, y, context = case(12)
    owner = DistributionFeatureSelectionPipeline(config())
    built, requests = [], []
    original_build, original_resolve = owner._build_feature_selector, owner._resolve_inner_split_plan
    def build(**options):
        selector = original_build(**options)
        built.append(selector)
        return selector
    def resolve(ctx, labels, **request):
        if request["purpose"] == PURPOSE:
            requests.append((ctx, np.asarray(labels).copy(), dict(request)))
        return original_resolve(ctx, labels, **request)
    monkeypatch.setattr(owner, "_build_feature_selector", build)
    monkeypatch.setattr(owner, "_resolve_inner_split_plan", resolve)
    owner.run(X, y, dataset_name="nsc-caller-fixture", seed=348, resampling_context=context, capture_diagnostics=True)
    assert len(requests) == 1
    selector = next(item for item in built if getattr(item, "selection_result_", None) is not None)
    ctx, labels, request = requests[0]
    assert request["seed"] == selector._derive_method_seed("nearest_shrunken_centroid")
    assert request["seed"] != selector.random_state
    result = selector.selection_result_.method_results["nearest_shrunken_centroid"]
    evidence = result["nsc_scoring"]
    assert evidence["request"]["seed"] == request["seed"]
    assert evidence["plan"]["context_fingerprint"] == ctx.fingerprint
    assert evidence["completed_candidates"] == len(result["nsc_path_metadata"])
    assert "nearest_shrunken_centroid" not in selector.resampling_diagnostics_["excluded_methods"]


def test_grouped_classifier_fit_with_fold_local_feature_subsampling():
    X, y, context = case(20)
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical", fs_fraction=.6)
    model = DFFSClassifier(config=cfg).fit(X, y, resampling_context=context)
    assert model.predict_proba(X[:2]).shape == (2, 3)


def test_actual_child_raw_reorder_and_nested_counts_preserve_training_scope():
    X, y, context = case(10)
    rows = np.arange(24)[::-1]
    cfg = config(selection_strategy="mnpo_portfolio", fs_oracle_fit_mode="fold_local",
                 fs_diversity_oracle_mode="categorical")
    raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, y, seed=348, context=context,
        feature_names=tuple(f"f{i}" for i in range(4)), dataset_name="nsc-raw").bind(
            rows, parent_split_fingerprint=context.fingerprint)
    child = context.take(rows, parent_split_fingerprint=context.fingerprint)
    calls = []
    factory = FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 2,
        resampling_context=child, resampling_policy="group",
        resampling_plan_provider=provider_for(child, y[rows], calls), input_provider=raw)
    train = np.arange(18)[::-1]
    prepared, _, _, upstream = factory._library(train, np.arange(18, 24))
    assert upstream is not None
    assert calls[0][0] == child.take(train)
    assert_complete(prepared.method_results["nearest_shrunken_centroid"][0], calls[0][2])
    local = np.arange(6)[::-1]
    nested_y = y[rows[train[local]]]
    nested_plan = factory._fold_provider(train)(y=nested_y, purpose=PURPOSE, n_splits=2,
        n_repeats=1, stratified=True, shuffle=True, seed=348, source_row_indices=local)
    assert nested_plan.expected_n_splits == 2
    assert calls[-1][0] == child.take(train[local])
    assert nested_plan.context_fingerprint != calls[0][2].context_fingerprint
    changed_y = y.copy()
    changed_y[24:] = (changed_y[24:] + 1) % 3
    other_raw = RawNumericFitScope(capture_raw_fold_config(cfg), X, changed_y, seed=348,
        context=context, feature_names=tuple(f"f{i}" for i in range(4)), dataset_name="nsc-raw").bind(
            rows, parent_split_fingerprint=context.fingerprint)
    other_calls = []
    other = FoldCandidateFactory(other_raw.new_selector(), X[rows], changed_y[rows], 2,
        resampling_context=child, resampling_policy="group", input_provider=other_raw,
        resampling_plan_provider=provider_for(child, changed_y[rows], other_calls))
    other._library(train, np.arange(18, 24))
    assert other_calls[0][2].fingerprint == calls[0][2].fingerprint
    for wrong_context in (
        replace(child, row_ids=tuple(reversed(child.row_ids))),
        replace(child, patient_ids=tuple(reversed(child.patient_ids))),
        replace(child, policy=replace(child.policy, require_full_coverage=False)),
        replace(child, parent_split_fingerprint=None),
    ):
        with pytest.raises(ResamplingContractError, match="raw input row scope"):
            FoldCandidateFactory(raw.new_selector(), X[rows], y[rows], 2,
                resampling_context=wrong_context, resampling_policy="group", input_provider=raw,
                resampling_plan_provider=provider_for(child, y[rows]))
    with pytest.raises(ResamplingContractError, match="declared source rows"):
        FoldCandidateFactory(raw.new_selector(), X[rows], (y[rows] + 1) % 3, 2,
            resampling_context=child, resampling_policy="group", input_provider=raw,
            resampling_plan_provider=provider_for(child, y[rows]))


def test_mixed_adapters_keep_independent_purposes_counts_and_seeds():
    X, y, context = case()
    calls = []
    selector = instance(enabled_methods=("copula_knockoff", "nearest_shrunken_centroid"))
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    assert [request["purpose"] for _, request, _ in calls] == ["copula_lcd_cv", PURPOSE]
    assert [plan.expected_n_splits for _, _, plan in calls] == [5, 3]
    assert_complete(result.method_results["nearest_shrunken_centroid"], calls[1][2])
    assert result.method_results["copula_knockoff"]["copula_scoring_plan"]["plan_fingerprint"] == calls[0][2].fingerprint


class ObservedNSCSelector(FeatureSelector):
    def _dispatch_method(self, method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes):
        if method_name == "nearest_shrunken_centroid" and os.getpid() != getattr(self, "parent_pid", os.getpid()):
            mutation = getattr(self, "worker_mutation", "")
            if mutation == "context":
                del self._resampling_context
            elif mutation == "provider":
                del self._resampling_plan_provider
            elif mutation == "target":
                y = np.asarray([object()] * len(y), dtype=object)
            elif mutation == "provider_error":
                def broken(**request):
                    raise LookupError("isolated-provider-origin")
                self._resampling_plan_provider = broken
        return super()._dispatch_method(method_name, method_fn, contract, X, y, n_target, class_pareto_min_classes)

    def _nearest_shrunken_centroid_selection(self, X, y, n_target_features):
        original = multiclass.safe_balanced_accuracy
        if (getattr(self, "worker_mutation", "") == "score_failure"
                and os.getpid() != self.parent_pid):
            attempted = []
            def score(true, pred):
                attempted.append(1)
                if len(attempted) == 2:
                    raise RuntimeError("isolated-score-origin")
                return original(true, pred)
            multiclass.safe_balanced_accuracy = score
        try:
            result, scores = super()._nearest_shrunken_centroid_selection(X, y, n_target_features)
        finally:
            multiclass.safe_balanced_accuracy = original
        result["test_worker_pid"] = os.getpid()
        return result, scores


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_actual_isolated_centroid_scoring_returns_complete_evidence(monkeypatch, start_method):
    if start_method not in mp.get_all_start_methods():
        pytest.skip(f"{start_method} unavailable")
    if start_method == "spawn":
        pytest.importorskip("cloudpickle")
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedNSCSelector, method_timeout_seconds=30)
    calls = []
    _, result = fit(selector, X, y, context, provider_for(context, y, calls))
    assert calls == []  # Lazy resolution happened in the worker, not by parent mutation.
    payload = result.method_results["nearest_shrunken_centroid"]
    assert payload["test_worker_pid"] != os.getpid()
    assert payload["execution_provenance"]["backend"] == "process"
    request = dict(payload["nsc_scoring"]["request"], y=y)
    expected = provider_for(context, y)(**request)
    assert_complete(payload, expected)
    assert not any(child.pid == payload["test_worker_pid"] for child in mp.active_children())


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
@pytest.mark.parametrize("mutation", ["context", "provider", "target", "provider_error", "score_failure"])
def test_worker_missing_contract_or_provider_failure_cannot_be_dropped(monkeypatch, start_method, mutation):
    if start_method not in mp.get_all_start_methods():
        pytest.skip(f"{start_method} unavailable")
    if start_method == "spawn":
        pytest.importorskip("cloudpickle")
    monkeypatch.setattr(method_execution, "_select_start_method", lambda: start_method)
    X, y, context = case()
    selector = instance(ObservedNSCSelector, method_timeout_seconds=30)
    selector.parent_pid, selector.worker_mutation = os.getpid(), mutation
    with pytest.raises(ResamplingContractError) as caught:
        fit(selector, X, y, context)
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE
    assert selector._resampling_context is not None and selector._resampling_plan_provider is not None
    if mutation == "provider_error":
        assert caught.value.diagnostics["exception_type"] == "LookupError"
        assert caught.value.diagnostics["message"] == "isolated-provider-origin"
    elif mutation == "score_failure":
        evidence = caught.value.diagnostics["nsc_scoring"]
        assert evidence["attempted_folds"] == 2 and evidence["completed_folds"] == 1
        assert caught.value.diagnostics["exception_type"] == "RuntimeError"


@pytest.mark.parametrize("path", ["racing", "main", "maqc"])
def test_genuine_nsc_child_infeasibility_propagates_without_fallback(monkeypatch, path):
    from tabnetics.feature_selection.mnpo.portfolio import runtime_race_candidates, evaluate_candidate_library
    X, y, context = case()
    # Two patients, each with every class repeated: labels request 3 folds, groups cannot supply them.
    context = replace(context, patient_ids=tuple(f"p{i // 9}" for i in range(len(y))))
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    candidates = {name: dict(selected_indices=np.array([0]), score_vector=np.ones(4))
                  for name in ("nearest_shrunken_centroid", "legacy_consensus")}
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
                maqc_pairing_method_sets=(("nearest_shrunken_centroid",), ("anova_f",)),
                maqc_pairing_method_set_names=("nsc", "must-not-hide-failure")))
            observed = []
            def evaluate(**kwargs):
                observed.append(kwargs["candidate_name"])
                return factory._library(train, validation)
            monkeypatch.setattr(owner, "_evaluate_selector_candidate", evaluate)
            try:
                owner._choose_selector_candidate(X, y, X, X[:3], y, seed=348,
                    fit_resampling_context=context, fs_resampling_context=context)
            finally:
                assert len(observed) == 1
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


@pytest.mark.parametrize("role", ["train", "validation", "nested"])
@pytest.mark.parametrize("bad", [[True, 2], [0., 2.], ["0", "2"], [0, 0], [-1, 2]])
def test_nsc_only_row_maps_remain_strict_before_coercion(role, bad):
    X, y, context = case()
    factory = FoldCandidateFactory(instance(), X, y, 2, resampling_context=context,
        resampling_policy="group", resampling_plan_provider=provider_for(context, y))
    with pytest.raises(ResamplingContractError) as caught:
        if role == "nested":
            factory._fold_provider(np.arange(12))(y=y[:2], purpose=PURPOSE, n_splits=2,
                n_repeats=1, stratified=True, shuffle=True, seed=348, source_row_indices=bad)
        else:
            factory.for_candidate("nearest_shrunken_centroid", bad if role == "train" else np.arange(12),
                                  bad if role == "validation" else np.arange(12, 18))
    assert caught.value.diagnostics["scoring_consumer"] == PURPOSE


def test_selector_refit_clears_required_state_and_preserves_iid_results():
    X, y, context = case()
    selector = instance()
    fit(selector, X, y, context)
    with pytest.raises(ResamplingContractError):
        selector.fit_transform(X, y, 2, resampling_policy="group",
            resampling_plan_provider=provider_for(context, y))
    assert selector.resampling_diagnostics_ == {}
    assert selector._resampling_context is None
    _, legacy = selector.fit_transform(X, y, 2)
    _, explicit_iid = instance().fit_transform(X, y, 2, resampling_context=FitResamplingContext.iid(len(y)))
    assert not selector._nsc_scoring_required
    first = legacy.method_results["nearest_shrunken_centroid"]
    second = explicit_iid.method_results["nearest_shrunken_centroid"]
    assert "nsc_scoring" not in first and "nsc_scoring" not in second
    assert first["nsc_path_metadata"] == second["nsc_path_metadata"]
    np.testing.assert_array_equal(first["selected_indices"], second["selected_indices"])
    assert first["scores"] == second["scores"]
