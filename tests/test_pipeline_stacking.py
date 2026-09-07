"""Whole-pipeline OOF/serving tests, not only the numerical weight optimizer."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from tabnetics.pipeline.estimator import DFFSClassifier
from tabnetics.pipeline.pipeline import DFFSConfig
from tabnetics.pipeline.resampling import (
    FitResamplingContext,
    ResamplingPolicy,
    SplitAssignment,
    resolve_cv,
)
from tabnetics.pipeline.stacking import (
    DFFSStackingClassifier,
    StackingConfig,
    _coverage,
    _observe_method_execution,
    _prepare_inputs,
    _probability_diversity,
)


def _config(width=3, grouped=False):
    return DFFSConfig(
        random_seed=17,
        fs_fraction=1.0,
        n_final_features=width,
        enabled_methods=("anova_f",),
        selection_strategy="legacy_voting",
        use_rank_prefilter=False,
        apply_cdf_transform=False,
        folding_method="none",
        stage2_ratio_augmentation_enabled=False,
        model_candidates=("lr",),
        include_elastic_net_model=False,
        include_rf_model=False,
        include_knn_model=False,
        include_svm_linear_model=False,
        include_dlda_model=False,
        include_nb_model=False,
        fs_correlation_mode="grouped" if grouped else "legacy",
    )


def _data(n=60):
    rng = np.random.default_rng(17)
    y = np.tile([0, 1], n // 2)
    X = rng.normal(size=(n, 8))
    X[:, 0] += 2 * y
    X[:, 1] -= y
    return pd.DataFrame(X, columns=[f"f{i}" for i in range(8)]), y


def _stack(**kwargs):
    return DFFSStackingClassifier(
        (
            ("baseline", DFFSClassifier(config=_config(2))),
            ("wider", DFFSClassifier(config=_config(4))),
        ),
        config=StackingConfig(n_splits=2, **kwargs),
        random_state=17,
    )


def test_real_fresh_complete_fits_and_native_serving(monkeypatch):
    X, y = _data()
    observed = []
    original = DFFSClassifier.fit

    def record(self, X, y, *args, **kwargs):
        result = original(self, X, y, *args, **kwargs)
        context = kwargs["resampling_context"]
        observed.append((self, tuple(X.index), context, np.asarray(y).copy()))
        return result

    monkeypatch.setattr(DFFSClassifier, "fit", record)
    stack = _stack().fit(X, y)
    assert len(observed) == 6
    assert len({id(item[0]) for item in observed}) == 6
    assert [len(item[1]) for item in observed] == [30, 30, 60, 30, 30, 60]
    assert all(
        item[2].parent_split_fingerprint for item in observed if len(item[1]) == 30
    )
    assert all(
        not hasattr(prototype, "components_") for _, prototype in stack.estimators
    )
    ids, probabilities = stack._aligned_member_probabilities(X)
    assert ids == ("baseline", "wider")
    np.testing.assert_allclose(
        stack.predict_proba(X), np.einsum("nmc,m->nc", probabilities, stack.weights_)
    )
    np.testing.assert_array_equal(
        stack.predict(X), stack.classes_[stack.predict_proba(X).argmax(axis=1)]
    )
    evidence = stack.evidence_
    assert evidence["complete_fits"] == 6
    assert len(evidence["fits"]) == 6
    assert (
        len(
            {fit["method_execution"]["fit_identity_sha256"] for fit in evidence["fits"]}
        )
        == 6
    )
    for fit in evidence["fits"]:
        ledger = fit["method_execution"]
        assert ledger["selector_result_observed"]
        assert ledger["requested_methods"] == ["anova_f"]
        assert ledger["observed_result_count"] == 1
        outcome = ledger["outcomes"][0]
        assert outcome["execution_admitted"] and outcome["result_observed"]
        assert outcome["selected_count"] > 0
        assert not outcome["scientific_utility_evaluated"]
    assert evidence["oof_completed"] and evidence["oof_eligible_rows"] == 60
    assert evidence["oof_weight_fit_scores_are_training_diagnostics"]
    assert evidence["promotion_eligible"] is False
    assert all(
        member["probability_descriptor"]["fitted_probability_kind"] == "native"
        for member in evidence["member_lineage"].values()
    )
    evidence["weights"][0] = -7
    assert stack.evidence_["weights"][0] >= 0
    assert not any(key in stack.__dict__ for key in ("oof_predictions_", "y_", "X_"))
    with pytest.raises(ValueError):
        stack.predict_proba(X.rename(columns={"f0": "other"}))


def test_real_member_and_caller_row_order_invariance():
    X, y = _data()
    context = FitResamplingContext.iid(
        len(y), row_ids=tuple(f"subject-{i:03}" for i in range(len(y)))
    )
    stack = _stack().fit(X, y, resampling_context=context)
    order = np.random.default_rng(82).permutation(len(y))
    other = _stack()
    other.estimators = other.estimators[::-1]
    other.fit(X.iloc[order], y[order], resampling_context=context.take(order))
    np.testing.assert_array_equal(stack.weights_, other.weights_)
    np.testing.assert_allclose(
        stack.predict_proba(X), other.predict_proba(X), atol=1e-12
    )
    assert stack.evidence_["oof_plan"] == other.evidence_["oof_plan"]


def test_real_small_n_fixed_baseline_no_invented_oof():
    X, y = _data(20)
    stack = _stack().fit(X, y)
    assert tuple(name for name, _ in stack.estimators_) == ("baseline",)
    assert stack.weights_ == (1.0,)
    assert stack.evidence_["fallback_reason"] == "small_oof_row_count"
    assert stack.evidence_["solver"] is None
    assert stack.evidence_["oof_completed"] is False
    assert stack.evidence_["complete_fits"] == 1


def test_real_failed_refit_invalidates_all_fitted_state():
    X, y = _data()
    stack = _stack(min_oof_rows=100).fit(X, y)
    with pytest.raises(ValueError, match="two_classes"):
        stack.fit(X, np.zeros(len(y)))
    assert not hasattr(stack, "estimators_")
    with pytest.raises(Exception, match="not fitted"):
        stack.predict_proba(X)


@pytest.mark.parametrize(
    "mutation",
    ["weights", "classes", "members", "descriptor", "alignment", "width", "maps"],
)
def test_real_mutable_serving_state_is_revalidated(mutation):
    X, y = _data()
    stack = _stack(min_oof_rows=100).fit(X, y)
    if mutation == "weights":
        stack.weights_ = (-1.0,)
    elif mutation == "classes":
        stack.classes_ = stack.classes_[::-1].copy()
    elif mutation == "members":
        stack.estimators_ = (("fake", stack.estimators_[0][1]),)
    elif mutation == "alignment":
        stack.estimators_[0][1].feature_alignment_ = "reorder"
    elif mutation == "width":
        stack.n_features_in_ += 1
    elif mutation == "maps":
        model = stack.estimators_[0][1].components_.runtime_model
        model.prefilter_indices = model.prefilter_indices[::-1].copy()
    else:
        stack.estimators_[0][1].components_.runtime_model.metadata[
            "classification_final_fitted_descriptor"
        ]["fitted_probability_kind"] = "score_derived"
    with pytest.raises(ValueError, match="stacking_"):
        stack.predict_proba(X)


def test_duplicate_prototypes_not_duplicate_predictions_rejected_before_fit(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("must reject before fitting")

    monkeypatch.setattr(DFFSClassifier, "fit", forbidden)
    X, y = _data()
    model = DFFSClassifier(config=_config())
    for members in (
        (("baseline", model), ("baseline", clone(model))),
        (("baseline", model), ("alias", clone(model))),
    ):
        with pytest.raises(ValueError, match="duplicate"):
            DFFSStackingClassifier(members).fit(X, y)
    with pytest.raises(ValueError, match="budget"):
        _stack(max_complete_fits=1).fit(X, y)


def test_context_weight_and_batch_identity_reconciliation():
    X, y = _data()
    weights = np.arange(60, dtype=float)
    context = FitResamplingContext.iid(
        60, row_ids=tuple(reversed(range(60))), sample_weights=weights
    )
    data = _prepare_inputs(X, y, weights, context, None)
    expected = sorted(
        range(60),
        key=lambda i: __import__(
            "tabnetics.pipeline.resampling", fromlist=["typed_scalar_key"]
        ).typed_scalar_key(context.row_ids[i]),
    )
    np.testing.assert_array_equal(data.sample_weight, weights[expected])
    np.testing.assert_array_equal(data.y, y[expected])
    with pytest.raises(ValueError, match="context_mismatch"):
        _prepare_inputs(X, y, np.ones(60), context, None)
    with pytest.raises(ValueError, match="vector"):
        _prepare_inputs(X, y, weights.reshape(-1, 1), context, None)


def test_temporal_prefix_and_explicit_gap_admission():
    _, y = _data()
    context = FitResamplingContext(
        n_rows=60,
        timestamps=tuple(range(60)),
        policy=ResamplingPolicy(kind="blocked_temporal", temporal_gap=2),
    )
    plan = resolve_cv(context, y, n_splits=2, seed=17, purpose="stacking_oof")
    mask = _coverage(plan, context, "forward_prefix")
    np.testing.assert_array_equal(mask, np.arange(60) >= 20)
    with pytest.raises(ValueError, match="incomplete"):
        _coverage(plan, context, "reject")
    bad_assignment = replace(plan.splits[0].assignment, train_indices=tuple(range(20)))
    bad_split = replace(plan.splits[0], assignment=bad_assignment)
    with pytest.raises(ValueError, match="gap_violation"):
        _coverage(
            replace(plan, splits=(bad_split, plan.splits[1])), context, "forward_prefix"
        )


def test_missing_duplicate_oof_cells_are_not_repaired():
    _, y = _data()
    context = FitResamplingContext.iid(60)
    plan = resolve_cv(context, y, n_splits=2, seed=17, purpose="stacking_oof")
    with pytest.raises(ValueError, match="duplicate_split"):
        _coverage(
            replace(plan, splits=(plan.splits[0], plan.splits[0])), context, "reject"
        )
    with pytest.raises(ValueError, match="incomplete"):
        _coverage(replace(plan, splits=(plan.splits[0],)), context, "reject")


def test_missing_supplied_scope_fails_even_when_small_n():
    X, y = _data(20)
    context = FitResamplingContext(n_rows=20, policy=ResamplingPolicy(kind="supplied"))
    with pytest.raises(ValueError, match="supplied inner splits"):
        _stack().fit(X, y, resampling_context=context)


def test_real_grouped_feature_pipeline_complete_oof():
    X, y = _data()
    stack = DFFSStackingClassifier(
        (
            (
                "baseline",
                DFFSClassifier(
                    config=_config(2, grouped=True), feature_alignment="reorder"
                ),
            ),
            (
                "wider",
                DFFSClassifier(
                    config=_config(4, grouped=True), feature_alignment="reorder"
                ),
            ),
        ),
        config=StackingConfig(n_splits=2),
        random_state=17,
    ).fit(X, y)
    np.testing.assert_allclose(
        stack.predict_proba(X), stack.predict_proba(X.iloc[:, ::-1])
    )
    assert all(
        model.components_.grouped_identity is not None for _, model in stack.estimators_
    )


def test_optimizer_failure_uses_fixed_baseline_but_retains_uniform_controls(
    monkeypatch,
):
    import tabnetics.pipeline.stacking as module
    from tabnetics.pipeline.stacking_weights import SimplexWeightFit

    def fail(*args, **kwargs):
        return SimplexWeightFit(
            (), tuple(kwargs["prior"]), False, "failed", "injected", 0, None, None, None
        )

    monkeypatch.setattr(module, "solve_simplex_weights", fail)
    X, y = _data()
    stack = _stack().fit(X, y)
    assert stack.weights_ == (1.0, 0.0)
    assert stack.evidence_["fallback_reason"] == "optimizer:injected"
    assert len(stack.estimators_) == 2
    np.testing.assert_allclose(
        stack.predict_proba(X), stack.estimators_[0][1].predict_proba(X)
    )


def test_every_oof_prediction_comes_from_disjoint_raw_rows(monkeypatch):
    X, y = _data()
    original_fit = DFFSClassifier.fit
    original_predict = DFFSClassifier.predict_proba
    seen = {}
    observed_tests = []

    def fit(self, X, y, *args, **kwargs):
        result = original_fit(self, X, y, *args, **kwargs)
        seen[id(self)] = (
            set(X.index),
            kwargs["resampling_context"].parent_split_fingerprint,
        )
        return result

    def predict(self, X, **kwargs):
        rows, parent = seen[id(self)]
        if parent is not None:
            assert not rows.intersection(X.index)
            observed_tests.append(tuple(X.index))
        return original_predict(self, X, **kwargs)

    monkeypatch.setattr(DFFSClassifier, "fit", fit)
    monkeypatch.setattr(DFFSClassifier, "predict_proba", predict)
    _stack().fit(X, y)
    assert len(observed_tests) == 4
    for start in (0, 2):
        assert sorted(observed_tests[start] + observed_tests[start + 1]) == list(
            range(60)
        )


def test_oof_heldout_labels_do_not_change_ancestor_model(monkeypatch):
    X, y = _data()
    train_a, train_b = tuple(range(30)), tuple(range(30, 60))
    context = FitResamplingContext.iid(60).with_supplied_splits(
        (
            SplitAssignment(
                scope="stacking_oof",
                split_id="a",
                train_indices=train_a,
                test_indices=train_b,
            ),
            SplitAssignment(
                scope="stacking_oof",
                split_id="b",
                train_indices=train_b,
                test_indices=train_a,
            ),
        ),
        policy=ResamplingPolicy(kind="iid"),
    )
    fits = []
    original = DFFSClassifier.fit

    def fit(self, X, y, *args, **kwargs):
        result = original(self, X, y, *args, **kwargs)
        if set(X.index) == set(train_a):
            fits.append(
                (
                    self.random_state,
                    self.components_.transform(X).copy(),
                    self.predict_proba(X),
                )
            )
        return result

    monkeypatch.setattr(DFFSClassifier, "fit", fit)
    _stack().fit(X, y, resampling_context=context)
    changed = y.copy()
    changed[30:] = 1 - changed[30:]
    _stack().fit(X, changed, resampling_context=context)
    assert len(fits) == 4
    for before, after in zip(fits[:2], fits[2:]):
        assert before[0] == after[0]
        np.testing.assert_array_equal(before[1], after[1])
        np.testing.assert_array_equal(before[2], after[2])


def test_real_weighted_grouped_context_and_zero_weights(monkeypatch):
    X, y = _data(80)
    weights = np.linspace(0, 2, len(y))
    context = FitResamplingContext(
        n_rows=len(y),
        row_ids=tuple(f"row-{i:03}" for i in range(len(y))),
        groups=tuple(np.repeat(np.arange(20), 4)),
        sample_weights=tuple(weights),
        policy=ResamplingPolicy(
            kind="stratified_group", enforced_boundaries=("groups",)
        ),
    )
    original = DFFSClassifier.fit
    fits = []

    def fit(self, X, y, *args, **kwargs):
        child = kwargs["resampling_context"]
        np.testing.assert_array_equal(kwargs["sample_weight"], weights[X.index])
        assert tuple(kwargs["sample_weight"]) == child.sample_weights
        fits.append((set(X.index), set(child.groups)))
        return original(self, X, y, *args, **kwargs)

    monkeypatch.setattr(DFFSClassifier, "fit", fit)
    stack = _stack().fit(X, y, sample_weight=weights, resampling_context=context)
    assert len(fits) == 6
    assert not fits[0][1].intersection(fits[1][1])
    assert stack.evidence_["context"]["sample_weights_consumed"]
    assert stack.evidence_["solver"]["success"]


def test_real_temporal_full_pipeline_prefix_oof():
    X, y = _data(90)
    context = FitResamplingContext(
        n_rows=len(y),
        timestamps=tuple(range(len(y))),
        policy=ResamplingPolicy(kind="blocked_temporal", temporal_gap=2),
    )
    stack = _stack(temporal_coverage="forward_prefix").fit(
        X, y, resampling_context=context
    )
    assert stack.evidence_["oof_eligible_rows"] == 60
    assert stack.evidence_["oof_excluded_rows"] == 30
    assert stack.evidence_["complete_fits"] == 6
    assert stack.evidence_["oof_completed"]


def test_score_derived_candidate_excluded_whole_universe(monkeypatch):
    X, y = _data()
    original = DFFSClassifier.fit

    def fit(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if self.config.n_final_features == 4:
            self.components_.runtime_model.metadata[
                "classification_final_fitted_descriptor"
            ]["fitted_probability_kind"] = "score_derived"
        return result

    monkeypatch.setattr(DFFSClassifier, "fit", fit)
    stack = _stack().fit(X, y)
    assert stack.weights_ == (1.0,)
    assert stack.evidence_["exclusions"] == [
        {
            "member_id": "wider",
            "reason": "stacking_genuine_observed_probability_required",
            "scope": "entire_local_universe",
        }
    ]
    assert stack.evidence_["complete_fits"] == 4


def test_unexpected_base_failure_is_not_exclusion_or_fallback(monkeypatch):
    X, y = _data()
    original = DFFSClassifier.fit

    def fit(self, *args, **kwargs):
        if self.config.n_final_features == 4:
            raise RuntimeError("injected fit error")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DFFSClassifier, "fit", fit)
    stack = _stack()
    with pytest.raises(RuntimeError, match="injected"):
        stack.fit(X, y)
    assert not hasattr(stack, "estimators_")
    assert stack.failure_evidence_["complete_fits_started"] == 4
    assert stack.failure_evidence_["error_type"] == "RuntimeError"
    fits = stack.failure_evidence_["fits"]
    assert len(fits) == 4
    assert fits[-1]["fit_status"] == "failed_or_unfinished"
    assert fits[-1]["method_execution"]["observed_result_count"] == 0
    assert (
        fits[-1]["method_execution"]["outcomes"][0]["scientific_interpretation"]
        == "unobserved"
    )


def test_real_label_bijection_keeps_aligned_probabilities():
    X, y = _data()
    ordinary = _stack().fit(X, y)
    renamed = _stack().fit(X, np.asarray(["z" if label == 0 else "a" for label in y]))
    np.testing.assert_allclose(ordinary.weights_, renamed.weights_, atol=2e-7)
    np.testing.assert_allclose(
        ordinary.predict_proba(X), renamed.predict_proba(X)[:, ::-1], atol=2e-7
    )


def test_raw_negative_extended_precision_weight_is_not_rounded_to_zero():
    if np.finfo(np.longdouble).tiny >= np.finfo(np.float64).tiny:
        pytest.skip("longdouble does not extend float64 exponent range")
    X, y = _data()
    weights = np.ones(60, dtype=np.longdouble)
    weights[0] = -np.finfo(np.longdouble).tiny
    with pytest.raises(ValueError, match="raw_sample_weight"):
        _stack().fit(X, y, sample_weight=weights)


def test_explicit_grouped_array_ids_preserved_for_internal_oof_predictions():
    X, y = _data()
    stack = DFFSStackingClassifier(
        (
            ("baseline", DFFSClassifier(config=_config(2, grouped=True))),
            ("wider", DFFSClassifier(config=_config(4, grouped=True))),
        ),
        config=StackingConfig(n_splits=2),
        random_state=17,
    ).fit(X.to_numpy(), y, feature_ids=tuple(X.columns))
    assert stack.evidence_["oof_completed"]
    assert stack.predict_proba(X).shape == (60, 2)
    with pytest.raises(ValueError, match="named"):
        stack.predict_proba(X.to_numpy())


def test_distinct_splits_with_duplicate_ids_are_rejected():
    _, y = _data()
    context = FitResamplingContext.iid(60)
    plan = resolve_cv(context, y, n_splits=2, seed=17, purpose="stacking_oof")
    duplicate = replace(
        plan.splits[1],
        assignment=replace(
            plan.splits[1].assignment, split_id=plan.splits[0].assignment.split_id
        ),
    )
    with pytest.raises(ValueError, match="duplicate_split"):
        _coverage(replace(plan, splits=(plan.splits[0], duplicate)), context, "reject")


def test_configuration_scalars_canonicalized_before_hashing():
    from tabnetics.pipeline.stacking import _digest

    config = StackingConfig(regularization=np.longdouble("0.1"), n_splits=np.int64(2))
    assert type(config.regularization) is float
    assert type(config.n_splits) is int
    assert _digest(config) == _digest(StackingConfig(regularization=0.1, n_splits=2))


def test_probability_diversity_weighted_tv_and_no_identity_collapse():
    cube = np.asarray([[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.5], [0.5, 0.5]]])
    result = _probability_diversity(("a", "b"), cube, np.asarray([1.0, 3.0]))
    assert result["pair_count"] == 1
    assert result["mean_pair_total_variation"] == 0.25
    assert result["exact_equal_pair_count"] == 0
    one = _probability_diversity(("a",), cube[:, :1], np.ones(2))
    assert one["pair_count"] == 0
    assert one["mean_pair_total_variation"] is None
    duplicate = _probability_diversity(
        ("a", "b"), np.repeat(cube[:, :1], 2, axis=1), np.ones(2)
    )
    assert duplicate["pair_count"] == duplicate["exact_equal_pair_count"] == 1
    assert duplicate["mean_pair_total_variation"] == 0
    assert (
        _probability_diversity(("a", "b"), cube[:, :, ::-1], np.asarray([1.0, 3.0]))
        == result
    )


def test_real_distinct_members_with_equal_predictions_are_retained(monkeypatch):
    X, y = _data()

    def uniform(self, X, **kwargs):
        return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_))

    monkeypatch.setattr(DFFSClassifier, "predict_proba", uniform)
    stack = _stack().fit(X, y)
    assert len(stack.estimators_) == 2
    assert (
        stack.evidence_["oof_training_probability_diversity"]["exact_equal_pair_count"]
        == 1
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.float64])
def test_probability_diversity_arithmetic_does_not_wrap_unsigned(dtype):
    cube = np.asarray([[[1, 0], [0, 1]]], dtype=dtype)
    result = _probability_diversity(("a", "b"), cube, np.ones(1))
    assert result["mean_pair_total_variation"] == 1.0
    assert result["exact_equal_pair_count"] == 0


def _observer_fixture(payloads, *, requested=None):
    from tabnetics.feature_selection.base import FeatureSelector
    from tabnetics.feature_selection.result import FeatureSelectionResult
    from tabnetics.pipeline.pipeline import _FixedIndexFeatureSelector

    requested = tuple(payloads) if requested is None else tuple(requested)
    config = _config()
    config.enabled_methods = requested
    selector = FeatureSelector(enabled_methods=requested)
    selector.selection_result_ = FeatureSelectionResult(
        selected_feature_indices=np.array([0]),
        selected_feature_votes={0: 1.0},
        all_features_info={},
        method_results=payloads,
        eliminated_features={},
    )
    model = SimpleNamespace(
        components_=SimpleNamespace(
            runtime_model=SimpleNamespace(
                selector=_FixedIndexFeatureSelector([0], base_selector=selector)
            )
        )
    )
    return model, config, selector


def test_observer_all44_real_guards_and_fixed_selector_wrapper():
    from tabnetics.feature_selection.registry import METHOD_REGISTRY

    payloads = {
        name: {
            "selected_indices": np.array([0]),
            "complete": True,
            "execution_status": "completed",
        }
        for name in METHOD_REGISTRY
    }
    model, config, selector = _observer_fixture(payloads)
    X, y = _data()
    # Exercise actual guard-return contracts; no sidecar or neural inference.
    for name in (
        "diakrino_prior",
        "diakrino_screening_prior",
        "diakrino_conformal_selection",
    ):
        method = getattr(selector, METHOD_REGISTRY[name].fn_name)
        raw = method(X.to_numpy(), y, 2)
        assert raw[0] == {}
        payloads[name] = selector._attach_method_execution_provenance(
            raw,
            method_name=name,
            method_seed=17,
            status="completed",
            runtime_seconds=0.01,
            backend="process",
            peak_rss_bytes=0,
            worker_exit_code=0,
        )[0]
    ledger = _observe_method_execution(model, config)
    assert len(ledger["requested_methods"]) == 44
    assert len(ledger["outcomes"]) == 44
    assert ledger["observed_terminal_count"] == 44
    assert ledger["selector_wrappers_followed"] == 1
    outcomes = {item["method_id"]: item for item in ledger["outcomes"]}
    assert (
        outcomes["pathway_group_sparse_lasso"]["method_role"]
        == "cpu_training_only_inferred_grouping"
    )
    for name in ("diakrino_prior", "diakrino_screening_prior"):
        assert outcomes[name]["scientific_interpretation"] == "missing_prerequisite"
        assert outcomes[name]["execution_status"] == "completed"
        assert outcomes[name]["selected_count"] == 0
        assert (
            outcomes[name]["reason_provenance"]
            == "derived_frozen_config_observed_empty_known_guard"
        )
    conformal = outcomes["diakrino_conformal_selection"]
    assert conformal["scientific_interpretation"] == "disabled"
    assert conformal["qualification_checks"] == "not_reached_by_known_guard"
    assert conformal["runtime_seconds"] == 0.01
    assert not any(item["scientific_utility_evaluated"] for item in outcomes.values())
    assert not ledger["internal_selector_subfits_accounted"]


@pytest.mark.parametrize(
    "payload,meaning",
    [
        ({}, "empty_or_abstention"),
        ({"execution_status": "completed"}, "empty_or_abstention"),
        ({"selected_indices": [], "skipped_by_contract": True}, "contract_skip"),
        ({"selected_indices": [0], "complete": False}, "incomplete"),
        (
            {
                "selected_indices": [0],
                "complete": False,
                "budget_exhausted": True,
                "fallback_applied": True,
                "budget_fallback_mode_requested": "relevance_only",
            },
            "budget_fallback",
        ),
        ({"selected_indices": [0], "complete": True}, "candidate_available"),
        ({"selected_indices": [0]}, "candidate_completeness_unreported"),
        ({"selected_indices": [0], "complete": "True"}, "malformed_candidate_state"),
        ({"execution_status": "timed_out", "complete": False}, "timeout"),
        ({"execution_status": "rss_limit_exceeded", "complete": False}, "failure"),
        ({"execution_status": "crashed", "complete": False}, "failure"),
        ({"execution_status": "launch_failed", "complete": False}, "failure"),
        ({"execution_status": "failed", "complete": False}, "failure"),
        ({"execution_status": "secret row values"}, "malformed_or_unrecognized_status"),
    ],
)
def test_observer_normalizes_without_promoting_completion(payload, meaning):
    model, config, _ = _observer_fixture({"anova_f": payload})
    outcome = _observe_method_execution(model, config)["outcomes"][0]
    assert outcome["scientific_interpretation"] == meaning
    assert not outcome["scientific_utility_evaluated"]
    assert outcome["runtime_seconds"] is None


def test_observer_payload_allowlist_and_unknown_accounting():
    payload = {
        "selected_indices": np.array([1, 3]),
        "scores": {1: 123456.789},
        "execution_status": "failed",
        "stop_reason": "secret row values",
        "execution_provenance": {
            "runtime_seconds": 0.4,
            "exception_message": "secret row values",
            "raw_y": [0, 1],
        },
        "complete": False,
    }
    model, config, _ = _observer_fixture(
        {"anova_f": payload}, requested=("anova_f", "random")
    )
    ledger = _observe_method_execution(model, config)
    encoded = json.dumps(ledger)
    assert "secret row values" not in encoded
    assert "123456.789" not in encoded
    assert "selected_indices" not in encoded and "raw_y" not in encoded
    assert ledger["observed_result_count"] == 1
    assert ledger["unobserved_result_count"] == 1
    unknown = next(item for item in ledger["outcomes"] if item["method_id"] == "random")
    assert unknown["scientific_interpretation"] == "unobserved"
    assert unknown["candidate_complete"] is None
    assert unknown["runtime_seconds"] is None
    assert ledger["outcomes"][0]["runtime_seconds"] == 0.4


@pytest.mark.parametrize(
    "enabled,sidecar,meaning",
    [
        (True, "", "missing_prerequisite"),
        (True, "unreadable.parquet", "empty_or_abstention"),
        (False, "unreadable.parquet", "disabled"),
    ],
)
def test_observer_does_not_invent_later_diakrino_qualification(
    enabled, sidecar, meaning
):
    model, config, selector = _observer_fixture({"diakrino_conformal_selection": {}})
    config.diakrino_conformal_selection_enabled = enabled
    config.diakrino_sidecar_path = sidecar
    selector.diakrino_conformal_selection_enabled = enabled
    selector.diakrino_prior_sidecar_path = sidecar
    outcome = _observe_method_execution(model, config)["outcomes"][0]
    assert outcome["scientific_interpretation"] == meaning
    assert outcome["qualification_checks"] != "passed"
    if sidecar and enabled:
        assert outcome["qualification_checks"] == "unobserved"


def test_accessible_failed_fit_retains_real_selector_outcome(monkeypatch):
    X, y = _data()
    original = DFFSClassifier.fit

    def fail_after_fit(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise RuntimeError("private row payload must not be logged")

    monkeypatch.setattr(DFFSClassifier, "fit", fail_after_fit)
    stack = _stack()
    with pytest.raises(RuntimeError):
        stack.fit(X, y)
    evidence = stack.failure_evidence_
    assert evidence["complete_fits_started"] == 1
    assert len(evidence["fits"]) == 1
    assert evidence["fits"][0]["method_execution"]["observed_result_count"] == 1
    assert "private row payload" not in json.dumps(evidence)
    assert not hasattr(stack, "estimators_")


def test_observer_records_structured_contract_exclusion_without_execution():
    model, config, selector = _observer_fixture({}, requested=("anova_f", "random"))
    selector._fit_enabled_methods = {"anova_f"}
    selector.resampling_diagnostics_ = {
        "excluded_methods": ["random"],
        "exclusion_reason": "non_iid_internal_resampling_unsupported",
    }
    outcomes = _observe_method_execution(model, config)["outcomes"]
    excluded = next(item for item in outcomes if item["method_id"] == "random")
    assert not excluded["execution_admitted"]
    assert excluded["scientific_interpretation"] == "contract_skip"
    assert excluded["reason_provenance"] == "selector_resampling_diagnostics_allowlist"
    assert not excluded["result_observed"]
    assert excluded["execution_status"] is None


def test_observer_failure_does_not_change_successful_learning(monkeypatch):
    X, y = _data()

    def unavailable(*args):
        raise RuntimeError("private observer payload")

    monkeypatch.setattr(
        "tabnetics.pipeline.stacking._observe_method_execution", unavailable
    )
    stack = _stack().fit(X, y)
    assert stack.evidence_["complete_fits"] == 6
    assert all(
        fit["method_execution"]["observer_failed"] for fit in stack.evidence_["fits"]
    )
    assert "private observer payload" not in json.dumps(stack.evidence_)
    assert np.isfinite(stack.predict_proba(X)).all()


def test_actual_complete_fit_observes_empty_diakrino_methods():
    X, y = _data()
    config = _config()
    config.enabled_methods = (
        "anova_f",
        "diakrino_prior",
        "diakrino_screening_prior",
        "diakrino_conformal_selection",
    )
    stack = DFFSStackingClassifier(
        (("baseline", DFFSClassifier(config=config)),),
        config=StackingConfig(n_splits=2),
        random_state=17,
    ).fit(X, y)
    assert stack.evidence_["complete_fits"] == 3
    for fit in stack.evidence_["fits"]:
        outcomes = {
            item["method_id"]: item for item in fit["method_execution"]["outcomes"]
        }
        assert set(outcomes) == set(config.enabled_methods)
        assert (
            outcomes["diakrino_prior"]["scientific_interpretation"]
            == "missing_prerequisite"
        )
        assert (
            outcomes["diakrino_screening_prior"]["scientific_interpretation"]
            == "missing_prerequisite"
        )
        assert (
            outcomes["diakrino_conformal_selection"]["scientific_interpretation"]
            == "disabled"
        )


@pytest.mark.parametrize("changed_field", ["X", "y", "batch_labels"])
def test_input_content_identity_is_exact_sha1_and_tracks_content_mutation(
    changed_field,
):
    from joblib import hash as content_hash

    X, y = _data()
    batches = np.asarray(["batch-a"] * len(y), dtype=object)
    original = _stack(min_oof_rows=100).fit(X, y, batch_labels=batches)
    first = original.evidence_["input_content_identity"]
    assert first["algorithm"] == "joblib-sha1"
    for name, value in (("X", X), ("y", y), ("batch_labels", batches)):
        assert first[name] == content_hash(value, hash_name="sha1")
        assert len(first[name]) == 40
        assert set(first[name]) <= set("0123456789abcdef")
    assert len(first["feature_ids_sha256"]) == 64
    changed_X, changed_y, changed_batches = X.copy(), y.copy(), batches.copy()
    if changed_field == "X":
        changed_X.iloc[0, 0] += 0.25
    elif changed_field == "y":
        changed_y[0] = 1 - changed_y[0]
    else:
        changed_batches[0] = "batch-b"
    changed = _stack(min_oof_rows=100).fit(
        changed_X, changed_y, batch_labels=changed_batches
    )
    second = changed.evidence_["input_content_identity"]
    assert first[changed_field] != second[changed_field]
    for name in {"X", "y", "batch_labels"} - {changed_field}:
        assert first[name] == second[name]
    assert first["feature_ids_sha256"] == second["feature_ids_sha256"]
    assert (
        original.evidence_["complete_fits"] == changed.evidence_["complete_fits"] == 1
    )


def test_input_content_identity_hashes_absent_batch_labels_as_sha1():
    from joblib import hash as content_hash

    X, y = _data()
    stack = _stack(min_oof_rows=100).fit(X, y)
    assert stack.evidence_["input_content_identity"]["batch_labels"] == content_hash(
        None, hash_name="sha1"
    )
