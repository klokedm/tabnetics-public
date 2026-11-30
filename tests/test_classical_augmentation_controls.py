from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from tabnetics.feature_selection import augmentation_slot as slot
from tabnetics.feature_selection.classical_controls import (
    ClassicalControlConfig, build_rank_evidence, classical_rank, evaluate_fold,
    training_fold_selections,
)


def test_frozen_classical_proposal_and_decision_golden():
    views = np.asarray([[.95, .85, .75, .35, .25, .15], [.94, .84, .74, .36, .24, .14], [.93, .83, .73, .37, .23, .13]])
    proposals, diagnostics = slot.native_null_proposals(
        real_rank=views.mean(axis=0), shadow_rank=[.1, .1, .7, .1, .1, .1],
        label_null_rank=[.1, .1, .1, .3, .1, .1], rank_std=views.std(axis=0),
        ranks_by_view=views, protected_core=[0], config=slot.AugmentationSlotConfig(
            shadow_margin_min=.1, label_null_margin_min=.1, rank_std_max=.2,
            proposal_pool_multiplier=2),
    )
    assert proposals == (1,)
    assert diagnostics["proposal_pool_size"] == 2
    decision = slot.finalize_closeout_decision("protected_native_null_jmi", protected_core=[0], additions=proposals, n_features=6, reason="golden")
    assert decision.final == (0, 1)
    assert decision.addition_budget == 1
    assert decision.fallback_exact is False


def test_explicit_budget_25_not_legacy_capped_and_zero_exact():
    ranks = np.linspace(1, 0, 128)
    evidence = dict(real_rank=ranks, shadow_rank=np.zeros(128), label_null_rank=np.zeros(128), rank_std=np.zeros(128), ranks_by_view=[ranks, ranks])
    proposals, diagnostics = slot.native_null_proposals(**evidence, protected_core=[127], config=slot.AugmentationSlotConfig(), addition_budget=25)
    assert diagnostics["proposal_pool_size"] == 100
    assert len(proposals) == 100
    decision = slot.finalize_closeout_decision("protected_native_null_jmi", protected_core=[127], additions=proposals[:25], n_features=128, reason="curve", addition_budget=25)
    assert decision.realized_additions == decision.addition_budget == 25
    zero, _ = slot.native_null_proposals(**evidence, protected_core=[127], config=slot.AugmentationSlotConfig(), addition_budget=0)
    assert zero == ()
    baseline = slot.finalize_closeout_decision("protected_native_null_jmi", protected_core=[127], additions=[], n_features=128, reason="B0", addition_budget=0)
    assert baseline.final == (127,) and baseline.fallback_exact


@pytest.mark.parametrize("name", ["anova_f", "cluster_stability", "mrmr_jmi"])
def test_actual_repository_rankers_are_finite_and_deterministic(name):
    rng = np.random.default_rng(22)
    y = np.tile([0, 1], 20)
    X = rng.normal(size=(40, 6))
    X[:, 0] += 3 * y
    config = ClassicalControlConfig(bootstrap_iterations=2)
    first = classical_rank(name, X, y, seed=71, config=config)
    second = classical_rank(name, X, y, seed=71, config=config)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (6,)
    assert np.isfinite(first).all() and first.min() >= 0 and first.max() <= 1


def test_random_draws_are_independent_and_deterministic():
    X = np.arange(40 * 128).reshape(40, 128)
    y = np.tile([0, 1], 20)
    config = ClassicalControlConfig()
    evidence = [build_rank_evidence(X, y, name="random_pool", seed=307 + 104729 * i, config=config)["real_rank"] for i in range(20)]
    assert len({ranks.tobytes() for ranks in evidence}) == 20
    np.testing.assert_array_equal(evidence[0], build_rank_evidence(X, y, name="random_pool", seed=307, config=config)["real_rank"])


def test_fixed_fold_heldout_labels_do_not_change_selection_or_preprocessing():
    rng = np.random.default_rng(53)
    X = rng.normal(size=(40, 6))
    X[0, 0] = np.nan
    y = np.tile([0, 1], 20)
    config = ClassicalControlConfig(core_size=2, rankers=("anova_f",), bootstrap_iterations=2)
    train, test = np.arange(30), np.arange(30, 40)
    first = evaluate_fold(X, y, train, test, config=config, seed=53)
    changed_y = y.copy()
    changed_y[test] = 1 - changed_y[test]
    changed_X = X.copy()
    changed_X[test] += 10000
    second = evaluate_fold(changed_X, changed_y, train, test, config=config, seed=53)
    assert len(first) == 21 * 4 * 3
    for left, right in zip(first, second):
        assert left["decision"] == right["decision"]
        assert left["jmi_ledger"] == right["jmi_ledger"]
    random_records = [item for item in first if item["source"] == "random_pool"]
    assert {item["draw"] for item in random_records} == set(range(20))
    assert {item["budget"] for item in first} == {0, 5, 10, 25}
    assert all(item["decision"]["fallback_exact"] for item in first if item["budget"] == 0)


def test_invalid_protocol_and_query_arguments_rejected():
    with pytest.raises(ValueError, match="20 random"):
        replace(ClassicalControlConfig(), random_draws=19).validate()
    with pytest.raises(TypeError):
        training_fold_selections(np.ones((4, 2)), np.array([0, 1, 0, 1]), config=ClassicalControlConfig(), seed=1, y_test=[0, 1])


def test_portfolio_core_factory_fits_fresh_training_only_per_fold():
    from types import SimpleNamespace
    from tabnetics.feature_selection.classical_controls import portfolio_core_builder
    seen = []

    class Selector:
        def fit_transform(self, X, y, *, n_final_features, return_result_object):
            seen.append((id(self), X.copy(), y.copy()))
            assert return_result_object and n_final_features == 2
            return X[:, :2], SimpleNamespace(selected_feature_indices=np.array([0, 1]))

    instances = []
    def factory(*, seed):
        selector = Selector()
        instances.append(selector)
        return selector

    rng = np.random.default_rng(99)
    X = rng.normal(size=(40, 6))
    y = np.tile([0, 1], 20)
    builder = portfolio_core_builder(factory, core_size=2)
    config = ClassicalControlConfig(core_size=2, rankers=("anova_f",), bootstrap_iterations=2)
    train, test = np.arange(30), np.arange(30, 40)
    first = evaluate_fold(X, y, train, test, config=config, seed=99, core_builder=builder)
    changed_y = y.copy()
    changed_y[test] = 1 - changed_y[test]
    second = evaluate_fold(X, changed_y, train, test, config=config, seed=99, core_builder=builder)
    assert len(seen) == 2 and seen[0][0] != seen[1][0]
    assert seen[0][1].shape == (30, 6)
    np.testing.assert_array_equal(seen[0][1], seen[1][1])
    np.testing.assert_array_equal(seen[0][2], y[train])
    np.testing.assert_array_equal(seen[0][2], seen[1][2])
    assert [r["decision"] for r in first] == [r["decision"] for r in second]
