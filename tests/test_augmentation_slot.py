from __future__ import annotations

import numpy as np
import pytest

from tabnetics.feature_selection.augmentation_slot import (
    AugmentationSlotConfig,
    AugmentationSlotError,
    build_support_only_null_design,
    dynamic_addition_budget,
    finalize_closeout_decision,
    jmi_admit,
    native_null_proposals,
    nogueira_selected_set_stability,
)


def test_support_only_nulls_are_deterministic_and_preserve_marginals() -> None:
    X = np.arange(48, dtype=float).reshape(12, 4)
    y = np.asarray([0] * 6 + [1] * 4 + [2] * 2)

    first = build_support_only_null_design(X, y, seed=29)
    second = build_support_only_null_design(X, y, seed=29)

    assert np.array_equal(first.shadow_support, second.shadow_support)
    assert np.array_equal(first.label_null, second.label_null)
    assert sorted(first.label_null.tolist()) == sorted(y.tolist())
    assert not np.array_equal(first.label_null, y)
    for column, permutation in enumerate(first.shadow_permutations):
        assert np.array_equal(first.shadow_support[:, column], X[list(permutation), column])
        assert sorted(first.shadow_support[:, column].tolist()) == sorted(X[:, column].tolist())


def test_support_only_nulls_do_not_accept_query_arrays_or_degenerate_support() -> None:
    with pytest.raises(TypeError):
        build_support_only_null_design(  # type: ignore[call-arg]
            np.ones((4, 2)), np.asarray([0, 0, 1, 1]), seed=1, X_query=np.ones((2, 2))
        )
    with pytest.raises(AugmentationSlotError, match="two rows and classes"):
        build_support_only_null_design(np.ones((4, 2)), np.zeros(4), seed=1)


def test_nogueira_uses_full_feature_width_not_selected_union() -> None:
    selected = ({0, 1}, {0, 2}, {0, 1})
    observed = nogueira_selected_set_stability(selected, n_features=10)
    wrong_union_width = nogueira_selected_set_stability(selected, n_features=3)

    assert observed == pytest.approx(0.5833333333333333)
    assert observed != pytest.approx(wrong_union_width)
    assert nogueira_selected_set_stability(({0},), n_features=10) is None


def test_native_null_proposals_gate_each_signal_and_truthfully_abstain() -> None:
    config = AugmentationSlotConfig(
        shadow_margin_min=0.1,
        label_null_margin_min=0.1,
        rank_std_max=0.2,
        selected_set_stability_min=0.0,
        proposal_pool_multiplier=2,
    )
    views = np.asarray(
        [
            [0.95, 0.85, 0.75, 0.35, 0.25, 0.15],
            [0.94, 0.84, 0.74, 0.36, 0.24, 0.14],
            [0.93, 0.83, 0.73, 0.37, 0.23, 0.13],
        ]
    )
    proposals, diagnostics = native_null_proposals(
        real_rank=views.mean(axis=0),
        shadow_rank=[0.1, 0.1, 0.7, 0.1, 0.1, 0.1],
        label_null_rank=[0.1, 0.1, 0.1, 0.3, 0.1, 0.1],
        rank_std=views.std(axis=0),
        ranks_by_view=views,
        protected_core=[0],
        config=config,
    )

    assert proposals == (1,)
    assert diagnostics["selected_set_stability_feature_width"] == 6
    assert diagnostics["selected_set_stability_pass"] is True

    abstained, unstable = native_null_proposals(
        real_rank=views.mean(axis=0),
        shadow_rank=[0.1] * 6,
        label_null_rank=[0.1] * 6,
        rank_std=views.std(axis=0),
        ranks_by_view=np.asarray([views[0], views[0][::-1], views[1]]),
        protected_core=[0, 1],
        config=AugmentationSlotConfig(selected_set_stability_min=0.9),
    )
    assert abstained == ()
    assert unstable["selected_set_stability_pass"] is False


def test_native_null_proposals_reject_cross_wired_widths_and_nonfinite_values() -> None:
    kwargs = {
        "real_rank": [0.9, 0.8, 0.7],
        "shadow_rank": [0.2, 0.2, 0.2],
        "label_null_rank": [0.1, 0.1, 0.1],
        "rank_std": [0.1, 0.1, 0.1],
        "ranks_by_view": [[0.9, 0.8, 0.7], [0.8, 0.9, 0.7]],
        "protected_core": [0],
        "config": AugmentationSlotConfig(),
    }
    with pytest.raises(AugmentationSlotError, match="shadow_rank"):
        native_null_proposals(**{**kwargs, "shadow_rank": [0.2, 0.2]})
    with pytest.raises(AugmentationSlotError, match="label_null_rank"):
        native_null_proposals(**{**kwargs, "label_null_rank": [0.1, np.nan, 0.1]})


def test_native_null_proposal_pool_excludes_gated_tail_features() -> None:
    proposals, diagnostics = native_null_proposals(
        real_rank=[0.9, 0.8, 0.7, 0.6, 0.5],
        shadow_rank=[0.0] * 5,
        label_null_rank=[0.0] * 5,
        rank_std=[0.0] * 5,
        ranks_by_view=[
            [0.9, 0.8, 0.7, 0.6, 0.5],
            [0.9, 0.8, 0.7, 0.6, 0.5],
        ],
        protected_core=[0],
        config=AugmentationSlotConfig(proposal_pool_multiplier=2),
    )

    assert proposals == (1,)
    assert diagnostics["feature_gate_pass_count"] == 5
    assert diagnostics["proposal_pool_size"] == 2


def test_jmi_admission_is_support_only_bounded_and_never_evicts_core() -> None:
    rng = np.random.default_rng(47)
    y = np.repeat([0, 1], 20)
    signal = y + rng.normal(0.0, 0.05, y.size)
    duplicate = signal + rng.normal(0.0, 0.01, y.size)
    interaction = (np.arange(y.size) % 3) + y
    noise = rng.normal(size=y.size)
    X = np.column_stack([signal, duplicate, interaction, noise])

    admitted, ledger = jmi_admit(
        X,
        y,
        protected_core=[0],
        proposals=[1, 2, 3],
        real_rank=[1.0, 0.95, 0.9, 0.2],
        budget=2,
    )

    assert len(admitted) == 2
    assert 0 not in admitted
    assert len(ledger) == 2
    assert set(ledger[0]) == {
        "feature_index",
        "criterion",
        "diakrino_relevance_rank01",
        "diakrino_relevance_nats",
        "label_entropy_nats",
        "mean_redundancy_mi",
        "mean_conditional_complementarity_mi",
    }
    entropy = ledger[0]["label_entropy_nats"]
    assert entropy == pytest.approx(np.log(2.0))
    assert ledger[0]["diakrino_relevance_nats"] <= entropy


def test_exact_fallback_identity_and_dynamic_budget() -> None:
    assert dynamic_addition_budget(1) == 1
    assert dynamic_addition_budget(8) == 2
    assert dynamic_addition_budget(100) == 10

    fallback = finalize_closeout_decision(
        "protected_native_null_abstain",
        protected_core=[4, 1],
        additions=[],
        n_features=8,
        reason="native_null_abstain",
    )
    assert fallback.final == fallback.protected_core == (4, 1)
    assert fallback.abstained is True
    assert fallback.fallback_exact is True

    with pytest.raises(AugmentationSlotError, match="overlap"):
        finalize_closeout_decision(
            "protected_native_null_jmi",
            protected_core=[0],
            additions=[0],
            n_features=4,
            reason="invalid",
        )
