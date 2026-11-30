"""Composition, seed and source-view contracts at the model-input boundary."""

import numpy as np
import pytest

from tabnetics.pipeline.numeric_stage_graph import (
    fit_numeric_base, fit_numeric_routing, fit_numeric_candidate_suffix,
    variance_floor_mask,
)
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline


@pytest.mark.parametrize("position", ["before_fs", "after_fs"])
def test_prefix_stage_order_source_views_and_seed_identity(monkeypatch, position):
    owner = DistributionFeatureSelectionPipeline(DFFSConfig(df_stage_position=position))
    train = np.arange(24, dtype=float).reshape(6, 4)
    apply = train[:2] + 100
    y = np.arange(6)
    rng = np.random.default_rng(327)
    calls = []

    def distribution(raw_train, raw_apply, base_train, base_apply, labels, seed, stream):
        calls.append("df")
        assert raw_train is train and raw_apply is apply
        assert labels is y and seed == 327 and stream is rng
        return base_train + 10, base_apply + 10, [], {}

    def rank(X, labels, A, seed, **kwargs):
        calls.append("rank")
        assert labels is y and seed == 327
        assert kwargs == {"top_k_override": 2, "feature_ids": ("a", "b", "c", "d")}
        indices = np.asarray([2, 0])
        return X[:, indices], A[:, indices], indices

    def folding(**kwargs):
        calls.append("fold")
        assert kwargs["y_train"] is y and kwargs["seed"] == 327
        return kwargs["X_train_fs_input"] * 2, kwargs["X_test_fs_input"] * 2, {"folding_applied": True}

    monkeypatch.setattr(owner, "_distribution_transform_block", distribution)
    monkeypatch.setattr(owner, "_rank_prefilter", rank)
    monkeypatch.setattr(owner, "_apply_folding_stage", folding)
    base = fit_numeric_base(owner, train, apply, y, 327, rng)
    routed = fit_numeric_routing(owner, base, y, 327, top_k_override=2, feature_ids=("a", "b", "c", "d"))
    if position == "before_fs":
        assert calls == ["df", "rank", "fold"]
        assert routed.source_space == "folded_selector_input"
        np.testing.assert_array_equal(routed.raw_train, routed.train)
        np.testing.assert_array_equal(routed.base_apply, routed.apply)
    else:
        assert calls == ["rank"]
        assert routed.source_space == "prefilter_raw"
        np.testing.assert_array_equal(routed.raw_train, train[:, [2, 0]])
        np.testing.assert_array_equal(routed.raw_apply, apply[:, [2, 0]])
        np.testing.assert_array_equal(routed.base_train, base.base_train[:, [2, 0]])


@pytest.mark.parametrize("position", ["before_fs", "after_fs"])
def test_suffix_order_explicit_seeds_and_fresh_candidate_state(monkeypatch, position):
    owner = DistributionFeatureSelectionPipeline(DFFSConfig(df_stage_position=position))
    raw = np.arange(24, dtype=float).reshape(6, 4)
    raw_apply = raw[:2] + 100
    calls = []

    def distribution(**kwargs):
        calls.append(("df", kwargs["seed"]))
        idx = kwargs["selected_indices"]
        assert kwargs["source_raw_train"] is raw
        assert kwargs["source_raw_test"] is raw_apply
        return raw[:, idx], raw_apply[:, idx], [], {}, 0.0

    def folding(**kwargs):
        calls.append(("fold", kwargs["seed"]))
        owner._last_folding_state = {"candidate": float(kwargs["X_train_fs_input"][0, 0])}
        return kwargs["X_train_fs_input"], kwargs["X_test_fs_input"], {"folding_applied": True}

    def ratios(**kwargs):
        calls.append(("ratio", kwargs["seed"]))
        return kwargs["X_train_sel"], kwargs["X_test_sel"], {}

    monkeypatch.setattr(owner, "_apply_post_selection_distribution_transform", distribution)
    monkeypatch.setattr(owner, "_apply_folding_stage", folding)
    monkeypatch.setattr(owner, "_stage2_ratio_augmentation", ratios)
    results = []
    for indices in ([0, 1], [2, 3]):
        results.append(fit_numeric_candidate_suffix(
            owner, selected_train=raw[:, indices], selected_apply=raw_apply[:, indices],
            selected_indices=indices, y_train=np.arange(6), post_df_seed=11,
            folding_seed=22, stage2_seed=33, source_space="prefilter_raw",
            source_raw_train=raw, source_raw_apply=raw_apply,
            source_base_train=raw, source_base_apply=raw_apply,
        ))
    expected = [("df", 11)] + ([("fold", 22)] if position == "after_fs" else []) + [("ratio", 33)]
    assert calls == expected * 2
    np.testing.assert_array_equal(results[0].train, raw[:, :2])
    np.testing.assert_array_equal(results[1].apply, raw_apply[:, 2:])
    if position == "after_fs":
        assert results[0].folding_state == {"candidate": 0.0}
        assert results[1].folding_state == {"candidate": 2.0}


def test_variance_mask_preserves_strict_boundaries_and_all_rejected_signal():
    X = np.asarray([[0, 0, 1], [0, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=float)
    np.testing.assert_array_equal(
        variance_floor_mask(X, threshold=0.1875, mode_frequency=0.75), [True, True, False],
    )
    assert not variance_floor_mask(X, threshold=1.0, mode_frequency=1.0).any()


@pytest.mark.parametrize("bypass", [False, True])
def test_normal_and_bypass_use_shared_suffix_with_original_fs_rows(monkeypatch, bypass):
    from tabnetics.pipeline import pipeline as module
    from tabnetics.pipeline.estimator import DFFSClassifier

    rng = np.random.default_rng(328)
    y = np.tile(np.arange(5), 16)
    X = rng.normal(size=(80, 9)) + y[:, None] * np.linspace(-1, 1, 9)
    config = DFFSConfig(
        random_seed=328, n_final_features=5, enabled_methods=("anova_f",),
        selection_strategy="legacy_voting", prefilter_top_k=7, max_dist_features=5,
        model_candidates=("lr",), include_elastic_net_model=False,
        include_rf_model=False, include_knn_model=False, include_svm_linear_model=False,
        include_dlda_model=False, include_nb_model=False,
        regime_gating_enabled=bypass, regime_gating_low_p_over_n_threshold=1.0,
        regime_gating_low_p_over_n_mode="fast_univariate_filter",
        regime_gating_low_p_over_n_filter_max_k=3,
    )
    original_suffix = module.fit_numeric_candidate_suffix
    original_rows = DistributionFeatureSelectionPipeline._sample_fs_indices
    calls, sampled_rows = [], []

    def suffix_spy(owner, **kwargs):
        result = original_suffix(owner, **kwargs)
        calls.append(result)
        return result

    def rows_spy(labels, **kwargs):
        result = original_rows(labels, **kwargs)
        sampled_rows.append(result)
        return result

    monkeypatch.setattr(module, "fit_numeric_candidate_suffix", suffix_spy)
    monkeypatch.setattr(DistributionFeatureSelectionPipeline, "_sample_fs_indices", staticmethod(rows_spy))
    fitted = DFFSClassifier(config=config, random_state=328).fit(X, y)
    assert len(calls) == len(sampled_rows) == 1
    np.testing.assert_array_equal(sampled_rows[0], original_rows(
        y, fs_fraction=0.40, seed=328, use_balanced=False, min_per_class=2,
    ))
    assert calls[0].folding_metadata["folding_applied"]
    assert calls[0].ratio_metadata["stage2_ratio_features_applied"]
    np.testing.assert_array_equal(fitted.transform(X), calls[0].train)
