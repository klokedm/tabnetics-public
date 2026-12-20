"""Behavioral contracts for shared train-fitted selector preparation."""

import numpy as np
import pytest

from tabnetics.feature_selection import FeatureSelector
from tabnetics.feature_selection.aggregation import safe_normalize_scores
from tabnetics.feature_selection.methods import screening
from tabnetics.feature_selection.mnpo import portfolio


def _training_data():
    """One constant, one duplicate, and three orthogonal feature directions."""
    a = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=float)
    b = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=float)
    c = np.array([-1, 1, -1, 1, -1, 1, -1, 1], dtype=float)
    X = np.column_stack([np.full(8, 9.0), 10 + 2 * a, 100 + 5 * a,
                         -4 + 3 * b, 7 + 4 * c])
    return X, (a > 0).astype(int)


def _selector():
    return FeatureSelector(
        random_state=17,
        enabled_methods=["anova_f"],
        n_bootstrap_iterations=1,
        selection_strategy="legacy_voting",
        variance_threshold=0.01,
        correlation_threshold=0.9,
    )


def _capture_methods(monkeypatch, selector):
    calls = []

    def run_methods(X, y, n_target, **kwargs):
        calls.append((X.copy(), y.copy(), n_target))
        # Deliberately rank the last prepared column first, so full-fit output
        # tests distinguish original-column mapping from matrix position.
        selected = np.arange(X.shape[1] - 1, -1, -1, dtype=int)
        scores = {int(index): float(index + 1) for index in selected}
        return {"anova_f": ({"selected_indices": selected, "scores": scores},
                             scores)}, {"anova_f": 0.125}

    monkeypatch.setattr(selector, "_run_selection_methods", run_methods)
    return calls


@pytest.mark.parametrize("screened", [False, True])
def test_preparation_transform_preserves_removed_columns_and_screening_order(
    monkeypatch, screened,
):
    X, y = _training_data()
    selector = _selector()
    calls = _capture_methods(monkeypatch, selector)
    if screened:
        selector.screening_enabled = True
        selector.screening_method = "stir"
        monkeypatch.setattr(screening, "screen_features",
                            lambda *args, **kwargs: np.array([2, 0]))

    prepared = selector._prepare_candidate_methods(X, y, n_final_features=2)

    expected_mapping = [4, 1] if screened else [1, 3, 4]
    np.testing.assert_array_equal(prepared.feature_mapping, expected_mapping)
    np.testing.assert_array_equal(prepared.variance_support,
                                  [False, True, True, True, True])
    assert prepared.eliminated_features["low_variance"] == [0]
    assert prepared.eliminated_features["high_correlation"] == [2]
    np.testing.assert_allclose(prepared.transform(X), prepared.X_uncorr)
    expected_train = (X[:, expected_mapping] - X[:, expected_mapping].mean(axis=0))
    expected_train /= X[:, expected_mapping].std(axis=0)
    np.testing.assert_allclose(prepared.X_uncorr, expected_train)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0][0], expected_train)
    np.testing.assert_array_equal(calls[0][1], y)
    assert calls[0][2] == prepared.n_target

    original_mean = prepared.scaler.mean_.copy()
    original_scale = prepared.scaler.scale_.copy()
    original_count = prepared.scaler.n_samples_seen_

    def refit_forbidden(*args, **kwargs):
        raise AssertionError("validation transformation refitted the scaler")

    monkeypatch.setattr(prepared.scaler, "fit", refit_forbidden)
    monkeypatch.setattr(prepared.scaler, "fit_transform", refit_forbidden)
    validation = X[:3] + np.array([1000, 40, -700, 30, -80])
    expected_validation = validation[:, expected_mapping] - X[:, expected_mapping].mean(axis=0)
    expected_validation /= X[:, expected_mapping].std(axis=0)
    np.testing.assert_allclose(prepared.transform(validation), expected_validation)
    np.testing.assert_array_equal(prepared.scaler.mean_, original_mean)
    np.testing.assert_array_equal(prepared.scaler.scale_, original_scale)
    assert prepared.scaler.n_samples_seen_ == original_count
    assert len(calls) == 1


def test_preparation_transform_retains_all_columns_under_variance_fallback(monkeypatch):
    X, y = _training_data()
    X *= 1e-4
    selector = _selector()
    _capture_methods(monkeypatch, selector)

    with pytest.warns(RuntimeWarning, match="VarianceThreshold would drop all features"):
        prepared = selector._prepare_candidate_methods(X, y, n_final_features=2)

    np.testing.assert_array_equal(prepared.variance_support, np.ones(5, dtype=bool))
    np.testing.assert_array_equal(prepared.feature_mapping, [0, 1, 3, 4])
    assert prepared.eliminated_features["low_variance"] == []
    assert prepared.eliminated_features["high_correlation"] == [2]
    np.testing.assert_allclose(prepared.transform(X), prepared.X_uncorr)
    np.testing.assert_allclose(prepared.X_uncorr[:, 0], 0.0, atol=1e-15)


@pytest.mark.parametrize("invalid_shape", [(8, 4), (40,)])
def test_preparation_transform_rejects_input_width_or_rank_drift(monkeypatch, invalid_shape):
    X, y = _training_data()
    selector = _selector()
    _capture_methods(monkeypatch, selector)
    prepared = selector._prepare_candidate_methods(X, y, n_final_features=2)

    with pytest.raises(ValueError, match="candidate_preparation_feature_width_mismatch"):
        prepared.transform(np.zeros(invalid_shape))


def test_full_fit_returns_original_selected_columns_after_shared_preparation(monkeypatch):
    X, y = _training_data()
    selector = _selector()
    selector.screening_enabled = True
    selector.screening_method = "stir"
    monkeypatch.setattr(screening, "screen_features",
                        lambda *args, **kwargs: np.array([2, 0]))
    calls = _capture_methods(monkeypatch, selector)
    monkeypatch.setattr(selector, "_plot_feature_importance", lambda *args: None)

    selected, result = selector.fit_transform(X, y, n_final_features=2)

    assert len(calls) == 1
    np.testing.assert_array_equal(result.selected_feature_indices, [1, 4])
    np.testing.assert_array_equal(selected, X[:, [1, 4]])
    assert result.eliminated_features["low_variance"] == [0]
    assert result.eliminated_features["high_correlation"] == [2]
    assert not np.allclose(selected, calls[0][0][:, ::-1])


def _method(selected, scores, **execution):
    values = {index: float(score) for index, score in enumerate(scores)}
    return {"selected_indices": np.asarray(selected, dtype=int),
            "scores": values, **execution}, values


@pytest.mark.parametrize("rank_mode", ["none", "borda", "rra"])
def test_shared_library_rebuilds_consensus_and_ranks_from_eligible_base_methods(
    monkeypatch, rank_mode,
):
    monkeypatch.setattr(portfolio, "get_experimental_keys", lambda: {"experimental_only"})
    methods = {
        "anova_f": _method([0], [10, 9, 1, 0]),
        "mutual_information": _method([1], [8, 10, 2, 0]),
        "experimental_only": _method([3], [0, 0, 0, 100]),
        "mrmr_jmi": _method([3], [0, 0, 0, 1000], complete=False),
    }
    vote_sources = []

    def votes(results, n_features):
        vote_sources.append(set(results))
        assert n_features == 4
        return np.array([3.0, 2.0, 0.0, 0.0]), {}

    candidates, sources, eligibility, degraded = portfolio.build_candidate_library(
        4, methods, {"anova_f": 1.5, "mutual_information": 2.5},
        n_target=2, n_final_features=2,
        safe_normalize_scores_fn=safe_normalize_scores,
        calculate_weighted_votes_fn=votes,
        mnpo_include_legacy_consensus=True,
        mnpo_include_majority_consensus=True,
        rank_aggregation_mode=rank_mode,
    )

    expected_names = {"anova_f", "mutual_information", "experimental_only",
                      "legacy_consensus", "majority_consensus"}
    if rank_mode != "none":
        expected_names.add(f"rank_aggregate_{rank_mode}")
    assert set(candidates) == expected_names
    assert sources == {"anova_f", "mutual_information"}
    assert vote_sources == [sources]
    assert degraded == ["mrmr_jmi"]
    assert eligibility["mrmr_jmi"]["mnpo_candidate_eligible"] is False
    assert eligibility["mrmr_jmi"]["mnpo_consensus_eligible"] is False
    np.testing.assert_array_equal(candidates["anova_f"]["selected_indices"], [0])
    assert candidates["anova_f"]["runtime_sec"] == 1.5
    np.testing.assert_array_equal(candidates["legacy_consensus"]["selected_indices"], [0, 1])
    np.testing.assert_allclose(candidates["legacy_consensus"]["score_vector"], [1, 2 / 3, 0, 0])
    np.testing.assert_array_equal(candidates["majority_consensus"]["score_vector"], [1, 1, 0, 0])
    assert set(candidates["majority_consensus"]["selected_indices"]) == {0, 1}
    if rank_mode != "none":
        rank_candidate = candidates[f"rank_aggregate_{rank_mode}"]
        assert set(rank_candidate["selected_indices"]) == {0, 1}
        assert set(rank_candidate["method_result"]["rank_aggregation_source_methods"]) == sources
        assert rank_candidate["method_result"]["rank_aggregation_n_methods"] == 2


@pytest.mark.parametrize("execution", [
    {"complete": False},
    {"complete": False, "fallback_applied": True,
     "budget_fallback_mode_requested": "relevance_only"},
])
def test_shared_library_does_not_reintroduce_ineligible_methods_via_consensus(execution):
    def unexpected_votes(*args, **kwargs):
        raise AssertionError("ineligible library reached consensus construction")

    candidates, sources, eligibility, degraded = portfolio.build_candidate_library(
        4, {"mrmr_jmi": _method([3], [0, 0, 0, 10], **execution)}, {},
        n_target=2, n_final_features=2,
        safe_normalize_scores_fn=safe_normalize_scores,
        calculate_weighted_votes_fn=unexpected_votes,
        mnpo_include_legacy_consensus=True,
        mnpo_include_majority_consensus=True,
        rank_aggregation_mode="borda",
    )

    assert candidates == {}
    assert sources == set()
    assert degraded == ["mrmr_jmi"]
    assert eligibility["mrmr_jmi"]["mnpo_candidate_eligible"] is False
