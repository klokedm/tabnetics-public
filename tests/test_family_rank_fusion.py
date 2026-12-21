"""Independent checks for completed ballots and incomplete schedules."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
from tabnetics.feature_selection import (
    FeatureSelector,
    family_rank_fusion,
    selection_consensus,
)
from tabnetics.feature_selection.mnpo.consensus import build_rank_aggregation_candidate


def test_family_clone_permutation_and_missing_support():
    rankings = {"x": [1, 0], "y": {2: 1, 1: 2}, "z": None}
    families = {"x": "filter", "y": "sparse", "z": "other"}
    baseline = family_rank_fusion(rankings, families, n_features=4)
    for i in range(100):
        rankings[str(i)] = [1, 0] if i % 2 else [1]
        families[str(i)] = "filter"
    result = family_rank_fusion(
        dict(reversed(rankings.items())), families, n_features=4
    )
    np.testing.assert_array_equal(result.scores, baseline.scores)
    np.testing.assert_allclose(result.scores, [1 / 3, 5 / 6, 1 / 2, 0])
    assert result.order.tolist() == [1, 2, 0]
    assert result.coverage["missing"] == ["z"]
    assert result.coverage["family_columns"]["other"] == 0
    families["0"] = "other"
    changed = family_rank_fusion(rankings, families, n_features=4)
    assert changed.scores[1] > result.scores[1]


def test_exact_order_preserves_tied_ranks_and_very_close_weighted_scores():
    families = {"a": "x", "b": "y"}
    result = family_rank_fusion(
        {"a": {0: 1, 1: 1}, "b": [1]},
        families,
        n_features=2,
        weights={"x": 1, "y": Fraction(1, 10**20)},
    )
    assert result.scores[0] == result.scores[1] and result.order.tolist() == [1, 0]
    tied = family_rank_fusion({"a": [1, 0], "b": [0, 1]}, families, n_features=2)
    assert tied.order.tolist() == [0, 1]


@pytest.mark.parametrize(
    "ballot", [[True], [0, 0], [1.1], [-1], [3], {1: 0}, {0: 4}, {1, 2}]
)
def test_bad_ballot(ballot):
    with pytest.raises(ValueError):
        family_rank_fusion({"x": ballot}, {"x": "a"}, n_features=3)


def test_combination_rejects_bad_families_or_weights():
    for kwargs in (
        {"offset": 0},
        {"weights": {"a": -1}},
        {"weights": {"a": np.nan}},
        {"weights": {}},
    ):
        with pytest.raises(ValueError):
            family_rank_fusion({"x": [1]}, {"x": "a"}, n_features=2, **kwargs)
    with pytest.raises(ValueError):
        family_rank_fusion({"unknown": [1]}, {"x": "a"}, n_features=2)


def test_completed_candidate_respects_missing_families_and_omitted_columns():
    source = {
        "anova_f": {"selected_indices": [2, 1], "score_vector": [10, 2, 2]},
        "mutual_information": {"selected_indices": [2], "score_vector": [1, 1, 1]},
    }
    name, payload = build_rank_aggregation_candidate(
        source,
        2,
        2,
        3,
        rank_aggregation_mode="family_rrf",
        normalize_fn=None,
        declared_methods=[*source, "stability_lasso"],
    )
    assert name == "rank_aggregate_family_rrf"
    assert payload["method_result"]["coverage"]["missing"] == ["stability_lasso"]
    np.testing.assert_array_equal(payload["selected_indices"], [1, 2])
    np.testing.assert_array_equal(payload["score_vector"], [0, 0.5, 0.5])


def test_live_mnpo_family_aggregation_and_configuration():
    rng = np.random.default_rng(133)
    X = rng.normal(size=(64, 18))
    y = np.arange(64) % 2
    X[:, :3] += y[:, None]
    selector = FeatureSelector(
        n_bootstrap_iterations=1,
        random_state=63,
        problem_type="classification",
        selection_strategy="mnpo_portfolio",
        inner_cv_splits=3,
        inner_cv_repeats=1,
        mirror_descent_steps=12,
        portfolio_size=3,
        rank_aggregation_mode="family_rrf",
        enabled_methods=["linear_svm", "mutual_information", "anova_f"],
    )
    _, result = selector.fit_transform(
        X, y, n_final_features=4, return_result_object=True
    )
    metadata = result.method_results["mnpo_portfolio"]
    assert metadata["rank_aggregation_candidate"] == "rank_aggregate_family_rrf"
    assert (
        metadata["rank_aggregation_coverage"]
        == selector.mnpo_diagnostics_["rank_aggregation_coverage"]
    )
    assert FeatureSelector().rank_aggregation_mode == "none"


def test_failed_fits_do_not_shrink_the_schedule_or_inflate_counts():
    schedule = ["p", "q", "r", "s"]
    outcomes = {"p": [0, 1], "q": [0], "r": None}
    result = selection_consensus(
        schedule, outcomes, n_features=3, threshold=Fraction(3, 4)
    )
    assert result.counts.tolist() == [2, 1, 0]
    assert result.missing == ("r", "s")
    assert result.unresolved.tolist() == [True, True, False]
    assert result.rejected.tolist() == [False, False, True]
    for tau in [0, Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), 1]:
        for inclusion in product([True, False, None], repeat=4):
            observed = {
                key: None if val is None else [0] if val else []
                for key, val in zip(schedule, inclusion, strict=True)
            }
            z = selection_consensus(schedule, observed, n_features=1, threshold=tau)
            completions = [
                (inclusion.count(True) + sum(x)) / 4
                for x in product((0, 1), repeat=inclusion.count(None))
            ]
            assert z.accepted[0] == (min(completions) >= tau)
            assert z.rejected[0] == (max(completions) < tau)
    for keys, values in ((["p", "p"], {}), (["p"], {"q": []}), (["p"], {"p": [0, 0]})):
        with pytest.raises(ValueError):
            selection_consensus(keys, values, n_features=2, threshold=0.5)
