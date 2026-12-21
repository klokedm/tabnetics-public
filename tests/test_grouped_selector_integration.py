"""Actual selector/fresh-fold integration, separate from the standalone kernel."""

import numpy as np
import pandas as pd
import pytest
from tabnetics.feature_selection import (
    FeatureSelector,
    FeatureSelectorConfig,
    grouped_correlation,
)
from tabnetics.feature_selection.fold_candidates import FoldCandidateFactory


def _data():
    rng = np.random.default_rng(1729)
    y = np.tile([0, 1, 2], 24)
    latent = rng.normal(size=(72, 3))
    latent[:, 0] += y
    X = np.column_stack(
        [
            latent[:, 0],
            latent[:, 0] + 0.05 * rng.normal(size=72),
            latent[:, 0] - 0.05 * rng.normal(size=72),
            latent[:, 1],
            latent[:, 2],
            np.ones(72),
        ]
    )
    return X, y, ("zeta", "alpha", "omega", "beta", "gamma", "constant")


def _selector(**kwargs):
    options = {
        "enabled_methods": ["anova_f"],
        "n_bootstrap_iterations": 1,
        "selection_strategy": "legacy_voting",
        "variance_threshold": 0.0,
        "correlation_mode": "grouped",
        "random_state": 17,
        "inner_cv_splits": 2,
        "inner_cv_repeats": 1,
        "use_robust_oracle": False,
    }
    options.update(kwargs)
    return FeatureSelector(**options)


@pytest.mark.parametrize("named", [False, True])
def test_real_fit_transform_returns_same_final_raw_columns(named):
    X, y, ids = _data()
    selector = _selector()
    data = pd.DataFrame(X, columns=ids) if named else X
    kwargs = {} if named else {"feature_ids": ids}
    fitted, result = selector.fit_transform(data, y, n_final_features=3, **kwargs)
    np.testing.assert_array_equal(fitted, selector.transform(data, **kwargs))
    np.testing.assert_array_equal(fitted, X[:, result.selected_feature_indices])
    selected_names = [ids[i] for i in result.selected_feature_indices]
    assert selected_names == sorted(selected_names)
    evidence = result.config["correlation_prefilter"]
    assert evidence["scope"] == "train_fitted_selector_preparation"
    assert evidence["promotion_eligible"] is False
    assert evidence["later_selectors_can_remove_retained_features"] is True
    assert "constant" not in selector.correlation_prefilter_fit_.feature_ids
    cols = [4, 2, 0, 5, 1, 3]
    moved = (
        pd.DataFrame(X[:, cols], columns=[ids[i] for i in cols])
        if named
        else X[:, cols]
    )
    moved_kwargs = {} if named else {"feature_ids": [ids[i] for i in cols]}
    np.testing.assert_array_equal(selector.transform(moved, **moved_kwargs), fitted)
    new_selector = _selector()
    new_fitted, new_result = new_selector.fit_transform(
        moved, y, n_final_features=3, **moved_kwargs
    )
    np.testing.assert_allclose(new_fitted, fitted, atol=0)
    moved_ids = [ids[i] for i in cols]
    assert [moved_ids[i] for i in new_result.selected_feature_indices] == selected_names


def test_explicit_ids_and_dataframe_must_agree():
    X, y, ids = _data()
    selector = _selector()
    frame = pd.DataFrame(X, columns=ids)
    with pytest.raises(ValueError, match="ids_conflict"):
        selector.fit_transform(frame, y, feature_ids=ids[::-1])
    selector.fit_transform(frame, y, feature_ids=ids, n_final_features=3)
    with pytest.raises(ValueError, match="ids_conflict"):
        selector.transform(frame, feature_ids=ids[::-1])


@pytest.mark.parametrize("ids", [None, ["a"], ["a"] * 6, [0, 1, 2, 3, 4, 5]])
def test_grouped_rejects_missing_or_invalid_array_ids(ids):
    X, y, _ = _data()
    with pytest.raises(ValueError):
        _selector().fit_transform(X, y, feature_ids=ids)


def test_dataframe_requires_real_unique_string_names():
    X, y, _ = _data()
    with pytest.raises(ValueError, match="nonempty_string"):
        _selector().fit_transform(pd.DataFrame(X), y)


def test_public_grouped_transform_requires_ids_and_fitted_mode():
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    with pytest.raises(ValueError, match="explicit_feature_ids"):
        selector.transform(X)
    with pytest.raises(ValueError, match="identity_mismatch"):
        selector.transform(X, feature_ids=(*ids[:-1], "substituted"))
    selector.correlation_mode = "legacy"
    with pytest.raises(RuntimeError, match="requires_refit"):
        selector.transform(X)
    selector.fit_transform(X, y, n_final_features=3)
    assert selector._grouped_input_feature_ids_ is None
    assert selector.correlation_prefilter_fit_ is None
    assert selector.transform(X).shape == (72, 3)


def test_failed_refit_cannot_serve_previous_grouped_selection():
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    with pytest.raises(ValueError):
        selector.fit_transform(X, y, feature_ids=["bad"])
    assert selector.get_selection_result() is None
    assert selector.get_feature_scores() is None
    assert selector.mnpo_diagnostics_ == {}
    with pytest.raises(RuntimeError, match="not been fitted"):
        selector.transform(X, feature_ids=ids)


def test_prepared_transform_replays_scaling_and_arbitrary_order_mapping():
    X, y, ids = _data()
    selector = _selector()
    prepared = selector._prepare_candidate_methods(X, y, 3, feature_ids=ids)
    assert prepared.correlation_fit is selector.correlation_prefilter_fit_
    np.testing.assert_allclose(prepared.transform(X), prepared.X_uncorr)
    names = [ids[i] for i in prepared.feature_mapping]
    assert names == sorted(names)
    assert list(prepared.feature_mapping) != sorted(prepared.feature_mapping)
    before = prepared.correlation_fit.training_sha256
    prepared.transform(X[:8] + 100)
    assert prepared.correlation_fit.training_sha256 == before


def test_factory_refits_training_only_and_snapshots_identity(monkeypatch):
    X, y, ids = _data()
    selector = _selector(
        selection_strategy="mnpo_portfolio", oracle_fit_mode="fold_local"
    )
    supplied_ids = list(ids)
    factory = FoldCandidateFactory(selector, X, y, 3, feature_ids=supplied_ids)
    supplied_ids[0] = "changed-after-snapshot"
    selector.correlation_min_representatives = 10
    records = []
    original = grouped_correlation.fit_grouped_correlation

    def observed(values, target, **kwargs):
        records.append((values.copy(), target.copy(), kwargs.copy()))
        return original(values, target, **kwargs)

    monkeypatch.setattr(grouped_correlation, "fit_grouped_correlation", observed)
    train, val = np.arange(48), np.arange(48, 72)
    first = factory._library(train, val)
    assert len(records) == 1
    np.testing.assert_array_equal(records[0][1], y[train])
    assert records[0][0].shape[0] == len(train)
    assert records[0][2]["min_representatives"] == 2
    assert "changed-after-snapshot" not in records[0][2]["feature_ids"]
    factory._library(train, val)
    assert len(records) == 1
    changedX, changedY = X.copy(), y.copy()
    changedX[val] += 1000
    changedY[val] = np.roll(changedY[val], 1)
    other = FoldCandidateFactory(
        _selector(selection_strategy="mnpo_portfolio", oracle_fit_mode="fold_local"),
        changedX,
        changedY,
        3,
        feature_ids=ids,
    )._library(train, val)
    assert len(records) == 2
    assert first[0].correlation_fit == other[0].correlation_fit
    assert first[2] == other[2]
    factory._library(np.arange(24, 72), np.arange(24))
    assert len(records) == 3
    assert records[-1][0].shape[0] == 48


def test_actual_fold_local_oracle_mode_runs_with_grouped_prefilter():
    X, y, ids = _data()
    selector = _selector(
        selection_strategy="mnpo_portfolio", oracle_fit_mode="fold_local"
    )
    selected, result = selector.fit_transform(X, y, n_final_features=3, feature_ids=ids)
    assert selected.shape == (72, 3)
    assert result.config["oracle_fit_mode"] == "fold_local"
    assert result.config["correlation_prefilter"]["reason"] == "fitted"
    assert selector.mnpo_diagnostics_["fold_candidate_factory"]["library_fits"] > 0


def test_config_roundtrip_and_legacy_defaults():
    config = FeatureSelectorConfig(
        correlation_mode="grouped",
        correlation_block_size=7,
        correlation_min_representatives=3,
        correlation_min_class_count=4,
        correlation_protected_feature_ids=["alpha"],
    )
    selector = FeatureSelector.from_config(config)
    assert (
        selector.correlation_mode,
        selector.correlation_block_size,
        selector.correlation_min_representatives,
        selector.correlation_min_class_count,
        selector.correlation_protected_feature_ids,
    ) == ("grouped", 7, 3, 4, ("alpha",))
    assert FeatureSelector().correlation_mode == "legacy"
    assert (
        FeatureSelector.from_config(FeatureSelectorConfig()).correlation_mode
        == "legacy"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"correlation_mode": "unknown"},
        {"correlation_block_size": 0},
        {"correlation_min_representatives": 1},
        {"correlation_min_class_count": True},
        {"correlation_protected_feature_ids": [1]},
    ],
)
def test_invalid_public_config_fails_early(kwargs):
    for construct in (FeatureSelectorConfig, FeatureSelector):
        with pytest.raises(ValueError):
            construct(**kwargs)


def test_protected_feature_removed_by_prior_variance_is_explicit():
    X, y, ids = _data()
    selector = _selector(correlation_protected_feature_ids=("constant",))
    _, result = selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    assert (
        result.config["correlation_prefilter"]["protected_removed_by_variance_count"]
        == 1
    )
    assert "constant" not in selector.correlation_prefilter_fit_.protected_ids


def test_old_legacy_fitted_selector_transform_remains_readable():
    X, y, _ = _data()
    selector = _selector(correlation_mode="legacy")
    selected, _ = selector.fit_transform(X, y, n_final_features=3)
    del selector.correlation_mode
    del selector._fit_correlation_mode
    np.testing.assert_array_equal(selector.transform(X), selected)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_grouped_input_fails_before_variance_and_at_transform(invalid):
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    broken = X.copy()
    broken[:, -1] = invalid
    with pytest.raises(ValueError, match="finite_features"):
        selector.transform(broken, feature_ids=ids)
    with pytest.raises(ValueError, match="finite_features"):
        selector.fit_transform(broken, y, feature_ids=ids, n_final_features=3)


def test_mutated_invalid_mode_cannot_silently_refit_legacy():
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    selector.correlation_mode = "typo"
    with pytest.raises(ValueError, match="mode_must_be"):
        selector.fit_transform(X, y)
    assert selector.get_selection_result() is None


@pytest.mark.parametrize(
    "name,value",
    [
        ("correlation_threshold", 0.8),
        ("correlation_block_size", 2),
        ("correlation_min_representatives", 3),
        ("correlation_min_class_count", 4),
        ("correlation_protected_feature_ids", ("alpha",)),
        ("problem_type", "regression"),
    ],
)
def test_mutated_grouped_policy_requires_refit(name, value):
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    setattr(selector, name, value)
    with pytest.raises(RuntimeError, match="policy_changed_requires_refit"):
        selector.transform(X, feature_ids=ids)


@pytest.mark.parametrize(
    "name,value",
    [
        ("correlation_block_size", 256.0),
        ("correlation_min_representatives", 2.0),
        ("correlation_min_class_count", 2.0),
    ],
)
def test_malformed_equal_valued_policy_does_not_match_fitted_policy(name, value):
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    setattr(selector, name, value)
    with pytest.raises(ValueError, match="must_be_integer"):
        selector.transform(X, feature_ids=ids)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64, np.float32])
def test_exact_raw_dtype_and_large_integer_replay(dtype):
    rng = np.random.default_rng(1729)
    X = (2**53 + rng.integers(1, 1000, (72, 6))).astype(dtype)
    if dtype == np.float32:
        X = rng.normal(size=(72, 6)).astype(dtype)
    y, ids = np.tile([0, 1, 2], 24), tuple("abcdef")
    selector = _selector()
    fitted, _ = selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)
    replayed = selector.transform(X, feature_ids=ids)
    assert replayed.dtype == fitted.dtype == dtype
    np.testing.assert_array_equal(replayed, fitted)


def test_late_failed_grouped_refit_publishes_no_model_or_success_evidence(monkeypatch):
    X, y, ids = _data()
    selector = _selector()
    selector.fit_transform(X, y, feature_ids=ids, n_final_features=3)

    def fail_plot(*args, **kwargs):
        raise RuntimeError("injected_plot_failure")

    monkeypatch.setattr(selector, "_build_feature_importance_figure", fail_plot)
    with pytest.raises(RuntimeError, match="injected_plot_failure"):
        selector.fit_transform(X + 1, y, feature_ids=ids, n_final_features=3)
    assert selector.get_selection_result() is None
    assert selector.get_feature_scores() is None
    assert selector._fit_correlation_mode is None
    assert selector._grouped_policy_ is None
    assert selector._grouped_input_feature_ids_ is None
    assert selector.correlation_prefilter_fit_ is None
    assert selector.mnpo_diagnostics_ == {}
    assert selector.get_feature_importance_plot() is None
    with pytest.raises(RuntimeError, match="not been fitted"):
        selector.transform(X, feature_ids=ids)
