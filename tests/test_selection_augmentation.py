"""Post-selection classical augmentation (default on in the DFFS pipeline, 2026-10-03)."""
import numpy as np
import pytest

from tabnetics.feature_selection.selection_augmentation import augment_selection


def planted(n=120, p=60, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = (X[:, :6].sum(axis=1) + 0.5 * rng.normal(size=n) > 0).astype(int)
    return X, y


def test_admits_informative_features_missing_from_core():
    X, y = planted()
    additions, diag = augment_selection(X, y, core=(0, 1, 2), ranker="mrmr_jmi", budget=5, seed=1)
    assert diag["applied"] and 0 < len(additions) <= 5
    assert not set(additions) & {0, 1, 2}
    assert set(additions) & {3, 4, 5}  # at least one planted driver the core missed


def test_fails_safe_and_respects_disabled_budget():
    X, y = planted()
    assert augment_selection(X, y, core=(0, 1), budget=0)[0] == ()
    y_bad = np.zeros(len(y), dtype=int)
    y_bad[0] = 1  # single-member class: stratified views impossible
    additions, diag = augment_selection(X, y_bad, core=(0, 1), budget=5)
    assert additions == () and not diag["applied"] and diag["reason"]
    additions, diag = augment_selection(X, y, core=(0,), ranker="unknown")
    assert additions == () and "unsupported" in diag["reason"]


def test_feature_selector_default_off_and_augments_when_enabled():
    from tabnetics.feature_selection.base import FeatureSelector
    X, y = planted(n=100, p=40)
    kwargs = dict(random_state=3, enabled_methods=["anova_f", "mutual_information"], selection_strategy="legacy_voting")
    base = FeatureSelector(**kwargs)
    base.fit_transform(X, y, n_final_features=4)
    assert len(base.get_selected_features_indices()) == 4
    assert base.augmentation_diagnostics_["applied"] is False
    aug = FeatureSelector(**kwargs)
    aug.augmentation_ranker = "mrmr_jmi"
    aug.augmentation_budget = 5
    aug.fit_transform(X, y, n_final_features=4)
    selected = list(aug.get_selected_features_indices())
    assert selected[:4] == list(base.get_selected_features_indices())
    assert aug.augmentation_diagnostics_["applied"] and 4 <= len(selected) <= 9
    assert aug.transform(X).shape[1] == len(selected)


def test_pipeline_default_enables_mrmr_jmi_augmentation():
    from tabnetics.pipeline.pipeline import DFFSConfig
    config = DFFSConfig()
    assert config.fs_augmentation_ranker == "mrmr_jmi" and config.fs_augmentation_budget == 10
    assert config.fs_augmentation_positive_only is False


def test_positive_jmi_stops_before_zero_or_negative_proposals():
    from tabnetics.feature_selection.augmentation_slot import jmi_admit

    y = np.tile([0, 1], 32)
    # Feature 1 duplicates the core and has negative net JMI. Constant
    # feature 2 ties zero, and independent feature 3 has positive rank.
    X = np.column_stack([y, y, np.zeros(len(y)), np.tile([0, 0, 1, 1], 16)])
    args = dict(protected_core=[0], proposals=[1, 2, 3], real_rank=[1., 0., 0., 1.], budget=3)
    replay, _ = jmi_admit(X, y, **args)
    positive, ledger = jmi_admit(X, y, **args, positive_only=True)
    assert replay == (3, 2, 1)
    assert positive == (3,) and ledger[0]["criterion"] > 0


@pytest.mark.parametrize("policy", ["group", "stratified_group", "blocked_temporal", "supplied"])
def test_slot_skips_unsupported_resampling_before_generating_nulls(policy, monkeypatch):
    from tabnetics.feature_selection import classical_controls

    monkeypatch.setattr(classical_controls, "build_rank_evidence",
                        lambda *a, **kw: pytest.fail("constructed IID views for a structured policy"))
    X, y = planted()
    additions, diag = augment_selection(X, y, (0,), resampling_policy=policy)
    assert additions == ()
    assert diag["resampling_policy"] == policy and diag["reason"] == "unsupported_resampling_policy"


def test_grouped_column_filter_reports_distinct_skip():
    from tabnetics.feature_selection.base import FeatureSelector

    X, y = planted(n=84, p=14)
    selector = FeatureSelector(random_state=9, enabled_methods=("anova_f",), correlation_mode="grouped",
                               selection_strategy="legacy_voting")
    selector.augmentation_ranker = "anova_f"
    selector.fit_transform(X, y, n_final_features=3, feature_ids=tuple(f"f{i}" for i in range(X.shape[1])))
    assert selector.augmentation_diagnostics_ == {"applied": False, "reason": "grouped_correlation"}
