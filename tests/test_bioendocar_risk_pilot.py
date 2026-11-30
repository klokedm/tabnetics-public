"""Behavioral checks for the opt-in BioEndoCar exploration runner."""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_risk.py"
_spec = importlib.util.spec_from_file_location("bio_risk_pilot", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)
_panel_spec = importlib.util.spec_from_file_location("bio_risk_panels", _path.with_name("explore_bioendocar_panels.py"))
panels = importlib.util.module_from_spec(_panel_spec)
with patch.dict("sys.modules", {"explore_bioendocar_risk": pilot}):
    _panel_spec.loader.exec_module(panels)


def test_assay_transform_is_inductive_and_preserves_signed_proteins():
    train = np.array([[-3., 2.], [4., 8.], [-1., np.nan]])
    transformer = pilot.AssayLog((1,)).fit(train)
    test = np.array([[-5., 0.], [10., 1024.]])
    batch = transformer.transform(test)
    assert np.array_equal(batch[:, 0], test[:, 0])
    np.testing.assert_allclose(batch[0], transformer.transform(test[:1])[0])
    np.testing.assert_allclose(batch[:, 1], [0., 10.])
    np.testing.assert_allclose(transformer.floor_, [1.])
    assert np.isnan(transformer.transform(train)[2, 1])


def test_outer_and_inner_site_boundaries_and_complete_coverage():
    groups = np.repeat(["a", "b", "c", "d"], 6)
    y = np.tile([0, 1, 0, 1, 0, 1], 4)
    seen = np.zeros(len(y), int)
    for tr, te in pilot.site_splits(y, groups):
        assert not set(groups[tr]) & set(groups[te])
        seen[te] += 1
        for a, b in pilot.site_splits(y[tr], groups[tr]):
            assert not set(groups[tr[a]]) & set(groups[tr[b]])
            assert not set(tr[a]) & set(te)
            assert not set(tr[b]) & set(te)
    assert np.all(seen == 1)


def test_auc_selection_uses_inner_evidence_and_stable_ties():
    rows = [dict(candidate="high_outer", status="complete", inner_auc=.51, outer_auc=1.),
            dict(candidate="low_outer", status="complete", inner_auc=.80, outer_auc=.40),
            dict(candidate="failed", status="failed", inner_auc=.99, outer_auc=1.)]
    assert pilot.choose_inner(rows) == "low_outer"
    rows[0]["inner_auc"] = .80
    assert pilot.choose_inner(rows[::-1]) == "high_outer"


def test_registry_ridge_exposes_continuous_risk1_score():
    X = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    spec = dict(model="ridge", log_columns=(), k="all")
    model = pilot.make_model(spec, X, y).fit(X, y)
    score = pilot.continuous_score(model, X)
    assert len(np.unique(score)) > 2
    assert roc_auc_score(y, score) == 1.


def test_panel_log_ratios_and_clinical_values_use_separate_scales():
    X = np.full((3, len(panels.PANEL) + len(panels.CLINICAL)), 2.)
    X[:, panels.PANEL.index("His")] = 8.
    X[:, len(panels.PANEL)] = [40., 50., 60.]
    transform = panels.PanelFeatures(True, True).fit(X)
    actual = transform.transform(X)
    np.testing.assert_allclose(actual[:, len(panels.PANEL)], 2.)  # log2(His/Trp)
    np.testing.assert_allclose(actual[:, -len(panels.CLINICAL)], [40., 50., 60.])
    np.testing.assert_allclose(transform.transform(X[:1]), actual[:1])


def test_fusion_rejects_mismatched_patient_order():
    left = [dict(fold=0, test_rows=[0, 1], percentiles=[.1, .9])]
    right = [dict(fold=0, test_rows=[1, 0], percentiles=[.9, .1])]
    with pytest.raises(ValueError, match="patient order mismatch"):
        panels.fusion("mismatched", [left, right], np.array([0, 1]))
