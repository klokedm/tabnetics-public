import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import evaluate_bioendocar_holdout as pilot


def test_pairwise_auc_ties_and_bootstrap_are_reproducible():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.5, 0.7, 0.5, 0.6, 0.9])
    a = pilot.stratified_auc_interval(y, p, repetitions=1000, seed=7)
    b = pilot.stratified_auc_interval(y, p, repetitions=1000, seed=7)
    assert a == b
    assert abs(a["auc"] - roc_auc_score(y, p)) < 1e-12
    assert a["pairs"] == 9 and a["n0"] == 3 and a["n1"] == 3
    assert 0 <= a["ci95"][0] <= a["ci95"][1] <= 1


def test_perfect_and_reversed_scores_and_missing_class():
    y = np.array([0, 0, 1, 1])
    perfect = pilot.stratified_auc_interval(y, y, repetitions=100)
    reversed_scores = pilot.stratified_auc_interval(y, 1 - y, repetitions=100)
    assert perfect["auc"] == 1 and perfect["ci95"] == [1.0, 1.0]
    assert reversed_scores["auc"] == 0 and reversed_scores["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError, match="both binary classes"):
        pilot.stratified_auc_interval(np.zeros(4), y)


def test_dynamic_assay_helper_roundtrip(tmp_path):
    model = pilot.shared.AssayLog((0,)).fit(np.array([[1.0], [4.0]]))
    path = tmp_path / "helper.joblib"
    pilot.joblib.dump(model, path)
    restored = pilot.joblib.load(path)
    np.testing.assert_array_equal(model.transform([[2.0]]), restored.transform([[2.0]]))
