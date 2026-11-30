"""Verify the actual selector and clinical bypass, not only profile names."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_selectors as pilot


def test_native_selection_uses_training_labels_and_retains_transform():
    rng = np.random.default_rng(7)
    y = np.tile([0, 1], 25)
    X = rng.normal(size=(50, 25))
    X[:, 4] = 10 * y + rng.normal(0, 0.01, 50)
    selector = pilot.NativeSelection("wmw_auc", k=3).fit(X, y)
    assert 4 in selector.indices_
    assert selector.method_statuses_["wmw_auc"]
    before = selector.indices_.copy()
    heldout = rng.normal(1e6, 10, size=(2, 25))
    np.testing.assert_array_equal(selector.transform(heldout), heldout[:, before])
    np.testing.assert_array_equal(selector.indices_, before)


def test_clinical_fields_are_not_sent_to_selector(monkeypatch):
    seen = []
    original = pilot.NativeSelection.fit

    def fit(self, X, y):
        seen.append(X.shape)
        return original(self, X, y)

    monkeypatch.setattr(pilot.NativeSelection, "fit", fit)
    rng = np.random.default_rng(19)
    names = tuple(f"PROT_ab{i}" for i in range(24))
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = rng.normal(size=(40, 24 + len(clinical_names)))
    y = np.tile([0, 1], 20)
    features = pilot.SelectedClinicalFeatures(names, clinical_names, "wmw_auc").fit(
        X, y
    )
    assert seen == [(40, 24)]
    assert features.transform(X).shape[1] == 20 + features.clinical_width_
