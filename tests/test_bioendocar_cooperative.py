import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_cooperative as pilot


def test_blocks_and_clinical_bypass_are_fitted_on_training_only():
    rng = np.random.default_rng(12)
    names = tuple(
        f"{prefix}{i}"
        for prefix in ("PROT_ab", "META_TG_", "META_UT_")
        for i in range(22)
    )
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = np.abs(rng.normal(size=(40, len(names) + len(clinical_names)))) + 0.01
    y = np.tile([0, 1], 20)
    for k in (None, 20):
        model = pilot.CooperativeClinicalClassifier(
            names, clinical_names, per_block_k=k
        ).fit(X, y)
        assert model.block_widths_[:3] == [22 if k is None else 20] * 3
        clinical_width = model.clinical_.transform(X[:, len(names) :]).shape[1]
        assert model.block_widths_[-1] == clinical_width
        medians = model.classifier_.imputer_.statistics_.copy()
        heldout = X[:2].copy()
        heldout[:, : len(names)] = 1e12
        scores = model.decision_function(heldout)
        assert np.isfinite(scores).all()
        np.testing.assert_array_equal(model.classifier_.imputer_.statistics_, medians)


def test_profile_grid_contains_both_endpoint_controls():
    configs = pilot.configurations()
    assert len(configs) == len({c["id"] for c in configs}) == 18
    assert {c["rho"] for c in configs} == {0.0, 0.5, 1.0}
    assert {c["per_block_k"] for c in configs} == {None, 20}
