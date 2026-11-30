import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_ipf as pilot


def fixture():
    rng = np.random.default_rng(84)
    names = tuple(
        f"{prefix}{i}"
        for prefix in ("PROT_ab", "META_TG_", "META_UT_")
        for i in range(12)
    )
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = np.abs(rng.normal(size=(60, len(names) + len(clinical_names)))) + 0.01
    return X, np.tile([0, 1], 30), names, clinical_names


def test_all_assays_and_block_factors_survive_clinical_encoding():
    X, y, names, clinical_names = fixture()
    model = pilot.IPFClinicalClassifier(
        names, clinical_names, C=0.1, factors=(1.0, 2.0, 3.0, 0.5)
    ).fit(X, y)
    assert model.block_widths_[:3] == [12] * 3
    native = model.classifier_
    for block, factor in zip(native.blocks_, (1.0, 2.0, 3.0, 0.5), strict=True):
        np.testing.assert_array_equal(native.feature_penalty_factors_[block], factor)
    assert np.isfinite(model.decision_function(X[:2])).all()
    assert native.converged_


def test_nonconverged_model_cannot_be_scored_as_success(monkeypatch):
    X, y, names, clinical_names = fixture()
    original = pilot.BlockPenaltyLogisticClassifier.fit

    def fit(self, X, y):
        original(self, X, y)
        self.converged_ = False
        return self

    monkeypatch.setattr(pilot.BlockPenaltyLogisticClassifier, "fit", fit)
    with pytest.raises(RuntimeError, match="did not converge"):
        pilot.IPFClinicalClassifier(names, clinical_names, C=0.1).fit(X, y)


def test_nine_fixed_profiles_with_uniform_control():
    configs = pilot.configurations()
    assert len(configs) == len({c["id"] for c in configs}) == 9
    assert {c["C"] for c in configs} == {0.1, 1.0, 10.0}
    assert pilot.FACTORS["uniform"] == (1.0, 1.0, 1.0, 1.0)


def test_blend_converts_logistic_margin_and_rejects_row_mismatch():
    import explore_bioendocar_ipf_blend as blend

    row = {
        "status": "complete",
        "config": "ipf",
        "fold": 0,
        "score_kind": "logistic_margin",
        "scores": [0.0, np.log(3)],
        "validation_rows": [4, 7],
    }
    kwargs = {
        "config": "ipf",
        "fold": 0,
        "validation": np.array([4, 7]),
        "kind": "logistic_margin",
    }
    np.testing.assert_allclose(blend.probability(row, **kwargs), [0.5, 0.75])
    with pytest.raises(ValueError, match="validation rows"):
        blend.probability(row, **{**kwargs, "validation": np.array([7, 4])})


def test_chemical_blend_is_opt_in_and_preserves_ipf_source():
    import explore_bioendocar_ipf_blend as blend

    original, augmented = blend.source_profiles(), blend.source_profiles(True)
    assert original[0][0].name == "internal_clinical_hgb_v2"
    assert original[0][1] == blend.HGB
    assert augmented[0][0].name == "internal_chemical_classes_v1"
    assert augmented[0][1] == "union__shallow"
    assert original[1] == augmented[1]
    assert original[0][2] == augmented[0][2] == "native_probability"
