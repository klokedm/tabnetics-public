import sys
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_classifiers as pilot


@pytest.mark.parametrize("name", pilot.MODELS + pilot.NONLINEAR_MODELS)
def test_native_models_and_continuous_scores(name):
    rng = np.random.default_rng(132)
    names = tuple(f"PROT_ab{i}" for i in range(30))
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = rng.normal(size=(44, len(names) + len(clinical_names)))
    y = np.tile([0, 1], 22)
    X[:, 0] += 3 * y
    with threadpool_limits(limits=1):
        model = pilot.fit_model({"model": name, "k": 20}, X, y, names, clinical_names)
        scores, kind = pilot.score_model(model, X, name)
    assert np.isfinite(scores).all()
    assert len(np.unique(scores)) > 2
    assert model.named_steps["features"].assay_width_ == 20
    if name == "pls_da_classifier":
        np.testing.assert_array_equal((scores > 0).astype(int), model.predict(X))
        assert kind == "uncalibrated_pls_latent_margin"
    if name in ("hdrda", "spls_da_classifier"):
        assert kind == "score_derived_probability"


def test_grid_is_twenty_fixed_profiles():
    configs = pilot.configurations()
    assert len(configs) == len({c["id"] for c in configs}) == 20
    assert {c["k"] for c in configs} == {20, 100}


def test_nonlinear_lane_is_explicit_and_disjoint():
    original = pilot.configurations()
    nonlinear = pilot.configurations(nonlinear=True)
    assert len(nonlinear) == 8
    assert {c["id"] for c in original}.isdisjoint(c["id"] for c in nonlinear)
    assert {c["model"] for c in nonlinear} == {"rf", "catboost", "svm_rbf", "xgb"}
