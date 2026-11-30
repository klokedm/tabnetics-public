import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_chemical_pca as pilot


def test_pc_recovers_opposing_log_analytes_that_mean_cancels():
    z = np.linspace(-2, 2, 30)
    X = np.column_stack([2.0**z, 2.0**-z, 2.0 ** (2 * z), np.ones(30)])
    means = pilot.chemical.ChemicalClassMeans(
        {"opposed": [0, 1], "single": [2], "constant": [3]}
    ).fit(X)
    pcs = pilot.ChemicalClassPCs(means).fit(X)
    assert np.std(means.transform(X)[:, 0]) < 1e-12
    assert abs(np.corrcoef(pcs.transform(X)[:, 0], z)[0, 1]) > 0.999999
    assert abs(pcs.diagnostics_[0]["variance_fraction"] - 1) < 1e-12
    assert pcs.diagnostics_[0]["mixed_loading_signs"]
    np.testing.assert_allclose(
        pcs.transform(X)[:, 1], means.transform(X)[:, 1], atol=1e-12
    )
    assert pcs.models_[2] is None
    probe = X[:2].copy()
    probe[:, 3] = 100
    assert (pcs.transform(probe)[:, 2] == 0).all()
    assert pcs.nonsingletons_ == [0]


def test_projection_is_fixed_and_matches_manual_training_svd():
    rng = np.random.default_rng(16)
    X = rng.lognormal(size=(40, 5))
    means = pilot.chemical.ChemicalClassMeans({"A": [0, 2, 4], "B": [1, 3]}).fit(X)
    pcs = pilot.ChemicalClassPCs(means).fit(X)
    values = means.pipeline_.transform(X[:, means.columns_])[:, :3]
    centered = values - values.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    fitted = pcs.models_[0].components_[0]
    assert abs(np.dot(direction, fitted)) > 1 - 1e-12
    before = fitted.copy()
    probe = rng.lognormal(size=(3, 5))
    probe[1, 2] = np.nan
    np.testing.assert_allclose(pcs.transform(probe)[:1], pcs.transform(probe[:1]))
    np.testing.assert_array_equal(before, pcs.models_[0].components_[0])
    assert np.isfinite(pcs.transform(probe)).all()


def test_matched_control_and_no_duplicate_singleton_in_both():
    rng = np.random.default_rng(19)
    names = tuple(f"PROT_{i}" for i in range(24)) + (
        "META_TG_A",
        "META_TG_A.1",
        "META_TG_B",
    )
    clinical = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = rng.uniform(1, 5, size=(40, len(names) + len(clinical)))
    views = pilot.PCAViews(names, clinical, {"A": [24, 25], "B": [26]}).fit(
        X, np.tile([0, 1], 20)
    )
    control = views.base_.transform(X, "union")
    np.testing.assert_array_equal(views.transform(X, "means"), control)
    both = views.transform(X, "both")
    assert both.shape[1] == control.shape[1] + 1
    np.testing.assert_array_equal(both[:, :-1], control)
    np.testing.assert_array_equal(both[:, -1], views.pcs_.transform(X)[:, 0])
    assert views.transform(X, "pcs").shape == control.shape
    assert len(pilot.configurations()) == 6
