import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_chemical_classes as pilot


def test_exact_annotation_identity_and_column_permutation(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text(
        "exported_feature,analyte,plates_found,consistent_analyte\n"
        "META_TG_A.2,x,6,True\nMETA_TG_B,y,6,True\n"
        "META_TG_A,z,6,True\n"
    )
    names = ("META_TG_B", "PROT_A", "META_TG_A", "META_TG_A.2")
    assert pilot.chemical_groups(names, path) == {"A": [2, 3], "B": [0]}
    with pytest.raises(ValueError, match="match exactly"):
        pilot.chemical_groups(names[:-1], path)
    with pytest.raises(ValueError, match="Duplicate"):
        pilot.chemical_groups(names + names[:1], path)
    path.write_text(path.read_text().replace("6,True", "5,True"))
    with pytest.raises(ValueError, match="six-plate"):
        pilot.chemical_groups(names, path)


def test_group_means_match_manual_and_inference_is_inductive():
    X = np.array(
        [[2.0, 100.0, 8.0], [4.0, 200.0, np.nan], [8.0, 400.0, 2.0], [16.0, 800.0, 4.0]]
    )
    model = pilot.ChemicalClassMeans({"A": [2, 0], "B": [1]}).fit(X)
    expected = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(np.log2(X))
    )
    np.testing.assert_allclose(
        model.transform(X),
        np.column_stack([expected[:, [2, 0]].mean(axis=1), expected[:, 1]]),
    )
    before = model.pipeline_.named_steps["scale"].mean_.copy()
    probe = np.array([[0.0, 1e12, np.nan], [1e9, 0.0, 1e-12]])
    np.testing.assert_allclose(model.transform(probe)[:1], model.transform(probe[:1]))
    np.testing.assert_array_equal(before, model.pipeline_.named_steps["scale"].mean_)
    assert np.isfinite(model.transform(probe)).all()


def test_clinical_bypass_and_fixed_views():
    rng = np.random.default_rng(13)
    names = tuple(f"PROT_{i}" for i in range(25)) + ("META_TG_A", "META_TG_A.1")
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = rng.uniform(1, 5, size=(40, len(names) + len(clinical_names)))
    views = pilot.ChemicalViews(names, clinical_names, {"A": [25, 26]}).fit(
        X, np.tile([0, 1], 20)
    )
    control, means, union = (
        views.transform(X, v) for v in ("anova20", "classes", "union")
    )
    width = views.clinical_width_
    np.testing.assert_array_equal(means[:, -width:], control[:, -width:])
    np.testing.assert_array_equal(union[:, :-1], control)
    np.testing.assert_array_equal(union[:, -1], means[:, 0])
    assert means.shape[1] == 1 + width
    assert len(pilot.configurations()) == 6
