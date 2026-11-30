import sys
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_ipf_hgb as pilot


def fixture():
    rng = np.random.default_rng(35)
    names = tuple(
        f"{prefix}{i}"
        for prefix in ("PROT_ab", "META_TG_", "META_UT_")
        for i in range(12)
    )
    clinical_names = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = np.abs(rng.normal(size=(60, len(names) + len(clinical_names)))) + 0.01
    return X, np.tile([0, 1], 30), names, clinical_names


def test_clinical_bypass_union_mapping_and_inductive_inference():
    X, y, names, clinical_names = fixture()
    views = pilot.AssaySelectionViews(names, clinical_names).fit(X, y)
    np.testing.assert_array_equal(
        views.assay_indices_["union"],
        np.union1d(views.assay_indices_["anova20"], views.assay_indices_["ipf"]),
    )
    n_clinical = len(views.clinical_indices_)
    for view in ("ipf", "union"):
        assert (
            views.transform(X, view).shape[1]
            == len(views.assay_indices_[view]) + n_clinical
        )
    np.testing.assert_array_equal(
        views.transform(X, "ipf")[:, -n_clinical:],
        views.transform(X, "union")[:, -n_clinical:],
    )
    medians = views.ipf_.classifier_.imputer_.statistics_.copy()
    indices = views.assay_indices_["ipf"].copy()
    probes = X[:2].copy()
    probes[:, 0] = 1e10
    views.transform(probes, "union")
    np.testing.assert_array_equal(views.ipf_.classifier_.imputer_.statistics_, medians)
    np.testing.assert_array_equal(views.assay_indices_["ipf"], indices)
    # A clinical-only model is valid when sparse selection retains no assay.
    views.assay_indices_["ipf"] = np.array([], dtype=int)
    assert views.transform(X, "ipf").shape[1] == n_clinical


def test_anova_control_matches_existing_preprocessing_and_original_mapping():
    X, y, names, clinical_names = fixture()
    X[:, 3] = 2.0  # force variance removal to exercise original-column mapping
    views = pilot.AssaySelectionViews(names, clinical_names).fit(X, y)
    features = pilot.clinical.ClinicalAssayFeatures(
        names, clinical_names, pilot.clinical.clinical_export.CORE_FIELDS, 20
    )
    direct = Pipeline([("features", features), ("scale", StandardScaler())]).fit(X, y)
    np.testing.assert_array_equal(views.transform(X, "anova20"), direct.transform(X))
    assert 3 not in views.assay_indices_["anova20"]
    raw = features.assay_.named_steps["median"].transform(
        features.assay_.named_steps["assay"].transform(X[:, : len(names)])
    )
    np.testing.assert_array_equal(
        raw[:, views.assay_indices_["anova20"]],
        features.assay_.transform(X[:, : len(names)]),
    )


def test_six_fixed_profiles_and_capacity_parameters():
    assert len(pilot.configurations()) == 6
    X = np.ones((40, 25))
    y = np.tile([0, 1], 20)
    original = pilot.classifier("original", X, y).get_params()
    shallow = pilot.classifier("shallow", X, y).get_params()
    changes = {k for k in original if original[k] != shallow[k]}
    # The registry's original model already uses L2=1.
    assert changes == {"min_samples_leaf", "max_depth"}
    assert original["l2_regularization"] == 1
    assert (
        shallow["min_samples_leaf"] == 5
        and shallow["max_depth"] == 2
        and shallow["l2_regularization"] == 1
    )
    assert not original["early_stopping"] and not shallow["early_stopping"]
