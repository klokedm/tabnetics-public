import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_ipf as ipf
import explore_bioendocar_relative as pilot


def test_relative_logs_remove_within_patient_scale_and_keep_other_columns():
    names = ("PROT_ab0", "META_TG_A", "META_TG_A.1", "META_TG_B", "META_UT_0")
    groups = {"A": [1, 2], "B": [3]}
    X = np.array(
        [
            [1.0, 2.0, 8.0, 3.0, 4.0],
            [2.0, 4.0, 2.0, 4.0, 5.0],
            [3.0, 8.0, 4.0, 5.0, 6.0],
        ]
    )
    relative = pilot.RelativeAssays(names, groups, True).fit(X)
    absolute = pilot.RelativeAssays(names, groups, False).fit(X)
    values = relative.transform(X)
    np.testing.assert_allclose(
        values[:, [1, 2]],
        np.log2(X[:, [1, 2]]) - np.log2(X[:, [1, 2]]).mean(axis=1, keepdims=True),
    )
    scaled = X.copy()
    scaled[:, [1, 2]] *= np.array([2.0, 4.0, 8.0])[:, None]
    np.testing.assert_allclose(relative.transform(scaled), values, atol=1e-12)
    np.testing.assert_array_equal(
        values[:, [0, 3, 4]], absolute.transform(X)[:, [0, 3, 4]]
    )
    np.testing.assert_allclose(values[:, [1, 2]].sum(axis=1), 0, atol=1e-12)


def test_imputation_is_train_fitted_and_inference_is_inductive():
    names = ("META_TG_A", "META_TG_A.1", "PROT_ab0")
    X = np.array([[1.0, 4.0, 1.0], [2.0, 8.0, 2.0], [4.0, 2.0, 3.0]])
    model = pilot.RelativeAssays(names, {"A": [0, 1]}, True).fit(X)
    before = model.pipeline_.named_steps["median"].statistics_.copy()
    probe = np.array([[np.nan, 0.0, 4.0], [1e9, 1e-9, 5.0]])
    np.testing.assert_array_equal(
        model.transform(probe)[:1], model.transform(probe[:1])
    )
    assert np.isfinite(model.transform(probe)).all()
    np.testing.assert_array_equal(
        before, model.pipeline_.named_steps["median"].statistics_
    )


def test_absolute_ipf_frontend_matches_existing_pipeline():
    rng = np.random.default_rng(23)
    names = tuple(
        f"{prefix}{i}"
        for prefix in ("PROT_ab", "META_TG_", "META_UT_")
        for i in range(10)
    )
    fields = pilot.clinical.clinical_export.CLINICAL_FIELDS
    X = rng.uniform(1, 5, size=(60, len(names) + len(fields)))
    X[0, 3] = np.nan
    X[2, 14] = 0
    y = np.tile([0, 1], 30)
    direct = ipf.IPFClinicalClassifier(
        names, fields, C=0.1, factors=(1.0, 1.0, 1.0, 0.5)
    ).fit(X, y)
    predicted, _ = pilot.fit_predict(
        X, y, X[:5], names, fields, {"A": list(range(10, 20))}, False, "ipf"
    )
    np.testing.assert_allclose(
        predicted, direct.predict_proba(X[:5])[:, 1], atol=1e-12, rtol=0
    )
