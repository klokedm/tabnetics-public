"""Clinical timing is owner-confirmed; tests cover numerical model boundaries."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_clinical.py"
_spec = importlib.util.spec_from_file_location("bio_clinical_pilot", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def fixture():
    names = pilot.clinical_export.CLINICAL_FIELDS
    clinical = np.tile(np.arange(len(names), dtype=float), (12, 1))
    clinical[:, names.index("AGE")] = np.arange(12) + 40.
    clinical[0, names.index("BMI")] = np.nan
    for name in pilot.clinical_export.CATEGORICAL_FIELDS:
        clinical[:, names.index(name)] = np.tile([0., 1., 2.], 4)
    assays = np.column_stack([np.arange(12)-6., 2.**np.arange(12), np.arange(12)**2 + 1.])
    return np.column_stack([assays, clinical]), np.tile([0, 1], 6), ("PROT_ab1", "META_TG_a", "META_UT_a"), names


def test_clinical_features_bypass_assay_selection_and_codes_are_one_hot():
    X, y, assays, names = fixture()
    a = pilot.ClinicalAssayFeatures(assays, names, names, assay_k=1).fit(X, y)
    b = pilot.ClinicalAssayFeatures(assays, names, names, assay_k=2).fit(X, y)
    assert a.clinical_width_ == b.clinical_width_
    assert a.transform(X).shape[1] == 1 + a.clinical_width_
    assert b.transform(X).shape[1] == 2 + a.clinical_width_
    np.testing.assert_array_equal(a.transform(X)[:, 1:], b.transform(X)[:, 2:])
    encoder = a.clinical_.named_transformers_["categorical"].named_steps["encode"]
    assert len(encoder.categories_) == 2
    for values in encoder.categories_:
        np.testing.assert_array_equal(values, [0., 1., 2.])
    heldout = X[:1].copy()
    for name in pilot.clinical_export.CATEGORICAL_FIELDS:
        heldout[:, len(assays)+names.index(name)] = 99.
    transformed = a.clinical_.transform(heldout[:, len(assays):])
    np.testing.assert_array_equal(transformed[:, -6:], np.zeros((1, 6)))


def test_validation_extremes_do_not_refit_clinical_or_assay_preprocessing():
    X, y, assays, names = fixture()
    model = pilot.ClinicalAssayFeatures(assays, names, names, assay_k=2).fit(X, y)
    imputer = model.clinical_.named_transformers_["numeric"].named_steps["impute"]
    medians, floors = imputer.statistics_.copy(), model.assay_.named_steps["assay"].floor_.copy()
    heldout = X[:2].copy()
    heldout[:, 1] = [1e-20, 1e20]
    heldout[:, len(assays)+names.index("AGE")] = [-1000., 10000.]
    model.transform(heldout)
    np.testing.assert_array_equal(imputer.statistics_, medians)
    np.testing.assert_array_equal(model.assay_.named_steps["assay"].floor_, floors)


def test_clinical_preprocessor_does_not_receive_labels(monkeypatch):
    X, y, assays, names = fixture()
    seen = []

    class ClinicalSpy:
        def fit_transform(self, values):  # Passing y would fail this contract.
            seen.append(values.copy())
            return values[:, :2]

        def transform(self, values):
            return values[:, :2]

    monkeypatch.setattr(pilot, "clinical_preprocessor", lambda *args: ClinicalSpy())
    model = pilot.ClinicalAssayFeatures(assays, names, names, assay_k=1).fit(X, y)
    np.testing.assert_array_equal(seen[0], X[:, len(assays):])
    assert model.assay_.named_steps["anova"].scores_.shape == (len(assays),)


def test_fixed_blend_requires_exact_source_rows_and_training_identity(tmp_path):
    y, groups = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1]), np.zeros(10)
    folds, rows = [], []
    (tmp_path / "jobs").mkdir()
    for fold in range(5):
        validation = np.array([2*fold, 2*fold+1])
        folds.append((np.setdiff1d(np.arange(10), validation), validation))
        common = dict(fold=fold, status="complete", score_kind="native_probability", validation_rows=validation.tolist(), scores=[.2, .8], auc=1.)
        rows.append(dict(config="clinical21__lr", **common))
        prior = dict(config=pilot.BASELINE, **common, identity=dict(train_sha256=pilot.internal.EXPECTED_TRAIN_SHA256, seed=pilot.shared.SEED))
        (tmp_path / "jobs" / f"{pilot.BASELINE}__{fold}.json").write_text(json.dumps(prior))
    summary, blend_rows = pilot.fixed_blend(rows, y, groups, folds, tmp_path)
    assert summary["oof_auc"] == 1. and summary["new_model_fits"] == 0
    assert blend_rows[0]["scores"] == [.2, .8]
    path = tmp_path / "jobs" / f"{pilot.BASELINE}__0.json"
    prior = json.loads(path.read_text()); prior["identity"]["train_sha256"] = "wrong"
    path.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="different frozen training"):
        pilot.fixed_blend(rows, y, groups, folds, tmp_path)
    rows[0]["validation_rows"] = [1, 0]
    with pytest.raises(ValueError, match="row alignment"):
        pilot.aligned_probability(rows[0], 0, np.array([0, 1]), required_config="clinical21__lr")


def test_exact_eighteen_profiles():
    configs = pilot.configurations()
    assert len(configs) == 18 and len({c["id"] for c in configs}) == 18
    assert {c["clinical_set"] for c in configs} == {"clinical7", "clinical21"}
    assert {c["assay_k"] for c in configs} == {None, 20, 100}
    assert {c["model"] for c in configs} == {"lr", "dlda", "hist_gradient_boosting"}
