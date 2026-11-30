"""CPU-only checks of the exploratory runner; no GPU model fits."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("bio_tabicl_pilot", ROOT / "scripts/validation/explore_bioendocar_tabicl.py")
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_small_sample_override_is_explicit_and_keeps_other_adapter_methods():
    adapter = pilot.load_adapter(ROOT / "core/src/tabnetics/classification/tabiclv2.py")
    normal = pilot.make_classifier(adapter, "unused", False)
    with pytest.raises(adapter.TabICLv2AvailabilityError):
        normal._validate_limits(n_rows=114, n_features=20)
    small = pilot.make_classifier(adapter, "unused", True)
    small._validate_limits(n_rows=114, n_features=20)
    assert small.min_train_rows == 1
    assert type(small).fit is adapter.TabICLv2Classifier.fit
    assert type(small).predict_proba is adapter.TabICLv2Classifier.predict_proba
    for n, p in [(0, 20), (114, 0), (114, 2001), (100001, 20)]:
        with pytest.raises(adapter.TabICLv2ContractError):
            small._validate_limits(n_rows=n, n_features=p)


def test_assay_transform_preserves_signed_proteins_and_train_only_floors():
    train = np.array([[-3., 2.], [4., 8.], [-1., np.nan]])
    transform = pilot.AssayLog((1,)).fit(train)
    heldout = np.array([[-8., 0.], [9., 1024.]])
    np.testing.assert_array_equal(transform.transform(heldout)[:, 0], heldout[:, 0])
    np.testing.assert_allclose(transform.transform(heldout)[:, 1], [0., 10.])
    np.testing.assert_array_equal(transform.floor_, [1.])


def test_input_rejects_patient_identifiers_and_nonunicode_names(tmp_path):
    data = dict(X=np.arange(24).reshape(12, 2), y=np.tile([0, 1], 6),
                groups=np.repeat(np.arange(6), 2), feature_names=np.array(["PROT_ab1", "META_TG_a"]))
    path = tmp_path / "input.npz"
    np.savez(path, **data)
    assert pilot.load_input(path)[0].shape == (12, 2)
    np.savez(path, **data, patient_keys=np.arange(12))
    with pytest.raises(ValueError, match="no patient IDs"):
        pilot.load_input(path)
    data["feature_names"] = data["feature_names"].astype(object)
    np.savez(path, **data)
    with pytest.raises(ValueError):
        pilot.load_input(path)


def test_incomplete_or_failed_folds_do_not_produce_full_cohort_auc():
    config = pilot.CONFIGURATIONS[0]["id"]
    result = pilot.aggregate([dict(config=config, fold=0, status="failed")], np.array([0, 1]))
    assert not result[config]["complete"]
    assert result[config]["failed_folds"] == 1
    assert "pair_weighted_auc" not in result[config]


def test_training_cv_uses_five_folds_without_six_site_completeness_assumption():
    config = pilot.CONFIGURATIONS[0]["id"]
    y = np.tile([0, 1], 5)
    rows = [dict(config=config, fold=i, status="complete", site=None, n_train=8,
                 n_test=2, n0=1, n1=1, pairs=1, auc=1., test_rows=[2*i, 2*i+1],
                 probabilities=[.1, .9]) for i in range(5)]
    assert not pilot.aggregate(rows, y)[config]["complete"]
    actual = pilot.aggregate(rows, y, expected_folds=5)[config]
    assert actual["complete"]
    assert actual["pooled_probability_auc"] == 1.
