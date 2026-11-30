"""Synthetic checks of train-only admission, predictors and fold-fitted state."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_internal_cv.py"
_spec = importlib.util.spec_from_file_location("bio_internal_cv", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_fixed_config_count_and_site_metadata_never_enters_feature_views():
    names = np.array(["PROT_ab1", "META_TG_a", "META_UT_a"])
    configs = pilot.configurations(names)
    assert len(configs) == 95
    assert sum(c["model"] in pilot.TREES for c in configs) == 18
    assert all(set(c["columns"]) <= {0, 1, 2} for c in configs)


def test_loader_accepts_only_training_file_and_rejects_metadata_predictor(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="only accepts"):
        pilot.load_training(tmp_path / "reserved.npz")  # Rejected before filesystem access.
    path = tmp_path / "train.npz"
    data = dict(X=np.arange(24).reshape(12, 2), y=np.tile([0, 1], 6),
                groups=np.repeat(np.arange(6), 2), feature_names=np.array(["PROT_ab1", "META_TG_a"]))
    np.savez(path, **data)
    monkeypatch.setattr(pilot, "EXPECTED_TRAIN_SHA256", pilot.shared.sha(path))
    X, _, groups, _ = pilot.load_training(path)
    assert X.shape == (12, 2) and groups.shape == (12,)
    data["feature_names"] = np.array(["PROT_ab1", "site_id"])
    np.savez(path, **data)
    monkeypatch.setattr(pilot, "EXPECTED_TRAIN_SHA256", pilot.shared.sha(path))
    with pytest.raises(ValueError, match="metadata cannot enter"):
        pilot.load_training(path)


def test_small_sample_tree_override_is_local_and_hgb_has_no_hidden_validation():
    X, y = np.arange(24).reshape(12, 2), np.tile([0, 1], 6)
    assert not pilot.SklearnBackend(candidate_names=("rf",), allow_tree_models=True)._tree_allowed(X)
    assert pilot.ExploratoryTreeBackend(candidate_names=("rf",), allow_tree_models=True)._tree_allowed(X)
    spec = dict(model="hist_gradient_boosting", k=2, log_columns=[])
    model = pilot.make_model(spec, X, y)
    assert model.named_steps["classifier"].early_stopping is False


def test_validation_values_do_not_change_training_imputation_or_log_floor():
    X = np.array([[2., 1.], [4., np.nan], [8., 3.], [16., 4.], [32., 5.], [64., 6.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    spec = dict(model="lr", k=2, log_columns=[0])
    model = pilot.make_model(spec, X, y).fit(X, y)
    floors = model.named_steps["assay"].floor_.copy()
    medians = model.named_steps["impute"].statistics_.copy()
    model.predict_proba(np.array([[.00001, -10000.], [100000., np.nan]]))
    np.testing.assert_array_equal(model.named_steps["assay"].floor_, floors)
    np.testing.assert_array_equal(model.named_steps["impute"].statistics_, medians)
