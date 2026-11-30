"""Spies verify both validation boundaries without fitting a neural network."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_tabm.py"
_spec = importlib.util.spec_from_file_location("bio_official_tabm", _path)
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)


def test_feature_selector_sees_only_inner_training_values_and_labels(monkeypatch):
    X = np.arange(60).reshape(30, 2).astype(float)
    y = np.tile([0, 1], 15)
    inner_train, inner_validation = np.arange(16), np.arange(16, 20)
    outer_validation = np.arange(20, 30)
    seen = []

    class TransformSpy:
        def fit_transform(self, X, y):
            seen.append((X.copy(), y.copy()))
            return X

        def transform(self, X):
            return X

    monkeypatch.setattr(pilot, "train_test_split", lambda *a, **kw: (inner_train, inner_validation))
    monkeypatch.setattr(pilot.views, "preprocessing", lambda *a: (np.array([0, 1]), TransformSpy()))
    prepared = pilot.prepare_fold({}, X, y, np.array(["PROT_ab1", "PROT_ab2"]), np.arange(20), outer_validation)
    np.testing.assert_array_equal(seen[0][0], X[inner_train])
    np.testing.assert_array_equal(seen[0][1], y[inner_train])
    changed = y.copy()
    changed[16:] = 1 - changed[16:]
    pilot.prepare_fold({}, X, changed, np.array(["PROT_ab1", "PROT_ab2"]), np.arange(20), outer_validation)
    np.testing.assert_array_equal(seen[1][1], seen[0][1])
    np.testing.assert_array_equal(prepared["val_idxs"], np.arange(16, 20))
    np.testing.assert_array_equal(prepared["X_outer"], X[outer_validation])


def test_actual_official_interface_excludes_val_idxs_from_gradient_train(monkeypatch):
    pytest.importorskip("pytabkit")
    from pytabkit.models.alg_interfaces.tabm_interface import TabMSubSplitInterface
    seen = {}

    def fit_spy(self, ds, idxs_list, *args, **kwargs):
        seen["train"] = idxs_list[0].train_idxs[0].numpy().copy()
        seen["validation"] = idxs_list[0].val_idxs[0].numpy().copy()
        seen["n"] = ds.n_samples
        return None

    monkeypatch.setattr(TabMSubSplitInterface, "fit", fit_spy)
    X, y = np.arange(40).reshape(20, 2).astype(float), np.tile([0, 1], 10)
    classifier = pilot.make_classifier(X[:16], y[:16])
    classifier.fit(X, y, val_idxs=np.arange(16, 20))
    np.testing.assert_array_equal(seen["train"], np.arange(16))
    np.testing.assert_array_equal(seen["validation"], np.arange(16, 20))
    assert seen["n"] == 20 and not set(seen["train"]) & set(seen["validation"])


def test_registry_returns_official_class_with_every_exact_frozen_setting():
    pytest.importorskip("pytabkit")
    X, y = np.arange(40).reshape(20, 2).astype(float), np.tile([0, 1], 10)
    classifier = pilot.make_classifier(X, y)
    assert type(classifier).__module__ == "pytabkit.models.sklearn.sklearn_interfaces"
    assert type(classifier).__name__ == "TabM_D_Classifier"
    params = classifier.get_params()
    assert {key: params[key] for key in pilot.PARAMETERS} == pilot.PARAMETERS
    assert len(pilot.views.CONFIGURATIONS) == 4


def test_fit_receives_only_inner_rows_and_predict_receives_only_outer(monkeypatch):
    seen = {}

    class ModelSpy:
        classes_ = np.array([0, 1])

        def fit(self, X, y, val_idxs):
            seen.update(fit_X=X.copy(), fit_y=y.copy(), val_idxs=val_idxs.copy())
            return self

        def predict_proba(self, X):
            seen["predict_X"] = X.copy()
            return np.tile([.4, .6], (len(X), 1))

    def factory(X, y):
        seen.update(build_X=X.copy(), build_y=y.copy())
        return ModelSpy()

    monkeypatch.setattr(pilot, "make_classifier", factory)
    prepared = dict(X_fit=np.arange(40).reshape(20, 2), y_fit=np.tile([0, 1], 10),
                    val_idxs=np.arange(16, 20), X_outer=np.array([[101., 102.], [103., 104.]]),
                    inner_train=np.arange(16))
    score, kind = pilot.fit_predict(prepared)
    np.testing.assert_array_equal(seen["build_X"], prepared["X_fit"][:16])
    np.testing.assert_array_equal(seen["fit_X"], prepared["X_fit"])
    np.testing.assert_array_equal(seen["predict_X"], prepared["X_outer"])
    assert kind == "native_probability" and score.tolist() == [.6, .6]
