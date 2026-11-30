from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from tabnetics.classification import tabdpt as adapter


class FakeTabDPT:
    def __init__(self, **kwargs):
        import torch
        self.constructor = kwargs
        self.checkpoint_bytes = Path(kwargs["model_weight_path"]).read_bytes()
        torch.rand(2)
        self.bad_output = None

    def fit(self, X, y):
        import torch
        torch.rand(2)
        self.training_labels = y.copy()
        self.classes = np.unique(y)
        return None

    def predict_proba(self, X, **kwargs):
        import torch
        torch.rand(2)
        self.prediction_options = kwargs
        if self.bad_output is not None:
            return self.bad_output
        output = np.ones((X.shape[0], self.classes.size))
        output[:, 0] = 2
        return output / output.sum(axis=1, keepdims=True)


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    data = b"explicit fixture safetensor bytes"
    path = tmp_path / "weights.safetensors"
    path.write_bytes(data)
    monkeypatch.setattr(adapter, "TABDPT_CHECKPOINT_SIZE_BYTES", len(data))
    monkeypatch.setattr(adapter, "TABDPT_CHECKPOINT_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(adapter, "_load_upstream", lambda: (FakeTabDPT, torch))
    return path


def data():
    return np.arange(24, dtype=float).reshape(8, 3), np.array(["case", "control"] * 4)


def test_local_fit_mapping_clone_pickle_and_rng_preservation(fake_runtime):
    import torch
    X, y = data()
    model = adapter.TabDPTClassifier(fake_runtime, random_state=17)
    initial = torch.random.get_rng_state().clone()
    assert model.fit(X, y) is model
    assert torch.equal(initial, torch.random.get_rng_state())
    np.testing.assert_array_equal(model._estimator_.training_labels, [0, 1] * 4)
    np.testing.assert_array_equal(model.classes_, ["case", "control"])
    assert model.n_features_in_ == 3
    options = model._estimator_.constructor
    assert options["device"] == "cpu" and not options["compile"] and not options["use_flash"]
    assert options["model_weight_path"] != str(fake_runtime)
    assert not Path(options["model_weight_path"]).exists()
    probabilities = model.predict_proba(X[:3])
    assert torch.equal(initial, torch.random.get_rng_state())
    np.testing.assert_array_equal(model.predict(X[:3]), ["case"] * 3)
    np.testing.assert_array_equal(model.predict_proba(X[:3]), probabilities)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).predict_proba(X[:3]), probabilities)
    assert not hasattr(clone(model), "classes_")
    assert model.predict_proba(np.empty((0, 3))).shape == (0, 2)
    assert model.predict(np.empty((0, 3))).shape == (0,)


def test_tamper_fails_before_upstream_import(fake_runtime, monkeypatch):
    fake_runtime.write_bytes(b"x" * fake_runtime.stat().st_size)
    def forbidden():
        pytest.fail("optional upstream imported before checkpoint approval")
    monkeypatch.setattr(adapter, "_load_upstream", forbidden)
    with pytest.raises(adapter.TabDPTAvailabilityError, match="SHA-256"):
        adapter.TabDPTClassifier(fake_runtime).fit(*data())


def test_verified_snapshot_survives_source_replacement(fake_runtime, monkeypatch):
    import torch
    expected = fake_runtime.read_bytes()
    def replace_source():
        fake_runtime.write_bytes(b"replacement")
        return FakeTabDPT, torch
    monkeypatch.setattr(adapter, "_load_upstream", replace_source)
    model = adapter.TabDPTClassifier(fake_runtime).fit(*data())
    assert model._estimator_.checkpoint_bytes == expected


@pytest.mark.parametrize("path", [None, "/missing/tabdpt.safetensors"])
def test_missing_checkpoint_fails_without_upstream_import(path, monkeypatch):
    monkeypatch.setattr(adapter, "_load_upstream", lambda: pytest.fail("must not import"))
    with pytest.raises(adapter.TabDPTAvailabilityError):
        adapter.TabDPTClassifier(path).fit(*data())


def test_missing_or_wrong_version_dependency(monkeypatch):
    def absent(_):
        raise adapter.metadata.PackageNotFoundError("tabdpt")
    monkeypatch.setattr(adapter.metadata, "version", absent)
    with pytest.raises(adapter.TabDPTAvailabilityError, match="optional"):
        adapter._load_upstream()
    monkeypatch.setattr(adapter.metadata, "version", lambda _: "0.0.0")
    with pytest.raises(adapter.TabDPTAvailabilityError, match="Expected"):
        adapter._load_upstream()


@pytest.mark.parametrize("bad", [np.ones((3, 3)), np.array([[np.nan, 0]] * 3), np.array([[-.1, 1.1]] * 3), np.ones((3, 2))])
def test_invalid_upstream_probabilities_are_rejected(fake_runtime, bad):
    X, y = data()
    model = adapter.TabDPTClassifier(fake_runtime).fit(X, y)
    model._estimator_.bad_output = bad
    with pytest.raises(adapter.TabDPTContractError):
        model.predict_proba(X[:3])


def test_resource_feature_and_refit_contracts(fake_runtime):
    X, y = data()
    with pytest.raises(adapter.TabDPTContractError, match="resource"):
        adapter.TabDPTClassifier(fake_runtime, max_train_rows=4).fit(X, y)
    with pytest.raises(adapter.TabDPTContractError, match="cpu"):
        adapter.TabDPTClassifier(fake_runtime, device="cuda").fit(X, y)
    model = adapter.TabDPTClassifier(fake_runtime).fit(X, y)
    with pytest.raises(adapter.TabDPTContractError, match="feature count"):
        model.predict_proba(X[:, :2])
    with pytest.raises(adapter.TabDPTContractError, match="class count"):
        model.fit(X, np.zeros(8))
    assert not hasattr(model, "classes_")


def test_official_checkpoint_cpu_smoke():
    checkpoint = os.environ.get("TABNETICS_TABDPT_CHECKPOINT")
    if not checkpoint:
        pytest.skip("official local weights not staged; set TABNETICS_TABDPT_CHECKPOINT")
    import torch
    rng = np.random.default_rng(312)
    X = rng.normal(size=(32, 8))
    y = np.where(X[:, 0] > 0, "positive", "negative")
    model = adapter.TabDPTClassifier(checkpoint, context_size=32, batch_size=8, random_state=312)
    original_rng = torch.random.get_rng_state().clone()
    assert model.fit(X, y) is model
    first = model.predict_proba(X[:4])
    np.testing.assert_array_equal(first, model.predict_proba(X[:4]))
    assert first.shape == (4, 2) and np.isfinite(first).all()
    np.testing.assert_allclose(first.sum(axis=1), 1.0, rtol=1e-5)
    assert set(model.predict(X[:4])).issubset(set(y))
    assert torch.equal(original_rng, torch.random.get_rng_state())
    assert model.metadata_["sha256"] == adapter.TABDPT_CHECKPOINT_SHA256
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(first, restored.predict_proba(X[:4]))


def test_official_checkpoint_cpu_pca_and_large_class_path():
    checkpoint = os.environ.get("TABNETICS_TABDPT_CHECKPOINT")
    if not checkpoint:
        pytest.skip("official local weights not staged; set TABNETICS_TABDPT_CHECKPOINT")
    import torch
    rng = np.random.default_rng(313)
    # Pinned model metadata: native width 128, classifier output width 16.
    X = rng.normal(size=(68, 136))
    y = np.asarray([f"class-{i % 17}" for i in range(68)])
    original_rng = torch.random.get_rng_state().clone()
    model = adapter.TabDPTClassifier(checkpoint, context_size=64, batch_size=4, random_state=313).fit(X, y)
    assert model._estimator_.projection is not None
    probabilities = model.predict_proba(X[:3])
    assert probabilities.shape == (3, 17) and np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_array_equal(probabilities, model.predict_proba(X[:3]))
    assert torch.equal(original_rng, torch.random.get_rng_state())


def test_backend_explicit_candidate_and_missing_artifact_diagnostic(tmp_path, monkeypatch):
    from tabnetics.classification import backends
    from tabnetics.classification.registry import ProbabilityKind, get_classifier_spec
    checkpoint = tmp_path / "staged.safetensors"
    checkpoint.write_bytes(b"existence-only construction; fit verifies the pinned digest")
    version = backends.metadata.version
    monkeypatch.setattr(backends.metadata, "version", lambda name: "1.3.1" if name == "tabdpt" else version(name))
    monkeypatch.setenv("TABNETICS_TABDPT_CHECKPOINT", str(checkpoint))
    X, y = data()
    backend = backends.SklearnBackend(candidate_names=("tabdpt",))
    candidates = backend._build_candidates(X_train=X, y_train=y, seed=312)
    assert set(candidates) == {"tabdpt"}
    assert isinstance(candidates["tabdpt"], adapter.TabDPTClassifier)
    assert candidates["tabdpt"].checkpoint_path == str(checkpoint)
    assert candidates["tabdpt"].random_state == 312
    assert get_classifier_spec("tabdpt").probability_kind is ProbabilityKind.NATIVE
    from tabnetics.pipeline.pipeline import DFFSConfig
    assert "tabdpt" not in DFFSConfig().model_candidates
    monkeypatch.delenv("TABNETICS_TABDPT_CHECKPOINT")
    assert backend._build_candidates(X_train=X, y_train=y, seed=312) == {}
    assert backend._last_candidate_build_failures["tabdpt"] == "tabdpt checkpoint not configured or unavailable"
