"""Frozen local Mitra-v2 classification with the pinned AutoGluon sklearn interface."""
from hashlib import file_digest
from importlib import metadata
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

MITRA_PACKAGE = "autogluon.tabular"
MITRA_VERSION = "1.6.3"
MITRA_REPO = "autogluon/mitra-classifier-2"
MITRA_REVISION = "edada0d20759c58ada8c8605c25f22f6e98ea5f0"
MITRA_FILES = {
    "config.json": "2c96c24dd25f64e92753f6f2ba00cc7833b9923459403dcd8504e8700c0995df",
    "model.safetensors": "5ffab0e2cf52f61c5b7c7eb1e8542996736d1023a0212190cc09abc2119a1e09",
}
MITRA_MAX_ROWS = 10_000
MITRA_MAX_FEATURES = 500
MITRA_MAX_CLASSES = 10


class MitraUnavailable(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(f"{status}: {detail}")
        self.status = status


def verify_mitra_checkpoint(directory):
    if not directory:
        raise MitraUnavailable("skipped_mitra_checkpoint_unavailable", "no local directory configured")
    path = Path(directory).expanduser().resolve()
    for name, expected in MITRA_FILES.items():
        try:
            with (path / name).open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise MitraUnavailable("skipped_mitra_checkpoint_unavailable", name) from exc
        if digest != expected:
            raise MitraUnavailable("skipped_mitra_checkpoint_identity_mismatch", name)
    return path


def _upstream():
    try:
        if metadata.version(MITRA_PACKAGE) != MITRA_VERSION:
            raise MitraUnavailable("skipped_mitra_version_mismatch", MITRA_VERSION)
        from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier
    except (ImportError, metadata.PackageNotFoundError) as exc:
        raise MitraUnavailable("skipped_mitra_dependency_unavailable", str(exc)) from exc
    return MitraClassifier


class MitraV2Classifier(ClassifierMixin, BaseEstimator):
    """One frozen estimator; class column j represents classes_[j]."""
    def __init__(self, checkpoint_path=None, device="cuda", random_state=42):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.random_state = random_state

    def fit(self, X, y):
        for key in ("estimator_", "classes_", "n_features_in_", "metadata_"):
            self.__dict__.pop(key, None)
        X, y = check_X_y(X, y, dtype=np.float32)
        check_classification_targets(y)
        labels = LabelEncoder().fit(y)
        if (len(X) < 2 or len(X) > MITRA_MAX_ROWS or X.shape[1] > MITRA_MAX_FEATURES
                or not 2 <= len(labels.classes_) <= MITRA_MAX_CLASSES):
            raise MitraUnavailable("skipped_mitra_outside_regime", f"shape={X.shape}, classes={len(labels.classes_)}")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("Mitra device must be cpu or cuda")
        path = verify_mitra_checkpoint(self.checkpoint_path)
        cls = _upstream()
        if self.device == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise MitraUnavailable("skipped_mitra_cuda_unavailable", self.device)
        estimator = cls(hf_model=str(path), fine_tune=False, fine_tune_steps=0,
                        n_estimators=1, device=self.device, seed=self.random_state, verbose=False)
        encoded = labels.transform(y)
        estimator.fit(X, encoded)
        # The pinned interface's trainer.predict takes its ordered, integer-encoded
        # support labels from estimator.y and slices logits to this class count.
        if not np.array_equal(estimator.y, encoded):
            raise ValueError("Mitra support labels differ from the encoded training labels")
        self.estimator_ = estimator
        self.classes_ = labels.classes_
        self.n_features_in_ = X.shape[1]
        self.metadata_ = dict(package=MITRA_PACKAGE, version=MITRA_VERSION, repo=MITRA_REPO,
                              revision=MITRA_REVISION, files=dict(MITRA_FILES), license="Apache-2.0",
                              fine_tune=False, device=self.device, n_train=len(X))
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        X = check_array(X, dtype=np.float32)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Mitra input feature width changed")
        proba = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        if (proba.shape != (len(X), len(self.classes_)) or not np.isfinite(proba).all()
                or (proba < 0).any() or not np.allclose(proba.sum(axis=1), 1, atol=1e-4)):
            raise ValueError("Mitra returned invalid class probabilities")
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class IsolatedMitraV2Classifier(ClassifierMixin, BaseEstimator):
    """Keep support in the core process; materialize frozen inference in an isolated AutoGluon env."""
    def __init__(self, checkpoint_path, python, device="cuda", random_state=42):
        self.checkpoint_path = checkpoint_path
        self.python = python
        self.device = device
        self.random_state = random_state

    def fit(self, X, y):
        for name in ("support_", "labels_", "classes_", "n_features_in_"):
            self.__dict__.pop(name, None)
        X, y = check_X_y(X, y, dtype=np.float32)
        check_classification_targets(y)
        classes, encoded = np.unique(y, return_inverse=True)
        if len(X) > MITRA_MAX_ROWS or X.shape[1] > MITRA_MAX_FEATURES or not 2 <= len(classes) <= MITRA_MAX_CLASSES:
            raise MitraUnavailable("skipped_mitra_outside_regime", f"shape={X.shape}, classes={len(classes)}")
        if not self.python or not Path(self.python).is_file():
            raise MitraUnavailable("skipped_mitra_dependency_unavailable", "missing AutoGluon python")
        verify_mitra_checkpoint(self.checkpoint_path)
        self.support_, self.labels_ = X.copy(), encoded
        self.classes_, self.n_features_in_ = classes, X.shape[1]
        return self

    def predict_proba(self, X):
        import subprocess
        import tempfile

        check_is_fitted(self, "support_")
        X = check_array(X, dtype=np.float32)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Mitra input feature width changed")
        with tempfile.TemporaryDirectory(prefix="tabnetics-mitra-") as tmp:
            data = Path(tmp) / "input.npz"
            output = Path(tmp) / "probabilities.npy"
            np.savez(data, train=self.support_, labels=self.labels_, query=X)
            proc = subprocess.run(
                [self.python, "-I", __file__, str(data), str(output), str(self.checkpoint_path),
                 self.device, str(self.random_state)], capture_output=True, text=True,
            )
            if proc.returncode:
                raise MitraUnavailable("failed_mitra_worker", proc.stderr[-1800:])
            return np.load(output, allow_pickle=False)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


if __name__ == "__main__":
    import sys

    data, output, checkpoint, device, seed = sys.argv[1:]
    with np.load(data, allow_pickle=False) as src:
        model = MitraV2Classifier(checkpoint, device=device, random_state=int(seed))
        model.fit(src["train"], src["labels"])
        np.save(output, model.predict_proba(src["query"]), allow_pickle=False)
