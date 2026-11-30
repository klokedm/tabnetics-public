"""Pinned, local-only CPU TabDPT adapter; no inference-time downloads.

The optional upstream package and torch are imported only in fit. Operational
row/feature/context caps are resource controls, not published accuracy limits.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
from importlib import metadata
from pathlib import Path
import tempfile

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

TABDPT_PACKAGE_VERSION = "1.3.1"
TABDPT_REPO_ID = "Layer6/TabDPT"
TABDPT_REVISION = "a5ca6e01c0fa09ec68c73e958e5199d1932abb3a"
TABDPT_CHECKPOINT = "tabdpt1_3.safetensors"
TABDPT_CHECKPOINT_SIZE_BYTES = 252_233_296
TABDPT_CHECKPOINT_SHA256 = "97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb"


class TabDPTAvailabilityError(RuntimeError):
    """Missing or incompatible optional runtime/artifact, with a runner status."""

    def __init__(self, message: str, *, status: str = "skipped_tabdpt_unavailable"):
        super().__init__(message)
        self.status = status


class TabDPTContractError(ValueError):
    """Malformed inputs or upstream outputs; never substituted predictions."""


def tabdpt_contract_identity() -> dict:
    return {
        "package": "tabdpt", "package_version": TABDPT_PACKAGE_VERSION,
        "repo_id": TABDPT_REPO_ID, "revision": TABDPT_REVISION,
        "checkpoint": TABDPT_CHECKPOINT, "sha256": TABDPT_CHECKPOINT_SHA256,
        "size_bytes": TABDPT_CHECKPOINT_SIZE_BYTES, "license": "Apache-2.0",
        "device": "cpu", "use_flash": False, "compile": False,
    }


def _load_upstream():
    try:
        version = metadata.version("tabdpt")
    except metadata.PackageNotFoundError as exc:
        raise TabDPTAvailabilityError("Install optional tabdpt==1.3.1", status="skipped_tabdpt_dependency_unavailable") from exc
    if version != TABDPT_PACKAGE_VERSION:
        raise TabDPTAvailabilityError(f"Expected tabdpt=={TABDPT_PACKAGE_VERSION}; found {version}", status="skipped_tabdpt_version_mismatch")
    try:
        module = importlib.import_module("tabdpt")
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise TabDPTAvailabilityError("Pinned TabDPT dependencies are unavailable", status="skipped_tabdpt_dependency_unavailable") from exc
    cls = getattr(module, "TabDPTClassifier", None)
    if (not isinstance(cls, type) or cls.__module__ != "tabdpt.classifier"
            or cls.__name__ != "TabDPTClassifier" or cls.__qualname__ != "TabDPTClassifier"):
        raise TabDPTAvailabilityError("Pinned TabDPTClassifier API unavailable", status="skipped_tabdpt_api_mismatch")
    return cls, torch


@contextmanager
def _verified_local_snapshot(checkpoint_path):
    """Hash and consume a private snapshot, closing replacement races on source paths."""
    if not isinstance(checkpoint_path, (str, Path)) or not str(checkpoint_path).strip():
        raise TabDPTAvailabilityError("Provide an explicit local TabDPT checkpoint_path", status="skipped_tabdpt_checkpoint_not_configured")
    try:
        source = Path(checkpoint_path).expanduser().resolve(strict=True)
        if not source.is_file() or source.stat().st_size != TABDPT_CHECKPOINT_SIZE_BYTES:
            raise TabDPTAvailabilityError("TabDPT checkpoint size mismatch", status="skipped_tabdpt_checkpoint_identity_mismatch")
    except (OSError, RuntimeError) as exc:
        if isinstance(exc, TabDPTAvailabilityError):
            raise
        raise TabDPTAvailabilityError("TabDPT local checkpoint unavailable", status="skipped_tabdpt_checkpoint_unavailable") from exc
    with tempfile.TemporaryDirectory(prefix="tabnetics-tabdpt-") as temporary:
        snapshot = Path(temporary) / TABDPT_CHECKPOINT
        digest = hashlib.sha256()
        size = 0
        try:
            with source.open("rb") as reader, snapshot.open("wb") as writer:
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                    writer.write(chunk)
        except OSError as exc:
            raise TabDPTAvailabilityError("Cannot snapshot local TabDPT checkpoint", status="skipped_tabdpt_checkpoint_unavailable") from exc
        if size != TABDPT_CHECKPOINT_SIZE_BYTES or digest.hexdigest() != TABDPT_CHECKPOINT_SHA256:
            raise TabDPTAvailabilityError("TabDPT checkpoint SHA-256 mismatch", status="skipped_tabdpt_checkpoint_identity_mismatch")
        snapshot.chmod(0o400)
        yield str(snapshot), str(source)


def _numeric_matrix(X, *, allow_empty=False):
    try:
        result = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TabDPTContractError("TabDPT requires dense numeric features") from exc
    if result.ndim != 2 or result.shape[1] < 1 or (not allow_empty and result.shape[0] < 2):
        raise TabDPTContractError("TabDPT requires a two-dimensional nonempty feature matrix and at least two training rows")
    if np.isinf(result).any():
        raise TabDPTContractError("Infinite feature values are unsupported")
    return result


class TabDPTClassifier(ClassifierMixin, BaseEstimator):
    """Sklearn wrapper for frozen TabDPT 1.3.1 CPU inference.

    ``context_size`` bounds sampled support; all training rows still participate
    in upstream imputation/scaling/PCA. Caps are user-configurable operational
    guards. Upstream instances are mutable and should not be shared across
    concurrent prediction threads. Clone creates an unfitted wrapper.
    """

    def __init__(self, checkpoint_path=None, *, device="cpu", random_state=42,
                 context_size=128, batch_size=16, max_train_rows=10_000,
                 max_features=2_000, max_classes=100):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.random_state = random_state
        self.context_size = context_size
        self.batch_size = batch_size
        self.max_train_rows = max_train_rows
        self.max_features = max_features
        self.max_classes = max_classes

    def _clear_fitted_state(self):
        for name in ("_estimator_", "_label_encoder_", "classes_", "n_features_in_", "n_samples_in_", "metadata_"):
            self.__dict__.pop(name, None)

    def fit(self, X, y):
        self._clear_fitted_state()
        if self.device != "cpu":
            raise TabDPTContractError("This pinned TabDPT adapter supports device='cpu' only")
        for name in ("context_size", "batch_size", "max_train_rows", "max_features", "max_classes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise TabDPTContractError(f"{name} must be a positive integer")
        if isinstance(self.random_state, bool) or not isinstance(self.random_state, (int, np.integer)) or not 0 <= self.random_state < 2**32:
            raise TabDPTContractError("random_state must be an integer in [0, 2**32)")
        features = _numeric_matrix(X)
        labels = np.asarray(y)
        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise TabDPTContractError("y must be one-dimensional and aligned with X")
        check_classification_targets(labels)
        encoder = LabelEncoder().fit(labels)
        if not 2 <= encoder.classes_.size <= self.max_classes:
            raise TabDPTContractError("Training class count is outside configured limits")
        if features.shape[0] > self.max_train_rows or features.shape[1] > self.max_features:
            raise TabDPTContractError("Training rows/features exceed configured resource limits")
        if np.isnan(features).all(axis=0).all():
            raise TabDPTContractError("Training data has no observed feature values")
        # Neither optional package import nor constructor occurs before identity approval.
        with _verified_local_snapshot(self.checkpoint_path) as (snapshot, source):
            upstream, torch = _load_upstream()
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(int(self.random_state))
                estimator = upstream(model_weight_path=snapshot, device="cpu", use_flash=False,
                                     compile=False, verbose=False, context_reduction="subsample",
                                     feature_reduction="pca")
                estimator.fit(features.copy(), encoder.transform(labels))
        self._estimator_ = estimator
        self._label_encoder_ = encoder
        self.classes_ = encoder.classes_
        self.n_features_in_ = features.shape[1]
        self.n_samples_in_ = features.shape[0]
        self.metadata_ = {**tabdpt_contract_identity(), "source_path": source,
                          "context_size": int(self.context_size), "batch_size": int(self.batch_size),
                          "random_state": int(self.random_state), "train_rows": self.n_samples_in_,
                          "input_features": self.n_features_in_, "num_classes": len(self.classes_),
                          "max_train_rows": int(self.max_train_rows), "max_features": int(self.max_features),
                          "max_classes": int(self.max_classes), "limits_semantics": "operational_not_accuracy_validation",
                          "context_reduction": "subsample", "feature_reduction": "pca"}
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "_estimator_")
        features = _numeric_matrix(X, allow_empty=True)
        if features.shape[1] != self.n_features_in_:
            raise TabDPTContractError("Query feature count differs from fitted input")
        if features.shape[0] == 0:
            return np.empty((0, len(self.classes_)), dtype=float)
        torch = importlib.import_module("torch")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(self.random_state))
            output = self._estimator_.predict_proba(features, context_size=int(self.context_size),
                       batch_size=int(self.batch_size), temperature=1.0, return_logits=False,
                       seed=int(self.random_state))
        probabilities = np.asarray(output, dtype=float)
        if probabilities.shape != (features.shape[0], len(self.classes_)):
            raise TabDPTContractError("Upstream probability dimensions do not match rows/classes")
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
            raise TabDPTContractError("Upstream probabilities must be finite and within [0, 1]")
        if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5, atol=1e-6):
            raise TabDPTContractError("Upstream probability rows are not normalized")
        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
