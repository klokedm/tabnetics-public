"""Explicit supplied schema binding for the exact post-loader benchmark matrix."""

import hashlib
import json
from pathlib import Path

import numpy as np

from tabnetics.pipeline.grouped_identity import validate_grouped_input

SCHEMA_VERSION = "tabnetics_grouped_feature_schema_v1"


def matrix_sha256(X):
    """Hash dtype, shape and contiguous bytes, including loader/cap ordering."""
    arr = np.asarray(X)
    if arr.ndim != 2 or arr.dtype.kind not in "biuf" or np.ma.isMaskedArray(X):
        raise ValueError("grouped_manifest_requires_dense_numeric_matrix")
    digest = hashlib.sha256()
    digest.update(
        json.dumps([arr.dtype.str, list(arr.shape)], separators=(",", ":")).encode()
    )
    digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def bind_grouped_feature_schema(X, *, dataset_id, seed, manifest):
    """Bind declared IDs; never infer source identity from current positions."""
    if not manifest:
        raise ValueError("grouped_feature_schema_manifest_required")
    if isinstance(manifest, (str, Path)):
        manifest = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("grouped_feature_schema_manifest_version_invalid")
    matches = [
        entry
        for entry in manifest.get("datasets", [])
        if entry.get("dataset_id") == dataset_id and entry.get("seed") == seed
    ]
    if len(matches) != 1:
        raise ValueError("grouped_feature_schema_manifest_requires_unique_dataset_seed")
    entry = matches[0]
    if type(entry.get("seed")) is not int or not isinstance(
        entry.get("feature_ids"), (list, tuple)
    ):
        raise ValueError("grouped_feature_schema_manifest_seed_or_ids_invalid")
    origin = entry.get("declared_origin")
    if not isinstance(origin, str) or not origin.strip():
        raise ValueError("grouped_feature_schema_manifest_origin_required")
    if type(entry.get("width")) is not int or entry["width"] != np.asarray(X).shape[1]:
        raise ValueError("grouped_feature_schema_manifest_width_mismatch")
    if entry.get("matrix_sha256") != matrix_sha256(X):
        raise ValueError("grouped_feature_schema_manifest_matrix_mismatch")
    frame = validate_grouped_input(X, entry["feature_ids"])
    frame = frame.copy()
    frame.attrs["grouped_feature_schema"] = {
        "schema_version": SCHEMA_VERSION,
        "datasets": [dict(entry)],
    }
    return frame


def validate_bound_grouped_frame(X, *, dataset_id, seed):
    manifest = getattr(X, "attrs", {}).get("grouped_feature_schema")
    return bind_grouped_feature_schema(
        X, dataset_id=dataset_id, seed=seed, manifest=manifest
    )
