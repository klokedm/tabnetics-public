"""Readers for validation tabular files, the configured bundle and public data sources."""

from __future__ import annotations

import csv
import io
import logging
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.io import loadmat
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


@dataclass
class LoadedTabularDataset:
    X: np.ndarray
    y: np.ndarray
    data_source: str
    notes: str = ""
    batch_labels: Optional[np.ndarray] = None
    modality_membership: Optional[Dict[str, Tuple[int, ...]]] = None


_T = TypeVar("_T")


def _retry_with_backoff(
    fn: Callable[[], _T],
    *,
    max_retries: int = 3,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
    label: str = "network_call",
) -> _T:
    """Execute *fn* with exponential-backoff retry on transient failures.

    Retries on ``OSError``, ``urllib.error.URLError``, ``TimeoutError``, and
    ``ConnectionError``.  HTTP 4xx errors (client errors) are NOT retried
    because they indicate a permanent problem (e.g. 404 Not Found).
    Other exceptions propagate immediately.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (OSError, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            # Don't retry HTTP client errors (4xx) — they are permanent.
            _resp = getattr(exc, "response", None)
            if _resp is not None:
                _status = getattr(_resp, "status_code", None) or getattr(_resp, "status", None)
                if _status is not None and 400 <= int(_status) < 500:
                    raise
            last_exc = exc
            if attempt < max_retries:
                delay = min(base_delay * (2 ** attempt), max_delay)
                logger.warning(
                    "[%s] attempt %d/%d failed (%s); retrying in %.1fs…",
                    label, attempt + 1, max_retries + 1, exc, delay,
                )
                time.sleep(delay)
            else:
                logger.error(
                    "[%s] all %d attempts failed; last error: %s",
                    label, max_retries + 1, exc,
                )
    assert last_exc is not None
    raise last_exc


def _safe_label_encode(y_raw: np.ndarray) -> np.ndarray:
    if y_raw.dtype.kind in {"i", "u"}:
        return y_raw.astype(int)
    if y_raw.dtype.kind == "f":
        if np.all(np.isfinite(y_raw)):
            uniq = np.unique(y_raw)
            if np.allclose(uniq, np.round(uniq)):
                return y_raw.astype(int)
    return LabelEncoder().fit_transform(y_raw.astype(str))


def _stratified_subsample_indices(y: np.ndarray, n_keep: int, seed: int) -> np.ndarray:
    if n_keep <= 0 or n_keep >= y.shape[0]:
        return np.arange(y.shape[0], dtype=int)
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_keep, random_state=seed)
    (keep_idx, _) = next(splitter.split(np.zeros((y.shape[0], 1)), y))
    return np.asarray(keep_idx, dtype=int)


def _cap_sparse_features(X: sp.spmatrix, feature_cap: int) -> sp.spmatrix:
    if feature_cap <= 0 or X.shape[1] <= feature_cap:
        return X
    X_csc = X.tocsc(copy=False)
    nnz_per_col = np.diff(X_csc.indptr)
    # Keep the densest columns (most non-zeros) to preserve signal under cap.
    keep_cols = np.argsort(-nnz_per_col, kind="mergesort")[:feature_cap]
    keep_cols = np.sort(keep_cols)
    return X_csc[:, keep_cols].tocsr(copy=False)


def _cap_dense_features_by_variance(X: np.ndarray, feature_cap: int) -> np.ndarray:
    if feature_cap <= 0 or X.shape[1] <= feature_cap:
        return X
    var = np.nanvar(X, axis=0)
    if var.ndim != 1 or var.size != X.shape[1]:
        raise RuntimeError("Dense feature variance computation failed.")
    keep_cols = np.argsort(-var, kind="mergesort")[:feature_cap]
    keep_cols = np.sort(keep_cols)
    return X[:, keep_cols]


def _download_url_bytes(url: str, *, timeout_sec: int = 60, max_retries: int = 3) -> bytes:
    def _do_download() -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "tabnetics-validation/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = resp.read()
        if not payload:
            raise RuntimeError(f"Downloaded empty payload from {url}")
        return payload

    return _retry_with_backoff(_do_download, max_retries=max_retries, label=f"download:{url[:80]}")


def _extract_mat_array(mat_obj: Dict[str, Any], keys: Sequence[str]) -> Optional[np.ndarray]:
    for key in keys:
        if key in mat_obj:
            return np.asarray(mat_obj[key])
    return None


def _load_mat_dataset_from_url_options(
    options: Sequence[Dict[str, Any]],
    *,
    seed: int,
    download_url: Callable[..., bytes] | None = None,
    sample_cap: Optional[int] = None,
    feature_cap: Optional[int] = None,
) -> LoadedTabularDataset:
    failures: List[str] = []
    for option in options:
        try:
            url = str(option.get("url", "")).strip()
            if not url:
                raise RuntimeError("Missing `url` in mat_url_options entry.")

            payload = (download_url or _download_url_bytes)(url, timeout_sec=int(option.get("timeout_sec", 120)))
            mat_obj = loadmat(io.BytesIO(payload))

            x_key = str(option.get("x_key", "X")).strip()
            y_key = str(option.get("y_key", "Y")).strip()
            X_raw = _extract_mat_array(mat_obj, (x_key, "X", "x", "data", "Data"))
            y_raw = _extract_mat_array(mat_obj, (y_key, "Y", "y", "labels", "label", "target"))
            if X_raw is None or y_raw is None:
                raise RuntimeError(f"Unable to locate X/Y arrays in .mat payload (keys={list(mat_obj.keys())}).")

            X = np.asarray(X_raw, dtype=float)
            if X.ndim != 2:
                X = np.asarray(X).reshape(X.shape[0], -1)
            y = _safe_label_encode(np.asarray(y_raw).ravel())

            notes: List[str] = []
            if X.shape[0] != y.shape[0] and X.shape[1] == y.shape[0]:
                X = X.T
                notes.append("transposed_x_to_match_y")
            if X.shape[0] != y.shape[0]:
                raise RuntimeError(
                    f"X/y row mismatch after normalization: X.shape={X.shape}, y.shape={y.shape}."
                )

            eff_feature_cap = int(feature_cap or 0)
            if eff_feature_cap and X.shape[1] > eff_feature_cap:
                before = X.shape[1]
                X = _cap_dense_features_by_variance(X, eff_feature_cap)
                notes.append(f"dense_feature_cap:{before}->{X.shape[1]}")

            eff_sample_cap = int(sample_cap or 0)
            if eff_sample_cap and X.shape[0] > eff_sample_cap:
                keep = _stratified_subsample_indices(y, eff_sample_cap, seed)
                before = X.shape[0]
                X = X[keep]
                y = y[keep]
                notes.append(f"sample_cap:{before}->{X.shape[0]}")

            return LoadedTabularDataset(
                X=X.astype(float, copy=False),
                y=y,
                data_source=f"mat_url:{url}",
                notes="; ".join(notes),
            )
        except Exception as exc:
            failures.append(f"{option}: {exc}")

    raise RuntimeError("All MAT URL options failed. " + " | ".join(failures))


def _load_tab_url_dataset(
    options: Sequence[Dict[str, Any]],
    *,
    seed: int,
    download_url: Callable[..., bytes] | None = None,
    sample_cap: Optional[int] = None,
    feature_cap: Optional[int] = None,
) -> LoadedTabularDataset:
    """Load a dataset from a biolab.si (or compatible) Orange .tab URL.

    The Orange .tab format is tab-delimited with three header rows:
      1. Column names (features + class column)
      2. Column types (continuous, discrete, string, etc.)
      3. Column roles (meta, class, ignore, or blank for feature)

    Data rows follow. The class column is identified by the "class" role
    in the third header row.
    """
    failures: List[str] = []
    for option in options:
        try:
            url = str(option.get("url", "")).strip()
            if not url:
                raise RuntimeError("Missing `url` in tab_url_options entry.")

            payload = (download_url or _download_url_bytes)(url, timeout_sec=int(option.get("timeout_sec", 120)))
            text = payload.decode("utf-8", errors="replace")
            lines = text.split("\n")

            # Parse the three header rows.
            if len(lines) < 4:
                raise RuntimeError(f"Tab file has fewer than 4 lines (need 3 headers + data): {len(lines)}")

            col_names = lines[0].rstrip("\r").split("\t")
            col_types = lines[1].rstrip("\r").split("\t")
            col_roles = lines[2].rstrip("\r").split("\t")

            # Pad roles to match col_names length (blank = feature).
            while len(col_roles) < len(col_names):
                col_roles.append("")

            # Identify class column and feature columns.
            class_col_idx: Optional[int] = None
            feature_col_indices: List[int] = []
            for i, role in enumerate(col_roles):
                role_clean = role.strip().lower()
                if role_clean == "class":
                    class_col_idx = i
                elif role_clean in ("", "feature"):
                    # Only keep continuous/numeric features.
                    ctype = col_types[i].strip().lower() if i < len(col_types) else ""
                    if ctype in ("continuous", "c", ""):
                        feature_col_indices.append(i)
                # Skip "meta", "ignore", "string", "weight" columns.

            if class_col_idx is None:
                raise RuntimeError(f"No 'class' column found in .tab header roles: {col_roles[:10]}")
            if not feature_col_indices:
                raise RuntimeError("No feature columns found in .tab file.")

            # Parse data rows.
            data_rows: List[List[str]] = []
            for line in lines[3:]:
                stripped = line.rstrip("\r").strip()
                if not stripped:
                    continue
                data_rows.append(stripped.split("\t"))

            if not data_rows:
                raise RuntimeError("No data rows found in .tab file.")

            n_cols = len(col_names)
            X_list: List[List[float]] = []
            y_list: List[str] = []
            for row in data_rows:
                if len(row) < n_cols:
                    row.extend([""] * (n_cols - len(row)))
                y_list.append(row[class_col_idx].strip())
                feat_vals: List[float] = []
                for fi in feature_col_indices:
                    val_str = row[fi].strip()
                    if val_str in ("", "?", "NA", "nan", "NaN"):
                        feat_vals.append(float("nan"))
                    else:
                        try:
                            feat_vals.append(float(val_str))
                        except ValueError:
                            feat_vals.append(float("nan"))
                X_list.append(feat_vals)

            X = np.array(X_list, dtype=float)
            y = _safe_label_encode(np.array(y_list))

            notes: List[str] = []

            # Handle NaN: replace with column median.
            nan_mask = np.isnan(X)
            if nan_mask.any():
                col_medians = np.nanmedian(X, axis=0)
                for ci in range(X.shape[1]):
                    col_nans = nan_mask[:, ci]
                    if col_nans.any():
                        X[col_nans, ci] = col_medians[ci]
                notes.append(f"nan_imputed_median:{int(nan_mask.sum())}_values")

            eff_feature_cap = int(feature_cap or 0)
            if eff_feature_cap and X.shape[1] > eff_feature_cap:
                before = X.shape[1]
                X = _cap_dense_features_by_variance(X, eff_feature_cap)
                notes.append(f"dense_feature_cap:{before}->{X.shape[1]}")

            eff_sample_cap = int(sample_cap or 0)
            if eff_sample_cap and X.shape[0] > eff_sample_cap:
                keep = _stratified_subsample_indices(y, eff_sample_cap, seed)
                before = X.shape[0]
                X = X[keep]
                y = y[keep]
                notes.append(f"sample_cap:{before}->{X.shape[0]}")

            return LoadedTabularDataset(
                X=X.astype(float, copy=False),
                y=y,
                data_source=f"tab_url:{url}",
                notes="; ".join(notes),
            )
        except Exception as exc:
            failures.append(f"{option}: {exc}")

    raise RuntimeError("All tab URL options failed. " + " | ".join(failures))


def _fetch_openml_dataset(
    options: Sequence[Dict[str, Any]],
    *,
    seed: int,
    sample_cap: Optional[int] = None,
    feature_cap: Optional[int] = None,
    max_retries: int = 3,
) -> LoadedTabularDataset:
    failures: List[str] = []
    for option in options:
        try:
            # Use as_frame='auto' to support:
            # - string attributes (DataFrame path)
            # - sparse ARFF datasets (scipy sparse matrix path)
            ds = _retry_with_backoff(
                lambda opt=option: fetch_openml(as_frame="auto", **opt),
                max_retries=max_retries,
                label=f"openml:{option}",
            )

            y_raw = ds.target
            if isinstance(y_raw, (pd.DataFrame, pd.Series)):
                y_arr = np.asarray(y_raw.to_numpy()).ravel()
            else:
                y_arr = np.asarray(y_raw).ravel()
            y = _safe_label_encode(y_arr)

            X_raw = ds.data
            notes: List[str] = []

            if sp.issparse(X_raw):
                X_sp = X_raw.tocsr(copy=False)

                eff_feature_cap = int(feature_cap or 0)
                X_sp = _cap_sparse_features(X_sp, eff_feature_cap)
                if eff_feature_cap and X_raw.shape[1] > eff_feature_cap:
                    notes.append(f"sparse_feature_cap:{X_raw.shape[1]}->{X_sp.shape[1]}")

                eff_sample_cap = int(sample_cap or 0)
                if eff_sample_cap and X_sp.shape[0] > eff_sample_cap:
                    keep = _stratified_subsample_indices(y, eff_sample_cap, seed)
                    X_sp = X_sp[keep]
                    y = y[keep]
                    notes.append(f"sample_cap:{X_raw.shape[0]}->{X_sp.shape[0]}")

                X = X_sp.toarray().astype(float, copy=False)
                notes.append("sparse_densified")
            else:
                if isinstance(X_raw, pd.DataFrame):
                    X_df = X_raw.apply(pd.to_numeric, errors="coerce")
                    keep_cols = [
                        c for c in X_df.columns if np.isfinite(X_df[c].to_numpy(dtype=float)).any()
                    ]
                    if keep_cols and len(keep_cols) != X_df.shape[1]:
                        notes.append(f"dropped_all_nan_cols:{X_df.shape[1]-len(keep_cols)}")
                    X = X_df[keep_cols].to_numpy(dtype=float)
                else:
                    X = np.asarray(X_raw)
                    if not np.issubdtype(X.dtype, np.number):
                        X = pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                    else:
                        X = X.astype(float, copy=False)

            return LoadedTabularDataset(
                X=X,
                y=y,
                data_source=f"openml:{option}",
                notes="; ".join(notes),
            )
        except Exception as exc:
            failures.append(f"{option}: {exc}")
    raise RuntimeError("All OpenML options failed. " + " | ".join(failures))


def _load_nci60_from_url(*, max_retries: int = 3) -> LoadedTabularDataset:
    url = "https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/NCI60.csv"
    df = _retry_with_backoff(
        lambda: pd.read_csv(url),
        max_retries=max_retries,
        label="nci60:rdatasets",
    )

    if df.shape[1] < 3:
        raise RuntimeError(f"Unexpected NCI60 shape: {df.shape}")

    y_raw = df.iloc[:, -1].to_numpy()
    first_col = df.iloc[:, 0]
    first_col_is_index = False
    try:
        if (
            (first_col.dtype == "int64" and first_col.nunique() == len(first_col))
            or (isinstance(first_col.iloc[0], str) and first_col.nunique() == len(first_col))
        ):
            first_col_is_index = True
    except Exception:
        first_col_is_index = False

    start_col = 1 if first_col_is_index else 0
    X_df = df.iloc[:, start_col:-1]
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    keep_cols = [c for c in X_df.columns if np.isfinite(X_df[c].to_numpy(dtype=float)).any()]
    if not keep_cols:
        raise RuntimeError("NCI60 numeric feature extraction failed.")

    X = X_df[keep_cols].to_numpy(dtype=float)
    y = _safe_label_encode(np.asarray(y_raw))
    return LoadedTabularDataset(X=X, y=y, data_source="rdatasets:ISLR:NCI60")


def _load_nci60_8class_proxy_dataset(*, target_features: int = 5244, max_retries: int = 3) -> LoadedTabularDataset:
    url = "https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/NCI60.csv"
    df = _retry_with_backoff(
        lambda: pd.read_csv(url),
        max_retries=max_retries,
        label="nci60_proxy:rdatasets",
    )
    if df.shape[1] < 3:
        raise RuntimeError(f"Unexpected NCI60 shape: {df.shape}")

    y_raw = df.iloc[:, -1].astype(str).str.strip()
    first_col = df.iloc[:, 0]
    first_col_is_index = False
    try:
        if (
            (first_col.dtype == "int64" and first_col.nunique() == len(first_col))
            or (isinstance(first_col.iloc[0], str) and first_col.nunique() == len(first_col))
        ):
            first_col_is_index = True
    except Exception:
        first_col_is_index = False

    start_col = 1 if first_col_is_index else 0
    X_df = df.iloc[:, start_col:-1].apply(pd.to_numeric, errors="coerce")
    keep_cols = [c for c in X_df.columns if np.isfinite(X_df[c].to_numpy(dtype=float)).any()]
    if not keep_cols:
        raise RuntimeError("NCI60 numeric feature extraction failed.")
    X = X_df[keep_cols].to_numpy(dtype=float)

    y_norm = y_raw.replace(
        {
            "K562A-repro": "LEUKEMIA",
            "K562B-repro": "LEUKEMIA",
            "MCF7A-repro": "BREAST",
            "MCF7D-repro": "BREAST",
        }
    )
    drop_labels = {"UNKNOWN", "PROSTATE"}
    keep_mask = ~y_norm.isin(drop_labels)
    X = X[keep_mask.to_numpy()]
    y_norm = y_norm[keep_mask]

    expected_labels = {"BREAST", "CNS", "COLON", "LEUKEMIA", "MELANOMA", "NSCLC", "OVARIAN", "RENAL"}
    observed_labels = set(np.unique(y_norm.to_numpy(dtype=object)).tolist())
    if observed_labels != expected_labels:
        raise RuntimeError(
            f"NCI60 proxy class-set mismatch: expected={sorted(expected_labels)}, observed={sorted(observed_labels)}"
        )
    if X.shape[0] != 61:
        raise RuntimeError(f"NCI60 proxy sample count mismatch: expected 61, got {X.shape[0]}")

    target_features = int(max(8, target_features))
    if X.shape[1] < target_features:
        raise RuntimeError(f"NCI60 proxy feature count too small: {X.shape[1]} < requested {target_features}")
    if X.shape[1] > target_features:
        X = _cap_dense_features_by_variance(X, target_features)

    y = _safe_label_encode(y_norm.to_numpy(dtype=object))
    notes = (
        "nci60_proxy_transform;"
        " merged_labels=[K562A-repro,K562B-repro->LEUKEMIA; MCF7A-repro,MCF7D-repro->BREAST];"
        " dropped_labels=[UNKNOWN,PROSTATE];"
        f" top_variance_features={target_features}"
    )
    return LoadedTabularDataset(
        X=X.astype(float, copy=False),
        y=y,
        data_source="rdatasets:ISLR:NCI60:proxy_61x5244_8class",
        notes=notes,
    )


def _load_hf_parquet_dataset(
    dataset_id: str,
    hf_org: str = "tabnetics",
    *,
    bundle_repo_name: str = "tabnetics-validation",
    repo_id: Optional[str] = None,
) -> LoadedTabularDataset:
    """Load a dataset from the HuggingFace validation bundle repo.

    Expects a single HF dataset repo ``<hf_org>/<bundle_repo_name>``
    with config-per-dataset_id structure. Each config exposes a 'train' split
    with columns: ``features`` (list[float32]) and ``label`` (int64).

    This loader uses the authoritative HF bundle and RAISES when the dataset/config
    is missing. No fallback to OpenML/URL/local or synthetic is performed.
    The calling code should only invoke this loader when HF_TOKEN + TABNETICS_HF_ORG
    are configured and the intention is to use HF as the single source of truth.

    Requires the ``datasets`` package and ``HF_TOKEN`` env var for private repos.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise RuntimeError(
            "datasets library not installed; run `pip install datasets` "
            "to enable HF bundle dataset loading."
        )

    repo_id = str(repo_id or "").strip() or f"{hf_org}/{bundle_repo_name}"

    # Token-free path: when TABNETICS_HF_LOCAL_PARQUET points at a cached HF snapshot
    # data dir, read the dataset's parquet directly (bit-identical bytes, no private-repo
    # auth/metadata call). Unset -> identical to the prior behaviour.
    import os as _os
    import glob as _glob
    _local = _os.environ.get("TABNETICS_HF_LOCAL_PARQUET", "").strip()
    if _local:
        _files = sorted(_glob.glob(_os.path.join(_local, f"{dataset_id}-*.parquet")))
        if not _files:
            raise RuntimeError(
                f"TABNETICS_HF_LOCAL_PARQUET={_local} set but no parquet matched '{dataset_id}-*.parquet'"
            )
        import pandas as _pd
        import numpy as _np
        _df = _pd.concat([_pd.read_parquet(_f) for _f in _files], ignore_index=True)
        if "features" not in _df.columns or "label" not in _df.columns:
            raise RuntimeError(
                f"local parquet '{dataset_id}' missing features/label; got {list(_df.columns)}"
            )
        _X = _np.array(_df["features"].tolist(), dtype=_np.float32)
        _y = _safe_label_encode(_np.array(_df["label"].tolist(), dtype=_np.int64))
        # Bit-identical to the HF bundle bytes (read from the cached snapshot), so it
        # carries the authoritative hf_bundle source label; the local read is recorded in notes.
        return LoadedTabularDataset(
            X=_X,
            y=_y,
            data_source=f"hf_bundle:{repo_id}/{dataset_id}",
            notes=f"loaded_from_hf_bundle:config={dataset_id},split=train,via=local_parquet_cache",
        )
    try:
        ds_dict = load_dataset(repo_id, name=dataset_id, split="train")
    except Exception as exc:
        # Fail fast — no fallback to other loaders or synthetic
        raise RuntimeError(
            f"Failed to load dataset '{dataset_id}' from HF bundle repo '{repo_id}': {exc}. "
            f"Ensure the dataset exists as a config in the HF repo and HF_TOKEN is valid. "
            f"No fallback to OpenML/URL/local or synthetic is performed."
        ) from exc

    # Extract features and label from the HF bundle format
    if "features" not in ds_dict.features or "label" not in ds_dict.features:
        raise RuntimeError(
            f"HF bundle dataset '{dataset_id}' missing expected columns 'features' and 'label'. "
            f"Found columns: {list(ds_dict.features.keys())}"
        )

    # Convert to numpy arrays
    # features is list[float32] per row, label is int64
    import numpy as np
    X = np.array(ds_dict["features"], dtype=np.float32)
    y = np.array(ds_dict["label"], dtype=np.int64)

    # Label encode to ensure 0-based contiguous labels
    y = _safe_label_encode(y)

    return LoadedTabularDataset(
        X=X,
        y=y,
        data_source=f"hf_bundle:{repo_id}/{dataset_id}",
        notes=f"loaded_from_hf_bundle:config={dataset_id},split=train",
    )


_HF_AUTHORITATIVE_SKIP_KINDS = {"synthetic_only", "dist_benchmark"}


def _hf_bundle_is_configured() -> bool:
    import os as _os

    return bool(_os.environ.get("TABNETICS_HF_ORG", "").strip() or _os.environ.get("TABNETICS_HF_REPO_ID", "").strip())


def _require_hf_bundle_configuration(*, dataset_id: str, loader_kind: str) -> None:
    if loader_kind in _HF_AUTHORITATIVE_SKIP_KINDS:
        return
    if _hf_bundle_is_configured():
        return
    raise RuntimeError(
        f"dataset={dataset_id} requires authoritative HuggingFace bundle loading for validation/testing runs. "
        "Set TABNETICS_HF_ORG or TABNETICS_HF_REPO_ID and ensure the dataset exists in the configured HF bundle."
    )


def _load_manual_tabular_dataset(path: Path) -> LoadedTabularDataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")

    suffix = path.suffix.lower()
    if suffix == ".arff":
        # Git LFS pointer stubs can appear in bundle clones. Fail fast with a
        # clear message so callers can fall back (or fetch LFS objects).
        if _is_git_lfs_pointer_file(path):
            raise RuntimeError(
                f"ARFF path looks like a Git LFS pointer file (not real data): {path}. "
                "Fetch LFS objects (git-lfs) or enable synthetic fallback."
            )
        return _load_dense_arff_dataset(path)
    if suffix == ".csv":
        df = pd.read_csv(path)
        if df.shape[1] < 2:
            raise RuntimeError("CSV must include at least one feature column and one target column.")
        first_col = df.iloc[:, 0]
        first_col_name = str(df.columns[0]).strip().lower()
        first_col_is_index = False
        try:
            if first_col_name in {"", "index"} or first_col_name.startswith("unnamed"):
                if first_col.nunique(dropna=False) == len(first_col):
                    first_col_is_index = True
            elif first_col.dtype.kind in {"i", "u"} and first_col.nunique(dropna=False) == len(first_col):
                vals = first_col.to_numpy()
                if vals.size:
                    min_val = int(np.nanmin(vals))
                    max_val = int(np.nanmax(vals))
                    if min_val in {0, 1} and max_val - min_val == len(vals) - 1:
                        first_col_is_index = True
        except Exception:
            first_col_is_index = False

        start_col = 1 if first_col_is_index else 0
        X_df = df.iloc[:, start_col:-1].apply(pd.to_numeric, errors="coerce")
        keep_cols = [c for c in X_df.columns if np.isfinite(X_df[c].to_numpy(dtype=float)).any()]
        if not keep_cols:
            raise RuntimeError("CSV numeric feature extraction failed (all columns NaN).")
        X = X_df[keep_cols].to_numpy(dtype=float)
        y = _safe_label_encode(df.iloc[:, -1].to_numpy())
        return LoadedTabularDataset(X=X, y=y, data_source=f"manual_csv:{path}")

    if suffix in {".npz", ".npy"}:
        obj = np.load(path, allow_pickle=True)
        if isinstance(obj, np.lib.npyio.NpzFile):
            if "X" not in obj or "y" not in obj:
                raise RuntimeError("NPZ file must contain `X` and `y` arrays.")
            X = np.asarray(obj["X"], dtype=float)
            y = _safe_label_encode(np.asarray(obj["y"]))
        else:
            raise RuntimeError("NPY is unsupported for manual tabular loading; use NPZ with X/y.")
        return LoadedTabularDataset(X=X, y=y, data_source=f"manual_npz:{path}")

    raise RuntimeError(f"Unsupported manual dataset format: {path.suffix}")


def _is_git_lfs_pointer_file(path: Path) -> bool:
    """Return True when `path` appears to be a Git LFS pointer stub, not real data."""
    try:
        size = int(path.stat().st_size)
    except Exception:
        return False
    # Pointer files are tiny; real ARFF/CSV datasets are typically much larger.
    if size <= 0 or size > 8192:
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="ignore")[:512]
    except Exception:
        return False
    head = head.strip()
    return bool(head.startswith("version https://git-lfs.github.com/spec/v1") and "oid sha256:" in head)


def _load_dense_arff_dataset(path: Path) -> LoadedTabularDataset:
    """Load a dense ARFF dataset with numeric features and a final class label.

    Notes:
    - We intentionally implement a lightweight parser here rather than relying
      on `scipy.io.arff.loadarff`, because some CuMiDa ARFF exports contain
      malformed/truncated rows that SciPy rejects (IndexError).
    - The parser assumes the target is the final attribute named "class"
      (case-insensitive). This matches the CuMiDa files used in this repo.
    """

    # First pass: count attributes and locate the class attribute.
    attr_names: List[str] = []
    class_labels_declared: Optional[Tuple[str, ...]] = None
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if s.upper().startswith("@ATTRIBUTE"):
                rest = s[len("@ATTRIBUTE") :].strip()
                if not rest:
                    continue
                # ARFF attribute names can be quoted or bare tokens.
                if rest[0] in {"'", '"'}:
                    quote = rest[0]
                    end = rest.find(quote, 1)
                    if end <= 0:
                        continue
                    name = rest[1:end]
                    attr_type = rest[end + 1 :].strip()
                else:
                    parts = rest.split(None, 1)
                    name = parts[0].strip().strip("'\"")
                    attr_type = parts[1].strip() if len(parts) > 1 else ""

                attr_names.append(name)
                if name.lower() == "class":
                    attr_type_clean = attr_type.strip()
                    if attr_type_clean.startswith("{") and attr_type_clean.endswith("}"):
                        raw_vals = attr_type_clean[1:-1]
                        vals = [v.strip().strip("'\"") for v in raw_vals.split(",")]
                        vals = [v for v in vals if v]
                        if vals:
                            class_labels_declared = tuple(vals)
                continue
            if s.upper() == "@DATA":
                break

    if not attr_names:
        raise RuntimeError(f"ARFF parse failed (no attributes): {path}")

    n_attr = int(len(attr_names))
    # Prefer an explicitly named "class" attribute; otherwise assume last column.
    target_idx = next((i for i in range(n_attr - 1, -1, -1) if attr_names[i].lower() == "class"), n_attr - 1)
    if target_idx != n_attr - 1:
        raise RuntimeError(f"ARFF loader expects class attribute last (found at index {target_idx}): {path}")

    n_features = int(n_attr - 1)
    declared_exact = set(class_labels_declared or ())
    declared_folded = {v.casefold() for v in declared_exact}

    X_rows: List[np.ndarray] = []
    y_rows: List[str] = []
    bad_rows = 0
    unknown_class_rows = 0

    # Second pass: parse data rows.
    with path.open("r", encoding="utf-8", errors="replace") as f:
        in_data = False
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                if s.upper() == "@DATA":
                    in_data = True
                continue

            try:
                row_tokens = next(csv.reader([s], skipinitialspace=True))
            except Exception:
                bad_rows += 1
                continue

            if len(row_tokens) != n_attr:
                bad_rows += 1
                continue

            numeric_str = ",".join(tok.strip() for tok in row_tokens[:n_features])
            # ARFF missing values are represented as '?'.
            if "?" in numeric_str:
                numeric_str = numeric_str.replace("?", "nan")
            vals = np.fromstring(numeric_str, sep=",", dtype=float)
            if vals.size != n_features:
                bad_rows += 1
                continue

            label = row_tokens[target_idx].strip().strip("'\"")
            if declared_exact and label not in declared_exact and label.casefold() not in declared_folded:
                unknown_class_rows += 1
                continue

            X_rows.append(vals)
            y_rows.append(label)

    if not X_rows:
        raise RuntimeError(f"ARFF parse failed (no valid rows): {path}")

    X = np.vstack(X_rows).astype(float, copy=False)
    y = _safe_label_encode(np.asarray(y_rows, dtype=object))
    note_parts: List[str] = []
    if bad_rows:
        note_parts.append(f"bad_rows_dropped:{bad_rows}")
    if unknown_class_rows:
        note_parts.append(f"unknown_class_rows_dropped:{unknown_class_rows}")
    notes = "; ".join(note_parts)
    return LoadedTabularDataset(X=X, y=y, data_source=f"manual_arff:{path}", notes=notes)
