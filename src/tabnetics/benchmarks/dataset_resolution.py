"""Dataset selection, source resolution and benchmark-only synthetic inputs."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.datasets import make_classification

from tabnetics.datasets.benchmark_catalog import BENCHMARK_DATASETS, DATASET_SETS, BenchmarkDatasetSpec
from tabnetics.datasets.validation_catalog import CATALOG


def _benchmark_dataset_promotion_metadata(spec: BenchmarkDatasetSpec) -> Dict[str, Any]:
    source_policy = "standard"
    promotion_eligible = True
    promotion_blocker = ""
    if spec.source_kind == "validation_catalog" and spec.validation_dataset_id in CATALOG:
        val_spec = CATALOG[spec.validation_dataset_id]
        params = dict(getattr(val_spec, "params", {}) or {})
        source_policy = str(params.get("source_policy", "standard") or "standard").strip().lower()
        promotion_eligible = bool(params.get("promotion_eligible", True))
        promotion_blocker = str(params.get("promotion_blocker", "") or "").strip()
        if promotion_eligible:
            promotion_blocker = ""
    return {
        "promotion_eligible": int(bool(promotion_eligible)),
        "promotion_blocker": promotion_blocker,
        "source_policy": source_policy,
    }


def _synthesize_dataset(dataset_id: str, seed: int) -> Tuple[np.ndarray, np.ndarray, str, str]:
    rng = np.random.default_rng(seed)

    if dataset_id == "synthetic_easy_dfshift":
        X, y = make_classification(
            n_samples=260,
            n_features=700,
            n_informative=55,
            n_redundant=35,
            n_classes=2,
            n_clusters_per_class=1,
            class_sep=2.2,
            flip_y=0.01,
            weights=[0.52, 0.48],
            random_state=seed,
        )
        # Add class-conditional skew and heavy-tail shifts on a subset.
        for j in range(60):
            col = X[:, j]
            if j % 3 == 0:
                X[:, j] = np.exp(0.35 * col)
            elif j % 3 == 1:
                X[:, j] = np.sign(col) * np.abs(col) ** 1.5
            else:
                X[:, j] = col + 0.25 * sps_student_t_sample(rng, size=col.size, df=5)
        X[y == 1, :40] += 0.3
        return X.astype(float), y.astype(int), "synthetic_enhanced", "easy"

    if dataset_id == "synthetic_medium_mixed":
        X, y = make_classification(
            n_samples=320,
            n_features=1200,
            n_informative=80,
            n_redundant=45,
            n_classes=3,
            n_clusters_per_class=1,
            class_sep=1.1,
            flip_y=0.035,
            weights=[0.52, 0.30, 0.18],
            random_state=seed,
        )
        for j in range(120):
            col = X[:, j]
            if j % 4 == 0:
                X[:, j] = np.log1p(np.abs(col)) * np.sign(col)
            elif j % 4 == 1:
                X[:, j] = np.exp(0.2 * col)
            elif j % 4 == 2:
                X[:, j] = col + 0.35 * sps_student_t_sample(rng, size=col.size, df=4)
            else:
                X[:, j] = np.tanh(col) + 0.05 * rng.normal(size=col.size)

        # Inject mild contamination and rounding to stress DF.
        contam_mask = rng.random(X.shape) < 0.005
        X[contam_mask] += 6.0 * rng.normal(size=int(np.sum(contam_mask)))
        for j in range(20):
            X[:, j] = np.round(X[:, j] / 0.25) * 0.25

        return X.astype(float), y.astype(int), "synthetic_enhanced", "medium"

    if dataset_id == "synthetic_very_hard_sparse":
        X, y = make_classification(
            n_samples=180,
            n_features=1800,
            n_informative=45,
            n_redundant=30,
            n_classes=6,
            n_clusters_per_class=1,
            class_sep=0.75,
            flip_y=0.08,
            weights=[0.24, 0.20, 0.18, 0.15, 0.13, 0.10],
            random_state=seed,
        )
        for j in range(150):
            col = X[:, j]
            if j % 5 == 0:
                X[:, j] = np.exp(0.25 * col)
            elif j % 5 == 1:
                X[:, j] = np.sign(col) * np.sqrt(np.abs(col) + 1e-8)
            elif j % 5 == 2:
                X[:, j] = col + 0.45 * sps_student_t_sample(rng, size=col.size, df=3)
            elif j % 5 == 3:
                X[:, j] = np.round(col / 0.5) * 0.5
            else:
                X[:, j] = np.tanh(col) + 0.08 * rng.normal(size=col.size)

        # Heavier contamination in very hard synthetic.
        contam_mask = rng.random(X.shape) < 0.012
        X[contam_mask] += 10.0 * rng.normal(size=int(np.sum(contam_mask)))

        return X.astype(float), y.astype(int), "synthetic_enhanced", "very_hard"

    raise ValueError(f"Unknown synthetic dataset id: {dataset_id}")


def sps_student_t_sample(rng: np.random.Generator, size: int, df: int) -> np.ndarray:
    return rng.standard_t(df=df, size=size)


def _extract_source_batch_labels(loaded: Any) -> Tuple[Optional[np.ndarray], str]:
    """Best-effort extraction of source-provided batch labels from a loaded dataset object."""
    candidates = (
        "batch_labels",
        "batch",
        "batch_ids",
        "study_labels",
        "source_batches",
    )
    for attr in candidates:
        if not hasattr(loaded, attr):
            continue
        try:
            raw = getattr(loaded, attr)
            if raw is None:
                continue
            arr = np.asarray(raw, dtype=object).ravel()
            if arr.size <= 1:
                continue
            return arr, f"attr:{attr}"
        except Exception:
            continue
    return None, "source_batch_labels_unavailable"


def _extract_source_modality_membership(
    loaded: Any,
) -> Tuple[Optional[Dict[str, Tuple[int, ...]]], str]:
    """Best-effort extraction of source-provided feature-block metadata."""
    raw = getattr(loaded, "modality_membership", None)
    if not isinstance(raw, dict):
        return None, "source_modality_membership_unavailable"
    block_map: Dict[str, Tuple[int, ...]] = {}
    for raw_name, raw_indices in raw.items():
        name = str(raw_name).strip()
        if not name:
            continue
        try:
            idx_arr = np.asarray(list(raw_indices), dtype=int).ravel()
        except Exception:
            continue
        cleaned = tuple(sorted({int(idx) for idx in idx_arr.tolist() if int(idx) >= 0}))
        if cleaned:
            block_map[name] = cleaned
    if len(block_map) < 2:
        return None, "source_modality_membership_insufficient"
    return block_map, "source_modality_membership_ok"


def _derive_kmeans2_batch_labels(
    X: np.ndarray,
    *,
    seed: int,
) -> Tuple[Optional[np.ndarray], str]:
    """Derive pseudo-batch labels via 2-means clustering for ComBat policy testing."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        return None, "invalid_matrix_shape"
    n_samples = int(X_arr.shape[0])
    n_features = int(X_arr.shape[1]) if X_arr.ndim == 2 else 0
    if n_samples < 4:
        return None, "too_few_samples"
    if n_features == 0:
        return None, "no_features"

    X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
    # Keep clustering lightweight in very high-dimensional regimes.
    if X_arr.shape[1] > 256:
        X_work = X_arr[:, :256]
    else:
        X_work = X_arr

    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler

        X_scaled = StandardScaler().fit_transform(X_work)
        labels = KMeans(
            n_clusters=2,
            random_state=int(seed),
            n_init=10,
        ).fit_predict(X_scaled)
        labels_arr = np.asarray(labels, dtype=object).ravel()
        if int(np.unique(labels_arr).size) < 2:
            return None, "kmeans_single_cluster"
        return labels_arr, "kmeans2_ok"
    except Exception as exc:
        return None, f"kmeans2_error:{type(exc).__name__}"


def load_dataset(
    spec: BenchmarkDatasetSpec,
    seed: int,
    allow_synthetic_fallback: bool,
    sample_cap: int,
    feature_cap: int,
    source_policy: Optional[str] = None,
    batch_label_policy: str = "none",
    dataset_integrity_policy: str = "error",
    dataset_min_classes: int = 2,
    dataset_min_class_count: int = 1,
    *,
    load_catalog_dataset: Callable[..., Any],
    require_bundle: Callable[..., None],
) -> Tuple[np.ndarray, np.ndarray, str, str, Optional[np.ndarray], Dict[str, Any]]:
    policy = str(batch_label_policy or "none").strip().lower()
    if policy not in {"none", "source", "kmeans2"}:
        policy = "none"

    source_batch_labels: Optional[np.ndarray] = None
    source_batch_reason = "not_attempted"
    source_modality_membership: Optional[Dict[str, Tuple[int, ...]]] = None
    source_modality_reason = "not_attempted"
    if spec.source_kind == "synthetic":
        X, y, data_source, tier = _synthesize_dataset(spec.dataset_id, seed)
    elif spec.source_kind == "validation_catalog":
        if spec.validation_dataset_id is None:
            raise ValueError(f"Missing validation dataset id for {spec.dataset_id}")
        validation_spec = CATALOG[spec.validation_dataset_id]
        require_bundle(
            dataset_id=str(spec.validation_dataset_id),
            loader_kind=str(validation_spec.loader_kind),
        )
        if allow_synthetic_fallback:
            raise ValueError(
                f"dataset={spec.dataset_id} forbids synthetic fallback in benchmark/validation runs"
            )
        loaded = load_catalog_dataset(
            validation_spec,
            seed=seed,
            allow_synthetic_fallback=False,
            sample_cap=sample_cap,
            feature_cap=feature_cap,
            source_policy="real_only",
            class_integrity_policy=dataset_integrity_policy,
            class_min_classes=dataset_min_classes,
            class_min_class_count=dataset_min_class_count,
            require_hf_source=True,
        )
        data_source = str(loaded.data_source)
        tier = validation_spec.tier
        X = np.asarray(loaded.X, dtype=float)
        y = np.asarray(loaded.y).ravel()
        source_batch_labels, source_batch_reason = _extract_source_batch_labels(loaded)
        source_modality_membership, source_modality_reason = _extract_source_modality_membership(loaded)
    else:
        raise ValueError(f"Unknown source kind: {spec.source_kind}")

    selected_batch_labels: Optional[np.ndarray] = None
    selected_reason = "policy_none"
    if policy == "source":
        if source_batch_labels is None:
            selected_reason = source_batch_reason
        else:
            batch_arr = np.asarray(source_batch_labels, dtype=object).ravel()
            if int(batch_arr.size) != int(np.asarray(X).shape[0]):
                selected_reason = "source_size_mismatch"
            elif int(np.unique(batch_arr).size) < 2:
                selected_reason = "source_single_batch"
            else:
                selected_batch_labels = batch_arr
                selected_reason = "source_ok"
    elif policy == "kmeans2":
        selected_batch_labels, selected_reason = _derive_kmeans2_batch_labels(
            np.asarray(X, dtype=float),
            seed=int(seed),
        )

    batch_meta: Dict[str, Any] = {
        "batch_label_policy": str(policy),
        "batch_label_policy_reason": str(selected_reason),
        "batch_label_source_reason": str(source_batch_reason),
        "batch_labels_available": bool(selected_batch_labels is not None),
        "batch_labels_n_unique": int(
            np.unique(np.asarray(selected_batch_labels, dtype=object)).size
        )
        if selected_batch_labels is not None
        else 0,
        "multiomics_feature_blocks_available": bool(source_modality_membership is not None),
        "multiomics_feature_blocks_source_reason": str(source_modality_reason),
        "multiomics_feature_blocks": dict(source_modality_membership or {}),
    }
    return np.asarray(X, dtype=float), np.asarray(y).ravel(), str(data_source), str(tier), selected_batch_labels, batch_meta


def _resolve_dataset_list(
    dataset_sets: Sequence[str],
    datasets: Sequence[str],
    exclude: Sequence[str],
) -> List[str]:
    selected: List[str] = []
    for set_name in dataset_sets:
        if set_name not in DATASET_SETS:
            raise ValueError(f"Unknown dataset set: {set_name}")
        selected.extend(DATASET_SETS[set_name])

    selected.extend(datasets)
    if not selected:
        selected = list(DATASET_SETS["smoke"])

    seen = set()
    out: List[str] = []
    for ds_id in selected:
        if ds_id not in BENCHMARK_DATASETS:
            raise ValueError(f"Unknown dataset id: {ds_id}")
        if ds_id in seen or ds_id in set(exclude):
            continue
        seen.add(ds_id)
        out.append(ds_id)
    if not out:
        raise ValueError("No datasets selected after filtering.")
    return out
