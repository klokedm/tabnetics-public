"""Feature-selection dataset resolution, source policy and class-integrity checks."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from tabnetics.core.errors import DatasetIntegrityPolicyError, DatasetIntegritySkipError
from tabnetics.core.paths import find_repo_root_or_none
from tabnetics.domains.face import load_face_proxy_dataset

from .registry import DatasetSpec as ValidationDatasetSpec
from .synthetic_fs import _generate_synthetic_fs_dataset
from .validation_catalog import CATALOG
from .validation_sources import (
    LoadedTabularDataset,
    _HF_AUTHORITATIVE_SKIP_KINDS,
    _download_url_bytes,
    _fetch_openml_dataset,
    _hf_bundle_is_configured,
    _load_dense_arff_dataset,
    _load_hf_parquet_dataset,
    _load_manual_tabular_dataset,
    _load_mat_dataset_from_url_options,
    _load_nci60_8class_proxy_dataset,
    _load_nci60_from_url,
    _load_tab_url_dataset,
    _require_hf_bundle_configuration,
)

logger = logging.getLogger(__name__)
REPO_ROOT = find_repo_root_or_none(__file__)
__tabnetics_execution_isolated_state__ = {
    "REPO_ROOT": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}


def _load_feature_selector_cls():
    from tabnetics.feature_selection import FeatureSelector

    return FeatureSelector


def _class_diversity_summary(y: np.ndarray) -> Dict[str, Any]:
    y_arr = np.asarray(y).ravel()
    classes, counts = np.unique(y_arr, return_counts=True)
    return {
        "n_classes": int(classes.size),
        "min_class_count": int(counts.min()) if counts.size else 0,
        "class_counts": {str(cls): int(cnt) for cls, cnt in zip(classes.tolist(), counts.tolist())},
    }


def _check_class_diversity(
    y: np.ndarray,
    min_classes: int,
    min_class_count: int,
) -> Tuple[bool, str, Dict[str, Any]]:
    stats = _class_diversity_summary(y)
    n_classes = int(stats["n_classes"])
    min_count = int(stats["min_class_count"])

    req_classes = int(max(1, min_classes))
    req_min_count = int(max(1, min_class_count))

    if n_classes < req_classes:
        reason = f"n_classes={n_classes}<required={req_classes}"
        return False, reason, stats
    if min_count < req_min_count:
        reason = f"min_class_count={min_count}<required={req_min_count}"
        return False, reason, stats
    return True, "", stats


def _enforce_loaded_dataset_integrity_policy(
    loaded: LoadedTabularDataset,
    *,
    spec: ValidationDatasetSpec,
    seed: int,
    source_policy: str,
    allow_synthetic_fallback: bool,
    sample_cap: int,
    feature_cap: int,
    class_integrity_policy: str,
    class_min_classes: int,
    class_min_class_count: int,
) -> LoadedTabularDataset:
    policy = str(class_integrity_policy).strip().lower()
    if policy not in {"fallback", "skip", "error"}:
        raise ValueError(f"Unknown class_integrity_policy: {class_integrity_policy}")

    source_policy_norm = str(source_policy).strip().lower() if source_policy is not None else "standard"

    ok, reason, stats = _check_class_diversity(
        loaded.y,
        min_classes=class_min_classes,
        min_class_count=class_min_class_count,
    )
    if ok:
        return loaded

    details = (
        f"dataset={spec.dataset_id} data_source={loaded.data_source} reason={reason} "
        f"class_counts={stats.get('class_counts', {})}"
    )

    if policy == "skip":
        raise DatasetIntegritySkipError(f"class_diversity_failed ({details})")
    if source_policy_norm == "real_only":
        raise DatasetIntegrityPolicyError(
            f"class_diversity_failed ({details}); source_policy=real_only forbids synthetic fallback"
        )
    if policy == "error":
        raise DatasetIntegrityPolicyError(f"class_diversity_failed ({details})")

    # policy == "fallback"
    if not allow_synthetic_fallback:
        raise DatasetIntegrityPolicyError(
            f"class_diversity_failed ({details}); synthetic fallback disabled"
        )

    fallback = _generate_synthetic_fs_dataset(
        spec,
        seed=seed,
        sample_cap=sample_cap,
        feature_cap=feature_cap,
        reason=f"class_diversity_failed:{reason}",
    )
    fb_ok, fb_reason, _ = _check_class_diversity(
        fallback.y,
        min_classes=class_min_classes,
        min_class_count=class_min_class_count,
    )
    if not fb_ok:
        raise DatasetIntegrityPolicyError(
            f"Synthetic fallback failed class-diversity checks: {fb_reason} (dataset={spec.dataset_id})"
        )

    original_notes = str(fallback.notes or "").strip()
    tag = f"integrity_fallback_from:{loaded.data_source}"
    fallback.notes = f"{original_notes}; {tag}" if original_notes else tag
    return fallback


def _load_feature_selection_dataset(
    spec: ValidationDatasetSpec,
    seed: int,
    allow_synthetic_fallback: bool,
    sample_cap: int,
    feature_cap: int,
    source_policy: Optional[str] = None,
    class_integrity_policy: str = "error",
    class_min_classes: int = 2,
    class_min_class_count: int = 1,
    require_hf_source: bool = False,
    *,
    catalog: Dict[str, ValidationDatasetSpec],
    repo_root: Path | None,
    download_url: Callable[..., bytes],
    load_bundle: Callable[..., LoadedTabularDataset],
) -> LoadedTabularDataset:
    if spec.pipeline not in {"fs", "integrated"}:
        raise ValueError(f"Unsupported pipeline for FS loader: {spec.pipeline}")

    source_policy = str(source_policy).strip().lower() if source_policy is not None else str(
        spec.params.get("source_policy", "standard")
    ).strip().lower()
    if source_policy not in {"standard", "real_only", "fallback_only"}:
        raise ValueError(f"Unknown source_policy: {source_policy}")
    force_fallback_only = source_policy == "fallback_only"
    kind = spec.loader_kind
    if require_hf_source and allow_synthetic_fallback:
        raise DatasetIntegrityPolicyError(
            f"dataset={spec.dataset_id} requires HF-authoritative loading; synthetic fallback is forbidden"
        )
    if require_hf_source:
        _require_hf_bundle_configuration(dataset_id=str(spec.dataset_id), loader_kind=str(kind))
    try:
        loaded: Optional[LoadedTabularDataset] = None

        # --- HF bundle: AUTHORITATIVE source when configured (fail-fast, no fallback) ---
        # When TABNETICS_HF_ORG is set, the HF validation bundle is the single source
        # of truth for all real datasets. No fallback to OpenML/URL/local or synthetic
        # is performed. This ensures data integrity and reproducibility.
        import os as _os
        hf_org = _os.environ.get("TABNETICS_HF_ORG", "").strip()
        hf_repo_name = _os.environ.get("TABNETICS_HF_REPO_NAME", "").strip() or "tabnetics-validation"
        hf_repo_id = _os.environ.get("TABNETICS_HF_REPO_ID", "").strip()
        if (hf_org or hf_repo_id) and kind not in _HF_AUTHORITATIVE_SKIP_KINDS:
            # HF is configured — use bundle repo as authoritative source
            # This will RAISE if the dataset/config is missing (no fallback)
            loaded = load_bundle(
                spec.dataset_id,
                hf_org,
                bundle_repo_name=hf_repo_name,
                repo_id=hf_repo_id or None,
            )
            resolved_repo = hf_repo_id or f"{hf_org}/{hf_repo_name}"
            logger.info("Loaded %s from HF bundle (%s, config=%s)", spec.dataset_id, resolved_repo, spec.dataset_id)
        elif loaded is None and kind == "openml_or_synth":
            options = spec.params.get("openml_options", [])
            if options:
                loaded = _fetch_openml_dataset(
                    options,
                    seed=seed,
                    sample_cap=spec.params.get("openml_sample_cap"),
                    feature_cap=spec.params.get("openml_feature_cap"),
                )
            else:
                raise RuntimeError("No OpenML options configured.")

        elif kind == "mat_url_or_synth":
            options = spec.params.get("mat_url_options", [])
            if not options:
                raise RuntimeError("No MAT URL options configured.")
            loaded = _load_mat_dataset_from_url_options(
                options,
                download_url=download_url,
                seed=seed,
                sample_cap=spec.params.get("mat_sample_cap"),
                feature_cap=spec.params.get("mat_feature_cap"),
            )

        elif kind == "tab_url_or_synth":
            options = spec.params.get("tab_url_options", [])
            if not options:
                raise RuntimeError("No tab URL options configured.")
            loaded = _load_tab_url_dataset(
                options,
                download_url=download_url,
                seed=seed,
                sample_cap=spec.params.get("tab_sample_cap"),
                feature_cap=spec.params.get("tab_feature_cap"),
            )

        elif kind == "nci60_url_or_synth":
            loaded = _load_nci60_from_url()

        elif kind == "nci60_proxy_or_synth":
            loaded = _load_nci60_8class_proxy_dataset(
                target_features=int(spec.params.get("proxy_target_features", 5244))
            )

        elif kind == "face_proxy_or_synth":
            face_proxy = load_face_proxy_dataset(spec, seed=seed)
            loaded = LoadedTabularDataset(
                X=np.asarray(face_proxy.X, dtype=float),
                y=np.asarray(face_proxy.y),
                data_source=str(face_proxy.data_source),
                notes=str(face_proxy.notes or ""),
            )

        elif kind == "manual_or_synth":
            if bool(spec.params.get("force_synthetic_fallback", False)):
                if source_policy == "real_only":
                    raise DatasetIntegrityPolicyError(
                        f"dataset={spec.dataset_id} source_policy=real_only; synthetic fallback disabled"
                    )
                if not allow_synthetic_fallback:
                    raise DatasetIntegrityPolicyError(
                        f"dataset={spec.dataset_id} requires synthetic fallback "
                        "(source_policy=fallback_only); synthetic fallback disabled"
                    )
                loaded = _generate_synthetic_fs_dataset(
                    spec,
                    seed=seed,
                    sample_cap=sample_cap,
                    feature_cap=feature_cap,
                    reason="policy_forced_fallback_only",
                )
                original_notes = str(loaded.notes or "").strip()
                policy_tag = "source_policy:fallback_only"
                loaded.notes = f"{original_notes}; {policy_tag}" if original_notes else policy_tag
            else:
                env_name = spec.params.get("local_path_env")
                if env_name:
                    import os

                    env_raw = os.environ.get(str(env_name), "").strip()
                    if env_raw:
                        env_value = Path(env_raw)
                        loaded = _load_manual_tabular_dataset(env_value)
                # Optional: repo-local fallback for convenience in CI/dev (e.g. CuMiDa).
                if loaded is None:
                    default_candidates: List[str] = []
                    default_one = spec.params.get("default_local_path")
                    if default_one:
                        default_candidates.append(str(default_one))
                    for extra in list(spec.params.get("default_local_paths", []) or ()):
                        default_candidates.append(str(extra))

                    for cand in default_candidates:
                        p = Path(cand)
                        if not p.is_absolute():
                            if repo_root is None:
                                continue
                            p = repo_root / p
                        if p.exists():
                            loaded = _load_manual_tabular_dataset(p)
                            break

                if loaded is None:
                    if source_policy == "real_only":
                        raise DatasetIntegrityPolicyError(
                            f"dataset={spec.dataset_id} source_policy=real_only; no real data path available"
                        )
                    if force_fallback_only and not allow_synthetic_fallback:
                        raise DatasetIntegrityPolicyError(
                            f"dataset={spec.dataset_id} source_policy=fallback_only; synthetic fallback disabled"
                        )
                    raise RuntimeError(
                        f"No data source for dataset={spec.dataset_id}. "
                        f"Set TABNETICS_HF_ORG and upload via migrate_datasets_to_hf.py, "
                        f"or configure local path via env var or default_local_path."
                    )

        elif kind == "synthetic_only":
            loaded = _generate_synthetic_fs_dataset(
                spec, seed=seed, sample_cap=sample_cap, feature_cap=feature_cap, reason="synthetic_only"
            )

        elif kind == "integrated":
            base_id = str(spec.params["base_dataset"])
            base_spec = catalog[base_id]
            loaded = _load_feature_selection_dataset(
                base_spec,
                catalog=catalog,
                repo_root=repo_root,
                download_url=download_url,
                load_bundle=load_bundle,
                seed=seed,
                allow_synthetic_fallback=allow_synthetic_fallback,
                sample_cap=sample_cap,
                feature_cap=feature_cap,
                source_policy=source_policy,
                class_integrity_policy=class_integrity_policy,
                class_min_classes=class_min_classes,
                class_min_class_count=class_min_class_count,
                require_hf_source=require_hf_source,
            )

        else:
            raise ValueError(f"Unknown loader kind: {kind}")

        if loaded is None:
            raise RuntimeError(f"Loader returned no dataset for kind={kind}")
        if require_hf_source and kind not in _HF_AUTHORITATIVE_SKIP_KINDS:
            resolved_source = str(getattr(loaded, "data_source", "") or "")
            if not resolved_source.startswith("hf_bundle:"):
                raise RuntimeError(
                    f"dataset={spec.dataset_id} loaded from non-HF source '{resolved_source}' "
                    "while HF-authoritative loading is required"
                )

        return _enforce_loaded_dataset_integrity_policy(
            loaded,
            spec=spec,
            seed=seed,
            source_policy=source_policy,
            allow_synthetic_fallback=allow_synthetic_fallback,
            sample_cap=sample_cap,
            feature_cap=feature_cap,
            class_integrity_policy=class_integrity_policy,
            class_min_classes=class_min_classes,
            class_min_class_count=class_min_class_count,
        )

    except (DatasetIntegritySkipError, DatasetIntegrityPolicyError):
        raise
    except Exception as exc:
        if require_hf_source:
            raise
        if source_policy == "real_only":
            raise
        if not allow_synthetic_fallback:
            raise
        if force_fallback_only:
            return _generate_synthetic_fs_dataset(
                spec,
                seed=seed,
                sample_cap=sample_cap,
                feature_cap=feature_cap,
                reason="policy_forced_fallback_only",
            )
        return _generate_synthetic_fs_dataset(
            spec,
            seed=seed,
            sample_cap=sample_cap,
            feature_cap=feature_cap,
            reason=f"loader_failed:{exc}",
        )


def load_feature_selection_dataset(
    spec: ValidationDatasetSpec,
    seed: int,
    allow_synthetic_fallback: bool,
    sample_cap: int,
    feature_cap: int,
    source_policy: Optional[str] = None,
    class_integrity_policy: str = "error",
    class_min_classes: int = 2,
    class_min_class_count: int = 1,
    require_hf_source: bool = False,
) -> LoadedTabularDataset:
    return _load_feature_selection_dataset(
        spec, seed, allow_synthetic_fallback, sample_cap, feature_cap,
        source_policy=source_policy,
        class_integrity_policy=class_integrity_policy,
        class_min_classes=class_min_classes,
        class_min_class_count=class_min_class_count,
        require_hf_source=require_hf_source,
        catalog=CATALOG,
        repo_root=REPO_ROOT,
        download_url=_download_url_bytes,
        load_bundle=_load_hf_parquet_dataset,
    )


__all__ = [
    "LoadedTabularDataset",
    "_hf_bundle_is_configured",
    "_load_dense_arff_dataset",
    "_load_feature_selector_cls",
    "_load_hf_parquet_dataset",
    "_load_manual_tabular_dataset",
    "_require_hf_bundle_configuration",
    "load_feature_selection_dataset",
]
