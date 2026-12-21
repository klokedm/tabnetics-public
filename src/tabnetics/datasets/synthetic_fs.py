"""Seeded fallback datasets for non-authoritative feature-selection runs."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.datasets import make_classification

from .registry import DatasetSpec as ValidationDatasetSpec
from .validation_sources import LoadedTabularDataset


def _balanced_weights(n_classes: int) -> List[float]:
    if n_classes <= 0:
        return [1.0]
    return [1.0 / n_classes] * n_classes


def _normalize_weights(weights: Sequence[float], n_classes: int) -> List[float]:
    vals = np.asarray(weights, dtype=float)
    if vals.size != n_classes:
        return _balanced_weights(n_classes)
    vals = np.clip(vals, 1e-6, np.inf)
    vals = vals / vals.sum()
    return vals.tolist()


def _generate_synthetic_fs_dataset(
    spec: ValidationDatasetSpec,
    seed: int,
    sample_cap: int,
    feature_cap: int,
    reason: str,
) -> LoadedTabularDataset:
    profile = dict(spec.params.get("synthetic_profile", {}))

    n_samples_orig = int(profile.get("n_samples", 120))
    n_features_orig = int(profile.get("n_features", 2000))

    n_samples = int(max(24, min(sample_cap, n_samples_orig)))
    n_features = int(max(40, min(feature_cap, n_features_orig)))
    n_classes = int(max(2, profile.get("n_classes", 2)))

    difficulty = str(profile.get("difficulty", spec.tier)).lower()
    class_sep_map = {
        "easy": 2.0,
        "medium": 1.25,
        "hard": 0.9,
        "very_hard": 0.65,
    }
    noise_map = {
        "easy": 0.01,
        "medium": 0.03,
        "hard": 0.05,
        "very_hard": 0.08,
    }

    class_sep = class_sep_map.get(difficulty, 1.1)
    flip_y = noise_map.get(difficulty, 0.04)

    weights = _normalize_weights(profile.get("weights", _balanced_weights(n_classes)), n_classes)

    n_informative = max(8, min(n_features // 3, n_classes * 8 + 8))
    n_redundant = max(4, min(n_features - n_informative - 1, n_informative // 2))
    if n_redundant < 0:
        n_redundant = 0

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_repeated=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        weights=weights,
        class_sep=class_sep,
        flip_y=flip_y,
        random_state=seed,
    )

    # Keep high-dimensional features numerically stable and mildly heavy-tailed.
    if spec.tier in {"hard", "very_hard"}:
        rng = np.random.default_rng(seed + 19)
        heavy_mask = rng.random(X.shape) < 0.03
        X = X.copy()
        X[heavy_mask] += rng.standard_t(df=3, size=int(heavy_mask.sum()))

    notes = (
        f"Synthetic fallback ({reason}); target profile n={n_samples_orig}, p={n_features_orig}, "
        f"c={n_classes}; capped to n={n_samples}, p={n_features}."
    )
    return LoadedTabularDataset(
        X=X.astype(float),
        y=y.astype(int),
        data_source="synthetic_fallback",
        notes=notes,
    )
