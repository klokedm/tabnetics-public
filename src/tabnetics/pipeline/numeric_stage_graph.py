"""Shared composition at the imputed numeric model-input boundary.

The owner supplies existing algorithms and their historical fit side effects.
These results are not independent raw-input fold states or a persisted format.
Row subsampling, adapters, selector fitting and classifier fitting stay outside.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .numeric_stages import BaseScaleStage


@dataclass
class NumericBaseFit:
    scaler: Any
    raw_train: np.ndarray
    raw_apply: np.ndarray
    base_train: np.ndarray
    base_apply: np.ndarray
    transformed_train: np.ndarray
    transformed_apply: np.ndarray
    summaries: list
    metadata: dict
    distribution_seconds: float


def fit_numeric_base(owner, train, apply, y_train, seed, rng, *, measure_time=False):
    scale, base_train = BaseScaleStage.fit(
        train, mode=getattr(owner.config, "scaler_mode", "standard"), seed=seed,
    )
    base_apply = scale.transform(apply)
    seconds = 0.0
    if owner._df_stage_position() == "before_fs":
        start = owner._timer() if measure_time else None
        transformed_train, transformed_apply, summaries, metadata = owner._distribution_transform_block(
            train, apply, base_train, base_apply, y_train, seed, rng,
        )
        if measure_time:
            seconds = float(owner._timer() - start)
        metadata = owner._annotate_distribution_stage_meta(
            metadata, stage_position="before_fs", source_space="model_input",
        )
    else:
        transformed_train = np.asarray(base_train, dtype=float)
        transformed_apply = np.asarray(base_apply, dtype=float)
        summaries = []
        owner._last_distribution_plan = {
            "schema_version": "1.0",
            "apply_cdf_transform": bool(owner.config.apply_cdf_transform),
            "n_input_features": 0,
            "dist_feature_indices": [],
            "feature_plans": [],
        }
        metadata = owner._annotate_distribution_stage_meta(
            {}, stage_position="after_fs", source_space="pending",
        )
    return NumericBaseFit(
        scale.estimator, train, apply, base_train, base_apply,
        transformed_train, transformed_apply, summaries, metadata, seconds,
    )


@dataclass
class NumericRoutingFit:
    train: np.ndarray
    apply: np.ndarray
    prefilter_indices: np.ndarray
    raw_train: np.ndarray
    raw_apply: np.ndarray
    base_train: np.ndarray
    base_apply: np.ndarray
    source_space: str
    folding_metadata: dict


def fit_numeric_routing(owner, base, y_train, seed, *, top_k_override=None, feature_ids=None):
    train, apply, indices = owner._rank_prefilter(
        base.transformed_train, y_train, base.transformed_apply, seed,
        top_k_override=top_k_override,
        **({"feature_ids": feature_ids} if feature_ids is not None else {}),
    )
    raw_train = np.asarray(base.raw_train[:, indices], dtype=float)
    raw_apply = np.asarray(base.raw_apply[:, indices], dtype=float)
    base_train = np.asarray(base.base_train[:, indices], dtype=float)
    base_apply = np.asarray(base.base_apply[:, indices], dtype=float)
    source_space = "prefilter_raw"
    if owner._df_stage_position() == "after_fs":
        folding_metadata = {}
        owner._last_folding_state = {}
    else:
        train, apply, folding_metadata = owner._apply_folding_stage(
            X_train_fs_input=train, X_test_fs_input=apply, y_train=y_train, seed=seed,
        )
        if bool(folding_metadata.get("folding_applied", False)):
            source_space = "folded_selector_input"
            raw_train = np.asarray(train, dtype=float)
            raw_apply = np.asarray(apply, dtype=float)
            base_train = np.asarray(train, dtype=float)
            base_apply = np.asarray(apply, dtype=float)
    return NumericRoutingFit(
        train, apply, indices, raw_train, raw_apply, base_train, base_apply,
        source_space, folding_metadata,
    )


def variance_floor_mask(train, *, threshold, mode_frequency):
    """Return the train-only mask; callers retain their all-rejected fallback."""
    keep = np.ones(train.shape[1], dtype=bool)
    for index in range(train.shape[1]):
        column = train[:, index]
        if np.var(column) < threshold:
            keep[index] = False
            continue
        _, counts = np.unique(column, return_counts=True)
        if counts.max() / len(column) > mode_frequency:
            keep[index] = False
    return keep


@dataclass
class NumericSuffixFit:
    train: np.ndarray
    apply: np.ndarray
    summaries: list
    metadata: dict
    distribution_seconds: float
    folding_metadata: dict
    folding_state: dict
    ratio_metadata: dict


def fit_numeric_candidate_suffix(
    owner, *, selected_train, selected_apply, selected_indices, y_train,
    post_df_seed, folding_seed, stage2_seed, source_space,
    source_raw_train, source_raw_apply, source_base_train, source_base_apply,
):
    train, apply, summaries, metadata, seconds = owner._apply_post_selection_distribution_transform(
        X_train_selected=np.asarray(selected_train, dtype=float),
        X_test_selected=np.asarray(selected_apply, dtype=float),
        selected_indices=np.asarray(selected_indices, dtype=int).ravel().tolist(),
        y_train=np.asarray(y_train).ravel(), seed=int(post_df_seed),
        source_space=str(source_space or "prefilter_raw"),
        source_raw_train=source_raw_train, source_raw_test=source_raw_apply,
        source_base_train=source_base_train, source_base_test=source_base_apply,
    )
    if owner._df_stage_position() == "after_fs":
        train, apply, folding_metadata = owner._apply_folding_stage(
            X_train_fs_input=np.asarray(train, dtype=float),
            X_test_fs_input=np.asarray(apply, dtype=float),
            y_train=np.asarray(y_train).ravel(), seed=int(folding_seed),
        )
        folding_state = dict(owner._last_folding_state or {})
    else:
        train = np.asarray(train, dtype=float)
        apply = np.asarray(apply, dtype=float)
        folding_metadata = {}
        folding_state = {}
    train, apply, ratio_metadata = owner._stage2_ratio_augmentation(
        X_train_sel=np.asarray(train, dtype=float),
        y_train=np.asarray(y_train).ravel(),
        X_test_sel=np.asarray(apply, dtype=float), seed=int(stage2_seed),
    )
    return NumericSuffixFit(
        train, apply, summaries, metadata, seconds,
        folding_metadata, folding_state, ratio_metadata,
    )
