"""Private raw numeric inputs for upstream fold-local selector utility.

Only stages preceding the selector are refitted. This is not nested downstream
classifier selection. No provider or raw snapshot belongs in a serving bundle.
"""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import inspect
from importlib.metadata import distributions
from pathlib import Path
import pickle
import platform

import numpy as np
import scipy
import sklearn

from tabnetics.feature_selection.candidate_preparation import FoldCandidateContractError
from tabnetics.feature_selection.fold_candidates import _digest, _indices
from .numeric_stages import MedianStage
from .numeric_stage_graph import fit_numeric_base, fit_numeric_routing, variance_floor_mask


def capture_raw_fold_config(config):
    if config.fs_oracle_fit_mode != "fold_local":
        return None
    unsupported = [name for name in (
        "typed_input_enabled", "enable_face_domain_projection", "enable_ratio_features",
        "auto_router_enabled", "tier_lockout_enabled", "tier_routing_enabled",
        "regime_gating_enabled", "enable_maqc_pairing",
        "cdf_block_gating_cv",
        "use_distribution_stability_weight",
    ) if bool(getattr(config, name, False))]
    for name in ("batch_correction", "multiomics_adapter", "meta_learning_selector_mode"):
        if str(getattr(config, name, "none")) != "none":
            unsupported.append(name)
    if str(config.selection_strategy) != "mnpo_portfolio":
        unsupported.append("selection_strategy")
    if unsupported:
        raise FoldCandidateContractError("raw_fold_unsupported_composition:" + ",".join(unsupported))
    if (config.fs_correlation_mode == "grouped" and config.df_stage_position != "after_fs"
            and config.folding_method != "none"):
        raise FoldCandidateContractError("raw_grouped_pre_selector_folding_unsupported")
    return deepcopy(config)


def _implementation_identity():
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    paths = sorted(root.rglob("*.py"))
    if not paths:
        raise FoldCandidateContractError("raw_fold_source_identity_unavailable")
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    dependencies = tuple(sorted((item.metadata.get("Name", ""), item.version)
                                for item in distributions()))
    runtime = (platform.python_version(), np.__version__, scipy.__version__, sklearn.__version__, dependencies)
    return digest.hexdigest(), _digest(runtime)


def _selector_settings(selector):
    return {name: getattr(selector, name) for name in inspect.signature(type(selector)).parameters}


@dataclass(frozen=True)
class NumericFeatureAxis:
    kind: str
    position: int
    source_positions: tuple[int, ...]
    fit_sha256: str


def numeric_axis(median, routing, keep, fingerprint):
    parents = tuple(median.source_positions[int(i)] for i in routing.prefilter_indices)
    if bool(routing.folding_metadata.get("folding_applied", False)):
        kind = str(routing.folding_metadata["folding_method"]) + "_component"
        return tuple(NumericFeatureAxis(kind, int(i), parents, fingerprint) for i in keep)
    return tuple(NumericFeatureAxis("source_feature", int(i), (parents[int(i)],), fingerprint) for i in keep)


@dataclass(frozen=True)
class FittedNumericFoldInput:
    train: np.ndarray
    replay: object
    axis: tuple[NumericFeatureAxis, ...]
    fit_sha256: str
    feature_ids: tuple[str, ...] | None = None
    protected_removed_by_rank: int = 0
    protected_removed_by_variance: int = 0


class RawNumericFitScope:
    def __init__(self, config, X, y, *, seed, context, feature_names, dataset_name):
        self.config = deepcopy(config)
        self.X = np.array(X, dtype=float, copy=True)
        self.y = np.array(y, copy=True).ravel()
        if self.X.ndim != 2 or self.X.shape[0] != self.y.size or context.n_rows != self.y.size:
            raise FoldCandidateContractError("raw_fold_scope_row_mismatch")
        self.X.setflags(write=False)
        self.y.setflags(write=False)
        self.seed, self.context = int(seed), context
        self.dataset_name = str(dataset_name)
        self.feature_names = tuple(feature_names)
        if len(self.feature_names) != self.X.shape[1]:
            raise FoldCandidateContractError("raw_fold_scope_schema_mismatch")
        self.grouped = config.fs_correlation_mode == "grouped"
        if self.grouped:
            from .grouped_identity import validate_grouped_input
            validate_grouped_input(self.X, self.feature_names)
            if not set(config.fs_correlation_protected_feature_ids).issubset(self.feature_names):
                raise FoldCandidateContractError("raw_grouped_unknown_protected_ids")
        self.source_sha256, self.runtime_sha256 = _implementation_identity()
        self.config_sha256 = _digest(self.config)
        self.schema_sha256 = _digest((self.feature_names, self.X.shape[1], str(self.X.dtype)))
        self.input_sha256 = _digest((self.X, self.y, self.context.fingerprint, self.schema_sha256))
        self.snapshot_bytes = len(pickle.dumps((self.X, self.y, self.config, context), protocol=5))

    def training_fingerprint(self, rows):
        # Do not include a parent-context fingerprint: it may bind held-out metadata.
        metadata = tuple(
            (name, tuple(getattr(self.context, name)[int(i)] for i in rows))
            for name in ("row_ids", "groups", "patient_ids", "site_ids", "batch_ids", "timestamps", "sample_weights")
            if getattr(self.context, name)
        )
        positions = {int(source): local for local, source in enumerate(rows)}
        supplied = tuple(
            (split.scope, split.split_id,
             tuple(positions[i] for i in split.train_indices),
             tuple(positions[i] for i in split.test_indices), split.source,
             split.allow_unassigned, split.metadata)
            for split in self.context.supplied_splits
            if set(split.train_indices).union(split.test_indices).issubset(positions)
        )
        return _digest((self.source_sha256, self.runtime_sha256, self.config_sha256,
                        self.schema_sha256, self.seed, self.context.policy,
                        rows, self.X[rows], self.y[rows], metadata, supplied))

    def bind(self, fs_rows, *, parent_split_fingerprint=None):
        return RawNumericFoldInputProvider(self, fs_rows, parent_split_fingerprint=parent_split_fingerprint)


class RawNumericFoldInputProvider:
    def __init__(self, scope, fs_rows, *, parent_split_fingerprint=None):
        self.scope = scope
        self.parent_split_fingerprint = parent_split_fingerprint
        self.rows = _indices(fs_rows, scope.y.size, "fs_source")
        self.rows.setflags(write=False)
        self.identity_sha256 = _digest((scope.input_sha256, scope.config_sha256,
                                       scope.source_sha256, scope.runtime_sha256, self.rows,
                                       parent_split_fingerprint))

    def new_selector(self):
        from .pipeline import DistributionFeatureSelectionPipeline
        owner = DistributionFeatureSelectionPipeline(deepcopy(self.scope.config))
        seed = int(np.random.SeedSequence(self.scope.seed).spawn(5)[0].generate_state(1, dtype=np.uint32)[0])
        return owner._build_feature_selector(
            seed=seed, enabled_methods=owner.config.enabled_methods,
            dataset_name=self.scope.dataset_name, selector_overrides=None,
        )

    def validate_alignment(self, selector, y, feature_ids=None):
        if not np.array_equal(np.asarray(y).ravel(), self.scope.y[self.rows]):
            raise FoldCandidateContractError("raw_fold_selector_row_alignment_mismatch")
        requested = self.new_selector()
        observed = _selector_settings(selector)
        if self.scope.grouped:
            from tabnetics.feature_selection.grouped_correlation import _ids
            ids = _ids(feature_ids, len(feature_ids)) if feature_ids is not None else ()
            if not ids or not set(ids).issubset(self.scope.feature_names):
                raise FoldCandidateContractError("raw_grouped_outer_feature_identity_mismatch")
            protections = tuple(requested.correlation_protected_feature_ids)
            if tuple(selector.correlation_protected_feature_ids) != tuple(name for name in protections if name in ids):
                raise FoldCandidateContractError("raw_grouped_outer_protection_mismatch")
            observed["correlation_protected_feature_ids"] = protections
        elif feature_ids is not None:
            raise FoldCandidateContractError("raw_numeric_feature_ids_unsupported")
        if _digest(_selector_settings(requested)) != _digest(observed):
            raise FoldCandidateContractError("raw_fold_outer_derived_selector_config")

    def fit(self, train_indices):
        from .pipeline import DistributionFeatureSelectionPipeline, DFFSReproducibleModel, _FixedIndexFeatureSelector
        train = _indices(train_indices, len(self.rows), "upstream_train")
        rows = self.rows[train]
        scope = self.scope
        owner = DistributionFeatureSelectionPipeline(deepcopy(scope.config))
        owner._active_fit_resampling_context = scope.context.take(
            rows, parent_split_fingerprint=self.parent_split_fingerprint,
        )
        median, imputed = MedianStage.fit(scope.X[rows], keep_empty_features=scope.grouped)
        labels = scope.y[rows].copy()
        base = fit_numeric_base(owner, imputed, imputed.copy(), labels,
                                scope.seed, np.random.default_rng(scope.seed))
        override = None
        if owner.config.folding_method != "none" and owner.config.folding_prefilter_k is not None:
            try:
                override = int(max(1, int(owner.config.folding_prefilter_k)))
            except (TypeError, ValueError, OverflowError):
                pass
        routing = fit_numeric_routing(owner, base, labels, scope.seed, top_k_override=override,
            feature_ids=scope.feature_names if scope.grouped else None)
        keep = np.arange(routing.train.shape[1], dtype=int)
        if owner.config.prefilter_variance_floor_enabled:
            mask = variance_floor_mask(routing.train,
                threshold=float(owner.config.prefilter_variance_floor_threshold),
                mode_frequency=float(owner.config.prefilter_variance_floor_mode_freq))
            if np.any(mask):
                keep = np.flatnonzero(mask)
        values = np.asarray(routing.train[:, keep], dtype=float)
        folding = dict(owner._last_folding_state or {})
        replay = DFFSReproducibleModel(
            n_input_features=scope.X.shape[1], imputer=median.estimator, batch_model=None,
            face_meta={}, face_pca=None, face_lda=None, ratio_meta={}, scaler_base=base.scaler,
            distribution_plan=deepcopy(owner._last_distribution_plan),
            prefilter_indices=routing.prefilter_indices, folding_meta=routing.folding_metadata,
            folding_transformer=folding.get("transformer"),
            folding_standardize_mean=folding.get("standardize_mean"),
            folding_standardize_scale=folding.get("standardize_scale"),
            selector=_FixedIndexFeatureSelector(np.arange(values.shape[1])),
            variance_keep_indices=tuple(keep.tolist()), stage2_ratio_meta={}, classifier_model=None,
        )
        replayed = replay.transform(scope.X[rows])
        if not np.array_equal(values, replayed):
            raise FoldCandidateContractError("raw_fold_prefix_fit_replay_mismatch")
        fingerprint = scope.training_fingerprint(rows)
        values.setflags(write=False)
        axis = numeric_axis(median, routing, keep, fingerprint)
        ids, rank_removed, variance_removed = None, 0, 0
        if scope.grouped:
            if any(item.kind != "source_feature" for item in axis):
                raise FoldCandidateContractError("raw_grouped_generated_components_unsupported")
            ids = tuple(scope.feature_names[item.source_positions[0]] for item in axis)
            requested = set(scope.config.fs_correlation_protected_feature_ids)
            ranked = {scope.feature_names[int(i)] for i in routing.prefilter_indices}
            rank_removed = len(requested - ranked)
            variance_removed = len((requested & ranked) - set(ids))
        return FittedNumericFoldInput(values, replay, axis, fingerprint, ids, rank_removed, variance_removed)

    def transform(self, fitted, validation_indices, *, feature_ids=None):
        if self.scope.grouped and tuple(feature_ids or ()) != fitted.feature_ids:
            raise FoldCandidateContractError("raw_grouped_replay_feature_identity_mismatch")
        rows = self.rows[_indices(validation_indices, len(self.rows), "upstream_validation")]
        return fitted.replay.transform(self.scope.X[rows])

    def diagnostics(self):
        scope = self.scope
        return {"scope": ("raw_grouped_upstream_selector_utility" if scope.grouped
                          else "raw_numeric_upstream_selector_utility"),
                "downstream_nested": False, "whole_pipeline_nested": False,
                "source_sha256": scope.source_sha256, "runtime_sha256": scope.runtime_sha256,
                "config_sha256": scope.config_sha256, "schema_sha256": scope.schema_sha256,
                "raw_input_sha256": scope.input_sha256, "fs_rows_sha256": _digest(self.rows),
                "raw_snapshot_serialized_bytes_outside_cache": scope.snapshot_bytes,
                "outer_training_sha256": scope.training_fingerprint(np.arange(scope.y.size)),
                "fs_row_count": len(self.rows), "outer_row_count": scope.y.size}


@contextmanager
def raw_fold_provider_scope(owner, provider):
    previous = getattr(owner, "_raw_fold_input_provider", None)
    owner._raw_fold_input_provider = provider
    try:
        yield
    finally:
        owner._raw_fold_input_provider = previous
