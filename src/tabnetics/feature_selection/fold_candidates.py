"""Private, fit-scoped MNPO candidate factories; no persisted fitted-state cache."""

import hashlib
import inspect
import pickle
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .candidate_preparation import FoldCandidateContractError
from .mnpo.portfolio import build_candidate_library
from .registry import METHOD_REGISTRY


def _digest(value):
    # Encoding only trusted in-memory values; never unpickle external content.
    return hashlib.sha256(pickle.dumps(value, protocol=5)).hexdigest()


def _indices(values, n_rows, role):
    original = np.asarray(values)
    if original.ndim != 1 or original.dtype.kind not in "iu":
        raise FoldCandidateContractError(f"fold_candidate_{role}_indices_not_integer_vector")
    indices = original.astype(np.int64, copy=True)
    if (not indices.size or np.unique(indices).size != indices.size
            or np.any(indices < 0) or np.any(indices >= n_rows)):
        raise FoldCandidateContractError(f"fold_candidate_{role}_indices_invalid")
    return indices


@dataclass(frozen=True)
class FoldCandidateData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    selected_original_indices: np.ndarray
    fit_fingerprint: str


class FoldCandidateFactory:
    """Fresh selector configuration per training fold, bounded in-memory cache.

    The input boundary is the selector input, not upstream pipeline transforms.
    A factory owns immutable input/config snapshots and must not be reused across
    fits. Cache eviction may cause deterministic refits and is reported explicitly.
    No raw rows, labels or fitted state are returned in public diagnostics.
    """

    def __init__(self, selector, X, y, n_final_features, *,
                 resampling_plan_provider=None, resampling_policy="iid",
                 max_cache_bytes=256 * 1024 * 1024, feature_ids=None):
        self._feature_ids = None
        if selector.correlation_mode == 'grouped':
            from .grouped_preparation import resolve_feature_ids

            self._feature_ids = resolve_feature_ids(X, feature_ids)
            if np.ma.isMaskedArray(y):
                raise FoldCandidateContractError('grouped_correlation_masked_target_unsupported')
        elif feature_ids is not None:
            raise FoldCandidateContractError('feature_ids_keyword_requires_grouped_correlation_mode')
        self._X = np.array(X, copy=True)
        self._y = np.array(y, copy=True).ravel()
        if self._X.ndim != 2 or self._X.shape[0] != self._y.size:
            raise FoldCandidateContractError("fold_candidate_input_shape_mismatch")
        self._X.setflags(write=False)
        self._y.setflags(write=False)
        self._selector_type = type(selector)
        self._config = deepcopy({
            name: getattr(selector, name)
            for name in inspect.signature(type(selector)).parameters
        })
        self._oracle = deepcopy(selector.oracle)
        self._n_final = int(n_final_features)
        self._policy = str(resampling_policy or "iid").strip().lower()
        self._provider = resampling_plan_provider
        if self._provider is not None and not bool(
            getattr(self._provider, "supports_source_row_indices", False)
        ):
            raise FoldCandidateContractError("fold_candidate_provider_cannot_subset_rows")
        if self._policy != "iid" and self._provider is None:
            raise FoldCandidateContractError("fold_candidate_non_iid_provider_missing")
        methods = self._config.get("enabled_methods")
        if methods is None:
            methods = [name for name, spec in METHOD_REGISTRY.items() if spec.default_enabled]
        if (any(str(name).startswith("diakrino") for name in methods)
                or self._config.get("diakrino_prior_sidecar_path")
                or self._oracle.use_diakrino_relevance_oracle
                or self._oracle.use_diakrino_selector_prior):
            raise FoldCandidateContractError("fold_candidate_static_sidecar_requires_fold_emitter")
        if self._config.get("wrapper_refine_enabled"):
            raise FoldCandidateContractError("fold_candidate_post_selection_wrapper_unsupported")
        self._limit = int(max_cache_bytes)
        if self._limit <= 0:
            raise FoldCandidateContractError("fold_candidate_cache_limit_must_be_positive")
        self._config_digest = _digest((self._config, self._oracle, self._n_final, self._policy))
        self._input_digest = _digest((self._X, self._y, self._feature_ids))
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._fits = 0
        self._hits = 0
        self._evictions = 0
        self._uncached = 0
        self._missing = 0

    def _fold_provider(self, train_indices):
        if self._provider is None:
            return None

        def provider(**request):
            local = request.pop("source_row_indices", None)
            positions = train_indices if local is None else train_indices[
                _indices(local, len(train_indices), "nested_train")
            ]
            observed_y = np.asarray(request["y"]).ravel()
            if not np.array_equal(observed_y, self._y[positions]):
                raise FoldCandidateContractError("fold_candidate_provider_row_identity_mismatch")
            plan = self._provider(**request, source_row_indices=positions.copy())
            pairs = list(plan.index_pairs() if hasattr(plan, "index_pairs") else plan)
            if 'n_splits' in request and 'n_repeats' in request:
                expected = int(request['n_splits']) * int(request['n_repeats'])
                if len(pairs) != expected:
                    raise FoldCandidateContractError(
                        f"fold_candidate_incomplete_child_split_plan:expected={expected}:actual={len(pairs)}"
                    )
            return pairs

        provider.supports_source_row_indices = True
        return provider

    @property
    def requires_conformal_evidence(self):
        return bool(self._policy == 'iid' and self._config.get('use_conformal_efficiency'))

    def _library(self, train, validation):
        if np.intersect1d(train, validation).size:
            raise FoldCandidateContractError("fold_candidate_train_validation_overlap")
        key = _digest((self._input_digest, self._config_digest, train, validation))
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key][0]
        selector = self._selector_type(**deepcopy(self._config))
        selector.oracle = deepcopy(self._oracle)
        prepared = selector._prepare_candidate_methods(
            self._X[train], self._y[train], self._n_final,
            resampling_plan_provider=self._fold_provider(train),
            resampling_policy=self._policy,
            **({'feature_ids': self._feature_ids} if self._feature_ids is not None else {}),
        )
        candidates, _, _, _ = build_candidate_library(
            prepared.X_uncorr.shape[1], prepared.method_results, prepared.method_runtimes,
            n_target=prepared.n_target, n_final_features=self._n_final,
            safe_normalize_scores_fn=selector._safe_normalize_scores,
            calculate_weighted_votes_fn=selector._calculate_weighted_votes,
            mnpo_include_legacy_consensus=selector.mnpo_include_legacy_consensus,
            mnpo_include_majority_consensus=selector.mnpo_include_majority_consensus,
            rank_aggregation_mode=selector.rank_aggregation_mode,
        )
        fit_fingerprint = _digest((
            self._config_digest, train, self._X[train], self._y[train], self._feature_ids,
        ))
        entry = (prepared, candidates, fit_fingerprint)
        # Serialized size includes method payloads and scaler state, not just X.
        # Temporary serialization is released immediately; oversized fits remain
        # usable but uncached rather than exceeding the declared retained bound.
        size = len(pickle.dumps(entry, protocol=5))
        self._fits += 1
        if size <= self._limit:
            while self._cache and self._cache_bytes + size > self._limit:
                _, (_, removed_size) = self._cache.popitem(last=False)
                self._cache_bytes -= removed_size
                self._evictions += 1
            self._cache[key] = (entry, size)
            self._cache_bytes += size
        else:
            self._uncached += 1
        return entry

    def for_candidate(self, name, train_indices, validation_indices):
        train = _indices(train_indices, len(self._y), "train")
        validation = _indices(validation_indices, len(self._y), "validation")
        prepared, candidates, fingerprint = self._library(train, validation)
        candidate = candidates.get(name)
        if candidate is None:
            self._missing += 1
            return None
        selected = np.asarray(candidate["selected_indices"], dtype=int)
        if not selected.size:
            self._missing += 1
            return None
        return FoldCandidateData(
            X_train=prepared.X_uncorr[:, selected].copy(),
            y_train=self._y[train].copy(),
            X_validation=prepared.transform(self._X[validation])[:, selected],
            y_validation=self._y[validation].copy(),
            selected_original_indices=prepared.feature_mapping[selected].copy(),
            fit_fingerprint=fingerprint,
        )

    def diagnostics(self):
        return {
            "scope": "selector_input_boundary", "input_sha256": self._input_digest,
            "config_sha256": self._config_digest, "library_fits": self._fits,
            "cache_hits": self._hits, "cache_evictions": self._evictions,
            "uncached_oversize_fits": self._uncached, "missing_candidate_requests": self._missing,
            "cache_serialized_bytes": self._cache_bytes, "cache_limit_bytes": self._limit,
        }
