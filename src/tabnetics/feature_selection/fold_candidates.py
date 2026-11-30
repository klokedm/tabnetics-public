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
    selected_feature_lineage: tuple = ()
    feature_space: str = "selector_input"


class FoldCandidateFactory:
    """Fresh selector configuration per training fold, bounded in-memory cache.

    By default the boundary is selector input. The private raw numeric provider
    additionally refits upstream pipeline transforms on each training fold.
    A factory owns immutable input/config snapshots and must not be reused across
    fits. Cache eviction may cause deterministic refits and is reported explicitly.
    No raw rows, labels or fitted state are returned in public diagnostics.
    """

    def __init__(self, selector, X, y, n_final_features, *,
                 resampling_plan_provider=None, resampling_policy="iid",
                 resampling_context=None,
                 max_cache_bytes=256 * 1024 * 1024, feature_ids=None,
                 input_provider=None):
        self._policy = str(resampling_policy or "iid").strip().lower()
        copula_requested = (
            METHOD_REGISTRY["copula_knockoff"].default_enabled
            if selector.enabled_methods is None else "copula_knockoff" in selector.enabled_methods
        )
        self._structured_copula = self._policy != "iid" and copula_requested
        nsc_requested = (
            METHOD_REGISTRY["nearest_shrunken_centroid"].default_enabled
            if selector.enabled_methods is None else "nearest_shrunken_centroid" in selector.enabled_methods
        )
        self._structured_nsc = self._policy != "iid" and nsc_requested
        rfecv_requested = (METHOD_REGISTRY["rfecv"].default_enabled
            if selector.enabled_methods is None else "rfecv" in selector.enabled_methods)
        self._structured_rfecv = self._policy != "iid" and rfecv_requested
        oaenet_requested = (METHOD_REGISTRY["oaenet"].default_enabled
            if selector.enabled_methods is None else "oaenet" in selector.enabled_methods)
        self._structured_oaenet = self._policy != "iid" and oaenet_requested
        joint_auc_requested = (METHOD_REGISTRY["joint_auc_l1"].default_enabled
            if selector.enabled_methods is None else "joint_auc_l1" in selector.enabled_methods)
        self._structured_joint_auc = self._policy != "iid" and joint_auc_requested
        from .scoring_plans import ITERATIVE_METHOD_PURPOSES
        self._iterative_requested = tuple(name for name in ITERATIVE_METHOD_PURPOSES
            if (METHOD_REGISTRY[name].default_enabled if selector.enabled_methods is None else name in selector.enabled_methods))
        self._structured_iterative = self._policy != "iid" and bool(self._iterative_requested)
        ova_requested = (METHOD_REGISTRY["ova_ensemble"].default_enabled
            if selector.enabled_methods is None else "ova_ensemble" in selector.enabled_methods)
        self._structured_ova = self._policy != "iid" and ova_requested
        bootstrap_lasso_requested = (METHOD_REGISTRY["stability_lasso"].default_enabled
            if selector.enabled_methods is None else "stability_lasso" in selector.enabled_methods)
        self._structured_bootstrap_lasso = self._policy != "iid" and bootstrap_lasso_requested
        from .scoring_plans import SUBSAMPLE_METHODS
        self._subsample_requested = tuple(name for name in SUBSAMPLE_METHODS
            if (METHOD_REGISTRY[name].default_enabled if selector.enabled_methods is None else name in selector.enabled_methods))
        self._structured_subsample = self._policy != "iid" and bool(self._subsample_requested)
        from .scoring_plans import subsample_selector_options
        self._subsample_seed_snapshot = {name: selector._derive_method_seed(name) for name in SUBSAMPLE_METHODS}
        self._subsample_options_snapshot = subsample_selector_options(selector)
        self._subsample_problem_snapshot = selector.problem_type
        self._structured_scoring = (self._structured_copula or self._structured_nsc
                                   or self._structured_rfecv or self._structured_oaenet or self._structured_joint_auc or self._structured_iterative or self._structured_ova or self._structured_bootstrap_lasso or self._structured_subsample)
        self._scoring_purpose = ("copula_lcd_cv" if self._structured_copula else
            "nsc_proxy_cv" if self._structured_nsc else "rfecv_tuning_cv" if self._structured_rfecv else
            "oaenet_tuning_cv" if self._structured_oaenet else
            "joint_auc_tuning_cv" if self._structured_joint_auc else ITERATIVE_METHOD_PURPOSES[self._iterative_requested[0]] if self._structured_iterative else "ova_calibration_cv" if self._structured_ova else "bootstrap_lasso_cv" if self._structured_bootstrap_lasso else "subsample_loss_holdout" if self._structured_subsample else "copula_lcd_cv")
        from .scoring_plans import scoring_prefix
        self._scoring_prefix = scoring_prefix(self._scoring_purpose)
        self._context = None
        if resampling_context is not None or self._structured_scoring:
            from .scoring_plans import scoring_context
            self._context = scoring_context(resampling_context, y, self._policy, self._scoring_purpose)
        if self._structured_nsc:
            from .scoring_plans import validate_nsc_inputs
            validate_nsc_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type)
        if self._structured_rfecv:
            from .scoring_plans import validate_rfecv_inputs, validate_rfecv_config, rfecv_counts
            validate_rfecv_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type)
            validate_rfecv_config(selector.n_bootstrap_iterations, selector._derive_method_seed("rfecv"))
            rfecv_counts(y, selector.problem_type, selector.inner_cv_splits, selector.inner_cv_repeats)
        if self._structured_oaenet:
            from .scoring_plans import validate_oaenet_inputs, validate_oaenet_selector_options, validate_oaenet_seed
            validate_oaenet_selector_options(selector)
            validate_oaenet_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type)
            validate_oaenet_seed(selector._derive_method_seed("oaenet"))
        if self._structured_joint_auc:
            from .scoring_plans import validate_joint_auc_inputs, validate_joint_auc_seed
            validate_joint_auc_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type)
            validate_joint_auc_seed(selector._derive_method_seed("joint_auc_l1"))
        if self._structured_subsample:
            from .scoring_plans import validate_subsample_inputs
            self._validate_subsample_selector(selector)
            validate_subsample_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type)
        if self._structured_bootstrap_lasso:
            from .scoring_plans import exclude_nominal_portfolio_lasso
            self._validate_bootstrap_lasso_selector(selector)
            exclude_nominal_portfolio_lasso(selector, X, y, self._context, resampling_plan_provider)
        if self._structured_ova:
            from .scoring_plans import validate_ova_inputs, validate_ova_options, ova_selector_options
            validate_ova_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type)
            validate_ova_options(ova_selector_options(selector), selector._derive_method_seed("ova_ensemble"))
        if self._structured_iterative:
            from .scoring_plans import validate_iterative_inputs
            self._validate_iterative_selector(selector)
            for name in self._iterative_requested:
                validate_iterative_inputs(X, y, self._context, resampling_plan_provider, selector.problem_type, ITERATIVE_METHOD_PURPOSES[name])
        if input_provider is not None:
            from tabnetics.pipeline.fold_inputs import RawNumericFoldInputProvider
            if type(input_provider) is not RawNumericFoldInputProvider:
                raise FoldCandidateContractError("fold_candidate_input_provider_type_invalid")
            if self._structured_subsample:
                self._validate_subsample_selector(input_provider.new_selector())
            if self._structured_bootstrap_lasso:
                self._validate_bootstrap_lasso_selector(input_provider.new_selector())
            if self._structured_ova:
                self._validate_ova_selector(input_provider.new_selector())
            if self._structured_iterative:
                self._validate_iterative_selector(input_provider.new_selector())
            if self._structured_oaenet:
                from .scoring_plans import validate_oaenet_selector_options
                validate_oaenet_selector_options(input_provider.new_selector())
            if self._context is not None:
                from .scoring_plans import (
                    require_matching_scoring_context, require_matching_scoring_labels,
                    strict_scoring_rows, scoring_child_context,
                )
                rows = strict_scoring_rows(input_provider.rows, self._scoring_purpose)
                require_matching_scoring_context(
                    self._context,
                    scoring_child_context(
                        input_provider.scope.context, rows, self._scoring_purpose,
                        parent_split_fingerprint=input_provider.parent_split_fingerprint,
                    ),
                    self._scoring_purpose,
                )
                require_matching_scoring_labels(y, input_provider.scope.y[list(rows)], self._scoring_purpose)
            input_provider.validate_alignment(selector, y, feature_ids)
            if int(n_final_features) != int(input_provider.scope.config.n_final_features):
                raise FoldCandidateContractError("raw_fold_requested_feature_count_mismatch")
        self._input_provider = input_provider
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
        if input_provider is not None:
            selector = input_provider.new_selector()
        self._oaenet_option_provenance = None
        if self._structured_oaenet:
            from .scoring_plans import validate_oaenet_selector_options
            self._oaenet_option_provenance = validate_oaenet_selector_options(selector)
        self._selector_type = type(selector)
        self._config = deepcopy({
            name: getattr(selector, name)
            for name in inspect.signature(type(selector)).parameters
        })
        self._oracle = deepcopy(selector.oracle)
        self._n_final = int(n_final_features)
        self._provider = resampling_plan_provider
        if self._provider is not None and not bool(
            getattr(self._provider, "supports_source_row_indices", False)
        ):
            if self._structured_scoring:
                from .scoring_plans import scoring_contract_violation
                raise scoring_contract_violation("Scoring child provider cannot subset rows.",
                    f"{self._scoring_prefix}_provider_cannot_subset", self._scoring_purpose)
            raise FoldCandidateContractError("fold_candidate_provider_cannot_subset_rows")
        if self._policy != "iid" and self._provider is None:
            if self._structured_scoring:
                from .scoring_plans import scoring_contract_violation
                raise scoring_contract_violation("Scoring child provider is missing.",
                    f"{self._scoring_prefix}_scoring_provider_missing", self._scoring_purpose)
            raise FoldCandidateContractError("fold_candidate_non_iid_provider_missing")
        if self._config.get("wrapper_refine_enabled"):
            raise FoldCandidateContractError("fold_candidate_post_selection_wrapper_unsupported")
        self._limit = int(max_cache_bytes)
        if self._limit <= 0:
            raise FoldCandidateContractError("fold_candidate_cache_limit_must_be_positive")
        self._config_digest = _digest((self._config, self._oracle, self._n_final, self._policy))
        if self._structured_oaenet:
            self._config_digest = _digest((self._config_digest, self._oaenet_option_provenance))
        self._input_digest = _digest((self._X, self._y, self._feature_ids)) if input_provider is None else input_provider.identity_sha256
        if self._context is not None:
            self._input_digest = _digest((self._input_digest, self._context))
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._fits = 0
        self._hits = 0
        self._evictions = 0
        self._uncached = 0
        self._missing = 0
        self._copula_group_exclusions = {}
        self._upstream_protection_removals = {"rank": 0, "variance": 0}

    def _row_indices(self, values, n_rows, role):
        if not self._structured_scoring:
            return _indices(values, n_rows, role)
        from .scoring_plans import strict_scoring_rows, scoring_contract_error
        try:
            return _indices(strict_scoring_rows(values, self._scoring_purpose), n_rows, role)
        except ValueError as exc:
            raise scoring_contract_error(exc, self._scoring_purpose) from exc

    def _validate_subsample_selector(self, selector):
        from .scoring_plans import subsample_selector_options, validate_subsample_options
        from tabnetics.pipeline.resampling import _scoring_state
        from .scoring_plans import scoring_contract_violation, SUBSAMPLE_SCORING_PURPOSE
        options = subsample_selector_options(selector)
        for name in self._subsample_requested:
            validate_subsample_options(options, selector._derive_method_seed(name), selector.problem_type)
            if (selector._derive_method_seed(name) != self._subsample_seed_snapshot[name]
                    or selector.problem_type != self._subsample_problem_snapshot
                    or _scoring_state(tuple(sorted(options.items()))) != _scoring_state(tuple(sorted(self._subsample_options_snapshot.items())))):
                raise scoring_contract_violation("Reconstructed subsample options/seed differ from factory snapshot.", "subsample_raw_options_changed", SUBSAMPLE_SCORING_PURPOSE)

    def _validate_bootstrap_lasso_selector(self, selector):
        from .scoring_plans import bootstrap_lasso_selector_options, validate_bootstrap_lasso_options
        validate_bootstrap_lasso_options(bootstrap_lasso_selector_options(selector), selector._derive_method_seed("stability_lasso"))

    def _validate_ova_selector(self, selector):
        from .scoring_plans import validate_ova_options, ova_selector_options
        validate_ova_options(ova_selector_options(selector), selector._derive_method_seed("ova_ensemble"))

    def _validate_iterative_selector(self, selector):
        from .scoring_plans import (ITERATIVE_METHOD_PURPOSES, validate_iterative_options,
            iterative_selector_options, iterative_integer)
        for name in self._iterative_requested:
            purpose = ITERATIVE_METHOD_PURPOSES[name]
            validate_iterative_options(iterative_selector_options(selector, preparing=True), selector.problem_type, purpose)
            iterative_integer(selector._derive_method_seed(name), "seed", 0, purpose, 2**32-1)

    def _fold_provider(self, train_indices):
        if self._provider is None:
            return None
        if self._structured_scoring:
            train_indices = self._row_indices(train_indices, len(self._y), "train")

        def provider(**request):
            local = request.pop("source_row_indices", None)
            purpose = request.get("purpose")
            if purpose in {"ova_calibration_cv", "bootstrap_lasso_cv", "subsample_loss_holdout"} and local is None:
                from .scoring_plans import scoring_contract_violation
                raise scoring_contract_violation("Nested scoring requests require explicit source rows.",
                    "ova_source_rows_missing" if purpose == "ova_calibration_cv" else "subsample_source_rows_missing" if purpose == "subsample_loss_holdout" else "bootstrap_lasso_source_rows_missing", purpose)
            scoring_request = purpose in {"copula_lcd_cv", "nsc_proxy_cv", "rfecv_tuning_cv", "oaenet_tuning_cv", "joint_auc_tuning_cv", "iterative_pruning_cv", "iterative_pruning_bounded_cv", "ova_calibration_cv", "bootstrap_lasso_cv", "subsample_loss_holdout"}
            if scoring_request and local is not None:
                from .scoring_plans import strict_scoring_rows
                local = strict_scoring_rows(local, purpose)
            positions = train_indices if local is None else train_indices[
                self._row_indices(local, len(train_indices), "nested_train")
            ]
            observed_y = np.asarray(request["y"]).ravel()
            if scoring_request:
                from .scoring_plans import require_matching_scoring_labels
                require_matching_scoring_labels(request["y"], self._y[positions], purpose)
                if purpose == "subsample_loss_holdout":
                    from .scoring_plans import require_subsample_request, SUBSAMPLE_OPTION_MAP
                    require_subsample_request(dict(request, source_row_indices=tuple(positions.tolist())),
                        self._config["problem_type"], {name: self._config[attr] for name, attr in SUBSAMPLE_OPTION_MAP.items()})
                    if request["method_seed"] != self._subsample_seed_snapshot[request["origin_method"]]:
                        from .scoring_plans import scoring_contract_violation
                        raise scoring_contract_violation("Subsample method seed differs from parent selector.", "subsample_method_seed_mismatch", purpose)
                if purpose == "bootstrap_lasso_cv":
                    from .scoring_plans import require_bootstrap_lasso_request
                    lasso_expected = require_bootstrap_lasso_request(
                        dict(request, source_row_indices=tuple(positions.tolist())), self._config["problem_type"], self._config)
                if purpose == "ova_calibration_cv":
                    from .scoring_plans import require_ova_request
                    ova_expected, ova_binary = require_ova_request(
                        dict(request, source_row_indices=tuple(positions.tolist())), self._config["ova_calibration_cv"])
                if purpose in {"iterative_pruning_cv", "iterative_pruning_bounded_cv"}:
                    from .scoring_plans import require_iterative_request
                    require_iterative_request(request, self._config["problem_type"], self._config["inner_cv_splits"], self._config["inner_cv_repeats"])
                if purpose == "joint_auc_tuning_cv":
                    from .scoring_plans import require_joint_auc_request
                    require_joint_auc_request(request)
                if purpose == "oaenet_tuning_cv":
                    from .scoring_plans import require_oaenet_request
                    require_oaenet_request(request)
                if purpose == "rfecv_tuning_cv":
                    from .scoring_plans import require_rfecv_request
                    require_rfecv_request(request, self._config["problem_type"],
                        self._config["inner_cv_splits"], self._config["inner_cv_repeats"])
            if not np.array_equal(observed_y, self._y[positions]):
                raise FoldCandidateContractError("fold_candidate_provider_row_identity_mismatch")
            plan = self._provider(**request, source_row_indices=(tuple(positions.tolist()) if purpose in {"bootstrap_lasso_cv", "subsample_loss_holdout"} else positions.copy()))
            if scoring_request:
                from .scoring_plans import validate_method_scoring_plan, scoring_child_context, nsc_split_count
                if purpose == "subsample_loss_holdout":
                    from .scoring_plans import require_subsample_request, validate_subsample_plan, SUBSAMPLE_OPTION_MAP
                    require_subsample_request(dict(request, source_row_indices=tuple(positions.tolist())),
                        self._config["problem_type"], {name: self._config[attr] for name, attr in SUBSAMPLE_OPTION_MAP.items()})
                    if request["method_seed"] != self._subsample_seed_snapshot[request["origin_method"]]:
                        from .scoring_plans import scoring_contract_violation
                        raise scoring_contract_violation("Subsample method seed differs from parent selector.", "subsample_method_seed_mismatch", purpose)
                    require_matching_scoring_labels(request["y"], self._y[positions], purpose)
                    return validate_subsample_plan(plan, scoring_child_context(self._context, positions, purpose),
                        request["y"], self._config["problem_type"], self._config["stability_validation_min_samples"])
                if purpose == "bootstrap_lasso_cv":
                    from .scoring_plans import require_bootstrap_lasso_request, validate_bootstrap_lasso_plan
                    require_bootstrap_lasso_request(dict(request, source_row_indices=tuple(positions.tolist())),
                        self._config["problem_type"], self._config)
                    require_matching_scoring_labels(request["y"], self._y[positions], purpose)
                    context = scoring_child_context(self._context, positions, purpose)
                    if (self._config.get("grouped_lasso_policy") == "skip_unsupported_draws"
                            and self._policy in {"group", "stratified_group"}
                            and self._config["problem_type"] == "classification"):
                        # The worker checks class coverage before any fit and records unsupported draws.
                        return validate_method_scoring_plan(plan, context, request["y"], purpose, lasso_expected)
                    return validate_bootstrap_lasso_plan(plan, context, request["y"], lasso_expected,
                                                         self._config["problem_type"])
                if purpose == "ova_calibration_cv":
                    from .scoring_plans import require_ova_request, validate_ova_plan
                    _, after_binary = require_ova_request(dict(request, source_row_indices=tuple(positions.tolist())), self._config["ova_calibration_cv"])
                    require_matching_scoring_labels(request["y"], self._y[positions], purpose)
                    if after_binary != ova_binary: raise ValueError("OVA target changed during parent provider call")
                    return validate_ova_plan(plan, scoring_child_context(self._context, positions, purpose), ova_binary, ova_expected)
                if purpose in {"iterative_pruning_cv", "iterative_pruning_bounded_cv"}:
                    from .scoring_plans import validate_iterative_plan
                    return validate_iterative_plan(plan, scoring_child_context(self._context, positions, purpose),
                        request["y"], purpose, request["n_splits"]*request["n_repeats"], self._config["problem_type"])
                if purpose == "joint_auc_tuning_cv":
                    from .scoring_plans import validate_joint_auc_plan
                    return validate_joint_auc_plan(plan, scoring_child_context(self._context, positions, purpose), request["y"])
                if purpose == "oaenet_tuning_cv":
                    from .scoring_plans import validate_oaenet_plan
                    return validate_oaenet_plan(plan, scoring_child_context(self._context, positions, purpose), request["y"])
                if purpose == "rfecv_tuning_cv":
                    from .scoring_plans import validate_rfecv_plan
                    return validate_rfecv_plan(plan, scoring_child_context(self._context, positions, purpose),
                        request["y"], request["n_splits"] * request["n_repeats"], self._config["problem_type"])
                expected = 5 if purpose == "copula_lcd_cv" else nsc_split_count(request["y"])
                return validate_method_scoring_plan(plan,
                    scoring_child_context(self._context, positions, purpose), request["y"], purpose, expected)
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
        if self._structured_scoring:
            train = self._row_indices(train, len(self._y), "train")
            validation = self._row_indices(validation, len(self._y), "validation")
        if np.intersect1d(train, validation).size:
            if self._structured_scoring:
                from .scoring_plans import scoring_contract_violation
                raise scoring_contract_violation("Candidate train/validation rows overlap.",
                    f"{self._scoring_prefix}_candidate_overlap", self._scoring_purpose)
            raise FoldCandidateContractError("fold_candidate_train_validation_overlap")
        key = _digest((self._input_digest, self._config_digest, train, validation))
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key][0]
        upstream = None
        if self._structured_scoring:
            from .scoring_plans import scoring_child_context
            child_context = scoring_child_context(self._context, train, self._scoring_purpose)
        else:
            child_context = None if self._context is None else self._context.take(train)
        fold_ids = self._feature_ids
        if self._input_provider is None:
            selector = self._selector_type(**deepcopy(self._config))
            if self._structured_subsample:
                self._validate_subsample_selector(selector)
            if self._structured_bootstrap_lasso:
                self._validate_bootstrap_lasso_selector(selector)
            if self._structured_ova:
                self._validate_ova_selector(selector)
            if self._structured_iterative:
                self._validate_iterative_selector(selector)
            if self._structured_oaenet:
                from .scoring_plans import validate_oaenet_selector_options
                validate_oaenet_selector_options(selector)
                selector._oaenet_option_provenance = deepcopy(self._oaenet_option_provenance)
                validate_oaenet_selector_options(selector)
            selector.oracle = deepcopy(self._oracle)
            fit_X = self._X[train]
        else:
            if child_context is not None:
                from .scoring_plans import require_matching_scoring_context, scoring_child_context
                require_matching_scoring_context(
                    child_context,
                    scoring_child_context(
                        self._input_provider.scope.context, self._input_provider.rows[train], self._scoring_purpose,
                        parent_split_fingerprint=self._input_provider.parent_split_fingerprint,
                    ),
                    self._scoring_purpose,
                )
            selector = self._input_provider.new_selector()
            if self._structured_subsample:
                self._validate_subsample_selector(selector)
            if self._structured_bootstrap_lasso:
                self._validate_bootstrap_lasso_selector(selector)
            if self._structured_ova:
                self._validate_ova_selector(selector)
            if self._structured_iterative:
                self._validate_iterative_selector(selector)
            if self._structured_oaenet:
                from .scoring_plans import validate_oaenet_selector_options
                validate_oaenet_selector_options(selector)
            upstream = self._input_provider.fit(train)
            fit_X = upstream.train
            fold_ids = upstream.feature_ids
            if fold_ids is not None:
                selector.correlation_protected_feature_ids = tuple(
                    name for name in selector.correlation_protected_feature_ids if name in fold_ids
                )
                self._upstream_protection_removals["rank"] += upstream.protected_removed_by_rank
                self._upstream_protection_removals["variance"] += upstream.protected_removed_by_variance
        prepared = selector._prepare_candidate_methods(
            fit_X, self._y[train], self._n_final,
            resampling_plan_provider=self._fold_provider(train),
            resampling_policy=self._policy,
            **({"resampling_context": child_context} if child_context is not None else {}),
            **({'feature_ids': fold_ids} if fold_ids is not None else {}),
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
        )) if upstream is None else _digest((self._config_digest, upstream.fit_sha256))
        if child_context is not None:
            fit_fingerprint = _digest((fit_fingerprint, child_context))
        copula_exclusion = getattr(selector, "resampling_diagnostics_", {}).get("copula_group_floor")
        if copula_exclusion is not None:
            self._copula_group_exclusions[fit_fingerprint] = dict(copula_exclusion)
        entry = (prepared, candidates, fit_fingerprint, upstream)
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
        train = self._row_indices(train_indices, len(self._y), "train")
        validation = self._row_indices(validation_indices, len(self._y), "validation")
        prepared, candidates, fingerprint, upstream = self._library(train, validation)
        candidate = candidates.get(name)
        if candidate is None:
            self._missing += 1
            return None
        selected = np.asarray(candidate["selected_indices"], dtype=int)
        if not selected.size:
            self._missing += 1
            return None
        original = prepared.feature_mapping[selected].copy()
        lineage = ()
        feature_space = "selector_input"
        validation_X = self._X[validation]
        if upstream is not None:
            validation_X = self._input_provider.transform(upstream, validation, feature_ids=upstream.feature_ids)
            lineage = tuple(upstream.axis[int(i)] for i in original)
            scalar = all(item.kind == "source_feature" for item in lineage)
            feature_space = "raw_source_features" if scalar else "generated_upstream_components"
            original = (np.asarray([item.source_positions[0] for item in lineage], dtype=int)
                        if scalar else np.asarray([], dtype=int))
        return FoldCandidateData(
            X_train=prepared.X_uncorr[:, selected].copy(),
            y_train=self._y[train].copy(),
            X_validation=prepared.transform(validation_X)[:, selected],
            y_validation=self._y[validation].copy(),
            selected_original_indices=original,
            fit_fingerprint=fingerprint,
            selected_feature_lineage=lineage,
            feature_space=feature_space,
        )

    def diagnostics(self):
        return {
            "scope": ("selector_input_boundary" if self._input_provider is None
                      else self._input_provider.diagnostics()["scope"]), "input_sha256": self._input_digest,
            "config_sha256": self._config_digest, "library_fits": self._fits,
            "cache_hits": self._hits, "cache_evictions": self._evictions,
            "uncached_oversize_fits": self._uncached, "missing_candidate_requests": self._missing,
            "cache_serialized_bytes": self._cache_bytes, "cache_limit_bytes": self._limit,
            **({"copula_group_exclusions": dict(self._copula_group_exclusions)}
               if self._copula_group_exclusions else {}),
            **({"upstream": self._input_provider.diagnostics(),
                "upstream_protected_removals_across_fits": dict(self._upstream_protection_removals)}
               if self._input_provider is not None else {}),
        }
