"""MNPO rank aggregation, wrapper refinement, and legacy consensus.

Standalone functions extracted from FeatureSelector (base.py).
"""

import numpy as np
import scipy.stats as sps
from typing import Dict, Any


# ---------------------------------------------------------------------------
# 1. wrapper_refine_subset_score
# ---------------------------------------------------------------------------
def wrapper_refine_subset_score(X, y, feature_subset,
                                get_inner_cv_splits_fn, fit_and_score_fold_fn):
    """Score one feature subset using the same inner-CV fit/score pathway as MNPO."""
    subset = np.asarray(feature_subset, dtype=int).ravel()
    subset = np.array(sorted(set(int(i) for i in subset if 0 <= int(i) < X.shape[1])), dtype=int)
    if subset.size == 0:
        return float("-inf")

    try:
        splits = get_inner_cv_splits_fn(X, y)
    except Exception as exc:
        return float("-inf")
    if not splits:
        return float("-inf")

    scores = []
    for train_idx, val_idx in splits:
        X_train = X[train_idx][:, subset]
        y_train = y[train_idx]
        X_val = X[val_idx][:, subset]
        y_val = y[val_idx]
        try:
            result = fit_and_score_fold_fn(X_train, y_train, X_val, y_val)
            fold_score = result[0] if isinstance(result, tuple) else result
        except Exception as exc:
            continue
        if np.isfinite(fold_score):
            scores.append(float(fold_score))

    if not scores:
        return float("-inf")
    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# 2. apply_wrapper_refinement
# ---------------------------------------------------------------------------
def apply_wrapper_refinement(
    X, y, vote_ranking, n_final_features,
    *,
    wrapper_refine_enabled,
    wrapper_refine_top_k,
    wrapper_refine_max_add,
    wrapper_refine_min_gain,
    get_inner_cv_splits_fn,
    fit_and_score_fold_fn,
):
    """
    Greedy wrapper refinement over top-ranked features.
    Uses inner-CV score improvements and falls back to vote ranking fill.
    """
    ranking_raw = np.asarray(vote_ranking, dtype=int).ravel()
    seen = set()
    ordered = []
    for idx in ranking_raw:
        idx_i = int(idx)
        if not (0 <= idx_i < X.shape[1]) or idx_i in seen:
            continue
        seen.add(idx_i)
        ordered.append(idx_i)
    ranking = np.asarray(ordered, dtype=int)
    target = int(max(1, min(int(n_final_features), ranking.size)))

    metadata: Dict[str, Any] = {
        "wrapper_refine_enabled": bool(wrapper_refine_enabled),
        "wrapper_refine_applied": False,
        "wrapper_refine_pool_size": 0,
        "wrapper_refine_wrapper_cap": 0,
        "wrapper_refine_min_gain": float(wrapper_refine_min_gain),
        "wrapper_refine_evaluations": 0,
        "wrapper_refine_score_initial": float("nan"),
        "wrapper_refine_score_final": float("nan"),
        "wrapper_refine_stop_reason": "disabled",
    }

    if ranking.size == 0:
        metadata["wrapper_refine_stop_reason"] = "empty_ranking"
        return np.array([], dtype=int), metadata
    if not wrapper_refine_enabled:
        return ranking[:target], metadata

    pool_size = int(min(max(1, wrapper_refine_top_k), ranking.size))
    pool = np.asarray(ranking[:pool_size], dtype=int)
    wrapper_cap = int(min(target, pool.size, max(1, wrapper_refine_max_add)))
    metadata["wrapper_refine_pool_size"] = int(pool_size)
    metadata["wrapper_refine_wrapper_cap"] = int(wrapper_cap)

    selected = [int(pool[0])]
    best_score = wrapper_refine_subset_score(
        X, y, selected, get_inner_cv_splits_fn, fit_and_score_fold_fn,
    )
    metadata["wrapper_refine_score_initial"] = float(best_score if np.isfinite(best_score) else float("nan"))
    evaluations = 1

    stop_reason = "wrapper_cap_reached"
    while len(selected) < wrapper_cap:
        best_feat = None
        best_candidate_score = float("-inf")
        for feat in pool:
            feat_i = int(feat)
            if feat_i in selected:
                continue
            cand = selected + [feat_i]
            score = wrapper_refine_subset_score(
                X, y, cand, get_inner_cv_splits_fn, fit_and_score_fold_fn,
            )
            evaluations += 1
            if score > best_candidate_score:
                best_candidate_score = score
                best_feat = feat_i

        if best_feat is None:
            stop_reason = "no_candidate"
            break

        if np.isfinite(best_score) and np.isfinite(best_candidate_score):
            if best_candidate_score <= (best_score + wrapper_refine_min_gain):
                stop_reason = "min_gain_not_met"
                break

        selected.append(int(best_feat))
        best_score = float(best_candidate_score)

    # Fill remainder from vote ranking to preserve target cardinality.
    selected_set = set(int(i) for i in selected)
    for feat in ranking:
        feat_i = int(feat)
        if feat_i in selected_set:
            continue
        selected.append(feat_i)
        selected_set.add(feat_i)
        if len(selected) >= target:
            break

    refined = np.asarray(selected[:target], dtype=int)
    baseline = np.asarray(ranking[:target], dtype=int)
    metadata["wrapper_refine_applied"] = bool(
        refined.size == baseline.size and np.any(refined != baseline)
    )
    metadata["wrapper_refine_evaluations"] = int(evaluations)
    metadata["wrapper_refine_score_final"] = float(best_score if np.isfinite(best_score) else float("nan"))
    metadata["wrapper_refine_stop_reason"] = str(stop_reason)

    return refined, metadata


# ---------------------------------------------------------------------------
# 3. build_rank_aggregation_candidate
# ---------------------------------------------------------------------------
def build_rank_aggregation_candidate(
    source_candidates, n_target, n_final_features, n_features,
    *,
    rank_aggregation_mode,
    normalize_fn, declared_methods=None,
):
    """
    Build a synthetic candidate from per-method rankings.
    Supports:
      - Borda: sum of reversed-rank points.
      - RRA: robust rank aggregation score via order-statistic Beta CDF p-values.
    """
    mode = str(rank_aggregation_mode).strip().lower()
    if mode == "none":
        return None
    if len(source_candidates) < 2 or n_features <= 0:
        return None

    rank_cap = int(min(n_features, max(8, int(n_target), int(n_final_features))))
    if mode == "family_rrf":
        from ..rank_fusion import _family_candidate

        return _family_candidate(source_candidates, n_features, max(1, n_target, n_final_features), rank_cap, declared_methods)

    default_rank = float(rank_cap + 1)
    source_names = list(source_candidates.keys())
    n_sources = int(len(source_names))

    rank_matrix = np.full((n_sources, n_features), default_rank, dtype=float)
    for row, source_name in enumerate(source_names):
        score_vector = np.asarray(
            source_candidates[source_name].get("score_vector", np.zeros(n_features, dtype=float)),
            dtype=float,
        ).ravel()
        if score_vector.size != n_features:
            padded = np.zeros(n_features, dtype=float)
            upto = int(min(n_features, score_vector.size))
            if upto > 0:
                padded[:upto] = score_vector[:upto]
            score_vector = padded
        score_vector = np.nan_to_num(score_vector, nan=0.0, posinf=0.0, neginf=0.0)
        ranked = np.argsort(score_vector)[::-1][:rank_cap]
        if ranked.size > 0:
            rank_matrix[row, ranked] = np.arange(1, ranked.size + 1, dtype=float)

    method_result: Dict[str, Any] = {
        "method": f"rank_aggregate_{mode}",
        "rank_aggregation_mode": mode,
        "rank_aggregation_n_methods": n_sources,
        "rank_aggregation_rank_cap": int(rank_cap),
        "rank_aggregation_source_methods": list(source_names),
    }

    if mode == "borda":
        points = np.maximum(0.0, default_rank - rank_matrix)
        agg_scores = np.sum(points, axis=0)
    else:
        normalized_ranks = np.clip(rank_matrix / default_rank, 1e-12, 1.0)
        sorted_ranks = np.sort(normalized_ranks, axis=0)
        p_values = np.ones(n_features, dtype=float)
        for k in range(n_sources):
            cdf_vals = sps.beta.cdf(sorted_ranks[k], a=float(k + 1), b=float(n_sources - k))
            cdf_vals = np.nan_to_num(cdf_vals, nan=1.0, posinf=1.0, neginf=1.0)
            p_values = np.minimum(p_values, cdf_vals)
        agg_scores = -np.log10(np.clip(p_values, 1e-12, 1.0))
        method_result["rank_aggregation_p_values"] = np.asarray(p_values, dtype=float)

    agg_scores = np.asarray(normalize_fn(agg_scores), dtype=float).ravel()
    agg_scores = np.nan_to_num(agg_scores, nan=0.0, posinf=0.0, neginf=0.0)
    if agg_scores.size != n_features:
        padded = np.zeros(n_features, dtype=float)
        upto = int(min(n_features, agg_scores.size))
        if upto > 0:
            padded[:upto] = agg_scores[:upto]
        agg_scores = padded
    if np.max(agg_scores) <= 0:
        return None

    k_select = int(min(n_features, max(1, int(n_target), int(n_final_features))))
    selected = np.argsort(agg_scores)[::-1][:k_select]
    selected = np.asarray(selected, dtype=int)

    method_result["selected_indices"] = selected
    method_result["scores"] = {int(i): float(agg_scores[i]) for i in selected}
    candidate_name = f"rank_aggregate_{mode}"
    candidate_payload = {
        "selected_indices": selected,
        "score_vector": agg_scores,
        "runtime_sec": 0.0,
        "method_result": method_result,
    }
    return candidate_name, candidate_payload


class IterativeScoringSession:
    """One protected method invocation; no state shared with other wrappers."""

    def __init__(self, X, y, target, *, method, context, provider, options, seed, problem_type, fold_fn):
        from ..scoring_plans import (ITERATIVE_METHOD_PURPOSES, validate_iterative_inputs,
            validate_iterative_options, iterative_integer, iterative_targets, iterative_matrix)
        self.purpose = ITERATIVE_METHOD_PURPOSES[method]
        self.context = validate_iterative_inputs(X, y, context, provider, problem_type, self.purpose)
        self.options = validate_iterative_options(options, problem_type, self.purpose)
        self.seed = iterative_integer(seed, "seed", 0, self.purpose, 2**32-1)
        self.target = iterative_integer(target, "target", 1, self.purpose)
        self.X = iterative_matrix(X, self.purpose).copy()
        self.X.setflags(write=False)
        self.y = np.asarray(y).copy()
        self.y.setflags(write=False)
        self.labels = iterative_targets(y, problem_type, self.purpose)
        self.problem_type, self.provider, self.fold_fn = problem_type, provider, fold_fn
        self.plan, self.pairs, self.pool = None, None, None
        self.evidence = dict(schema_version=1, method=method, purpose=self.purpose, seed=self.seed,
            effective_config=dict(self.options), config_scope="effective_after_legacy_constructor_normalization",
            conditioning_scope="opaque_full_fit_prefilter_relevance_correlation_and_heuristic_ranking",
            conformal_diagnostic_executed=False, multimodel_executed=False, status="not_executed",
            request=None, plan=None, evaluated_subsets=[], attempted_subsets=0, completed_subsets=0,
            fold_callback_attempts=0, fold_callback_returns=0, validated_fold_scores=0,
            selection_completed=False, final_selection_scored=False, final_selection_score=None,
            final_evaluation_ordinal=None, last_accepted_scored_subset=None, last_accepted_score=None,
            heuristic_trim_applied=False, matrix_fingerprint=self.fingerprint(self.X))

    @staticmethod
    def fingerprint(value):
        import hashlib
        raw = np.ascontiguousarray(value)
        return hashlib.sha256(str((raw.dtype.str, raw.shape)).encode()+raw.tobytes()).hexdigest()

    def fail(self, error, stage):
        from copy import deepcopy
        from ..scoring_plans import scoring_contract_error
        self.evidence.update(status="failed", failure_stage=stage,
            exception_type=type(error).__name__, exception_message=str(error))
        marked = scoring_contract_error(error, self.purpose)
        marked.diagnostics["iterative_scoring"] = deepcopy(self.evidence)
        return marked

    def bind_pool(self, pool, cap):
        from ..scoring_plans import strict_scoring_rows
        if np.ma.isMaskedArray(pool):
            raise ValueError("Masked iterative prefilter pool")
        self.pool = np.asarray(strict_scoring_rows(pool, self.purpose), dtype=np.intp)
        if (len(self.pool) > cap or len(set(self.pool.tolist())) != len(self.pool)
                or np.any(self.pool < 0) or np.any(self.pool >= self.X.shape[1])):
            raise ValueError("Invalid iterative prefilter pool")
        self.evidence.update(pool_original_columns=self.pool.tolist(), pool_fingerprint=self.fingerprint(self.X[:, self.pool]))

    def _resolve(self):
        from ..scoring_plans import iterative_counts, require_iterative_request, validate_iterative_plan
        count, repeats = iterative_counts(self.y, self.problem_type, self.options["inner_cv_splits"],
            self.options["inner_cv_repeats"], self.purpose)
        request = dict(y=self.y, purpose=self.purpose, n_splits=count, n_repeats=repeats,
            stratified=self.problem_type == "classification", shuffle=True, seed=self.seed)
        self.evidence["request"] = {key: value for key, value in request.items() if key != "y"}
        expected = require_iterative_request(request, self.problem_type, self.options["inner_cv_splits"], self.options["inner_cv_repeats"])
        self.plan = validate_iterative_plan(self.provider(**request), self.context, self.y, self.purpose, expected, self.problem_type)
        self.pairs = tuple(tuple(np.frombuffer(np.asarray(indices, dtype=np.intp).tobytes(), dtype=np.intp) for indices in pair) for pair in self.plan.index_pairs())
        for pair in self.pairs:
            for indices in pair: indices.setflags(write=False)
        self.evidence["plan"] = self.plan.to_metadata()

    def score(self, X, y, subset):
        from ..scoring_plans import require_matching_scoring_labels, iterative_matrix
        stage = "subset_input"
        record = None
        try:
            require_matching_scoring_labels(y, self.y, self.purpose)
            values = iterative_matrix(X, self.purpose)
            if self.pool is None or not np.array_equal(values, self.X[:, self.pool]):
                raise ValueError("Iterative scoring matrix differs from bound pool")
            if isinstance(subset, (list, tuple)) and any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in subset):
                raise ValueError("Invalid iterative feature subset types")
            raw = np.asarray(subset)
            if (np.ma.isMaskedArray(subset) or raw.ndim != 1 or raw.dtype.kind not in "iu" or not raw.size
                    or np.any(raw >= len(self.pool)) or np.any(raw < 0) or len(set(raw.tolist())) != raw.size):
                raise ValueError("Invalid iterative feature subset")
            canonical = np.sort(raw.astype(np.intp))
            record = dict(ordinal=len(self.evidence["evaluated_subsets"]), requested_subset=raw.tolist(),
                canonical_subset=canonical.tolist(), original_columns=self.pool[canonical].tolist(),
                subset_fingerprint=self.fingerprint(canonical), folds=[], completed=False, accepted=False, score=None)
            self.evidence["evaluated_subsets"].append(record)
            self.evidence["attempted_subsets"] += 1
            if self.plan is None:
                stage = "plan"
                self._resolve()
            self.evidence["status"] = "scoring"
            scores = []
            for ordinal, (train, test) in enumerate(self.pairs):
                stage = "fold_callback"
                fold = dict(ordinal=ordinal, split_fingerprint=self.plan.resolved_plan.splits[ordinal].fingerprint,
                    attempted=True, returned=False, validated=False, internal_work="unknown", score=None)
                record["folds"].append(fold)
                self.evidence["fold_callback_attempts"] += 1
                result = self.fold_fn(values[train][:, canonical], self.labels[train], values[test][:, canonical], self.labels[test])
                fold["returned"] = True
                self.evidence["fold_callback_returns"] += 1
                stage = "fold_result"
                score = result[0] if isinstance(result, tuple) else result
                raw_score = np.asarray(score)
                if (isinstance(score, (bool, np.bool_)) or np.ma.isMaskedArray(score) or raw_score.shape != ()
                        or raw_score.dtype.kind not in "iuf" or not np.isfinite(raw_score)
                        or (self.problem_type == "classification" and not 0 <= score <= 1)):
                    raise ValueError("Invalid iterative fold scalar score")
                if isinstance(result, tuple) and len(result) > 1:
                    def check_signal_leaves(item):
                        if isinstance(item, (list, tuple)):
                            for leaf in item: check_signal_leaves(leaf)
                        elif isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
                            raise ValueError("Invalid iterative fold signal numeric types")
                    if isinstance(result[1], (list, tuple)): check_signal_leaves(result[1])
                    signal = np.asarray(result[1])
                    shape = (len(test), len(np.unique(self.labels))) if self.problem_type == "classification" else (len(test),)
                    if np.ma.isMaskedArray(result[1]) or signal.shape != shape or signal.dtype.kind not in "iuf" or not np.all(np.isfinite(signal)):
                        raise ValueError("Invalid iterative fold signal")
                    if self.problem_type == "classification" and (np.any(signal < 0) or np.any(signal > 1) or not np.allclose(signal.sum(axis=1), 1., atol=1e-8, rtol=1e-8)):
                        raise ValueError("Invalid iterative classification signal normalization")
                if isinstance(result, tuple) and len(result) > 2:
                    fold["metric_metadata"] = result[2]
                converted_score = float(score)
                if not np.isfinite(converted_score):
                    raise ValueError("Iterative score conversion overflowed")
                fold.update(validated=True, score=converted_score)
                scores.append(converted_score)
                self.evidence["validated_fold_scores"] += 1
            stage = "mean"
            with np.errstate(over="raise", invalid="raise"):
                mean = float(np.mean(scores))
            if not np.isfinite(mean): raise ValueError("Nonfinite iterative complete-fold mean")
            record.update(completed=True, score=mean)
            self.evidence["completed_subsets"] += 1
            return mean
        except Exception as exc:
            if record is not None:
                record["failure_stage"] = stage
            raise self.fail(exc, stage) from exc

    def accept(self, subset):
        canonical = sorted(np.asarray(subset).tolist())
        for record in reversed(self.evidence["evaluated_subsets"]):
            if record["completed"] and record["canonical_subset"] == canonical:
                record["accepted"] = True
                for prior in self.evidence["evaluated_subsets"]:
                    if not prior["accepted"]:
                        prior.setdefault("discard_reason", "not_accepted")
                self.evidence.update(last_accepted_scored_subset=canonical, last_accepted_score=record["score"])
                return
        raise ValueError("Accepted iterative subset has no complete evaluation")

    def finish(self, result, scores):
        from ..scoring_plans import strict_scoring_rows
        indices = result.get("selected_indices", np.array([], dtype=int))
        if np.ma.isMaskedArray(indices):
            raise ValueError("Masked final iterative indices")
        raw = np.asarray(strict_scoring_rows(indices, self.purpose), dtype=np.intp)
        expected = min(self.target, len(self.pool)) if self.pool is not None else 0
        if (raw.ndim != 1 or raw.dtype.kind not in "iu" or raw.size != expected or np.any(raw < 0)
                or np.any(raw >= self.X.shape[1]) or len(set(raw.tolist())) != raw.size):
            raise ValueError("Invalid final iterative selected indices")
        if self.pool is not None and not set(raw.tolist()).issubset(set(self.pool.tolist())):
            raise ValueError("Final iterative selection leaves the fitted pool")
        for value in scores.values():
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not np.isfinite(value):
                raise ValueError("Invalid final iterative rank score")
        final = sorted(raw.tolist())
        matches = [record for record in self.evidence["evaluated_subsets"] if record["completed"] and sorted(record["original_columns"]) == final]
        if matches:
            record = matches[-1]
            self.evidence.update(final_selection_scored=True, final_selection_score=record["score"], final_evaluation_ordinal=record["ordinal"])
        accepted = self.evidence["last_accepted_scored_subset"]
        self.evidence["heuristic_trim_applied"] = accepted is not None and sorted(self.pool[accepted].tolist()) != final
        stop = result.get("iterative_pruning_stop_reason", "empty_features_or_pool")
        for record in self.evidence["evaluated_subsets"]:
            if not record["accepted"]:
                record.setdefault("discard_reason", "budget_exit" if stop in {"runtime_budget_exhausted", "evaluation_budget_exhausted"} else "not_accepted")
        elapsed = result.get("iterative_pruning_runtime_sec", 0.)
        budget = self.options["iterative_pruning_bounded_max_runtime_seconds"] if self.purpose.endswith("bounded_cv") else None
        self.evidence.update(status="complete" if self.plan is not None else "not_executed", selection_completed=True,
            final_original_columns=raw.tolist(), stop_reason=stop, elapsed_seconds=elapsed,
            cooperative_runtime_budget=True, runtime_overshoot_seconds=max(0., elapsed-budget) if budget else 0.)
        result["iterative_scoring"] = self.evidence
        result["iterative_pruning_best_score_final"] = self.evidence["final_selection_score"] if matches else float("nan")
        return result, scores
