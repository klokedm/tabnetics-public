"""Embedded feature selection methods (use sklearn estimators)."""
import logging
from typing import List, Tuple

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import RFECV
from sklearn.linear_model import Lasso, LassoCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from tabnetics.core.compat import make_logistic_regression
except Exception as exc:
    from tabnetics.core.compat import make_logistic_regression  # type: ignore

try:
    from boruta import BorutaPy
except Exception as exc:  # pragma: no cover
    BorutaPy = None  # type: ignore

logger = logging.getLogger(__name__)
from tabnetics.core.runtime import get_sklearn_n_jobs as _get_sklearn_n_jobs
from tabnetics.core.runtime import set_sklearn_n_jobs


def _invalid_xy_shape(X) -> bool:
    X_arr = np.asarray(X)
    if X_arr.ndim != 2:
        return True
    n_samples, n_features = X_arr.shape
    return int(n_samples) < 2 or int(n_features) <= 0


def stability_selection_lasso(X, y, n_target_features, n_bootstrap_iterations, problem_type, random_state, cv_splitter_fn,
                              *, resampling_context=None, resampling_plan_provider=None,
                              inner_cv_splits=3, inner_cv_repeats=1, options_snapshot_fn=None,
                              skip_unsupported_draws=False):
    """Perform stability selection using Lasso with bootstrap sampling."""
    if resampling_context is not None or resampling_plan_provider is not None or options_snapshot_fn is not None:
        return _protected_bootstrap_lasso(X, y, n_target_features, n_bootstrap_iterations, problem_type, random_state,
            resampling_context, resampling_plan_provider, inner_cv_splits, inner_cv_repeats, options_snapshot_fn,
            skip_unsupported_draws=skip_unsupported_draws)
    n_samples, n_features = np.asarray(X).shape
    if int(n_samples) < 2 or int(n_features) == 0:
        return {}, {}

    feature_scores = np.zeros(n_features)
    feature_counts = np.zeros(n_features)
    completed_draws = 0

    for i in range(n_bootstrap_iterations):
        # Bootstrap sampling — use per-iteration seeded RNG for reproducibility
        _rng = np.random.default_rng(random_state + i if random_state is not None else None)
        bootstrap_indices = _rng.choice(n_samples, size=int(n_samples * 0.8), replace=True)
        X_bootstrap, y_bootstrap = X[bootstrap_indices], y[bootstrap_indices]

        if len(np.unique(y_bootstrap)) < 2 and problem_type == 'classification':
            continue

        try:
            # Fit LassoCV with LOOCV
            cv_splitter = cv_splitter_fn(y_bootstrap)
            lasso_cv = LassoCV(cv=cv_splitter, random_state=random_state + i, max_iter=1000, n_jobs=_get_sklearn_n_jobs())
            lasso_cv.fit(X_bootstrap, y_bootstrap)

            # Get feature importance (absolute coefficients)
            coef_abs = np.abs(lasso_cv.coef_)
            selected_mask = coef_abs > 1e-5

            feature_counts[selected_mask] += 1
            feature_scores[selected_mask] += coef_abs[selected_mask]
            completed_draws += 1

        except Exception as e:
            logger.warning("Lasso iteration %d failed: %s", i, e)
            continue

    if not completed_draws:
        return {
            "selected_indices": np.array([], dtype=int),
            "scores": {},
            "selection_frequency": feature_counts,
            "execution_status": "failed",
            "complete": False,
            "incomplete": True,
            "stop_reason": "no_completed_bootstrap_draws",
        }, {}

    np.divide(feature_scores, feature_counts, out=feature_scores, where=feature_counts > 0)

    # Select top features
    selected_indices = np.argsort(feature_scores)[::-1][:n_target_features]

    results = {
        'selected_indices': selected_indices,
        'scores': {idx: feature_scores[idx] for idx in selected_indices},
        'selection_frequency': feature_counts / n_bootstrap_iterations
    }

    return results, {i: feature_scores[i] for i in range(n_features)}


def _bootstrap_lasso_numeric(value, shape, name):
    """Reject malformed public state before coercion can conceal scalar types."""
    if np.ma.isMaskedArray(value):
        raise ValueError(f"Masked Bootstrap Lasso {name}")
    leaves = np.asarray(value, dtype=object)
    if leaves.shape != shape or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in leaves.flat):
        raise ValueError(f"Invalid Bootstrap Lasso {name} shape or numeric leaves")
    with np.errstate(over="raise", invalid="raise"):
        values = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite Bootstrap Lasso {name}")
    return values


def _bootstrap_lasso_indices(values):
    from ..scoring_plans import strict_scoring_rows, BOOTSTRAP_LASSO_SCORING_PURPOSE
    raw = strict_scoring_rows(values, BOOTSTRAP_LASSO_SCORING_PURPOSE)
    return np.frombuffer(np.asarray(raw, dtype=np.int64).tobytes(), dtype=np.int64)


def _bootstrap_lasso_expand(draw, unique, inverse, multiplicities, source_pairs, n_rows):
    """Expand source assignments by their exact preimages in original draw order."""
    draw, unique, inverse, multiplicities = tuple(_bootstrap_lasso_indices(v) for v in (draw, unique, inverse, multiplicities))
    if (len(draw) != int(n_rows*.8) or len(draw) != len(inverse) or not len(unique)
            or len(unique) != len(multiplicities) or np.any(draw < 0) or np.any(draw >= n_rows)
            or np.any(unique < 0) or np.any(unique >= n_rows) or np.any(np.diff(unique) <= 0)
            or np.any(inverse < 0) or np.any(inverse >= len(unique))
            or not np.array_equal(unique[inverse], draw)
            or not np.array_equal(np.bincount(inverse, minlength=len(unique)), multiplicities)
            or np.any(multiplicities < 1)):
        raise ValueError("Invalid Bootstrap Lasso ancestry/inverse/multiplicity map")
    expanded = []
    for train, test in source_pairs:
        train, test = _bootstrap_lasso_indices(train), _bootstrap_lasso_indices(test)
        for side in (train, test):
            if not len(side) or len(np.unique(side)) != len(side) or np.any(side < 0) or np.any(side >= len(unique)):
                raise ValueError("Invalid Bootstrap Lasso source split indices")
        if np.intersect1d(train, test).size:
            raise ValueError("Bootstrap Lasso source split overlap")
        train_draw = _bootstrap_lasso_indices(np.flatnonzero(np.isin(inverse, train)))
        test_draw = _bootstrap_lasso_indices(np.flatnonzero(np.isin(inverse, test)))
        if (not len(train_draw) or not len(test_draw) or np.intersect1d(draw[train_draw], draw[test_draw]).size
                or len(train_draw) != int(multiplicities[train].sum())
                or len(test_draw) != int(multiplicities[test].sum())):
            raise ValueError("Invalid Bootstrap Lasso source multiplicity expansion")
        expanded.append((train_draw, test_draw))
    return tuple(expanded)


def _bootstrap_lasso_public_state(model, n_features, n_folds, record):
    """Observe returned public path/refit state, never infer internal fit counts."""
    from ..scoring_plans import iterative_integer, BOOTSTRAP_LASSO_SCORING_PURPOSE
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    params = model.get_params(deep=False)
    # sklearn <=1.6 used n_alphas=100; >=1.7 migrates the same default to alphas.
    grid_option = params.get("alphas")
    if isinstance(grid_option, (int, np.integer)) and not isinstance(grid_option, (bool, np.bool_)):
        grid_size = int(grid_option)
    elif grid_option is None or (type(grid_option) is str and grid_option in {"warn", "deprecated"}):
        old = params.get("n_alphas", 100)
        grid_size = int(old) if isinstance(old, (int, np.integer)) and not isinstance(old, (bool, np.bool_)) else 100
    else:
        raise ValueError("Bootstrap Lasso automatic alpha-grid default changed")
    if grid_size != 100:
        raise ValueError("Bootstrap Lasso effective default alpha count differs from supported 100")
    alphas = _bootstrap_lasso_numeric(model.alphas_, (grid_size,), "alphas_")
    if np.any(alphas <= 0) or np.any(np.diff(alphas) > 0):
        raise ValueError("Bootstrap Lasso alpha grid must be positive and nonincreasing")
    record["alpha_grid_validated"] = True
    record["alphas"] = tuple(alphas.tolist())
    mse = _bootstrap_lasso_numeric(model.mse_path_, (grid_size, n_folds), "mse_path_")
    if np.any(mse < 0):
        raise ValueError("Bootstrap Lasso MSE path is negative")
    with np.errstate(over="raise", invalid="raise"):
        means = np.mean(mse, axis=1)
    alpha = float(_bootstrap_lasso_numeric(model.alpha_, (), "alpha_"))
    if alpha <= 0 or alpha != alphas[int(np.argmin(means))]:
        raise ValueError("Bootstrap Lasso alpha differs from first mean-MSE minimum")
    record.update(public_path_validated=True, mse_path=tuple(tuple(row) for row in mse.tolist()), alpha=alpha)
    coef = _bootstrap_lasso_numeric(model.coef_, (n_features,), "coef_")
    intercept = float(_bootstrap_lasso_numeric(model.intercept_, (), "intercept_"))
    gap = float(_bootstrap_lasso_numeric(model.dual_gap_, (), "dual_gap_"))
    iterations = iterative_integer(model.n_iter_, "n_iter_", 0, purpose, params["max_iter"])
    features = iterative_integer(model.n_features_in_, "n_features_in_", 1, purpose)
    if features != n_features:
        raise ValueError("Bootstrap Lasso fitted feature dimension differs")
    record.update(public_refit_state_validated=True, coefficients=tuple(coef.tolist()), intercept=intercept,
                  dual_gap=gap, n_iter=iterations, n_features_in=features)
    return coef


def _protected_bootstrap_lasso(X, y, target, iterations, problem_type, seed, context, provider,
                               splits, repeats, options_snapshot_fn, *, skip_unsupported_draws=False):
    from copy import deepcopy
    import hashlib
    import sklearn
    from ..scoring_plans import (BOOTSTRAP_LASSO_SCORING_PURPOSE, validate_bootstrap_lasso_options,
        validate_bootstrap_lasso_inputs, bootstrap_lasso_targets, bootstrap_lasso_counts,
        require_bootstrap_lasso_request, validate_bootstrap_lasso_plan, scoring_child_context,
        iterative_integer, iterative_matrix, scoring_contract_error)
    from tabnetics.pipeline.resampling import ResamplingContractError, _scoring_labels, _scoring_state

    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    evidence = dict(schema_version=1, status="pending", selection_completed=False,
        conditioning_scope="full_fit_matrix_and_full_bootstrap_automatic_alpha_grid",
        config_scope="effective_post_constructor", sklearn_version=sklearn.__version__,
        requested_draws=iterations, completed_draws=0, skipped_draws=0, draw_records=[])
    stage, record = "preflight", None

    def check_options():
        if options_snapshot_fn is not None: options_snapshot_fn()

    def digest(values):
        return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()

    try:
        options = validate_bootstrap_lasso_options(dict(n_bootstrap_iterations=iterations, inner_cv_splits=splits, inner_cv_repeats=repeats), seed)
        target = iterative_integer(target, "n_target_features", 1, purpose)
        context = validate_bootstrap_lasso_inputs(X, y, context, provider, problem_type)
        skip_unsupported_draws = (skip_unsupported_draws and problem_type == "classification"
                                  and context.policy.kind in {"group", "stratified_group"})
        if skip_unsupported_draws:
            evidence["skip_unsupported_draws"] = True
        labels = _scoring_labels(y, context.n_rows)
        numeric_y = bootstrap_lasso_targets(labels, problem_type)
        matrix = iterative_matrix(X, purpose)
        matrix = np.frombuffer(matrix.tobytes(), dtype=float).reshape(matrix.shape)
        numeric_y = np.frombuffer(numeric_y.tobytes(), dtype=float)
        evidence.update(method_seed=int(seed), effective_options=options, context_fingerprint=context.fingerprint,
                        source_row_ids=tuple(context.row_ids), matrix_fingerprint=digest(matrix))
        check_options()
        n_rows, n_features = matrix.shape
        if n_rows < 2 or n_features == 0:
            evidence.update(status="not_applicable", reason="insufficient_rows" if n_rows < 2 else "no_features")
            return dict(selected_indices=np.array([], dtype=int), scores={}, bootstrap_lasso_scoring=evidence), {}
        totals, counts = np.zeros(n_features), np.zeros(n_features, dtype=np.int64)
        for iteration in range(options["n_bootstrap_iterations"]):
            stage = "draw"
            check_options()
            draw_seed = int(seed) + iteration
            record = dict(bootstrap_iteration=iteration, draw_seed=draw_seed, status="pending", draw_created=False,
                plan_requested=False, plan_validated=False, supplied_expanded_splits=0,
                fit_attempted=False, fit_returned=False, alpha_grid_validated=False, public_path_validated=False,
                public_refit_state_validated=False, contribution_completed=False,
                internally_completed_alpha_fold_fits=None)
            evidence["draw_records"].append(record)
            draw = _bootstrap_lasso_indices(np.random.default_rng(draw_seed).choice(n_rows, size=int(n_rows*.8), replace=True))
            unique, inverse = np.unique(draw, return_inverse=True)
            unique, inverse = _bootstrap_lasso_indices(unique), _bootstrap_lasso_indices(inverse)
            multiplicities = _bootstrap_lasso_indices(np.bincount(inverse, minlength=len(unique)))
            original = tuple(labels[int(i)] for i in unique)
            expanded_labels = tuple(labels[int(i)] for i in draw)
            X_draw = np.frombuffer(matrix[draw].tobytes(), dtype=float).reshape(len(draw), n_features)
            y_draw = np.frombuffer(numeric_y[draw].tobytes(), dtype=float)
            record.update(draw_created=True, draw_positions=tuple(draw.tolist()), unique_positions=tuple(unique.tolist()),
                inverse_positions=tuple(inverse.tolist()), multiplicities=tuple(multiplicities.tolist()),
                original_labels=original, expanded_labels=expanded_labels,
                source_row_ids=tuple(context.row_ids[int(i)] for i in unique),
                matrix_fingerprint=digest(X_draw), target_fingerprint=digest(y_draw))
            if problem_type == "classification" and len(np.unique(np.asarray(expanded_labels))) < 2:
                record.update(status="skipped", reason="one_class_draw")
                evidence["skipped_draws"] += 1
                continue
            stage = "plan"
            try:
                count, repeat_count = bootstrap_lasso_counts(original, problem_type, splits, repeats)
            except ResamplingContractError as exc:
                if not skip_unsupported_draws or exc.code != "bootstrap_lasso_class_support":
                    raise
                record.update(status="skipped", reason=exc.code)
                evidence["skipped_draws"] += 1
                continue
            request = dict(y=original, source_row_indices=tuple(unique.tolist()), purpose=purpose, seed=draw_seed,
                method_seed=int(seed), bootstrap_iteration=iteration, n_splits=count, n_repeats=repeat_count,
                stratified=problem_type == "classification", shuffle=True)
            expected = require_bootstrap_lasso_request(request, problem_type, options)
            record.update(request=dict(request), plan_requested=True)
            frozen_request = _scoring_state(tuple(sorted(request.items())))
            child = scoring_child_context(context, unique, purpose)
            plan = provider(**request)
            check_options()
            if _scoring_state(tuple(sorted(request.items()))) != frozen_request:
                raise ValueError("Bootstrap Lasso request changed during provider call")
            require_bootstrap_lasso_request(request, problem_type, options)
            try:
                plan = validate_bootstrap_lasso_plan(plan, child, original, expected, problem_type)
            except ResamplingContractError as exc:
                if not skip_unsupported_draws or exc.code != "bootstrap_lasso_fold_support":
                    raise
                record.update(status="skipped", reason=exc.code, plan_structure_validated=True,
                              plan=plan.to_metadata(), source_context_fingerprint=child.fingerprint)
                evidence["skipped_draws"] += 1
                continue
            record.update(plan_validated=True, plan=plan.to_metadata(), source_context_fingerprint=child.fingerprint)
            stage = "expansion"
            source_pairs = tuple(plan.index_pairs())
            expanded = _bootstrap_lasso_expand(draw, unique, inverse, multiplicities, source_pairs, n_rows)
            # Independently assert helper output against immutable ancestry before model consumption.
            if len(expanded) != expected:
                raise ValueError("Bootstrap Lasso expanded split count differs")
            expanded_records = []
            for ordinal, ((source_train, source_test), (train, test)) in enumerate(zip(source_pairs, expanded)):
                for source, actual in ((source_train, train), (source_test, test)):
                    actual_checked = _bootstrap_lasso_indices(actual)
                    desired = tuple(i for i, value in enumerate(inverse) if value in source)
                    if tuple(actual_checked.tolist()) != desired or not desired:
                        raise ValueError("Bootstrap Lasso expanded split differs from exact draw preimage")
                if _scoring_state(tuple(original[int(j)] for j in inverse)) != _scoring_state(expanded_labels):
                    raise ValueError("Bootstrap Lasso expanded labels differ")
                expanded_records.append(dict(source_train=tuple(source_train), source_test=tuple(source_test),
                    train_indices=tuple(train.tolist()), test_indices=tuple(test.tolist()),
                    source_split_fingerprint=plan.resolved_plan.splits[ordinal].fingerprint,
                    train_fingerprint=digest(train), test_fingerprint=digest(test)))
            # Rebuild even externally supplied arrays on immutable byte storage.
            expanded = tuple((_bootstrap_lasso_indices(a), _bootstrap_lasso_indices(b)) for a, b in expanded)
            record.update(expanded_splits=tuple(expanded_records), supplied_expanded_splits=len(expanded))
            check_options()
            stage = "lasso_fit"
            model = LassoCV(cv=expanded, random_state=draw_seed, max_iter=1000, n_jobs=_get_sklearn_n_jobs())
            params = model.get_params(deep=False)
            record["effective_parameters"] = {key: value for key, value in params.items() if key != "cv"}
            record["fit_attempted"] = True
            model.fit(X_draw, y_draw)
            record["fit_returned"] = True
            check_options()
            if (digest(X_draw) != record["matrix_fingerprint"] or digest(y_draw) != record["target_fingerprint"]
                    or _scoring_state(tuple(sorted((key, value) for key, value in model.get_params(deep=False).items() if key != "cv")))
                    != _scoring_state(tuple(sorted(record["effective_parameters"].items())))):
                raise ValueError("Bootstrap Lasso fit inputs or effective parameters changed")
            actual_cv = model.get_params(deep=False)["cv"]
            if (not isinstance(actual_cv, tuple) or len(actual_cv) != len(expanded)
                    or any(tuple(_bootstrap_lasso_indices(observed).tolist()) != tuple(wanted.tolist())
                           for observed_pair, wanted_pair in zip(actual_cv, expanded)
                           for observed, wanted in zip(observed_pair, wanted_pair))
                    or any(len(pair) != 2 for pair in actual_cv)):
                raise ValueError("Bootstrap Lasso model CV changed from expanded assignments")
            stage = "public_state"
            coefficients = _bootstrap_lasso_public_state(model, n_features, expected, record)
            stage = "aggregation"
            magnitudes = np.abs(coefficients)
            selected = magnitudes > 1e-5
            with np.errstate(over="raise", invalid="raise"):
                totals[selected] += magnitudes[selected]
                counts[selected] += 1
            if not np.all(np.isfinite(totals)) or np.any(counts < 0) or np.any(counts > iteration+1):
                raise ValueError("Invalid Bootstrap Lasso aggregation")
            record.update(status="completed", contribution_completed=True)
            evidence["completed_draws"] += 1
        stage = "final_aggregation"
        check_options()
        if skip_unsupported_draws and evidence["completed_draws"] == 0:
            reason = "no_completed_bootstrap_draws"
            evidence.update(status="failed", reason=reason)
            return dict(
                selected_indices=np.array([], dtype=int), scores={}, selection_frequency=np.zeros(n_features),
                execution_status="failed", complete=False, incomplete=True, stop_reason=reason,
                bootstrap_lasso_scoring=evidence,
            ), {}
        scores = np.divide(totals, counts, out=np.zeros(n_features), where=counts > 0)
        frequencies = counts / options["n_bootstrap_iterations"]
        _bootstrap_lasso_numeric(scores, (n_features,), "scores")
        _bootstrap_lasso_numeric(frequencies, (n_features,), "frequencies")
        selected = np.argsort(scores)[::-1][:target]
        if np.any(frequencies < 0) or np.any(frequencies > 1) or np.any(selected < 0) or np.any(selected >= n_features):
            raise ValueError("Invalid Bootstrap Lasso final ranking/frequency")
        evidence.update(status="completed", selection_completed=True, selected_counts=tuple(counts.tolist()),
                        magnitude_sums=tuple(totals.tolist()))
        return dict(selected_indices=selected, scores={int(i): scores[i] for i in selected},
            selection_frequency=frequencies, bootstrap_lasso_scoring=evidence), {i: scores[i] for i in range(n_features)}
    except Exception as exc:
        if record is not None and not record["contribution_completed"] and record["status"] != "skipped":
            record["status"] = "failed"
        evidence.update(status="failed", failure_stage=stage, exception_type=type(exc).__name__, message=str(exc))
        error = scoring_contract_error(exc, purpose)
        error.diagnostics["bootstrap_lasso_scoring"] = deepcopy(evidence)
        raise error from exc


def _rfecv_result_record(selector, grid, plan, n_features, labels, problem_type):
    """Validate public sklearn results after its atomic fit/refit has returned."""
    from sklearn.utils.validation import check_is_fitted
    import hashlib
    results = selector.cv_results_
    count, n_folds = len(grid), plan.expected_n_splits

    def integer_array(value, shape):
        array = np.asarray(value)
        if (array.shape != shape or array.dtype.kind not in "iu"
                or not np.all(array > 0) or not np.all(array <= n_features)):
            raise ValueError("Invalid RFECV integer result shape/type/value")
        return array

    observed_grid = integer_array(results["n_features"], (count,))
    if not np.array_equal(observed_grid, grid):
        raise ValueError("RFECV candidate feature counts differ from requested grid")
    expected_keys = {f"split{i}_{field}" for i in range(n_folds)
                     for field in ("test_score", "support", "ranking")}
    if {key for key in results if key.startswith("split")} != expected_keys:
        raise ValueError("RFECV split result keys differ from expected folds")
    folds, scores = [], []
    for i, split in enumerate(plan.resolved_plan.splits):
        score = np.asarray(results[f"split{i}_test_score"], dtype=float)
        support = np.asarray(results[f"split{i}_support"])
        ranking = integer_array(results[f"split{i}_ranking"], (count, n_features))
        if score.shape != (count,) or not np.all(np.isfinite(score)):
            raise ValueError("RFECV fold scores are incomplete or nonfinite")
        if (support.shape != (count, n_features) or support.dtype.kind != "b"
                or not np.array_equal(support.sum(axis=1), grid)
                or not np.array_equal(support, ranking == 1)):
            raise ValueError("RFECV fold support/ranking is inconsistent")
        scores.append(score)
        folds.append(dict(fold_ordinal=i, split_fingerprint=split.fingerprint,
                          scores=score.tolist(), feature_matrix_shape=[count, n_features],
                          support_encoding="C-order uint8", ranking_encoding="C-order little-endian int64",
                          support_sha256=hashlib.sha256(np.ascontiguousarray(support, dtype=np.uint8).tobytes()).hexdigest(),
                          ranking_sha256=hashlib.sha256(np.ascontiguousarray(ranking, dtype="<i8").tobytes()).hexdigest()))
    score_matrix = np.asarray(scores)
    for key, expected in (("mean_test_score", np.mean(score_matrix, axis=0)),
                          ("std_test_score", np.std(score_matrix, axis=0))):
        observed = np.asarray(results[key], dtype=float)
        if (observed.shape != (count,) or not np.all(np.isfinite(observed))
                or not np.allclose(observed, expected, rtol=1e-10, atol=1e-12)):
            raise ValueError("RFECV aggregate scores differ from completed folds")
    ranking = integer_array(selector.ranking_, (n_features,))
    support = np.asarray(selector.support_)
    chosen = selector.n_features_
    with np.errstate(over="raise", invalid="raise"):
        score_sums = np.sum(score_matrix, axis=0)
    if not np.all(np.isfinite(score_sums)):
        raise ValueError("RFECV candidate score sums are nonfinite")
    if (isinstance(chosen, (bool, np.bool_)) or not isinstance(chosen, (int, np.integer))
            or chosen != grid[int(np.argmax(score_sums))]
            or support.shape != (n_features,) or support.dtype.kind != "b"
            or support.sum() != chosen or not np.array_equal(support, ranking == 1)):
        raise ValueError("RFECV final support/ranking or chosen feature count is inconsistent")
    check_is_fitted(selector.estimator_)
    if selector.estimator_.n_features_in_ != chosen:
        raise ValueError("RFECV final estimator has the wrong feature count")
    coef, intercept = np.asarray(selector.estimator_.coef_), np.asarray(selector.estimator_.intercept_)
    if problem_type == "classification":
        classes = np.unique(labels)
        rows = 1 if classes.size == 2 else classes.size
        if (not np.array_equal(selector.estimator_.classes_, classes)
                or coef.shape != (rows, chosen) or intercept.shape != (rows,)):
            raise ValueError("RFECV classifier fitted state has inconsistent classes or coefficient shapes")
    elif coef.shape != (chosen,) or intercept.shape != ():
        raise ValueError("RFECV regressor fitted state has inconsistent coefficient shapes")
    for value in (coef, intercept):
        if not np.all(np.isfinite(value)):
            raise ValueError("RFECV final estimator is nonfinite")
    return dict(candidate_feature_counts=grid.tolist(), folds=folds,
                completed_candidates=count, completed_fold_assignments=n_folds,
                completed_fold_scores=count * n_folds, final_refit_completed=True,
                selected_feature_count=int(chosen), final_support=support.tolist(),
                final_ranking=ranking.tolist()), ranking, support


def _structured_rfe_cv_selection(X, y, n_target_features, iterations, problem_type, seed,
                                 context, provider, inner_cv_splits, inner_cv_repeats):
    from copy import deepcopy
    import sklearn
    from ..scoring_plans import (
        RFECV_SCORING_PURPOSE, validate_rfecv_inputs, validate_rfecv_config,
        rfecv_targets, rfecv_counts, request_rfecv_plan,
    )
    from tabnetics.pipeline.resampling import ResamplingContractError

    context = validate_rfecv_inputs(X, y, context, provider, problem_type)
    validate_rfecv_config(iterations, seed)
    iterations, seed = int(iterations), int(seed)
    labels = rfecv_targets(y, problem_type)
    n_splits, repeats = rfecv_counts(y, problem_type, inner_cv_splits, inner_cv_repeats)
    evidence = dict(schema_version=1, scope="conditional_on_upstream_preprocessing",
        sklearn_version=sklearn.__version__, score_name="accuracy" if problem_type == "classification" else "r2",
        source="not_executed", status="preparing", request=None, plan=None,
        requested_iterations=int(iterations), attempted_iterations=0, completed_iterations=0,
        requested_candidates=0, requested_fold_assignments=0, requested_fold_scores=0,
        known_completed_candidates=0, known_completed_fold_assignments=0, known_completed_fold_scores=0,
        completed_candidates=0, completed_fold_assignments=0, completed_fold_scores=0, iterations=[])
    record = None

    def failure(stage, exc):
        evidence["status"] = "failed"
        prior = getattr(exc, "diagnostics", {})
        if "scoring_request" in prior:
            evidence["request"] = prior["scoring_request"]
        if record is not None:
            record["status"] = "failed"
            record["accepted"] = False
            if record.get("execution_validated", False):
                for field in ("candidates", "fold_assignments", "fold_scores"):
                    evidence[f"known_completed_{field}"] += record[f"completed_{field}"]
                    evidence[f"completed_{field}"] = evidence[f"known_completed_{field}"]
            else:
                record["partial_execution_known"] = False
                record.update(completed_candidates=None, completed_fold_assignments=None,
                              completed_fold_scores=None)
                evidence.update(completed_candidates=None, completed_fold_assignments=None,
                                completed_fold_scores=None)
            if not record["fit_returned"]:
                record["final_refit_completed"] = None
        origin = dict(stage=stage, exception_type=prior.get("exception_type", type(exc).__name__),
                      message=prior.get("message", str(exc)))
        evidence["failure"] = origin
        return ResamplingContractError(f"RFECV structured scoring failed at {stage}: {exc}",
            code=getattr(exc, "code", "rfecv_scoring_failed"),
            diagnostics={"scoring_consumer": RFECV_SCORING_PURPOSE,
                         "rfecv_scoring": deepcopy(evidence), **origin})

    try:
        values = np.asarray(X, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("RFECV input must be finite")
    except Exception as exc:
        raise failure("input", exc) from exc
    p = values.shape[1]
    reason = ("fewer_than_two_features" if p < 2 else
              "requires_two_classes" if problem_type == "classification" and np.unique(labels).size < 2 else
              "zero_iterations" if iterations == 0 else None)
    if reason is not None:
        evidence.update(status="not_requested" if iterations == 0 else "not_applicable", reason=reason)
        return dict(method="rfecv", selected_indices=np.array([], dtype=int), scores={},
                    skipped_by_contract=True, rfecv_scoring=evidence), {}
    step, minimum = max(1, int(.1 * p)), min(5, p)
    grid = np.asarray(list(reversed(list(range(p, minimum, -step)) + [minimum])), dtype=int)
    evidence.update(requested_candidates=int(iterations * len(grid)),
                    requested_fold_assignments=int(iterations * n_splits * repeats),
                    requested_fold_scores=int(iterations * len(grid) * n_splits * repeats))
    try:
        plan, request = request_rfecv_plan(provider, context, y, seed, problem_type,
                                          inner_cv_splits, inner_cv_repeats)
    except Exception as exc:
        raise failure("plan", exc) from exc
    evidence.update(source="validated_plan", status="scoring", request=request, plan=plan.to_metadata())
    pairs = tuple(tuple(np.frombuffer(np.asarray(indices, dtype=np.intp).tobytes(), dtype=np.intp)
                        for indices in pair) for pair in plan.index_pairs())
    rankings_sum, selected_count = np.zeros(p), np.zeros(p)
    for i in range(iterations):
        record = dict(iteration_ordinal=i, estimator_seed=int(seed + i), plan_fingerprint=plan.fingerprint,
                      status="attempted", fit_returned=False, partial_execution_known=False,
                      completed_candidates=None, completed_fold_assignments=None, completed_fold_scores=None,
                      final_refit_completed=None)
        evidence["iterations"].append(record)
        evidence["attempted_iterations"] += 1
        stage = "estimator"
        try:
            estimator = (make_logistic_regression(solver="saga", penalty="l1", C=.1,
                max_iter=1000, n_jobs=_get_sklearn_n_jobs(), random_state=seed + i)
                if problem_type == "classification" else Lasso(alpha=.01, random_state=seed + i, max_iter=1000))
            selector = RFECV(estimator=estimator, step=.1, cv=pairs,
                             min_features_to_select=minimum, n_jobs=_get_sklearn_n_jobs())
            stage = "fit"
            selector.fit(values, labels)
            record["fit_returned"] = True
            stage = "results"
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(selector.estimator_)
            record["final_refit_completed"] = True
            checked, rankings, support = _rfecv_result_record(selector, grid, plan, p, labels, problem_type)
            record.update(checked)
            record.update(execution_validated=True, partial_execution_known=True)
            stage = "accumulate"
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                rankings_sum += rankings
                selected_count += support
            if not np.all(np.isfinite(rankings_sum)) or not np.all(np.isfinite(selected_count)):
                raise FloatingPointError("RFECV rank accumulation is nonfinite")
        except Exception as exc:
            raise failure(stage, exc) from exc
        record.update(status="completed", partial_execution_known=True, accepted=True)
        evidence["completed_iterations"] += 1
        for field in ("candidates", "fold_assignments", "fold_scores"):
            evidence[f"known_completed_{field}"] += record[f"completed_{field}"]
            evidence[f"completed_{field}"] = evidence[f"known_completed_{field}"]
    try:
        avg_rankings = rankings_sum / iterations
        frequencies = selected_count / iterations
        scores = 1. / (avg_rankings + 1.)
        if not all(np.all(np.isfinite(value)) for value in (avg_rankings, frequencies, scores)):
            raise FloatingPointError("RFECV aggregate ranks are nonfinite")
    except Exception as exc:
        record = None
        raise failure("aggregate", exc) from exc
    selected = np.argsort(avg_rankings)[:n_target_features]
    evidence["status"] = "completed"
    return dict(selected_indices=selected, scores={idx: scores[idx] for idx in selected},
                avg_rankings=avg_rankings, selection_frequency=frequencies,
                rfecv_scoring=evidence), {i: scores[i] for i in range(p)}


def rfe_cv_selection(X, y, n_target_features, n_bootstrap_iterations, problem_type, random_state, cv_splitter_fn,
                     *, resampling_context=None, scoring_plan_provider=None,
                     inner_cv_splits=3, inner_cv_repeats=1):
    """Perform RFECV with multiple runs."""
    if resampling_context is not None or scoring_plan_provider is not None:
        return _structured_rfe_cv_selection(X, y, n_target_features, n_bootstrap_iterations,
            problem_type, random_state, resampling_context, scoring_plan_provider, inner_cv_splits, inner_cv_repeats)
    if _invalid_xy_shape(X):
        return {}, {}

    feature_rankings_sum = np.zeros(X.shape[1])
    feature_selected_count = np.zeros(X.shape[1])

    for i in range(n_bootstrap_iterations):
        # Use different random state for each iteration
        if problem_type == 'classification':
            estimator = make_logistic_regression(
                solver='saga',
                penalty='l1',
                C=0.1,
                max_iter=1000,
                n_jobs=_get_sklearn_n_jobs(),
                random_state=random_state + i,
            )
        else:
            estimator = Lasso(alpha=0.01, random_state=random_state + i, max_iter=1000)

        try:
            cv_splitter = cv_splitter_fn(y)
            selector = RFECV(estimator=estimator, step=0.1, cv=cv_splitter,
                           min_features_to_select=min(5, X.shape[1]), n_jobs=_get_sklearn_n_jobs())
            selector.fit(X, y)

            # Track rankings (lower is better)
            feature_rankings_sum += selector.ranking_
            feature_selected_count[selector.support_] += 1

        except Exception as e:
            logger.warning("RFECV iteration %d failed: %s", i, e)
            continue

    # Average rankings
    avg_rankings = feature_rankings_sum / n_bootstrap_iterations

    # Select features based on average ranking
    selected_indices = np.argsort(avg_rankings)[:n_target_features]

    results = {
        'selected_indices': selected_indices,
        'scores': {idx: 1.0 / (avg_rankings[idx] + 1) for idx in selected_indices},
        'avg_rankings': avg_rankings,
        'selection_frequency': feature_selected_count / n_bootstrap_iterations
    }

    return results, {i: 1.0 / (avg_rankings[i] + 1) for i in range(len(avg_rankings))}


def boruta_selection(X, y, n_target_features, n_bootstrap_iterations, problem_type, random_state):
    """Perform Boruta selection with multiple runs."""
    if _invalid_xy_shape(X):
        return {}, {}

    feature_importance_sum = np.zeros(X.shape[1])
    feature_selected_count = np.zeros(X.shape[1])

    for i in range(n_bootstrap_iterations):
        if problem_type == 'classification':
            rf = RandomForestClassifier(n_jobs=_get_sklearn_n_jobs(), max_depth=7,
                                      random_state=random_state + i, n_estimators=100)
        else:
            rf = RandomForestRegressor(n_jobs=_get_sklearn_n_jobs(), max_depth=7,
                                     random_state=random_state + i, n_estimators=100)

        try:
            boruta = BorutaPy(estimator=rf, n_estimators='auto',
                            random_state=random_state + i, max_iter=100)
            boruta.fit(X, y)

            # Track selections and importance
            if hasattr(boruta, 'support_'):
                feature_selected_count[boruta.support_] += 1
            if hasattr(boruta, 'feature_importances_'):
                feature_importance_sum += boruta.feature_importances_

        except Exception as e:
            logger.warning("Boruta iteration %d failed: %s", i, e)
            continue

    # Average importance
    avg_importance = feature_importance_sum / n_bootstrap_iterations

    # Select top features
    selected_indices = np.argsort(avg_importance)[::-1][:n_target_features]

    results = {
        'selected_indices': selected_indices,
        'scores': {idx: avg_importance[idx] for idx in selected_indices},
        'avg_importance': avg_importance,
        'selection_frequency': feature_selected_count / n_bootstrap_iterations
    }

    return results, {i: avg_importance[i] for i in range(len(avg_importance))}


def gradient_boosting_selection(X, y, n_target_features, n_bootstrap_iterations, problem_type, random_state):
    """Perform Gradient Boosting feature selection."""
    if _invalid_xy_shape(X):
        return {}, {}

    feature_importance_sum = np.zeros(X.shape[1])

    for i in range(n_bootstrap_iterations):
        if problem_type == 'classification':
            gb = GradientBoostingClassifier(n_estimators=100, random_state=random_state + i)
        else:
            gb = GradientBoostingRegressor(n_estimators=100, random_state=random_state + i)

        try:
            gb.fit(X, y)
            feature_importance_sum += gb.feature_importances_
        except Exception as e:
            logger.warning("Gradient Boosting iteration %d failed: %s", i, e)
            continue

    # Average importance
    avg_importance = feature_importance_sum / n_bootstrap_iterations

    # Select top features
    selected_indices = np.argsort(avg_importance)[::-1][:n_target_features]

    results = {
        'selected_indices': selected_indices,
        'scores': {idx: avg_importance[idx] for idx in selected_indices},
        'avg_importance': avg_importance
    }

    return results, {i: avg_importance[i] for i in range(len(avg_importance))}


def linear_svm_selection(X, y, n_target_features, n_bootstrap_iterations, problem_type, random_state, linear_svm_max_iter):
    """Perform Linear SVM feature selection."""
    if _invalid_xy_shape(X):
        return {}, {}

    feature_weights_sum = np.zeros(X.shape[1])

    for i in range(n_bootstrap_iterations):
        try:
            if problem_type == 'classification':
                svm = LinearSVC(
                    penalty='l1',
                    dual=False,
                    random_state=random_state + i,
                    max_iter=linear_svm_max_iter,
                )
                svm.fit(X, y)
                weights = np.abs(svm.coef_[0])
            else:
                # Use Lasso for regression
                lasso = Lasso(alpha=0.01, random_state=random_state + i)
                lasso.fit(X, y)
                weights = np.abs(lasso.coef_)

            feature_weights_sum += weights

        except Exception as e:
            logger.warning("Linear SVM iteration %d failed: %s", i, e)
            continue

    # Average weights
    avg_weights = feature_weights_sum / n_bootstrap_iterations

    # Select top features
    selected_indices = np.argsort(avg_weights)[::-1][:n_target_features]

    results = {
        'selected_indices': selected_indices,
        'scores': {idx: avg_weights[idx] for idx in selected_indices},
        'avg_weights': avg_weights
    }

    return results, {i: avg_weights[i] for i in range(len(avg_weights))}


def _joint_auc_real(value, shape=None):
    array = np.asarray(value)
    if (np.ma.isMaskedArray(value) or array.dtype.kind not in "iuf"
            or (shape is not None and array.shape != shape) or not np.all(np.isfinite(array))):
        raise ValueError("Joint-AUC requires finite unmasked real arrays of the expected shape")
    array = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError("Joint-AUC numeric conversion overflowed")
    return array


def _joint_auc_final_coefficients(model, X, expected_kwargs):
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from tabnetics.core.compat import normalize_logistic_regression_kwargs
    n, p = X.shape
    if not isinstance(model, Pipeline) or [name for name, _ in model.steps] != ["standardscaler", "logisticregression"]:
        raise ValueError("Joint-AUC final pipeline steps differ from the requested pipeline")
    scaler, lr = (step for _, step in model.steps)
    if not isinstance(scaler, StandardScaler) or not isinstance(lr, LogisticRegression):
        raise ValueError("Joint-AUC final pipeline has foreign estimators")
    for estimator in (model, scaler, lr):
        width = estimator.n_features_in_
        if isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)) or width != p:
            raise ValueError("Joint-AUC fitted feature width mismatch")
    if scaler.with_mean is not True or scaler.with_std is not True:
        raise ValueError("Joint-AUC scaler options changed")
    _joint_auc_real(scaler.mean_, (p,))
    variance = _joint_auc_real(scaler.var_, (p,))
    scale = _joint_auc_real(scaler.scale_, (p,))
    count = _joint_auc_real(scaler.n_samples_seen_, ())
    if np.any(variance < 0) or np.any(scale <= 0) or count != n:
        raise ValueError("Joint-AUC scaler fitted state is inconsistent")
    for estimator in (model, lr):
        labels = _joint_auc_real(estimator.classes_, (2,))
        if not np.array_equal(labels, [0, 1]):
            raise ValueError("Joint-AUC final class mapping is inconsistent")
    coefficient = _joint_auc_real(lr.coef_, (1, p))
    _joint_auc_real(lr.intercept_, (1,))
    iterations = np.asarray(lr.n_iter_)
    if (np.ma.isMaskedArray(lr.n_iter_) or iterations.shape != (1,) or iterations.dtype.kind not in "iu"
            or np.any(iterations <= 0) or np.any(iterations > 8000)):
        raise ValueError("Joint-AUC final iteration count is invalid")
    actual = lr.get_params(deep=False)
    for name, value in normalize_logistic_regression_kwargs(expected_kwargs).items():
        if name not in actual or actual[name] != value:
            raise ValueError(f"Joint-AUC final effective option changed: {name}")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        _joint_auc_real(scaler.transform(X), X.shape)
    return coefficient[0]


def _structured_joint_auc_selection(X, y, n_target, problem_type, seed, prefilter_fn, context, provider):
    from copy import deepcopy
    import hashlib
    from ..scoring_plans import (JOINTAUC_SCORING_PURPOSE, validate_joint_auc_inputs,
        validate_joint_auc_seed, classification_scoring_labels, request_joint_auc_plan)
    from tabnetics.pipeline.resampling import ResamplingContractError
    context = validate_joint_auc_inputs(X, y, context, provider, problem_type)
    validate_joint_auc_seed(seed)
    evidence = dict(schema_version=1, scope="conditional_on_opaque_full_fit_prefilter",
        source="not_executed", status="preparing", request=None, plan=None, seed=int(seed),
        requested_candidates=0, attempted_candidates=0, completed_candidates=0,
        requested_fold_scores=0, completed_fold_scores=0, known_completed_fold_scores=0,
        candidates=[], prefilter=dict(status="not_started", scope="full_method_fit_conditioning",
            internal_validation="opaque_legacy_prefilter", hidden_fallbacks_observable=False),
        final_fit_attempted=False, final_fit_returned=False, final_state_validated=False,
        selection_completed=False)
    stage, candidate = "input", None

    def skip(reason):
        evidence.update(status="not_applicable", reason=reason)
        return dict(method="joint_auc_l1", selected_indices=np.array([], dtype=int), scores={},
                    skipped=True, skipped_by_contract=True, skip_reason=reason, joint_auc_scoring=evidence), {}

    try:
        if isinstance(n_target, (bool, np.bool_)) or not isinstance(n_target, (int, np.integer)) or n_target < 1:
            raise ValueError("Structured Joint-AUC target must be a positive integer")
        if not callable(prefilter_fn):
            raise ValueError("Joint-AUC requires a prefilter callback")
        n, p = np.shape(X)
        labels = classification_scoring_labels(y, JOINTAUC_SCORING_PURPOSE) if problem_type == "classification" else None
        if labels is None:
            return skip("not_classification")
        classes, counts = np.unique(labels, return_counts=True)
        if p == 0:
            return skip("no_features")
        if len(classes) != 2:
            return skip("requires_binary_classes")
        if min(counts) < 2:
            return skip("insufficient_class_count")
        values = _joint_auc_real(X, (n, p))
        y_bin = (labels == classes[-1]).astype(int)
        evidence["label_mapping"] = [dict(type=f"{type(value).__module__}.{type(value).__qualname__}",
            value=value.item() if isinstance(value, np.generic) else value, binary=i) for i, value in enumerate(classes)]
        evidence["mapped_labels_sha256"] = hashlib.sha256(np.asarray(y_bin, dtype="<i8").tobytes()).hexdigest()
        stage = "plan"
        plan, request = request_joint_auc_plan(provider, context, y, int(seed))
        evidence.update(source="validated_plan", request=request, plan=plan.to_metadata())
        pairs = tuple(tuple(np.frombuffer(np.asarray(indices, dtype=np.intp).tobytes(), dtype=np.intp)
                            for indices in pair) for pair in plan.index_pairs())
        stage = "prefilter"
        cap = int(min(p, max(64, min(256, 12 * int(n_target)))))
        evidence["prefilter"].update(status="attempted", requested_cap=cap)
        raw_pool = prefilter_fn(X, y_bin, max_features=cap)
        pool = np.asarray(raw_pool)
        if (np.ma.isMaskedArray(raw_pool) or pool.ndim != 1 or pool.dtype.kind not in "iu"
                or pool.size > cap or len(np.unique(pool)) != pool.size
                or np.any(pool < 0) or np.any(pool >= p)):
            raise ValueError("Joint-AUC prefilter returned invalid feature indices")
        pool = pool.astype(int)
        X_pool = _joint_auc_real(values[:, pool], (n, len(pool)))
        evidence["prefilter"].update(status="completed", feature_indices=pool.tolist(), pool_size=len(pool),
            indices_encoding="C-order little-endian int64",
            indices_sha256=hashlib.sha256(np.asarray(pool, dtype="<i8").tobytes()).hexdigest(),
            matrix_encoding="C-order little-endian float64",
            matrix_sha256=hashlib.sha256(np.ascontiguousarray(X_pool, dtype="<f8").tobytes()).hexdigest())
        if pool.size == 0:
            return skip("empty_prefilter_pool")
        grid = np.logspace(-2., 1.5, num=6)
        evidence.update(requested_candidates=len(grid), requested_fold_scores=len(grid) * plan.expected_n_splits)
        best_c, best_score = None, -np.inf

        def kwargs(c, iterations):
            return dict(solver="saga", penalty="l1", C=float(c), max_iter=iterations,
                        class_weight="balanced", random_state=int(seed), n_jobs=_get_sklearn_n_jobs())

        for ordinal, c in enumerate(grid):
            stage = "candidate_construction"
            candidate = dict(ordinal=ordinal, c=float(c), status="attempted", cv_attempted=False, cv_returned=False,
                scores_validated=False, partial_execution_known=True, completed_fold_scores=0)
            evidence["candidates"].append(candidate)
            evidence["attempted_candidates"] += 1
            model = make_pipeline(StandardScaler(), make_logistic_regression(**kwargs(c, 5000)))
            stage = "candidate_cv"
            candidate["cv_attempted"] = True
            raw_scores = cross_val_score(model, X_pool, y_bin, cv=pairs, scoring="roc_auc", error_score="raise")
            candidate["cv_returned"] = True
            stage = "candidate_scores"
            scores = _joint_auc_real(raw_scores, (plan.expected_n_splits,))
            if np.any(scores < 0) or np.any(scores > 1):
                raise ValueError("Joint-AUC fold AUC must lie in [0,1]")
            candidate.update(scores_validated=True, scores=scores.tolist(), completed_fold_scores=len(scores),
                split_fingerprints=[split.fingerprint for split in plan.resolved_plan.splits])
            evidence["known_completed_fold_scores"] += len(scores)
            evidence["completed_fold_scores"] = evidence["known_completed_fold_scores"]
            stage = "candidate_mean"
            mean = float(_joint_auc_real(np.mean(scores), ()))
            if not 0 <= mean <= 1:
                raise ValueError("Joint-AUC mean AUC must lie in [0,1]")
            candidate.update(status="completed", mean_score=mean)
            evidence["completed_candidates"] += 1
            if mean > best_score:
                best_c, best_score = float(c), mean
        stage = "final_construction"
        final_kwargs = kwargs(best_c, 8000)
        final = make_pipeline(StandardScaler(), make_logistic_regression(**final_kwargs))
        stage = "final_fit"
        evidence["final_fit_attempted"] = True
        final.fit(X_pool, y_bin)
        evidence["final_fit_returned"] = True
        stage = "final_state"
        coefficient = _joint_auc_final_coefficients(final, X_pool, final_kwargs)
        evidence["final_state_validated"] = True
        stage = "selection"
        absolute = _joint_auc_real(np.abs(coefficient), (len(pool),))
        selected_local = np.argsort(absolute)[::-1][:min(n_target, len(pool))]
        selected = pool[selected_local]
        if (selected.ndim != 1 or selected.dtype.kind not in "iu"
                or len(selected) != min(n_target, len(pool)) or len(np.unique(selected)) != len(selected)
                or np.any(selected < 0) or np.any(selected >= p)):
            raise ValueError("Joint-AUC selected feature indices are invalid")
        all_scores = np.zeros(p)
        all_scores[selected] = absolute[selected_local]
        if np.max(all_scores) > 0:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                all_scores = _joint_auc_real(all_scores / np.max(all_scores), (p,))
        evidence.update(status="completed", selection_completed=True)
        result = dict(selected_indices=selected, scores={int(i): float(absolute[j]) for i, j in zip(selected, selected_local)},
            all_scores=all_scores, positive_label=int(classes[-1]) if np.issubdtype(classes.dtype, np.integer) else str(classes[-1]),
            best_c=best_c, best_cv_auc=best_score, cv_auc_trace=[(item["c"], item["mean_score"]) for item in evidence["candidates"]],
            pool_size=len(pool), joint_auc_scoring=evidence)
        return result, {i: float(all_scores[i]) for i in range(p)}
    except Exception as exc:
        prior = getattr(exc, "diagnostics", {})
        if "scoring_request" in prior:
            evidence["request"] = prior["scoring_request"]
        if candidate is not None and candidate["status"] != "completed":
            candidate["status"] = "failed"
            if candidate["cv_attempted"] and not candidate["scores_validated"]:
                candidate.update(partial_execution_known=False, completed_fold_scores=None)
                evidence["completed_fold_scores"] = None
        if stage == "prefilter":
            evidence["prefilter"]["status"] = "failed"
        origin = dict(stage=stage, exception_type=prior.get("exception_type", type(exc).__name__),
                      message=prior.get("message", str(exc)))
        evidence.update(status="failed", failure=origin)
        raise ResamplingContractError(f"Joint-AUC structured scoring failed at {stage}: {exc}",
            code=getattr(exc, "code", "joint_auc_scoring_failed"), diagnostics={
                "scoring_consumer": JOINTAUC_SCORING_PURPOSE, "joint_auc_scoring": deepcopy(evidence), **origin}) from exc


def joint_auc_l1_selection(X, y, n_target_features, problem_type, random_state, prefilter_fn,
                          *, resampling_context=None, scoring_plan_provider=None):
    """
    Joint AUC-aware L1 feature selector (binary-only).

    Practical implementation: choose an L1-logistic regularization strength via
    CV ROC-AUC, then select features by absolute coefficient magnitude.
    """
    if resampling_context is not None or scoring_plan_provider is not None:
        return _structured_joint_auc_selection(X, y, n_target_features, problem_type, random_state,
            prefilter_fn, resampling_context, scoring_plan_provider)
    if problem_type != "classification" or _invalid_xy_shape(X):
        return {}, {}

    y_arr = np.asarray(y)
    classes = np.unique(y_arr)
    if classes.size != 2:
        return {}, {}

    pos_label = classes[-1]
    y_bin = (y_arr == pos_label).astype(int)
    counts = np.bincount(y_bin, minlength=2)
    if int(np.min(counts)) < 2:
        return {}, {}

    n_features = int(X.shape[1])
    max_pool = int(min(n_features, max(64, min(256, 12 * int(max(1, n_target_features))))))
    pool_idx = prefilter_fn(X, y_bin, max_features=max_pool)
    if pool_idx.size == 0:
        return {}, {}

    X_pool = np.asarray(X[:, pool_idx], dtype=float)
    # Small CV for throughput; this is an opt-in method used inside MNPO.
    n_splits = int(max(2, min(5, int(np.min(counts)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    c_grid = np.logspace(-2.0, 1.5, num=6)
    best_c = float(c_grid[0])
    best_score = float("-inf")
    score_trace: List[Tuple[float, float]] = []

    for c in c_grid:
        model = make_pipeline(
            StandardScaler(),
            make_logistic_regression(
                solver="saga",
                penalty="l1",
                C=float(c),
                max_iter=5000,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=_get_sklearn_n_jobs(),
            ),
        )
        try:
            scores = cross_val_score(model, X_pool, y_bin, cv=cv, scoring="roc_auc")
            scores = np.asarray(scores, dtype=float)
            scores = scores[np.isfinite(scores)]
            mean_score = float(np.mean(scores)) if scores.size else float("-inf")
        except Exception as exc:
            mean_score = float("-inf")
        score_trace.append((float(c), float(mean_score)))
        if mean_score > best_score:
            best_score = float(mean_score)
            best_c = float(c)

    model_final = make_pipeline(
        StandardScaler(),
        make_logistic_regression(
            solver="saga",
            penalty="l1",
            C=float(best_c),
            max_iter=8000,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=_get_sklearn_n_jobs(),
        ),
    )
    try:
        model_final.fit(X_pool, y_bin)
        lr = model_final.named_steps.get("logisticregression")
        coef = getattr(lr, "coef_", None)
    except Exception as exc:
        return {}, {}

    if coef is None:
        return {}, {}

    coef = np.asarray(coef, dtype=float)
    if coef.ndim == 2:
        coef = coef[0]
    coef = np.nan_to_num(coef, nan=0.0, posinf=0.0, neginf=0.0)
    abs_coef = np.abs(coef)
    if abs_coef.size != pool_idx.size:
        return {}, {}

    # Prefer sparse support, but always output exactly n_target_features when possible.
    ranked_local = np.argsort(abs_coef)[::-1]
    selected_local = ranked_local[: int(min(n_target_features, ranked_local.size))]
    selected_indices = np.asarray([int(pool_idx[int(i)]) for i in selected_local], dtype=int)

    scores_out = {int(idx): float(abs_coef[int(local_idx)]) for local_idx, idx in zip(selected_local, selected_indices)}
    all_scores = np.zeros(n_features, dtype=float)
    for local_idx, idx in zip(selected_local, selected_indices):
        all_scores[int(idx)] = float(abs_coef[int(local_idx)])
    if np.max(all_scores) > 0:
        all_scores = all_scores / float(np.max(all_scores))

    results = {
        "selected_indices": selected_indices,
        "scores": scores_out,
        "all_scores": all_scores,
        "positive_label": int(pos_label) if np.issubdtype(classes.dtype, np.integer) else str(pos_label),
        "best_c": float(best_c),
        "best_cv_auc": float(best_score) if np.isfinite(best_score) else float("nan"),
        "cv_auc_trace": [(float(c), float(score)) for c, score in score_trace],
        "pool_size": int(pool_idx.size),
    }
    return results, {i: float(all_scores[i]) for i in range(n_features)}


# ---------------------------------------------------------------------------
#  IPSS (Integrated Path Stability Selection) helpers
# ---------------------------------------------------------------------------

def bh_qvalues(p_values):
    """Benjamini-Hochberg q-value transform with monotone adjustment."""
    p = np.asarray(p_values, dtype=float).ravel()
    if p.size == 0:
        return p
    p = np.nan_to_num(p, nan=1.0, posinf=1.0, neginf=1.0)
    p = np.clip(p, 0.0, 1.0)
    order = np.argsort(p)
    ranked = p[order]
    m = float(p.size)
    q_ranked = np.zeros_like(ranked)
    running = 1.0
    for i in range(ranked.size - 1, -1, -1):
        rank = float(i + 1)
        val = float(ranked[i] * m / rank)
        running = min(running, val)
        q_ranked[i] = running
    q = np.zeros_like(q_ranked)
    q[order] = np.clip(q_ranked, 0.0, 1.0)
    return q


def ipss_path_grid(*, ipss_importance_model, ipss_min_c, ipss_max_c, ipss_path_grid_size):
    """Build the regularization path grid for IPSS."""
    if ipss_importance_model == "linear_svm":
        return np.logspace(
            np.log10(ipss_min_c),
            np.log10(ipss_max_c),
            num=ipss_path_grid_size,
        )
    # Tree-based models do not expose a native regularization path.
    # We emulate a path by varying quantile cutoffs over feature importances.
    return np.linspace(0.55, 0.95, num=ipss_path_grid_size)


def fit_ipss_model_importance(
    X_sub, y_sub, path_level, seed_shift, *,
    problem_type, random_state, ipss_importance_model, linear_svm_max_iter,
):
    """Fit a single IPSS model and return feature importance vector."""
    if problem_type == 'classification' and np.unique(y_sub).size < 2:
        return None

    if ipss_importance_model == "linear_svm":
        if problem_type == 'classification':
            model = LinearSVC(
                penalty='l1',
                dual=False,
                C=float(path_level),
                random_state=random_state + seed_shift,
                max_iter=linear_svm_max_iter,
            )
            model.fit(X_sub, y_sub)
            weights = np.abs(model.coef_)
            if weights.ndim == 2:
                weights = np.mean(weights, axis=0)
            return np.asarray(weights, dtype=float).ravel()

        alpha = float(np.clip(1.0 / max(1e-8, float(path_level) * X_sub.shape[0]), 1e-4, 0.25))
        model = Lasso(alpha=alpha, random_state=random_state + seed_shift, max_iter=3000)
        model.fit(X_sub, y_sub)
        return np.abs(np.asarray(model.coef_, dtype=float).ravel())

    if ipss_importance_model == "gradient_boosting":
        if problem_type == 'classification':
            model = GradientBoostingClassifier(n_estimators=120, random_state=random_state + seed_shift)
        else:
            model = GradientBoostingRegressor(n_estimators=120, random_state=random_state + seed_shift)
        model.fit(X_sub, y_sub)
        raw = np.asarray(getattr(model, "feature_importances_", np.zeros(X_sub.shape[1])), dtype=float).ravel()
    else:  # random_forest
        if problem_type == 'classification':
            model = RandomForestClassifier(
                n_estimators=160,
                class_weight='balanced',
                n_jobs=_get_sklearn_n_jobs(),
                random_state=random_state + seed_shift,
            )
        else:
            model = RandomForestRegressor(
                n_estimators=160,
                n_jobs=_get_sklearn_n_jobs(),
                random_state=random_state + seed_shift,
            )
        model.fit(X_sub, y_sub)
        raw = np.asarray(getattr(model, "feature_importances_", np.zeros(X_sub.shape[1])), dtype=float).ravel()

    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(raw > 0):
        return raw
    cutoff = float(np.quantile(raw, float(path_level)))
    sparse = np.clip(raw - cutoff, a_min=0.0, a_max=None)
    return sparse


def estimate_ipss_statistics(
    X_pool, y, path_grid, seed_offset=0, *,
    stability_subsample_fraction, n_bootstrap_iterations, random_state,
    problem_type, ipss_importance_model, linear_svm_max_iter, normalize_fn,
):
    """Estimate IPSS selection statistics over the regularization path."""
    n_samples, n_pool = X_pool.shape
    if n_pool == 0:
        return None

    subsample_size = int(max(4, round(stability_subsample_fraction * n_samples)))
    subsample_size = int(min(max(2, subsample_size), max(2, n_samples - 1)))
    total_rounds = int(max(2, n_bootstrap_iterations))
    rng = np.random.default_rng(random_state + seed_offset)

    n_path = len(path_grid)
    selection_counts = np.zeros((n_path, n_pool), dtype=float)
    coef_sum = np.zeros((n_path, n_pool), dtype=float)
    path_fit_counts = np.zeros(n_path, dtype=float)

    for i in range(total_rounds):
        subset = rng.choice(np.arange(n_samples), size=subsample_size, replace=False)
        complement_mask = np.ones(n_samples, dtype=bool)
        complement_mask[subset] = False
        complement = np.where(complement_mask)[0]

        for j, idx_group in enumerate([subset, complement]):
            if idx_group.size < 3:
                continue
            for p_idx, path_level in enumerate(path_grid):
                seed_shift = (2 * i + j) * n_path + p_idx + seed_offset
                try:
                    coeffs = fit_ipss_model_importance(
                        X_pool[idx_group],
                        y[idx_group],
                        path_level=path_level,
                        seed_shift=int(seed_shift),
                        problem_type=problem_type,
                        random_state=random_state,
                        ipss_importance_model=ipss_importance_model,
                        linear_svm_max_iter=linear_svm_max_iter,
                    )
                except Exception as exc:
                    coeffs = None
                if coeffs is None:
                    continue
                coeffs = np.asarray(coeffs, dtype=float).ravel()
                if coeffs.size != n_pool:
                    continue
                coeffs = np.nan_to_num(coeffs, nan=0.0, posinf=0.0, neginf=0.0)
                coef_sum[p_idx] += coeffs
                selection_counts[p_idx] += (coeffs > 1e-8).astype(float)
                path_fit_counts[p_idx] += 1.0

    valid_mask = path_fit_counts > 0
    if not np.any(valid_mask):
        return None

    selection_freq_path = np.zeros_like(selection_counts)
    selection_freq_path[valid_mask] = (
        selection_counts[valid_mask]
        / path_fit_counts[valid_mask][:, None]
    )
    mean_coef_path = np.zeros_like(coef_sum)
    mean_coef_path[valid_mask] = coef_sum[valid_mask] / path_fit_counts[valid_mask][:, None]

    path_x = np.linspace(0.0, 1.0, num=n_path)
    integrated_freq = np.trapezoid(selection_freq_path, x=path_x, axis=0)
    max_freq = np.max(selection_freq_path, axis=0)
    avg_coef = np.average(mean_coef_path, axis=0, weights=np.maximum(path_fit_counts, 1e-12))
    coef_norm = normalize_fn(avg_coef)
    integrated_score = (
        0.65 * integrated_freq
        + 0.25 * max_freq
        + 0.10 * coef_norm
    )

    return {
        "integrated_freq": integrated_freq,
        "max_freq": max_freq,
        "coef_norm": coef_norm,
        "integrated_score": integrated_score,
        "selection_freq_path": selection_freq_path,
        "path_fit_counts": path_fit_counts,
    }


def select_eats_threshold(
    integrated_scores, null_scores, *,
    ipss_eats_exclusion_quantile, ipss_eats_min_threshold, stability_selection_threshold,
):
    """Select the EATS elbow-adaptive threshold for IPSS."""
    scores = np.asarray(integrated_scores, dtype=float).ravel()
    null = np.asarray(null_scores, dtype=float).ravel()
    if scores.size == 0:
        return float(stability_selection_threshold), {}

    exclusion_floor = float(
        np.quantile(null, ipss_eats_exclusion_quantile)
    ) if null.size > 0 else float(stability_selection_threshold)
    exclusion_floor = float(np.clip(exclusion_floor, 0.0, 1.0))

    eligible = scores[scores >= exclusion_floor]
    if eligible.size < 3:
        threshold = max(
            float(ipss_eats_min_threshold),
            exclusion_floor,
            float(stability_selection_threshold),
        )
        return float(threshold), {
            "eats_exclusion_floor": float(exclusion_floor),
            "eats_elbow_threshold": float(threshold),
            "eats_n_threshold_candidates": int(eligible.size),
        }

    thresholds = np.unique(np.round(eligible, decimals=6))
    thresholds = np.sort(thresholds)[::-1]
    selected_counts = np.asarray([(scores >= t).sum() for t in thresholds], dtype=float)

    if thresholds.size < 3 or np.max(selected_counts) <= np.min(selected_counts) + 1e-9:
        elbow_threshold = float(thresholds[min(0, thresholds.size - 1)])
    else:
        x = np.linspace(0.0, 1.0, num=thresholds.size)
        y = (selected_counts - selected_counts.min()) / (selected_counts.max() - selected_counts.min() + 1e-12)
        baseline = np.linspace(y[0], y[-1], num=y.size)
        distances = np.abs(y - baseline)
        elbow_idx = int(np.argmax(distances))
        elbow_threshold = float(thresholds[elbow_idx])

    threshold = max(
        float(ipss_eats_min_threshold),
        float(exclusion_floor),
        float(elbow_threshold),
    )
    threshold = float(np.clip(threshold, 0.0, 1.0))
    return threshold, {
        "eats_exclusion_floor": float(exclusion_floor),
        "eats_elbow_threshold": float(elbow_threshold),
        "eats_n_threshold_candidates": int(thresholds.size),
    }


def _ipss_inference_metadata(null_rounds_requested):
    """Describe the local heuristic; these fields establish no error-rate bound."""
    return {
        "schema_version": 1,
        "status": "not_run",
        "calibration_source": "not_run",
        "fdr_control_established": False,
        "pfer_control_established": False,
        "q_values_semantics": "BH_transform_of_heuristic_tail_values",
        "target_fdr_semantics": "legacy_heuristic_q_cutoff_not_achieved_FDR",
        "null_rounds_requested": max(0, int(null_rounds_requested)),
        "null_rounds_attempted": 0,
        "null_rounds_contributing": 0,
        "candidate_pool_scope": "fixed_observed_label_prefilter",
        "exchangeability_status": "not_established_for_row_label_permutation",
    }


def ipss_selection(
    X, y, n_target_features, *,
    problem_type, random_state, mrmr_max_features, prefilter_fn, normalize_fn,
    stability_subsample_fraction, n_bootstrap_iterations,
    ipss_importance_model, ipss_min_c, ipss_max_c, ipss_path_grid_size,
    linear_svm_max_iter,
    ipss_null_shuffle_rounds, ipss_use_eats_threshold, ipss_target_fdr,
    ipss_eats_exclusion_quantile, ipss_eats_min_threshold, stability_selection_threshold,
    ipss_gate_min_classes, ipss_gate_min_p_over_n,
):
    """
    IPSS-inspired heuristic ranking with optional EATS threshold calibration.

    The pooled-null BH scores and target-count completion do not establish FDR
    or PFER control. See core/IPSS_INFERENCE.md for the published-method boundary.
    """
    n_samples, n_features = np.asarray(X).shape
    if int(n_samples) < 2 or int(n_features) == 0:
        return {}, {}

    gate_min_classes = int(max(0, ipss_gate_min_classes))
    gate_min_p_over_n = float(max(0.0, ipss_gate_min_p_over_n))
    use_class_gate = (problem_type == "classification") and (gate_min_classes > 0)
    use_ratio_gate = gate_min_p_over_n > 0.0
    if use_class_gate or use_ratio_gate:
        y_arr = np.asarray(y)
        n_classes = int(np.unique(y_arr).size) if problem_type == "classification" else 0
        p_over_n = float(n_features) / float(max(1, n_samples))
        passes = []
        if use_class_gate:
            passes.append(n_classes >= gate_min_classes)
        if use_ratio_gate:
            passes.append(p_over_n >= gate_min_p_over_n)
        if not any(passes):
            results = {
                "selected_indices": np.array([], dtype=int),
                "scores": {},
                "method": "ipss",
                "ipss_gated": True,
                "ipss_gate_reason": "gate_not_satisfied",
                "ipss_gate_min_classes": int(gate_min_classes),
                "ipss_gate_min_p_over_n": float(gate_min_p_over_n),
                "ipss_gate_n_classes": int(n_classes),
                "ipss_gate_p_over_n": float(p_over_n),
                "ipss_inference": _ipss_inference_metadata(ipss_null_shuffle_rounds),
            }
            return results, {}

    pool_cap = int(
        min(
            n_features,
            max(mrmr_max_features, min(640, max(96, 8 * int(max(1, n_target_features))))),
        )
    )
    pool_idx = prefilter_fn(X, y, max_features=pool_cap)
    if pool_idx.size == 0:
        return {}, {}

    X_pool = X[:, pool_idx]
    path_grid = ipss_path_grid(
        ipss_importance_model=ipss_importance_model,
        ipss_min_c=ipss_min_c,
        ipss_max_c=ipss_max_c,
        ipss_path_grid_size=ipss_path_grid_size,
    )
    observed = estimate_ipss_statistics(
        X_pool, y, path_grid=path_grid, seed_offset=0,
        stability_subsample_fraction=stability_subsample_fraction,
        n_bootstrap_iterations=n_bootstrap_iterations,
        random_state=random_state,
        problem_type=problem_type,
        ipss_importance_model=ipss_importance_model,
        linear_svm_max_iter=linear_svm_max_iter,
        normalize_fn=normalize_fn,
    )
    if observed is None:
        return {}, {}

    integrated_score_pool = np.asarray(observed["integrated_score"], dtype=float).ravel()
    integrated_freq_pool = np.asarray(observed["integrated_freq"], dtype=float).ravel()
    max_freq_pool = np.asarray(observed["max_freq"], dtype=float).ravel()

    rng = np.random.default_rng(random_state + 7919)
    null_scores_parts = []
    inference = _ipss_inference_metadata(ipss_null_shuffle_rounds)
    for rep in range(ipss_null_shuffle_rounds):
        inference["null_rounds_attempted"] += 1
        y_perm = rng.permutation(y)
        null_est = estimate_ipss_statistics(
            X_pool,
            y_perm,
            path_grid=path_grid,
            seed_offset=1000 + rep,
            stability_subsample_fraction=stability_subsample_fraction,
            n_bootstrap_iterations=n_bootstrap_iterations,
            random_state=random_state,
            problem_type=problem_type,
            ipss_importance_model=ipss_importance_model,
            linear_svm_max_iter=linear_svm_max_iter,
            normalize_fn=normalize_fn,
        )
        if null_est is None:
            continue
        null_part = np.asarray(null_est["integrated_score"], dtype=float).ravel()
        null_scores_parts.append(null_part)
        if null_part.size:
            inference["null_rounds_contributing"] += 1
    null_scores = (
        np.concatenate(null_scores_parts)
        if null_scores_parts
        else np.array([], dtype=float)
    )

    if null_scores.size > 0:
        p_values = np.array(
            [
                (1.0 + float(np.sum(null_scores >= s))) / (1.0 + float(null_scores.size))
                for s in integrated_score_pool
            ],
            dtype=float,
        )
    else:
        p_values = np.clip(1.0 - integrated_score_pool, 0.0, 1.0)
    q_values_pool = bh_qvalues(p_values)
    inference.update(
        status="heuristic_unvalidated",
        calibration_source=("pooled_row_permutation_tail" if null_scores.size
                            else "one_minus_score_no_null_fallback"),
    )

    if ipss_use_eats_threshold:
        stable_threshold, eats_meta = select_eats_threshold(
            integrated_score_pool, null_scores,
            ipss_eats_exclusion_quantile=ipss_eats_exclusion_quantile,
            ipss_eats_min_threshold=ipss_eats_min_threshold,
            stability_selection_threshold=stability_selection_threshold,
        )
    else:
        stable_threshold = float(stability_selection_threshold)
        eats_meta = {
            "eats_exclusion_floor": float("nan"),
            "eats_elbow_threshold": float("nan"),
            "eats_n_threshold_candidates": 0,
        }

    stable_idx = np.where(
        (integrated_score_pool >= stable_threshold)
        & (q_values_pool <= ipss_target_fdr)
    )[0]
    q_candidate_count = int(stable_idx.size)
    score_only_fallback = stable_idx.size == 0
    if stable_idx.size == 0:
        stable_idx = np.where(integrated_score_pool >= stable_threshold)[0]

    rank_signal = integrated_score_pool - 0.15 * q_values_pool
    stable_ranked = (
        stable_idx[np.argsort(rank_signal[stable_idx])[::-1]]
        if stable_idx.size > 0
        else np.array([], dtype=int)
    )
    ranked_all = np.argsort(rank_signal)[::-1]

    selected_local = []
    selected_reasons = []
    for idx in stable_ranked:
        selected_local.append(int(idx))
        selected_reasons.append("score_only_fallback" if score_only_fallback else "score_and_q_cutoff")
        if len(selected_local) >= n_target_features:
            break
    if len(selected_local) < n_target_features:
        for idx in ranked_all:
            idx = int(idx)
            if idx not in selected_local:
                selected_local.append(idx)
                selected_reasons.append("rank_top_up")
            if len(selected_local) >= n_target_features:
                break

    selected_indices = pool_idx[np.array(selected_local[:n_target_features], dtype=int)]

    integrated_score = np.zeros(n_features, dtype=float)
    integrated_score[pool_idx] = integrated_score_pool
    integrated_frequency = np.zeros(n_features, dtype=float)
    integrated_frequency[pool_idx] = integrated_freq_pool
    max_frequency = np.zeros(n_features, dtype=float)
    max_frequency[pool_idx] = max_freq_pool
    q_values = np.ones(n_features, dtype=float)
    q_values[pool_idx] = q_values_pool

    results = {
        "selected_indices": selected_indices,
        "scores": {int(idx): float(integrated_score[idx]) for idx in selected_indices},
        "selection_frequency": integrated_frequency,
        "stability_score": integrated_score,
        "selection_frequency_max": max_frequency,
        "q_values": q_values,
        "n_fits": int(np.sum(observed["path_fit_counts"])),
        "pool_size": int(pool_idx.size),
        "path_grid": [float(v) for v in np.asarray(path_grid, dtype=float).tolist()],
        "path_fit_counts": [int(v) for v in np.asarray(observed["path_fit_counts"], dtype=float).tolist()],
        "stable_threshold": float(stable_threshold),
        "target_fdr": float(ipss_target_fdr),
        "n_null_scores": int(null_scores.size),
        "ipss_importance_model": ipss_importance_model,
        "ipss_use_eats_threshold": bool(ipss_use_eats_threshold),
        "ipss_gated": False,
        "ipss_gate_reason": "",
        "ipss_gate_min_classes": int(gate_min_classes),
        "ipss_gate_min_p_over_n": float(gate_min_p_over_n),
        "ipss_gate_n_classes": int(np.unique(np.asarray(y)).size) if problem_type == "classification" else 0,
        "ipss_gate_p_over_n": float(n_features) / float(max(1, n_samples)),
        "ipss_inference": inference,
        "ipss_selection_provenance": {
            "schema_version": 1,
            "score_only_fallback_attempted": bool(score_only_fallback),
            "candidate_counts": {
                "score_and_q_cutoff": q_candidate_count,
                "score_only_fallback": int(stable_idx.size) if score_only_fallback else 0,
                "ranked_pool": int(pool_idx.size),
            },
            "selected_counts": {
                reason: selected_reasons[:n_target_features].count(reason)
                for reason in ("score_and_q_cutoff", "score_only_fallback", "rank_top_up")
            },
            "selected_features": [
                {"feature_index": int(index), "reason": reason}
                for index, reason in zip(selected_indices, selected_reasons[:n_target_features])
            ],
        },
        **eats_meta,
    }
    return results, {i: float(integrated_score[i]) for i in range(n_features)}


def ipss_benchmark_evaluate(
    ipss_result,
    *,
    y_true=None,
    y_pred=None,
):
    """Extract benchmark-mode diagnostics from an IPSS result dict.

    This is a post-hoc analysis function (VAL12_Suggestions §5.3) that
    takes the result dict returned by ``ipss_selection`` and computes
    additional benchmark metrics.

    Parameters
    ----------
    ipss_result : dict
        Result dict from ``ipss_selection``.
    y_true : array-like or None
        True labels (for BA computation).
    y_pred : array-like or None
        Predicted labels (for BA computation).

    Returns
    -------
    report : dict
        Benchmark report with keys:
        - ``selected_count``: number of selected features
        - ``stable_threshold``: threshold used for selection
        - ``target_fdr``: legacy heuristic q cutoff, not achieved FDR
        - ``eats_calibrated``: whether EATS was used
        - ``eats_elbow_threshold``: EATS elbow if used
        - ``pool_size``: size of the pre-filtered candidate pool
        - ``selection_frequency_stats``: summary stats of selection frequencies
        - ``balanced_accuracy``: BA if y_true/y_pred provided
    """
    if not ipss_result or not isinstance(ipss_result, dict):
        return {"error": "empty_or_invalid_ipss_result"}

    report = {
        "selected_count": int(
            len(ipss_result.get("selected_indices", []))
        ),
        "stable_threshold": float(ipss_result.get("stable_threshold", 0.0)),
        "target_fdr": float(ipss_result.get("target_fdr", 0.0)),
        "ipss_use_eats_threshold": bool(
            ipss_result.get("ipss_use_eats_threshold", False)
        ),
        "eats_elbow_threshold": float(
            ipss_result.get("eats_elbow_threshold", float("nan"))
        ),
        "pool_size": int(ipss_result.get("pool_size", 0)),
        "n_fits": int(ipss_result.get("n_fits", 0)),
        "ipss_gated": bool(ipss_result.get("ipss_gated", False)),
        "ipss_gate_reason": str(ipss_result.get("ipss_gate_reason", "")),
        "fdr_control_established": False,
        "pfer_control_established": False,
        "target_fdr_semantics": "legacy_heuristic_q_cutoff_not_achieved_FDR",
        "inference_status": "unqualified_legacy_or_malformed",
        "calibration_source": "unknown",
    }

    # Missing/legacy metadata cannot certify how the q-like scores were made.
    # Even recognized metadata is descriptive, never scientific authentication.
    inference = ipss_result.get("ipss_inference")
    if (isinstance(inference, dict)
            and type(inference.get("schema_version")) is int
            and inference["schema_version"] == 1
            and inference.get("fdr_control_established") is False
            and inference.get("pfer_control_established") is False
            and type(inference.get("status")) is str
            and type(inference.get("calibration_source")) is str):
        pair = (inference.get("status"), inference.get("calibration_source"))
        if pair in (
            ("not_run", "not_run"),
            ("heuristic_unvalidated", "pooled_row_permutation_tail"),
            ("heuristic_unvalidated", "one_minus_score_no_null_fallback"),
        ):
            report["inference_status"], report["calibration_source"] = pair

    # Selection frequency summary.
    sel_freq = ipss_result.get("selection_frequency", None)
    if sel_freq is not None:
        sel_freq_arr = np.asarray(sel_freq, dtype=float)
        nonzero = sel_freq_arr[sel_freq_arr > 0]
        report["selection_frequency_stats"] = {
            "mean": float(np.mean(nonzero)) if nonzero.size > 0 else 0.0,
            "median": float(np.median(nonzero)) if nonzero.size > 0 else 0.0,
            "max": float(np.max(nonzero)) if nonzero.size > 0 else 0.0,
            "n_nonzero": int(nonzero.size),
        }
    else:
        report["selection_frequency_stats"] = {}

    # Q-value summary if available.
    q_vals = ipss_result.get("q_values", None)
    if q_vals is not None:
        q_arr = np.asarray(q_vals, dtype=float)
        selected_idx = ipss_result.get("selected_indices", np.array([], dtype=int))
        if len(selected_idx) > 0:
            sel_q = q_arr[selected_idx]
            report["selected_q_value_stats"] = {
                "mean": float(np.mean(sel_q)),
                "median": float(np.median(sel_q)),
                "max": float(np.max(sel_q)),
                "fdr_estimate": None,
                "fdr_estimate_status": "unavailable_mean_heuristic_q_is_not_FDR",
            }
        else:
            report["selected_q_value_stats"] = {}
    else:
        report["selected_q_value_stats"] = {}

    # Balanced accuracy if labels provided.
    if y_true is not None and y_pred is not None:
        from sklearn.metrics import balanced_accuracy_score
        try:
            ba = balanced_accuracy_score(
                np.asarray(y_true).ravel(),
                np.asarray(y_pred).ravel(),
            )
            report["balanced_accuracy"] = float(ba)
        except Exception:
            report["balanced_accuracy"] = float("nan")

    return report


def treeshap_selection(
    X,
    y,
    n_target_features,
    *,
    problem_type,
    random_state,
    n_bootstrap_iterations,
    min_samples=50,
    n_estimators=200,
    max_depth=None,
    multi_seed_runs=3,
):
    """TreeSHAP selector with robust fallback when SHAP is unavailable."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y).ravel()
    if X_arr.ndim != 2:
        return {}, {}
    n_samples, n_features = X_arr.shape
    if n_samples < int(max(2, min_samples)) or n_features <= 0:
        return (
            {
                "selected_indices": np.array([], dtype=int),
                "scores": {},
                "method": "treeshap",
                "skipped": True,
                "skip_reason": "min_n_gate",
                "min_samples": int(min_samples),
                "n_samples": int(n_samples),
            },
            {},
        )

    def _normalize(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=float).ravel()
        if arr.size == 0:
            return arr
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = float(np.min(arr)), float(np.max(arr))
        rng = hi - lo
        if rng <= 1e-12:
            return np.zeros_like(arr)
        return (arr - lo) / rng

    use_shap = False
    shap_module = None
    try:
        import shap as _shap  # type: ignore

        shap_module = _shap
        use_shap = True
    except Exception as exc:
        use_shap = False

    score_accum = np.zeros(n_features, dtype=float)
    valid_runs = 0
    n_runs = int(max(1, multi_seed_runs))
    for run in range(n_runs):
        seed = int(random_state + 97 * run)
        try:
            if str(problem_type).lower() == "classification":
                model = RandomForestClassifier(
                    n_estimators=int(max(50, n_estimators)),
                    random_state=seed,
                    class_weight="balanced_subsample",
                    n_jobs=_get_sklearn_n_jobs(),
                    max_depth=max_depth,
                )
            else:
                model = RandomForestRegressor(
                    n_estimators=int(max(50, n_estimators)),
                    random_state=seed,
                    n_jobs=_get_sklearn_n_jobs(),
                    max_depth=max_depth,
                )
            model.fit(X_arr, y_arr)

            run_scores = None
            if use_shap and shap_module is not None:
                try:
                    explainer = shap_module.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_arr)
                    if isinstance(shap_values, list):
                        mats = [np.asarray(v, dtype=float) for v in shap_values]
                        mats = [m for m in mats if m.ndim == 2 and m.shape[1] == n_features]
                        if mats:
                            run_scores = np.mean(np.mean(np.abs(np.stack(mats, axis=0)), axis=0), axis=0)
                    else:
                        m = np.asarray(shap_values, dtype=float)
                        if m.ndim == 3 and m.shape[-1] == n_features:
                            run_scores = np.mean(np.abs(m), axis=(0, 1))
                        elif m.ndim == 2 and m.shape[1] == n_features:
                            run_scores = np.mean(np.abs(m), axis=0)
                except Exception as exc:
                    run_scores = None

            if run_scores is None:
                run_scores = np.asarray(
                    getattr(model, "feature_importances_", np.zeros(n_features, dtype=float)),
                    dtype=float,
                ).ravel()
            if run_scores.size != n_features:
                continue
            score_accum += np.asarray(run_scores, dtype=float)
            valid_runs += 1
        except Exception as exc:
            continue

    if valid_runs <= 0:
        return {}, {}
    avg_scores = score_accum / float(valid_runs)
    avg_scores = _normalize(avg_scores)
    selected_indices = np.argsort(avg_scores)[::-1][: int(max(1, min(n_target_features, n_features)))]
    results = {
        "selected_indices": np.asarray(selected_indices, dtype=int),
        "scores": {int(i): float(avg_scores[i]) for i in np.asarray(selected_indices, dtype=int).tolist()},
        "method": "treeshap",
        "shap_available": bool(use_shap),
        "multi_seed_runs": int(n_runs),
        "valid_runs": int(valid_runs),
        "min_samples": int(min_samples),
    }
    return results, {int(i): float(avg_scores[i]) for i in range(n_features)}


def _oaenet_real_array(value):
    array = np.asarray(value)
    if np.ma.isMaskedArray(value) or array.dtype.kind not in "iuf":
        raise ValueError("OAENet requires unmasked real numeric result arrays")
    return np.asarray(array, dtype=float)


def _oaenet_fitted_coefficients(model, classes, n_features):
    """Require every expected public binary learner before coefficient aggregation."""
    from sklearn.utils.validation import check_is_fitted
    check_is_fitted(model)
    if not np.array_equal(model.classes_, classes) or model.n_features_in_ != n_features:
        raise ValueError("OAENet final class/feature scope mismatch")
    if classes.size > 2:
        if (not isinstance(model, OneVsRestClassifier)
                or not np.array_equal(model.label_binarizer_.classes_, classes)
                or len(model.estimators_) != len(classes)):
            raise ValueError("OAENet requires one fitted OVR learner per class")
        estimators, expected_classes = model.estimators_, np.array([0, 1])
    else:
        estimators, expected_classes = [model], classes
    rows = []
    for estimator in estimators:
        check_is_fitted(estimator)
        coefficient, intercept = _oaenet_real_array(estimator.coef_), _oaenet_real_array(estimator.intercept_)
        if (not np.array_equal(estimator.classes_, expected_classes)
                or estimator.n_features_in_ != n_features or coefficient.shape != (1, n_features)
                or intercept.shape != (1,) or not np.all(np.isfinite(coefficient))
                or not np.all(np.isfinite(intercept))):
            raise ValueError("OAENet binary learner is incomplete or nonfinite")
        rows.append(coefficient[0])
    return np.asarray(rows, dtype=float)


def _structured_oaenet_selection(X, y, n_target_features, *, problem_type, random_state,
                                min_samples, prescreen_max_features, l1_ratio, c_grid_size,
                                resampling_context, scoring_plan_provider):
    from copy import deepcopy
    import hashlib
    from sklearn.feature_selection import f_classif, mutual_info_classif
    from ..scoring_plans import (
        OAENET_SCORING_PURPOSE, classification_scoring_labels, validate_oaenet_inputs,
        validate_oaenet_options, validate_oaenet_seed, request_oaenet_plan,
    )
    from tabnetics.pipeline.resampling import ResamplingContractError

    context = validate_oaenet_inputs(X, y, resampling_context, scoring_plan_provider, problem_type)
    options = validate_oaenet_options(min_samples, prescreen_max_features, l1_ratio, c_grid_size)
    validate_oaenet_seed(random_state)
    seed = int(random_state)
    evidence = dict(schema_version=1, scope="conditional_on_full_fit_prescreen_and_weights",
        source="not_executed", status="preparing", request=None, plan=None, seed=seed,
        options=options, requested_candidates=0, attempted_candidates=0, completed_candidates=0,
        requested_fold_scores=0, completed_fold_scores=0, known_completed_fold_scores=0,
        candidates=[], prescreen={"status": "not_started"},
        final_fit_attempted=False, final_fit_completed=False, completed_binary_fits=0,
        fitted_state_validated=False, selection_completed=False)
    candidate = None
    stage = "input"

    def failure(exc):
        prior = getattr(exc, "diagnostics", {})
        if "scoring_request" in prior:
            evidence["request"] = prior["scoring_request"]
        if candidate is not None and candidate["status"] != "completed":
            candidate["status"] = "failed"
            if candidate["cv_attempted"] and not candidate.get("scores_validated", False):
                candidate.update(partial_execution_known=False, completed_fold_scores=None)
                evidence["completed_fold_scores"] = None
        if evidence["final_fit_attempted"] and not evidence["final_fit_completed"]:
            evidence["completed_binary_fits"] = None
        if stage.startswith("prescreen"):
            evidence["prescreen"]["status"] = "failed"
        origin = dict(stage=stage, exception_type=prior.get("exception_type", type(exc).__name__),
                      message=prior.get("message", str(exc)))
        evidence.update(status="failed", failure=origin)
        return ResamplingContractError(f"OAENet structured scoring failed at {stage}: {exc}",
            code=getattr(exc, "code", "oaenet_scoring_failed"),
            diagnostics={"scoring_consumer": OAENET_SCORING_PURPOSE,
                         "oaenet_scoring": deepcopy(evidence), **origin})

    def checked(operation):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            value = operation()
        if not np.all(np.isfinite(value)):
            raise FloatingPointError("OAENet arithmetic returned nonfinite values")
        return value

    def normalize(value):
        arr = np.asarray(value, dtype=float)
        lo, hi = float(np.min(arr)), float(np.max(arr))
        span = checked(lambda: hi - lo)
        return np.zeros_like(arr) if span <= 1e-12 else checked(lambda: (arr - lo) / span)

    def fingerprint(value):
        array = np.ascontiguousarray(value, dtype="<f8")
        return dict(sha256=hashlib.sha256(array.tobytes()).hexdigest(), shape=list(array.shape),
                    encoding="C-order little-endian float64")

    try:
        if np.iscomplexobj(X) or np.ma.isMaskedArray(X):
            raise ValueError("OAENet requires real unmasked input")
        values = checked(lambda: np.asarray(X, dtype=float))
        n_samples, n_features = values.shape
        labels = (classification_scoring_labels(y, OAENET_SCORING_PURPOSE)
                  if problem_type == "classification" else None)
        classes = np.unique(labels) if labels is not None else np.array([])
        reason = ("not_classification" if problem_type != "classification" else
                  "no_features" if n_features == 0 else
                  "min_n_gate" if n_samples < options["min_samples"] else
                  "requires_two_classes" if classes.size < 2 else None)
        if reason is not None:
            evidence.update(status="not_applicable", reason=reason)
            return dict(method="oaenet", selected_indices=np.array([], dtype=int), scores={},
                skipped=True, skipped_by_contract=True, skip_reason=reason,
                min_samples=options["min_samples"], n_samples=n_samples, oaenet_scoring=evidence), {}

        stage = "plan"
        plan, request = request_oaenet_plan(scoring_plan_provider, context, y, seed)
        evidence.update(source="validated_plan", request=request, plan=plan.to_metadata(),
                        requested_candidates=options["c_grid_size"],
                        requested_fold_scores=options["c_grid_size"] * plan.expected_n_splits)
        pairs = tuple(tuple(np.frombuffer(np.asarray(indices, dtype=np.intp).tobytes(), dtype=np.intp)
                            for indices in pair) for pair in plan.index_pairs())
        stage = "prescreen_mi"
        evidence["prescreen"]["status"] = "attempted"
        mi = checked(lambda: _oaenet_real_array(mutual_info_classif(values, labels, random_state=seed)))
        if mi.shape != (n_features,) or np.any(mi < 0):
            raise ValueError("OAENet MI vector has invalid shape or negative values")
        stage = "prescreen_f"
        global_constant = np.all(values == values[0], axis=0)
        within_constant = np.ones(n_features, dtype=bool)
        for cls in classes:
            block = values[labels == cls]
            within_constant &= np.all(block == block[0], axis=0)
        with np.errstate(over="raise", invalid="ignore", divide="ignore"):
            f_values = _oaenet_real_array(f_classif(values, labels)[0])
        if f_values.shape != (n_features,):
            raise ValueError("OAENet F vector has invalid shape")
        global_nan = global_constant & np.isnan(f_values)
        within_inf = within_constant & ~global_constant & np.isposinf(f_values)
        if (np.any(~np.isfinite(f_values) & ~(global_nan | within_inf))
                or np.any(f_values < 0)
                or np.any(global_constant & np.isfinite(f_values) & (f_values != 0))
                or np.any(within_constant & ~global_constant & np.isfinite(f_values))):
            raise ValueError("OAENet F statistic has unexplained nonfinite or inconsistent finite values")
        f_values = f_values.copy()
        f_values[global_nan | within_inf] = 0.
        evidence["prescreen"].update(
            global_constant_nan_to_zero=int(np.sum(global_nan)),
            within_class_constant_posinf_to_zero=int(np.sum(within_inf)),
            global_constant_mask_sha256=hashlib.sha256(global_nan.astype(np.uint8).tobytes()).hexdigest(),
            within_class_constant_mask_sha256=hashlib.sha256(within_inf.astype(np.uint8).tobytes()).hexdigest())
        stage = "prescreen_weights"
        relevance = checked(lambda: .5 * normalize(mi) + .5 * normalize(f_values))
        pool_cap = int(max(16, min(n_features, options["prescreen_max_features"])))
        indices = np.asarray(sorted(set(int(i) for i in np.argsort(relevance)[::-1][:pool_cap])), dtype=int)
        pool = values[:, indices]
        rel_pool = relevance[indices]
        weights = checked(lambda: 1. / np.maximum(1e-6, rel_pool + 1e-3))
        weights = checked(lambda: weights / max(1e-12, np.median(weights)))
        weighted = checked(lambda: pool / weights[None, :])
        evidence["prescreen"].update(status="completed", feature_indices=indices.tolist(),
            relevance=rel_pool.tolist(), weights=weights.tolist(),
            full_relevance=fingerprint(relevance), weighted_matrix=fingerprint(weighted))
        stage = "c_grid"
        c_grid = checked(lambda: np.logspace(-2., 1.2, num=options["c_grid_size"]))

        def make_estimator(c_value, max_iter):
            base = make_logistic_regression(solver="saga", penalty="elasticnet",
                l1_ratio=options["l1_ratio"], C=float(c_value), max_iter=max_iter,
                class_weight="balanced", random_state=seed, n_jobs=_get_sklearn_n_jobs())
            return OneVsRestClassifier(base, n_jobs=_get_sklearn_n_jobs()) if classes.size > 2 else base

        best_c, best_score = None, -np.inf
        for ordinal, c_value in enumerate(c_grid):
            candidate = dict(candidate_ordinal=ordinal, c=float(c_value), seed=seed,
                plan_fingerprint=plan.fingerprint, expected_fold_scores=plan.expected_n_splits,
                status="attempted", cv_attempted=False, cv_returned=False,
                partial_execution_known=True, completed_fold_scores=0, folds=[])
            evidence["candidates"].append(candidate)
            evidence["attempted_candidates"] += 1
            stage = "candidate_estimator"
            model = make_estimator(c_value, 6000)
            stage = "candidate_cv"
            candidate["cv_attempted"] = True
            scores = cross_val_score(model, weighted, labels, cv=pairs,
                                     scoring="balanced_accuracy", error_score="raise")
            candidate["cv_returned"] = True
            stage = "candidate_scores"
            scores = _oaenet_real_array(scores)
            if (scores.shape != (plan.expected_n_splits,) or not np.all(np.isfinite(scores))
                    or np.any(scores < 0) or np.any(scores > 1)):
                raise ValueError("OAENet requires every finite balanced-accuracy fold score")
            candidate.update(scores_validated=True, completed_fold_scores=len(scores),
                folds=[dict(fold_ordinal=i, split_fingerprint=split.fingerprint, score=float(score))
                       for i, (split, score) in enumerate(zip(plan.resolved_plan.splits, scores))])
            evidence["known_completed_fold_scores"] += len(scores)
            evidence["completed_fold_scores"] = evidence["known_completed_fold_scores"]
            stage = "candidate_mean"
            score = float(checked(lambda: np.mean(scores)))
            candidate.update(status="completed", mean_score=score)
            evidence["completed_candidates"] += 1
            if score > best_score:
                best_c, best_score = float(c_value), score
        evidence["best_c"] = best_c
        stage = "final_estimator"
        final = make_estimator(best_c, 8000)
        stage = "final_fit"
        evidence["final_fit_attempted"] = True
        final.fit(weighted, labels)
        evidence["final_fit_completed"] = True
        evidence["completed_binary_fits"] = None
        stage = "final_state"
        coefficients = _oaenet_fitted_coefficients(final, classes, len(indices))
        evidence.update(fitted_state_validated=True, completed_binary_fits=len(coefficients),
                        coefficient_rows=len(coefficients))
        stage = "final_scores"
        coef_abs = checked(lambda: np.mean(np.abs(coefficients), axis=0))
        score_pool = normalize(checked(lambda: coef_abs / np.maximum(1e-8, weights)))
        full_scores = np.zeros(n_features, dtype=float)
        full_scores[indices] = score_pool
        selected = np.asarray(np.argsort(full_scores)[::-1][:int(max(1, min(n_target_features, n_features)))], dtype=int)
        evidence.update(status="completed", selection_completed=True)
        return dict(method="oaenet", selected_indices=selected,
            scores={int(i): float(full_scores[i]) for i in selected}, prescreen_size=len(indices),
            prescreen_cap=pool_cap, best_c=best_c, best_cv_balanced_accuracy=best_score,
            oaenet_scoring=evidence), {int(i): float(value) for i, value in enumerate(full_scores)}
    except Exception as exc:
        raise failure(exc) from exc


def oaenet_adaptive_selection(
    X,
    y,
    n_target_features,
    *,
    problem_type,
    random_state,
    min_samples=40,
    prescreen_max_features=512,
    l1_ratio=0.5,
    c_grid_size=6,
    resampling_context=None,
    scoring_plan_provider=None,
):
    """Outcome-adaptive elastic-net selector (no causal claims)."""
    if resampling_context is not None or scoring_plan_provider is not None:
        return _structured_oaenet_selection(X, y, n_target_features, problem_type=problem_type,
            random_state=random_state, min_samples=min_samples, prescreen_max_features=prescreen_max_features,
            l1_ratio=l1_ratio, c_grid_size=c_grid_size, resampling_context=resampling_context,
            scoring_plan_provider=scoring_plan_provider)
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y).ravel()
    if X_arr.ndim != 2:
        return {}, {}
    n_samples, n_features = X_arr.shape
    if n_features <= 0:
        return {}, {}
    if n_samples < int(max(2, min_samples)):
        return (
            {
                "selected_indices": np.array([], dtype=int),
                "scores": {},
                "method": "oaenet",
                "skipped": True,
                "skip_reason": "min_n_gate",
                "min_samples": int(min_samples),
                "n_samples": int(n_samples),
            },
            {},
        )

    def _normalize(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=float).ravel()
        if arr.size == 0:
            return arr
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = float(np.min(arr)), float(np.max(arr))
        rng = hi - lo
        if rng <= 1e-12:
            return np.zeros_like(arr)
        return (arr - lo) / rng

    from sklearn.feature_selection import f_classif, mutual_info_classif

    # Prescreen to cap runtime on extreme HDLSS pools.
    pool_cap = int(max(16, min(n_features, prescreen_max_features)))
    try:
        mi = np.asarray(
            mutual_info_classif(X_arr, y_arr, random_state=int(random_state)),
            dtype=float,
        ).ravel()
    except Exception as exc:
        mi = np.zeros(n_features, dtype=float)
    try:
        fvals, _ = f_classif(X_arr, y_arr)
        fvals = np.asarray(fvals, dtype=float).ravel()
    except Exception as exc:
        fvals = np.zeros(n_features, dtype=float)
    relevance = 0.5 * _normalize(mi) + 0.5 * _normalize(fvals)
    prescreen_idx = np.argsort(relevance)[::-1][:pool_cap]
    prescreen_idx = np.asarray(sorted(set(int(i) for i in prescreen_idx)), dtype=int)
    if prescreen_idx.size == 0:
        return {}, {}

    X_pool = np.asarray(X_arr[:, prescreen_idx], dtype=float)
    rel_pool = np.asarray(relevance[prescreen_idx], dtype=float)
    # Outcome-adaptive penalty weights: stronger shrinkage on weakly relevant features.
    weights = 1.0 / np.maximum(1e-6, rel_pool + 1e-3)
    weights = np.asarray(weights / max(1e-12, np.median(weights)), dtype=float)
    X_weighted = X_pool / weights[None, :]

    classes, counts = np.unique(y_arr, return_counts=True)
    if classes.size < 2:
        return {}, {}
    n_splits = int(max(2, min(5, int(np.min(counts)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(random_state))
    c_grid = np.logspace(-2.0, 1.2, num=int(max(3, c_grid_size)))

    def _make_oaenet_estimator(c_val: float, *, max_iter: int):
        base = make_logistic_regression(
            solver="saga",
            penalty="elasticnet",
            l1_ratio=float(np.clip(l1_ratio, 0.05, 0.95)),
            C=float(c_val),
            max_iter=int(max_iter),
            class_weight="balanced",
            random_state=int(random_state),
            n_jobs=_get_sklearn_n_jobs(),
        )
        if int(classes.size) > 2:
            return OneVsRestClassifier(base, n_jobs=_get_sklearn_n_jobs())
        return base

    best_c = float(c_grid[0])
    best_score = float("-inf")
    for c_val in c_grid:
        model = _make_oaenet_estimator(float(c_val), max_iter=6000)
        try:
            scores = np.asarray(
                cross_val_score(model, X_weighted, y_arr, cv=cv, scoring="balanced_accuracy"),
                dtype=float,
            ).ravel()
            scores = scores[np.isfinite(scores)]
            if scores.size == 0:
                continue
            score = float(np.mean(scores))
            if score > best_score:
                best_score = score
                best_c = float(c_val)
        except Exception as exc:
            continue

    final = _make_oaenet_estimator(float(best_c), max_iter=8000)
    try:
        final.fit(X_weighted, y_arr)
        if hasattr(final, "coef_"):
            coef = np.asarray(final.coef_, dtype=float)
        else:
            # OneVsRestClassifier path (multi-class): aggregate per-binary model coefficients.
            estimators = list(getattr(final, "estimators_", []) or [])
            coef_rows = []
            for est in estimators:
                coef_est = np.asarray(getattr(est, "coef_", np.array([])), dtype=float)
                if coef_est.size == 0:
                    continue
                if coef_est.ndim == 1:
                    coef_rows.append(coef_est.reshape(1, -1))
                elif coef_est.ndim == 2:
                    coef_rows.append(coef_est)
            if not coef_rows:
                return {}, {}
            coef = np.vstack(coef_rows)
    except Exception as exc:
        return {}, {}

    if coef.ndim == 2:
        coef_abs = np.mean(np.abs(coef), axis=0)
    else:
        coef_abs = np.abs(np.asarray(coef, dtype=float).ravel())
    if coef_abs.size != prescreen_idx.size:
        return {}, {}

    # Undo feature scaling before ranking importance.
    score_pool = np.asarray(coef_abs / np.maximum(1e-8, weights), dtype=float)
    score_pool = _normalize(score_pool)
    full_scores = np.zeros(n_features, dtype=float)
    full_scores[prescreen_idx] = score_pool
    selected = np.argsort(full_scores)[::-1][: int(max(1, min(n_target_features, n_features)))]
    selected = np.asarray(selected, dtype=int)

    results = {
        "selected_indices": selected,
        "scores": {int(i): float(full_scores[i]) for i in selected.tolist()},
        "method": "oaenet",
        "prescreen_size": int(prescreen_idx.size),
        "prescreen_cap": int(pool_cap),
        "best_c": float(best_c),
        "best_cv_balanced_accuracy": float(best_score) if np.isfinite(best_score) else float("nan"),
    }
    return results, {int(i): float(full_scores[i]) for i in range(n_features)}
