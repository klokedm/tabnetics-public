"""Internal scoring callers; splitting stays in pipeline.resampling."""

import numpy as np

from tabnetics.pipeline.resampling import (
    ResamplingContractError,
    _homogeneous_sklearn_labels,
    _scoring_context,
    _scoring_indices,
    _scoring_labels,
    _scoring_state,
    validate_scoring_plan,
)


__tabnetics_execution_isolated_state__ = {
    "ITERATIVE_PURPOSES": {"provider": "clean_isolated_reference_v1", "dependencies": ()},
    "SCORING_METHOD_PURPOSES": {"provider": "clean_isolated_reference_v1", "dependencies": ()},
}

COPULA_SCORING_PURPOSE = "copula_lcd_cv"
COPULA_SCORING_SPLITS = 5
NSC_SCORING_PURPOSE = "nsc_proxy_cv"
RFECV_SCORING_PURPOSE = "rfecv_tuning_cv"
OAENET_SCORING_PURPOSE = "oaenet_tuning_cv"
JOINTAUC_SCORING_PURPOSE = "joint_auc_tuning_cv"
SCORING_METHOD_PURPOSES = {
    "copula_knockoff": COPULA_SCORING_PURPOSE,
    "nearest_shrunken_centroid": NSC_SCORING_PURPOSE,
    "rfecv": RFECV_SCORING_PURPOSE,
    "oaenet": OAENET_SCORING_PURPOSE,
    "joint_auc_l1": JOINTAUC_SCORING_PURPOSE,
}


def scoring_method_purpose(method_name):
    """Look up the method's declared resampling purpose in the audited table."""
    return SCORING_METHOD_PURPOSES[method_name]


def scoring_prefix(purpose):
    return {COPULA_SCORING_PURPOSE: "copula", NSC_SCORING_PURPOSE: "nsc",
            RFECV_SCORING_PURPOSE: "rfecv", OAENET_SCORING_PURPOSE: "oaenet",
            JOINTAUC_SCORING_PURPOSE: "joint_auc",
            "iterative_pruning_cv": "iterative", "iterative_pruning_bounded_cv": "iterative_bounded", "ova_calibration_cv": "ova", "bootstrap_lasso_cv": "bootstrap_lasso", "subsample_loss_holdout": "subsample"}[purpose]


def scoring_contract_error(error, purpose):
    """Mark only a known consumer's errors for enclosing candidate boundaries."""
    diagnostics = dict(getattr(error, "diagnostics", {}))
    diagnostics["scoring_consumer"] = purpose
    if purpose in {NSC_SCORING_PURPOSE, RFECV_SCORING_PURPOSE, OAENET_SCORING_PURPOSE, JOINTAUC_SCORING_PURPOSE, "iterative_pruning_cv", "iterative_pruning_bounded_cv", "ova_calibration_cv", "bootstrap_lasso_cv", "subsample_loss_holdout"}:
        diagnostics.setdefault("exception_type", type(error).__name__)
        diagnostics.setdefault("message", str(error))
    prefix = scoring_prefix(purpose)
    return ResamplingContractError(
        str(error), code=getattr(error, "code", f"{prefix}_scoring_contract"),
        diagnostics=diagnostics,
    )


def scoring_contract_violation(message, code, purpose):
    return scoring_contract_error(ResamplingContractError(message, code=code), purpose)


def strict_scoring_rows(values, purpose):
    try:
        return _scoring_indices(values)
    except ResamplingContractError as exc:
        raise scoring_contract_error(exc, purpose) from exc


def scoring_child_context(context, rows, purpose, *, parent_split_fingerprint=None):
    try:
        return _scoring_context(context).take(
            strict_scoring_rows(rows, purpose), parent_split_fingerprint=parent_split_fingerprint,
        )
    except ResamplingContractError as exc:
        raise scoring_contract_error(exc, purpose) from exc


def scoring_context(context, y, policy, purpose):
    """Validate raw labels before any caller can erase their scalar types."""
    prefix = scoring_prefix(purpose)
    try:
        context = _scoring_context(context)
        if context.policy.kind != policy:
            raise scoring_contract_violation(
                "Scoring context and declared resampling policy differ.",
                f"{prefix}_context_policy_mismatch", purpose,
            )
        labels = _scoring_labels(y, context.n_rows)
        converted = _scoring_labels(np.asarray(y), context.n_rows)
        if _scoring_state(labels) != _scoring_state(converted):
            raise scoring_contract_violation(
                "Array conversion would change the typed scoring labels.",
                f"{prefix}_label_coercion", purpose,
            )
        return context
    except ResamplingContractError as exc:
        raise scoring_contract_error(exc, purpose) from exc


def require_matching_scoring_context(context, expected, purpose):
    try:
        if _scoring_state(_scoring_context(context)) != _scoring_state(_scoring_context(expected)):
            prefix = scoring_prefix(purpose)
            raise scoring_contract_violation(
                "Scoring context differs from the raw input row scope.",
                f"{prefix}_raw_context_mismatch", purpose,
            )
    except ResamplingContractError as exc:
        raise scoring_contract_error(exc, purpose) from exc


def require_matching_scoring_labels(y, expected, purpose):
    try:
        if _scoring_state(_scoring_labels(y, len(expected))) != _scoring_state(
            _scoring_labels(expected, len(expected))
        ):
            prefix = scoring_prefix(purpose)
            raise scoring_contract_violation(
                "Scoring labels differ from the declared source rows.",
                f"{prefix}_source_labels_mismatch", purpose,
            )
    except ResamplingContractError as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_method_scoring_plan(plan, context, y, purpose, expected_n_splits):
    try:
        plan = validate_scoring_plan(plan, context=context, y=y, purpose=purpose)
        if plan.expected_n_splits != expected_n_splits:
            prefix = scoring_prefix(purpose)
            raise scoring_contract_violation(
                f"Scoring requires exactly {expected_n_splits} splits.",
                f"{prefix}_scoring_split_count", purpose,
            )
        if purpose == NSC_SCORING_PURPOSE and any(
            split.audit.class_support_ok is not True for split in plan.resolved_plan.splits
        ):
            raise scoring_contract_violation(
                "Every NSC scoring fold must preserve all classes in train and test.",
                "nsc_scoring_class_support", purpose,
            )
        return plan
    except ResamplingContractError as exc:
        raise scoring_contract_error(exc, purpose) from exc


# Existing copula callers keep their narrow API and request semantics.
def copula_contract_error(error):
    return scoring_contract_error(error, COPULA_SCORING_PURPOSE)


def copula_contract_violation(message, code):
    return scoring_contract_violation(message, code, COPULA_SCORING_PURPOSE)


def strict_copula_rows(values):
    return strict_scoring_rows(values, COPULA_SCORING_PURPOSE)


def copula_child_context(context, rows):
    return scoring_child_context(context, rows, COPULA_SCORING_PURPOSE)


def copula_context(context, y, policy):
    return scoring_context(context, y, policy, COPULA_SCORING_PURPOSE)


def require_matching_copula_context(context, expected):
    return require_matching_scoring_context(context, expected, COPULA_SCORING_PURPOSE)


def require_matching_copula_labels(y, expected):
    return require_matching_scoring_labels(y, expected, COPULA_SCORING_PURPOSE)


def validate_copula_plan(plan, context, y):
    return validate_method_scoring_plan(plan, context, y, COPULA_SCORING_PURPOSE, COPULA_SCORING_SPLITS)


def request_copula_plan(provider, context, y):
    if provider is None:
        raise copula_contract_violation(
            "Structured copula scoring requires a plan provider.",
            "copula_scoring_provider_missing",
        )
    try:
        plan = provider(
            y=y, purpose=COPULA_SCORING_PURPOSE,
            n_splits=COPULA_SCORING_SPLITS, n_repeats=1,
            stratified=False, shuffle=False,
        )
    except Exception as exc:
        raise copula_contract_error(exc) from exc
    return validate_copula_plan(plan, context, y)


def require_copula_request(request):
    for name, expected in (
        ("n_splits", COPULA_SCORING_SPLITS), ("n_repeats", 1),
        ("stratified", False), ("shuffle", False),
    ):
        value = request.get(name)
        if type(value) is not type(expected) or value != expected:
            raise copula_contract_violation(
                f"Invalid fixed copula scoring request: {name}.",
                "copula_scoring_request_invalid",
            )


def classification_scoring_labels(y, purpose):
    """Preserve target types and reject unsupported classification semantics."""
    from sklearn.utils.multiclass import check_classification_targets, type_of_target
    try:
        labels = _scoring_labels(y, len(y))
        values = _homogeneous_sklearn_labels(labels)
        if values is None or values.dtype.kind not in "biufU":
            raise ValueError("Scoring requires homogeneous Boolean, integer, float or Unicode labels.")
        if type_of_target(values) not in {"binary", "multiclass"}:
            raise ValueError("Scoring requires a binary or multiclass classification target.")
        check_classification_targets(values)
        return values
    except (ValueError, TypeError, OverflowError) as exc:
        raise scoring_contract_violation(str(exc), f"{scoring_prefix(purpose)}_target_unsupported", purpose) from exc


def nsc_classification_labels(y):
    return classification_scoring_labels(y, NSC_SCORING_PURPOSE)


def nsc_applicability(y, *, problem_type, min_classes, n_features, production=False):
    if problem_type != "classification":
        return "not_classification"
    labels = nsc_classification_labels(y)
    classes, counts = np.unique(labels, return_counts=True)
    if n_features == 0:
        return "no_features"
    if production and classes.size < 3:
        return "requires_multiclass"
    if classes.size < int(min_classes):
        return "below_min_classes"
    if counts.size == 0 or int(counts.min()) < 2:
        return "insufficient_class_frequency"
    return None


def nsc_scoring_metadata(status, reason=""):
    return {
        "schema_version": 1, "scope": "conditional_on_full_fit_grid_and_subspace",
        "source": "not_executed", "status": status, "reason": reason,
        "request": None, "plan": None,
        "requested_candidates": 0, "attempted_candidates": 0, "completed_candidates": 0,
        "requested_folds": 0, "attempted_folds": 0, "completed_folds": 0,
        "candidates": [],
    }


def nsc_not_applicable(reason):
    return {
        "method": "nearest_shrunken_centroid", "selected_indices": np.array([], dtype=int),
        "scores": {}, "skipped_by_contract": True,
        "nsc_scoring": nsc_scoring_metadata("not_applicable", reason),
    }, {}


def validate_nsc_inputs(X, y, context, provider, problem_type):
    context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), NSC_SCORING_PURPOSE)
    if provider is None or not callable(provider):
        raise scoring_contract_violation("Structured NSC requires a plan provider.", "nsc_scoring_provider_missing", NSC_SCORING_PURPOSE)
    if np.ndim(X) != 2 or np.shape(X)[0] != context.n_rows:
        raise scoring_contract_violation("NSC input shape differs from context.", "nsc_scoring_input_shape", NSC_SCORING_PURPOSE)
    if problem_type == "classification":
        nsc_classification_labels(y)
    return context


def nsc_split_count(y):
    _, counts = np.unique(nsc_classification_labels(y), return_counts=True)
    if not counts.size or counts.min() < 2:
        raise scoring_contract_violation("NSC scoring requires at least two rows per class.", "nsc_scoring_class_frequency", NSC_SCORING_PURPOSE)
    return int(min(3, counts.min()))


def require_nsc_request(request):
    expected_count = nsc_split_count(request["y"])
    for name, expected in (("n_splits", expected_count), ("n_repeats", 1), ("stratified", True), ("shuffle", True)):
        value = request.get(name)
        if type(value) is not type(expected) or value != expected:
            raise scoring_contract_violation(f"Invalid NSC scoring request: {name}.", "nsc_scoring_request_invalid", NSC_SCORING_PURPOSE)
    seed = request.get("seed")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise scoring_contract_violation("NSC scoring requires an explicit integer method seed.", "nsc_scoring_seed_invalid", NSC_SCORING_PURPOSE)


def request_nsc_plan(provider, context, y, seed):
    request = dict(y=y, purpose=NSC_SCORING_PURPOSE, n_splits=nsc_split_count(y),
                   n_repeats=1, stratified=True, shuffle=True, seed=seed)
    metadata = {key: value for key, value in request.items() if key != "y"}
    try:
        require_nsc_request(request)
        plan = provider(**request)
        plan = validate_method_scoring_plan(plan, context, y, NSC_SCORING_PURPOSE, request["n_splits"])
    except Exception as exc:
        error = scoring_contract_error(exc, NSC_SCORING_PURPOSE)
        error.diagnostics["scoring_request"] = metadata
        raise error from exc
    return plan, metadata


def rfecv_targets(y, problem_type):
    if problem_type == "classification":
        return classification_scoring_labels(y, RFECV_SCORING_PURPOSE)
    try:
        if problem_type != "regression":
            raise ValueError("RFECV problem type must be classification or regression.")
        values = _homogeneous_sklearn_labels(_scoring_labels(y, len(y)))
        if values is None or values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
            raise ValueError("RFECV regression requires homogeneous finite real numeric targets.")
        return values
    except (ValueError, TypeError, OverflowError) as exc:
        raise scoring_contract_violation(str(exc), "rfecv_target_unsupported", RFECV_SCORING_PURPOSE) from exc


def validate_rfecv_inputs(X, y, context, provider, problem_type):
    context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), RFECV_SCORING_PURPOSE)
    if not callable(provider):
        raise scoring_contract_violation("Structured RFECV requires a plan provider.", "rfecv_scoring_provider_missing", RFECV_SCORING_PURPOSE)
    if np.ndim(X) != 2 or np.shape(X)[0] != context.n_rows:
        raise scoring_contract_violation("RFECV input shape differs from context.", "rfecv_scoring_input_shape", RFECV_SCORING_PURPOSE)
    rfecv_targets(y, problem_type)
    return context


def validate_rfecv_config(iterations, seed):
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise scoring_contract_violation("RFECV iterations must be a nonnegative integer.", "rfecv_iterations_invalid", RFECV_SCORING_PURPOSE)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise scoring_contract_violation("RFECV requires valid integer method and iteration seeds.", "rfecv_seed_invalid", RFECV_SCORING_PURPOSE)
    iterations, seed = int(iterations), int(seed)
    if seed < 0 or seed >= 2**32 or seed + max(0, iterations - 1) >= 2**32:
        raise scoring_contract_violation("RFECV requires valid integer method and iteration seeds.", "rfecv_seed_invalid", RFECV_SCORING_PURPOSE)


def rfecv_counts(y, problem_type, inner_cv_splits, inner_cv_repeats):
    from .cv import _provider_n_splits
    try:
        labels = rfecv_targets(y, problem_type)
        return (_provider_n_splits(len(labels), labels, problem_type, inner_cv_splits),
                max(1, int(inner_cv_repeats)))
    except Exception as exc:
        raise scoring_contract_error(exc, RFECV_SCORING_PURPOSE) from exc


def require_rfecv_request(request, problem_type, inner_cv_splits, inner_cv_repeats):
    count, repeats = rfecv_counts(request["y"], problem_type, inner_cv_splits, inner_cv_repeats)
    for name, expected in (("purpose", RFECV_SCORING_PURPOSE), ("n_splits", count),
                           ("n_repeats", repeats), ("stratified", problem_type == "classification"),
                           ("shuffle", True)):
        value = request.get(name)
        if type(value) is not type(expected) or value != expected:
            raise scoring_contract_violation(f"Invalid RFECV scoring request: {name}.", "rfecv_scoring_request_invalid", RFECV_SCORING_PURPOSE)
    validate_rfecv_config(1, request.get("seed"))
    return count * repeats


def validate_rfecv_plan(plan, context, y, expected, problem_type):
    plan = validate_method_scoring_plan(plan, context, y, RFECV_SCORING_PURPOSE, expected)
    for split in plan.resolved_plan.splits:
        if problem_type == "classification":
            valid = split.audit.class_support_ok is True
        else:
            valid = len(split.assignment.train_indices) >= 2 and len(split.assignment.test_indices) >= 2
        if not valid:
            raise scoring_contract_violation("RFECV fold lacks required class support or regression rows.", "rfecv_fold_support", RFECV_SCORING_PURPOSE)
    return plan


def request_rfecv_plan(provider, context, y, seed, problem_type, inner_cv_splits, inner_cv_repeats):
    count, repeats = rfecv_counts(y, problem_type, inner_cv_splits, inner_cv_repeats)
    request = dict(y=y, purpose=RFECV_SCORING_PURPOSE, n_splits=count, n_repeats=repeats,
                   stratified=problem_type == "classification", shuffle=True, seed=seed)
    metadata = {key: value for key, value in request.items() if key != "y"}
    try:
        expected = require_rfecv_request(request, problem_type, inner_cv_splits, inner_cv_repeats)
        plan = validate_rfecv_plan(provider(**request), context, y, expected, problem_type)
    except Exception as exc:
        error = scoring_contract_error(exc, RFECV_SCORING_PURPOSE)
        error.diagnostics["scoring_request"] = metadata
        raise error from exc
    return plan, metadata


OAENET_OPTION_NAMES = ("oaenet_min_samples", "oaenet_prescreen_max_features",
                       "oaenet_l1_ratio", "oaenet_c_grid_size")


def capture_oaenet_options(values):
    """Non-raising immutable snapshot; legacy constructor normalization is separate."""
    import math
    records = []
    for name, value in zip(OAENET_OPTION_NAMES, values):
        tag = f"{type(value).__module__}.{type(value).__qualname__}"
        payload, valid = None, False
        if not isinstance(value, (bool, np.bool_)):
            if isinstance(value, (int, np.integer)):
                tag = "integer:" + tag
                try:
                    payload, valid = int(value), True
                except Exception:
                    pass  # Provenance capture must not change legacy constructor failures.
            elif isinstance(value, (float, np.floating)):
                try:
                    payload = float(value)
                    valid = math.isfinite(payload)
                except Exception:
                    pass
                tag = "floating:" + tag
        records.append((name, tag, payload, valid))
    return tuple(records)


def validate_oaenet_provenance(provenance):
    import math
    integer_tags = {f"integer:{kind.__module__}.{kind.__qualname__}" for kind in
                    (int, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16,
                     np.uint32, np.uint64, np.longlong, np.ulonglong)}
    floating_tags = {f"floating:{kind.__module__}.{kind.__qualname__}" for kind in
                     (float, np.float16, np.float32, np.float64, np.longdouble)}
    valid = type(provenance) is tuple and len(provenance) == len(OAENET_OPTION_NAMES)
    if valid:
        for expected_name, record in zip(OAENET_OPTION_NAMES, provenance):
            if (type(record) is not tuple or len(record) != 4 or record[0] != expected_name
                    or type(record[1]) is not str or record[3] is not True):
                valid = False
                break
            _, tag, payload, _ = record
            if not ((tag in integer_tags and type(payload) is int)
                    or (tag in floating_tags and type(payload) is float and math.isfinite(payload))):
                valid = False
                break
    if not valid:
        raise scoring_contract_violation(
            "Invalid OAENet constructor option provenance; construct a new selector with finite real options.",
            "oaenet_constructor_options_invalid", OAENET_SCORING_PURPOSE)
    return provenance


def validate_oaenet_options(min_samples, prescreen_max_features, l1_ratio, c_grid_size):
    values = (min_samples, prescreen_max_features, l1_ratio, c_grid_size)
    try:
        validate_oaenet_provenance(capture_oaenet_options(values))
        return dict(min_samples=int(max(2, min_samples)),
                    prescreen_max_features=int(max(16, prescreen_max_features)),
                    l1_ratio=float(np.clip(l1_ratio, .05, .95)),
                    c_grid_size=int(max(3, c_grid_size)))
    except Exception as exc:
        raise scoring_contract_violation("OAENet current options must be finite real scalars.",
            "oaenet_options_invalid", OAENET_SCORING_PURPOSE) from exc


def validate_oaenet_selector_options(selector):
    provenance = validate_oaenet_provenance(getattr(selector, "_oaenet_option_provenance", None))
    try:
        validate_oaenet_options(*(getattr(selector, name) for name in OAENET_OPTION_NAMES))
    except Exception as exc:
        raise scoring_contract_error(exc, OAENET_SCORING_PURPOSE) from exc
    return provenance


def validate_oaenet_seed(seed):
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or not 0 <= int(seed) < 2**32):
        raise scoring_contract_violation("OAENet requires an explicit integer method seed.",
            "oaenet_seed_invalid", OAENET_SCORING_PURPOSE)


def validate_oaenet_inputs(X, y, context, provider, problem_type):
    context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), OAENET_SCORING_PURPOSE)
    if not callable(provider):
        raise scoring_contract_violation("Structured OAENet requires a plan provider.", "oaenet_provider_missing", OAENET_SCORING_PURPOSE)
    if np.ndim(X) != 2 or np.shape(X)[0] != context.n_rows:
        raise scoring_contract_violation("OAENet input shape differs from context.", "oaenet_input_shape", OAENET_SCORING_PURPOSE)
    if problem_type == "classification":
        classification_scoring_labels(y, OAENET_SCORING_PURPOSE)
    elif problem_type != "regression":
        raise scoring_contract_violation("Unknown OAENet problem type.", "oaenet_problem_type", OAENET_SCORING_PURPOSE)
    return context


def oaenet_split_count(y):
    labels = classification_scoring_labels(y, OAENET_SCORING_PURPOSE)
    _, counts = np.unique(labels, return_counts=True)
    return int(max(2, min(5, int(np.min(counts)))))


def require_oaenet_request(request):
    count = oaenet_split_count(request["y"])
    for name, expected in (("purpose", OAENET_SCORING_PURPOSE), ("n_splits", count),
                           ("n_repeats", 1), ("stratified", True), ("shuffle", True)):
        if type(request.get(name)) is not type(expected) or request.get(name) != expected:
            raise scoring_contract_violation(f"Invalid OAENet request: {name}.", "oaenet_request_invalid", OAENET_SCORING_PURPOSE)
    validate_oaenet_seed(request.get("seed"))
    return count


def validate_oaenet_plan(plan, context, y):
    plan = validate_method_scoring_plan(plan, context, y, OAENET_SCORING_PURPOSE, oaenet_split_count(y))
    if any(split.audit.class_support_ok is not True for split in plan.resolved_plan.splits):
        raise scoring_contract_violation("OAENet requires all classes in every train/test partition.",
            "oaenet_class_support", OAENET_SCORING_PURPOSE)
    return plan


def request_oaenet_plan(provider, context, y, seed):
    request = dict(y=y, purpose=OAENET_SCORING_PURPOSE, n_splits=oaenet_split_count(y),
                   n_repeats=1, stratified=True, shuffle=True, seed=seed)
    metadata = {key: value for key, value in request.items() if key != "y"}
    try:
        require_oaenet_request(request)
        plan = validate_oaenet_plan(provider(**request), context, y)
    except Exception as exc:
        error = scoring_contract_error(exc, OAENET_SCORING_PURPOSE)
        error.diagnostics["scoring_request"] = metadata
        raise error from exc
    return plan, metadata


def validate_joint_auc_inputs(X, y, context, provider, problem_type):
    purpose = JOINTAUC_SCORING_PURPOSE
    context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), purpose)
    if not callable(provider):
        raise scoring_contract_violation("Structured Joint-AUC requires a plan provider.", "joint_auc_provider_missing", purpose)
    if np.ndim(X) != 2 or np.shape(X)[0] != context.n_rows:
        raise scoring_contract_violation("Joint-AUC input shape differs from context.", "joint_auc_input_shape", purpose)
    if problem_type == "classification":
        classification_scoring_labels(y, purpose)
    elif problem_type != "regression":
        raise scoring_contract_violation("Unknown Joint-AUC problem type.", "joint_auc_problem_type", purpose)
    return context


def validate_joint_auc_seed(seed):
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or not 0 <= int(seed) < 2**32):
        raise scoring_contract_violation("Joint-AUC requires an explicit integer method seed.",
            "joint_auc_seed_invalid", JOINTAUC_SCORING_PURPOSE)


def joint_auc_split_count(y):
    labels = classification_scoring_labels(y, JOINTAUC_SCORING_PURPOSE)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) != 2 or min(counts) < 2:
        raise scoring_contract_violation("Joint-AUC scoring requires two classes with at least two rows each.",
            "joint_auc_request_inapplicable", JOINTAUC_SCORING_PURPOSE)
    return int(max(2, min(5, int(min(counts)))))


def require_joint_auc_request(request):
    count = joint_auc_split_count(request["y"])
    for name, expected in (("purpose", JOINTAUC_SCORING_PURPOSE), ("n_splits", count),
                           ("n_repeats", 1), ("stratified", True), ("shuffle", True)):
        if type(request.get(name)) is not type(expected) or request.get(name) != expected:
            raise scoring_contract_violation(f"Invalid Joint-AUC request: {name}.", "joint_auc_request_invalid", JOINTAUC_SCORING_PURPOSE)
    validate_joint_auc_seed(request.get("seed"))
    return count


def validate_joint_auc_plan(plan, context, y):
    plan = validate_method_scoring_plan(plan, context, y, JOINTAUC_SCORING_PURPOSE, joint_auc_split_count(y))
    if any(split.audit.class_support_ok is not True for split in plan.resolved_plan.splits):
        raise scoring_contract_violation("Joint-AUC requires both classes in every train/test partition.",
            "joint_auc_class_support", JOINTAUC_SCORING_PURPOSE)
    return plan


def request_joint_auc_plan(provider, context, y, seed):
    request = dict(y=y, purpose=JOINTAUC_SCORING_PURPOSE, n_splits=joint_auc_split_count(y),
                   n_repeats=1, stratified=True, shuffle=True, seed=seed)
    metadata = {key: value for key, value in request.items() if key != "y"}
    try:
        require_joint_auc_request(request)
        plan = validate_joint_auc_plan(provider(**request), context, y)
    except Exception as exc:
        error = scoring_contract_error(exc, JOINTAUC_SCORING_PURPOSE)
        error.diagnostics["scoring_request"] = metadata
        raise error from exc
    return plan, metadata


ITERATIVE_METHOD_PURPOSES = {
    "iterative_redundancy_pruning": "iterative_pruning_cv",
    "iterative_redundancy_pruning_bounded": "iterative_pruning_bounded_cv",
}
SCORING_METHOD_PURPOSES.update(ITERATIVE_METHOD_PURPOSES)
ITERATIVE_PURPOSES = frozenset(ITERATIVE_METHOD_PURPOSES.values())


def iterative_targets(y, problem_type, purpose):
    if problem_type == "classification":
        return classification_scoring_labels(y, purpose)
    try:
        values = _homogeneous_sklearn_labels(_scoring_labels(y, len(y)))
        if problem_type != "regression" or values is None or values.dtype.kind not in "iuf" or not np.all(np.isfinite(values)):
            raise ValueError("Iterative regression requires homogeneous finite real targets.")
        return values
    except (ValueError, TypeError, OverflowError) as exc:
        raise scoring_contract_error(exc, purpose) from exc


def iterative_integer(value, name, minimum, purpose, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum or (maximum is not None and value > maximum)):
        raise scoring_contract_violation(f"Invalid iterative integer option {name}.", "iterative_option_invalid", purpose)
    return int(value)


def iterative_matrix(X, purpose):
    try:
        raw = np.asarray(X)
        if np.ma.isMaskedArray(X) or raw.ndim != 2 or raw.dtype.kind not in "iuf" or not np.all(np.isfinite(raw)):
            raise ValueError("Iterative scoring requires a finite unmasked real matrix.")
        with np.errstate(over="raise", invalid="raise"):
            values = np.asarray(raw, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Iterative matrix conversion overflowed.")
        return values
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_iterative_inputs(X, y, context, provider, problem_type, purpose):
    context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), purpose)
    if not callable(provider):
        raise scoring_contract_violation("Structured iterative scoring requires a plan provider.", "iterative_provider_missing", purpose)
    values = iterative_matrix(X, purpose)
    if len(values) != context.n_rows:
        raise scoring_contract_violation("Iterative rows differ from context.", "iterative_input_shape", purpose)
    iterative_targets(y, problem_type, purpose)
    return context


def _validate_iterative_options(options, problem_type, purpose):
    """Validate effective (already constructor-normalized) configuration only."""
    bounded = purpose == "iterative_pruning_bounded_cv"
    out = dict(options)
    integers = {"inner_cv_splits": 2, "inner_cv_repeats": 1, "model_cv_lr_max_iter": 1,
                "mrmr_max_features": 1, "iterative_pruning_max_rounds": 1,
                "performance_min_classes_for_adaptive": 1}
    ranges = {"iterative_pruning_pool_factor": (1.2, 8.), "iterative_pruning_redundancy_weight": (0., 1.),
              "iterative_pruning_min_improvement": (-.1, .1), "iterative_pruning_max_cumulative_loss": (0., .5),
              "performance_balanced_weight": (0., None), "performance_macro_f1_weight": (0., None),
              "performance_imbalance_ratio_trigger": (1., None)}
    bools = ["eval_models_enabled", "effective_conformal_efficiency", "performance_use_adaptive_imbalance",
             "iterative_pruning_bounded_use_cpss_overlay", "iterative_pruning_class_pareto_prefilter_enabled",
             "iterative_pruning_class_pareto_stability_gate_enabled", "iterative_pruning_bounded_enable_class_gating"]
    if bounded:
        integers.update(iterative_pruning_bounded_prefilter_cap=48, iterative_pruning_bounded_min_candidates=1,
                        iterative_pruning_bounded_max_evaluations=1)
        ranges.update(iterative_pruning_bounded_candidate_fraction=(.05, 1.),
                      iterative_pruning_bounded_max_runtime_seconds=(1., 1200.),
                      iterative_pruning_bounded_multiclass_scale=(.1, 1.),
                      iterative_pruning_bounded_imbalance_trigger=(1., None),
                      iterative_pruning_bounded_imbalance_scale=(.1, 1.))
    for name in bools:
        if not isinstance(options.get(name), (bool, np.bool_)):
            raise scoring_contract_violation(f"Invalid iterative Boolean option {name}.", "iterative_option_invalid", purpose)
    pareto = problem_type == "classification" and options["iterative_pruning_class_pareto_prefilter_enabled"]
    if pareto:
        integers.update(iterative_pruning_class_pareto_min_classes=2, iterative_pruning_class_pareto_top_per_class=4)
        ranges.update(iterative_pruning_class_pareto_global_fraction=(0., 1.), iterative_pruning_class_pareto_minority_boost=(0., 2.))
    for name in bools:
        if not isinstance(options.get(name), (bool, np.bool_)):
            raise scoring_contract_violation(f"Invalid iterative Boolean option {name}.", "iterative_option_invalid", purpose)
        out[name] = bool(options[name])
    for name, minimum in integers.items():
        out[name] = iterative_integer(options.get(name), name, minimum, purpose)
    for name, (lower, upper) in ranges.items():
        value = options.get(name)
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value) or not np.isfinite(float(value)) or value < lower or (upper is not None and value > upper)):
            raise scoring_contract_violation(f"Invalid iterative real option {name}.", "iterative_option_invalid", purpose)
        out[name] = float(value)
    if out["performance_balanced_weight"] + out["performance_macro_f1_weight"] <= 0:
        raise scoring_contract_violation("Iterative performance weights require positive sum.", "iterative_option_invalid", purpose)
    unsupported = []
    if out["eval_models_enabled"]: unsupported.append("multimodel")
    if out["effective_conformal_efficiency"]: unsupported.append("effective_conformal_efficiency")
    if bounded and out["iterative_pruning_bounded_use_cpss_overlay"]: unsupported.append("cpss")
    if pareto and out["iterative_pruning_class_pareto_stability_gate_enabled"]: unsupported.append("pareto_stability")
    if unsupported:
        raise scoring_contract_violation("Unsupported active iterative options: " + ",".join(unsupported), "iterative_options_unsupported", purpose)
    return out


def iterative_selector_options(selector, *, preparing=False):
    names = ("inner_cv_splits", "inner_cv_repeats", "model_cv_lr_max_iter", "mrmr_max_features", "eval_models_enabled",
             "performance_balanced_weight", "performance_macro_f1_weight", "performance_use_adaptive_imbalance",
             "performance_imbalance_ratio_trigger", "performance_min_classes_for_adaptive")
    out = {name: getattr(selector, name, 2000) if name == "model_cv_lr_max_iter" else getattr(selector, name) for name in names}
    out.update({name: value for name, value in vars(selector).items() if name.startswith("iterative_pruning_")})
    # Structured policy disables configured conformal defaults before execution.
    out["effective_conformal_efficiency"] = False if preparing else getattr(selector, "_fit_use_conformal_efficiency", False)
    return out


def iterative_counts(y, problem_type, splits, repeats, purpose):
    from .cv import _provider_n_splits
    iterative_integer(splits, "inner_cv_splits", 2, purpose)
    iterative_integer(repeats, "inner_cv_repeats", 1, purpose)
    labels = iterative_targets(y, problem_type, purpose)
    return _provider_n_splits(len(labels), labels, problem_type, splits), int(repeats)


def require_iterative_request(request, problem_type, splits, repeats):
    purpose = request.get("purpose")
    if purpose not in ITERATIVE_PURPOSES:
        raise scoring_contract_violation("Unknown iterative purpose.", "iterative_purpose_invalid", "iterative_pruning_cv")
    count, repeats = iterative_counts(request["y"], problem_type, splits, repeats, purpose)
    for name, expected in (("n_splits", count), ("n_repeats", repeats), ("stratified", problem_type == "classification"), ("shuffle", True)):
        if type(request.get(name)) is not type(expected) or request[name] != expected:
            raise scoring_contract_violation(f"Invalid iterative request: {name}.", "iterative_request_invalid", purpose)
    iterative_integer(request.get("seed"), "seed", 0, purpose, 2**32-1)
    return count*repeats


def validate_iterative_plan(plan, context, y, purpose, expected, problem_type):
    if problem_type == "classification" and len(np.unique(iterative_targets(y, problem_type, purpose))) < 2:
        raise scoring_contract_violation("Iterative classification scoring requires at least two classes.", "iterative_class_support", purpose)
    plan = validate_method_scoring_plan(plan, context, y, purpose, expected)
    for split in plan.resolved_plan.splits:
        valid = (split.audit.class_support_ok is True if problem_type == "classification"
                 else len(split.assignment.test_indices) >= 2 and len(split.assignment.train_indices) >= 2)
        if not valid:
            raise scoring_contract_violation("Iterative fold lacks class support or regression rows.", "iterative_fold_support", purpose)
    return plan


def validate_iterative_options(options, problem_type, purpose):
    try:
        return _validate_iterative_options(options, problem_type, purpose)
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


OVA_SCORING_PURPOSE = "ova_calibration_cv"
SCORING_METHOD_PURPOSES["ova_ensemble"] = OVA_SCORING_PURPOSE
OVA_OPTION_NAMES = ("ova_min_classes", "ova_min_pos_samples", "ova_negative_ratio", "ova_linear_backend",
                    "linear_svm_max_iter", "ova_enable_calibration", "ova_calibration_cv",
                    "ova_class_weight_mode", "ova_aggregation_mode", "ova_aggregation_p")


def ova_selector_options(selector):
    return {name: getattr(selector, name) for name in OVA_OPTION_NAMES}


def validate_ova_options(options, seed):
    purpose = OVA_SCORING_PURPOSE
    try:
        out = dict(options)
        iterative_integer(seed, "seed", 0, purpose, 2**32-1)
        for name, minimum in (("ova_min_classes", 3), ("ova_min_pos_samples", 2),
                              ("linear_svm_max_iter", 1), ("ova_calibration_cv", 2)):
            out[name] = iterative_integer(options[name], name, minimum, purpose)
        for name in ("ova_negative_ratio", "ova_aggregation_p"):
            value = options[name]
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or not np.isfinite(float(value)) or value <= 0
                    or (name == "ova_negative_ratio" and not 1 <= value <= 10)):
                raise ValueError(f"Invalid effective OVA option {name}")
            out[name] = float(value)
        enums = dict(ova_linear_backend={"linear_svm_l1", "elastic_net_lr"},
            ova_aggregation_mode={"mean", "p_norm"},
            ova_class_weight_mode={"uniform", "sqrt_pos", "pos", "log_pos", "inv_pos", "inv_sqrt_pos", "inv_log_pos"})
        for name, allowed in enums.items():
            if type(options[name]) is not str or options[name] not in allowed:
                raise ValueError(f"Invalid effective OVA option {name}")
        if not isinstance(options["ova_enable_calibration"], (bool, np.bool_)):
            raise ValueError("OVA calibration flag must be Boolean")
        out["ova_enable_calibration"] = bool(options["ova_enable_calibration"])
        return out
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_ova_inputs(X, y, context, provider, problem_type):
    purpose = OVA_SCORING_PURPOSE
    try:
        context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), purpose)
        if not callable(provider) or getattr(provider, "supports_source_row_indices", False) is not True:
            raise ValueError("Protected OVA requires a row-scope-aware plan provider")
        values = iterative_matrix(X, purpose)
        if len(values) != context.n_rows:
            raise ValueError("OVA rows differ from context")
        if problem_type == "classification": classification_scoring_labels(y, purpose)
        elif problem_type != "regression": raise ValueError("Invalid OVA problem type")
        return context
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def require_ova_request(request, configured_cv):
    """Validate BOTH label views without relaxing original-source label binding."""
    purpose = OVA_SCORING_PURPOSE
    try:
        iterative_integer(configured_cv, "ova_calibration_cv", 2, purpose)
        original = _scoring_labels(request["y"], len(request["y"]))
        classification_scoring_labels(original, purpose)
        positive = _scoring_labels((request["positive_class"],), 1)[0]
        key = _scoring_state((positive,))
        matches = [_scoring_state((value,)) == key for value in original]
        if not any(matches): raise ValueError("OVA positive class is not an exactly typed source class")
        raw = request["binary_y"]
        if np.ma.isMaskedArray(raw): raise ValueError("Masked OVA binary targets")
        binary = strict_scoring_rows(raw, purpose)
        if len(binary) != len(original) or any(value not in (0, 1) for value in binary) or binary != tuple(map(int, matches)):
            raise ValueError("OVA binary target differs from typed positive-class derivation")
        npos, nneg = sum(binary), len(binary)-sum(binary)
        if min(npos, nneg) < 2: raise ValueError("OVA calibration requires two rows per binary class")
        expected = min(int(configured_cv), npos, nneg)
        for name, value in (("purpose", purpose), ("n_splits", expected), ("n_repeats", 1), ("stratified", True), ("shuffle", True)):
            if type(request.get(name)) is not type(value) or request[name] != value:
                raise ValueError(f"Invalid OVA request {name}")
        iterative_integer(request.get("seed"), "seed", 0, purpose, 2**32-1)
        rows = strict_scoring_rows(request["source_row_indices"], purpose)
        if len(rows) != len(original) or len(set(rows)) != len(rows) or any(row < 0 for row in rows):
            raise ValueError("Invalid OVA source-row subset")
        return expected, binary
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_ova_plan(plan, context, binary_y, expected):
    plan = validate_method_scoring_plan(plan, context, binary_y, OVA_SCORING_PURPOSE, expected)
    if any(split.audit.class_support_ok is not True for split in plan.resolved_plan.splits):
        raise scoring_contract_violation("OVA calibration requires both binary classes in each train/test fold.",
            "ova_fold_support", OVA_SCORING_PURPOSE)
    return plan


BOOTSTRAP_LASSO_SCORING_PURPOSE = "bootstrap_lasso_cv"
SCORING_METHOD_PURPOSES["stability_lasso"] = BOOTSTRAP_LASSO_SCORING_PURPOSE
BOOTSTRAP_LASSO_OPTION_NAMES = ("n_bootstrap_iterations", "inner_cv_splits", "inner_cv_repeats")


def bootstrap_lasso_selector_options(selector):
    return {name: getattr(selector, name) for name in BOOTSTRAP_LASSO_OPTION_NAMES}


def validate_bootstrap_lasso_options(options, seed):
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    out = {name: iterative_integer(options.get(name), name, minimum, purpose)
           for name, minimum in zip(BOOTSTRAP_LASSO_OPTION_NAMES, (1, 2, 1))}
    seed = iterative_integer(seed, "seed", 0, purpose, 2**32-1)
    if seed + out["n_bootstrap_iterations"] - 1 > 2**32-1:
        raise scoring_contract_violation("Bootstrap Lasso draw seeds overflow uint32.", "bootstrap_lasso_seed_overflow", purpose)
    return out


def bootstrap_lasso_targets(y, problem_type):
    """Keep original numeric responses; never assign codes to nominal classes."""
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    try:
        if np.ma.isMaskedArray(y) or (isinstance(y, np.ndarray) and y.dtype.kind == "O"):
            raise ValueError("Bootstrap Lasso does not accept masked/object targets")
        labels = _scoring_labels(y, len(y))
        values = _homogeneous_sklearn_labels(labels)
        if values is None or values.dtype.kind not in "biuf" or not np.all(np.isfinite(values)):
            raise ValueError("Bootstrap Lasso requires homogeneous finite numeric/Boolean targets")
        if problem_type == "classification":
            if len(values): classification_scoring_labels(labels, purpose)
        elif problem_type != "regression":
            raise ValueError("Invalid Bootstrap Lasso problem type")
        with np.errstate(over="raise", invalid="raise"):
            converted = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(converted)):
            raise ValueError("Bootstrap Lasso target conversion overflowed")
        return converted
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def _bootstrap_lasso_scope(X, y, context, provider):
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    try:
        context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), purpose)
        if not callable(provider) or getattr(provider, "supports_source_row_indices", False) is not True:
            raise ValueError("Bootstrap Lasso requires a row-scope-aware plan provider")
        if len(iterative_matrix(X, purpose)) != context.n_rows:
            raise ValueError("Bootstrap Lasso matrix rows differ from context")
        # Check leaves before NumPy can turn a mixed Boolean/numeric matrix into numbers.
        if any(isinstance(v, (bool, np.bool_)) for v in np.asarray(X, dtype=object).flat):
            raise ValueError("Bootstrap Lasso matrix contains Boolean leaves")
        return context
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_bootstrap_lasso_inputs(X, y, context, provider, problem_type):
    context = _bootstrap_lasso_scope(X, y, context, provider)
    bootstrap_lasso_targets(y, problem_type)
    return context


def exclude_nominal_portfolio_lasso(selector, X, y, context, provider):
    """Validate the requested Lasso and report whether the grouped portfolio can omit it."""
    context = _bootstrap_lasso_scope(X, y, context, provider)
    # Inspect original leaves. NumPy could otherwise stringify a mixed list.
    if (getattr(selector, "grouped_lasso_policy", "strict") == "skip_nominal"
            and context.policy.kind in {"group", "stratified_group"}
            and selector.problem_type == "classification" and selector.selection_strategy == "mnpo_portfolio"
            and selector.enabled_methods != {"stability_lasso"} and not np.ma.isMaskedArray(y)
            and all(isinstance(label, str) for label in y) and len(set(y)) >= 2):
        return True
    bootstrap_lasso_targets(y, selector.problem_type)
    return False


def bootstrap_lasso_counts(y, problem_type, splits, repeats):
    from .cv import _provider_n_splits
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    iterative_integer(splits, "inner_cv_splits", 2, purpose)
    iterative_integer(repeats, "inner_cv_repeats", 1, purpose)
    bootstrap_lasso_targets(y, problem_type)
    if len(y) < 2:
        raise scoring_contract_violation("Bootstrap Lasso needs at least two distinct sources.", "bootstrap_lasso_source_support", purpose)
    if problem_type == "classification":
        classes, counts = np.unique(np.asarray(y), return_counts=True)
        if len(classes) < 2 or min(counts) < 2:
            raise scoring_contract_violation("Bootstrap Lasso needs two distinct sources for every draw class.", "bootstrap_lasso_class_support", purpose)
    return _provider_n_splits(len(y), y, problem_type, splits), int(repeats)


def require_bootstrap_lasso_request(request, problem_type, options):
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    try:
        options = validate_bootstrap_lasso_options(options, request.get("method_seed"))
        iteration = iterative_integer(request.get("bootstrap_iteration"), "bootstrap_iteration", 0, purpose,
                                      options["n_bootstrap_iterations"]-1)
        seed = iterative_integer(request.get("seed"), "seed", 0, purpose, 2**32-1)
        if seed != request["method_seed"] + iteration:
            raise ValueError("Bootstrap Lasso draw seed differs from method seed plus iteration")
        labels = _scoring_labels(request["y"], len(request["y"]))
        count, repeats = bootstrap_lasso_counts(labels, problem_type, options["inner_cv_splits"], options["inner_cv_repeats"])
        for name, expected in (("purpose", purpose), ("n_splits", count), ("n_repeats", repeats),
                               ("stratified", problem_type == "classification"), ("shuffle", True)):
            if type(request.get(name)) is not type(expected) or request[name] != expected:
                raise ValueError(f"Invalid Bootstrap Lasso request {name}")
        rows = strict_scoring_rows(request["source_row_indices"], purpose)
        if len(rows) != len(labels) or len(set(rows)) != len(rows) or any(row < 0 for row in rows):
            raise ValueError("Bootstrap Lasso requires unique explicit source rows")
        return count * repeats
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_bootstrap_lasso_plan(plan, context, y, expected, problem_type):
    purpose = BOOTSTRAP_LASSO_SCORING_PURPOSE
    plan = validate_method_scoring_plan(plan, context, y, purpose, expected)
    if problem_type == "classification" and any(split.audit.class_support_ok is not True for split in plan.resolved_plan.splits):
        raise scoring_contract_violation("Bootstrap Lasso folds must retain every draw class on both sides.", "bootstrap_lasso_fold_support", purpose)
    return plan


SUBSAMPLE_SCORING_PURPOSE = "subsample_loss_holdout"
SUBSAMPLE_METHODS = ("stability_subsample", "subspace_stability", "tigress_stability", "decorrelated_stability", "cluster_stability")
SCORING_METHOD_PURPOSES.update({name: SUBSAMPLE_SCORING_PURPOSE for name in SUBSAMPLE_METHODS})
SUBSAMPLE_OPTION_MAP = {
    "subsample_fraction": "stability_subsample_fraction",
    "selection_threshold": "stability_selection_threshold",
    "selection_threshold_method": "stability_threshold_method",
    "selection_target_pfer": "stability_target_pfer",
    "eats_exclusion_quantile": "ipss_eats_exclusion_quantile",
    "eats_min_threshold": "ipss_eats_min_threshold",
    "n_bootstrap_iterations": "n_bootstrap_iterations",
    "linear_svm_max_iter": "linear_svm_max_iter",
    "mrmr_max_features": "mrmr_max_features",
    "use_loss_guided_validation": "stability_use_loss_guided_validation",
    "validation_fraction": "stability_validation_fraction",
    "validation_quantile": "stability_validation_quantile",
    "validation_min_samples": "stability_validation_min_samples",
    "parallel_n_jobs": "parallel_n_jobs",
}
SUBSAMPLE_METRIC_NAMES = ("eval_models_enabled", "performance_balanced_weight", "performance_macro_f1_weight",
    "performance_use_adaptive_imbalance", "performance_imbalance_ratio_trigger", "performance_min_classes_for_adaptive", "model_cv_lr_max_iter")


def subsample_selector_options(selector):
    out = {name: getattr(selector, attribute) for name, attribute in SUBSAMPLE_OPTION_MAP.items()}
    out.update({name: getattr(selector, name, 2000) if name == "model_cv_lr_max_iter" else getattr(selector, name)
                for name in SUBSAMPLE_METRIC_NAMES})
    # Native training-only and subspace settings are snapshot provenance, not new scientific gates.
    for name in ("ipss_min_c", "ipss_max_c", "ipss_path_grid_size", "decorrelated_stability_eps",
                 "decorrelated_stability_min_max_abs_corr", "cluster_stability_corr_threshold",
                 "cluster_stability_max_per_cluster", "cluster_stability_min_cluster_freq"):
        out[name] = getattr(selector, name)
    return out


def validate_subsample_options(options, seed, problem_type):
    purpose = SUBSAMPLE_SCORING_PURPOSE
    try:
        out = dict(options)
        iterative_integer(seed, "seed", 0, purpose, 2**32-1)
        if problem_type not in {"classification", "regression"}: raise ValueError("Invalid subsample problem type")
        for name, minimum in (("n_bootstrap_iterations", 1), ("linear_svm_max_iter", 1),
                              ("mrmr_max_features", 1), ("validation_min_samples", 3)):
            out[name] = iterative_integer(options[name], name, minimum, purpose)
        jobs = options["parallel_n_jobs"]
        if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs == 0 or jobs < -1:
            raise ValueError("Invalid protected subsample parallel_n_jobs")
        out["parallel_n_jobs"] = int(jobs)
        for name, low, high in (("subsample_fraction", .35, .8), ("selection_threshold", .05, .99),
            ("selection_target_pfer", 1e-6, None), ("eats_exclusion_quantile", .5, .995),
            ("eats_min_threshold", .05, .95), ("validation_fraction", .1, .5), ("validation_quantile", .05, .95)):
            value = options[name]
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or not np.isfinite(float(value)) or value < low or (high is not None and value > high)):
                raise ValueError(f"Invalid protected subsample option {name}")
            out[name] = float(value)
        if type(options["selection_threshold_method"]) is not str or options["selection_threshold_method"] not in {"fixed", "eats", "cpss"}:
            raise ValueError("Invalid protected subsample threshold method")
        if not isinstance(options["use_loss_guided_validation"], (bool, np.bool_)):
            raise ValueError("Invalid protected subsample validation flag")
        out["use_loss_guided_validation"] = bool(options["use_loss_guided_validation"])
        return out
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_subsample_metric_options(options):
    purpose = SUBSAMPLE_SCORING_PURPOSE
    try:
        if options.get("eval_models_enabled") is not False:
            raise ValueError("Protected subsample scoring supports only the existing single-model metric")
        for name, minimum in (("performance_min_classes_for_adaptive", 1), ("model_cv_lr_max_iter", 1)):
            iterative_integer(options[name], name, minimum, purpose)
        for name, minimum in (("performance_balanced_weight", 0), ("performance_macro_f1_weight", 0), ("performance_imbalance_ratio_trigger", 1)):
            value = options[name]
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.integer, np.floating)) or not np.isfinite(value) or value < minimum:
                raise ValueError(f"Invalid subsample metric option {name}")
        if options["performance_balanced_weight"] + options["performance_macro_f1_weight"] <= 0:
            raise ValueError("Invalid subsample metric weight sum")
        if not isinstance(options["performance_use_adaptive_imbalance"], (bool, np.bool_)):
            raise ValueError("Invalid subsample adaptive metric flag")
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_subsample_inputs(X, y, context, provider, problem_type):
    purpose = SUBSAMPLE_SCORING_PURPOSE
    try:
        context = scoring_context(context, y, getattr(getattr(context, "policy", None), "kind", None), purpose)
        if not callable(provider) or getattr(provider, "supports_source_row_indices", False) is not True:
            raise ValueError("Protected subsample requires a row-scope-aware provider")
        if len(iterative_matrix(X, purpose)) != context.n_rows:
            raise ValueError("Protected subsample matrix rows differ from context")
        if any(isinstance(v, (bool, np.bool_)) for v in np.asarray(X, dtype=object).flat):
            raise ValueError("Protected subsample matrix contains Boolean leaves")
        iterative_targets(y, problem_type, purpose)
        return context
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def subsample_validation_size(n_rows, options):
    if not options["use_loss_guided_validation"] or n_rows < max(6, options["validation_min_samples"]+2):
        return None
    return min(max(1, max(options["validation_min_samples"], round(options["validation_fraction"]*n_rows))), n_rows-2)


def subsample_split_id(method, seed, round_index, half_index):
    return f"subsample_loss_holdout:{method}:seed{seed}:round{round_index}:half{half_index}"


def require_subsample_request(request, problem_type, options):
    purpose = SUBSAMPLE_SCORING_PURPOSE
    try:
        seed = iterative_integer(request.get("method_seed"), "method_seed", 0, purpose, 2**32-1)
        config = validate_subsample_options(options, seed, problem_type)
        origin = request.get("origin_method")
        if type(origin) is not str or origin not in SUBSAMPLE_METHODS: raise ValueError("Invalid subsample origin method")
        i = iterative_integer(request.get("round_index"), "round_index", 0, purpose, max(2, config["n_bootstrap_iterations"])-1)
        j = iterative_integer(request.get("half_index"), "half_index", 0, purpose, 1)
        labels = _scoring_labels(request["y"], len(request["y"]))
        iterative_targets(labels, problem_type, purpose)
        rows = strict_scoring_rows(request["source_row_indices"], purpose)
        if len(rows) != len(labels) or len(set(rows)) != len(rows) or any(row < 0 for row in rows):
            raise ValueError("Invalid protected subsample source rows")
        size = subsample_validation_size(len(rows), config)
        if size is None or len(rows)-size < 3: raise ValueError("Subsample holdout request is not applicable")
        expected = dict(purpose=purpose, sparse_seed=(seed+2*i+j) % 2**32,
            holdout_seed=(seed+101+2*i+j) % 2**32, scorer_seed=seed, seed=(seed+101+2*i+j) % 2**32,
            validation_fraction=config["validation_fraction"], validation_min_samples=config["validation_min_samples"],
            requested_n_validation=size, expected_n_splits=1,
            supplied_split_id=subsample_split_id(origin, seed, i, j))
        for name, value in expected.items():
            if type(request.get(name)) is not type(value) or request[name] != value:
                raise ValueError(f"Invalid subsample holdout request {name}")
        if "n_repeats" in request or "n_splits" in request: raise ValueError("Holdout requests are not CV")
        return size
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc


def validate_subsample_plan(plan, context, y, problem_type, minimum_validation):
    from tabnetics.pipeline.resampling import validate_scoring_holdout
    purpose = SUBSAMPLE_SCORING_PURPOSE
    try:
        plan = validate_scoring_holdout(plan, context=context, y=y, purpose=purpose)
        split = plan.resolved_plan.splits[0]
        if len(split.assignment.train_indices) < 3 or len(split.assignment.test_indices) < max(2, minimum_validation):
            raise ValueError("Protected subsample holdout lacks required actual train/validation rows")
        if problem_type == "classification" and split.audit.class_support_ok is not True:
            raise ValueError("Protected subsample holdout lacks complete half-sample class support")
        return plan
    except Exception as exc:
        raise scoring_contract_error(exc, purpose) from exc
