"""Deterministic simplex shrinkage for already admitted OOF probabilities.

This numerical helper does not establish probability provenance, honest OOF
coverage, or nested evaluation; the complete-pipeline caller owns those checks.
Its training NLL uses additive smoothing `(mixture + epsilon) / (1 + C*epsilon)`.
Serving still mixes the original genuine probabilities without this smoothing.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.optimize import minimize

_SIMPLEX_ATOL = 1e-10
_MAX_ITERATIONS = 10_000


@dataclass(frozen=True)
class SimplexWeightFit:
    """Immutable solver evidence; failure exposes no usable fitted weights."""

    weights: tuple[float, ...]
    prior: tuple[float, ...]
    success: bool
    status: str
    reason: str
    n_iter: int
    objective: float | None
    nll: float | None
    penalty: float | None


def _positive_scalar(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"stacking_{name}_must_be_finite_positive")
    narrowed = float(value)
    if not np.isfinite(narrowed) or narrowed <= 0:
        raise ValueError(f"stacking_{name}_must_be_finite_positive_float64")
    return narrowed


def _numeric_array(
    values, *, name, ndim, minimum=None, maximum=None, normalized_axis=None
):
    if np.ma.isMaskedArray(values):
        raise ValueError(f"stacking_{name}_masked_values_unsupported")
    if not isinstance(values, np.ndarray) and any(
        isinstance(value, (bool, np.bool_))
        for value in np.asarray(values, dtype=object).flat
    ):
        raise ValueError(f"stacking_{name}_boolean_values_unsupported")
    arr = np.asarray(values)
    if arr.ndim != ndim or arr.dtype.kind not in "iuf":
        raise ValueError(f"stacking_{name}_requires_numeric_{ndim}d_array")
    # Check the supplied precision first: a negative longdouble must not become
    # an admissible float64 -0.0, nor a value just above one become exactly one.
    if not np.isfinite(arr).all():
        raise ValueError(f"stacking_{name}_must_be_finite")
    if (minimum is not None and np.any(arr < minimum)) or (
        maximum is not None and np.any(arr > maximum)
    ):
        raise ValueError(f"stacking_{name}_outside_numeric_bounds")
    if normalized_axis is not None and not np.allclose(
        arr.sum(axis=normalized_axis),
        1,
        atol=_SIMPLEX_ATOL,
        rtol=0,
    ):
        raise ValueError(f"stacking_{name}_must_be_normalized")
    arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"stacking_{name}_must_be_finite")
    return arr


def _simplex(values, width, *, name):
    arr = _numeric_array(
        values, name=name, ndim=1, minimum=0, maximum=1, normalized_axis=0
    )
    if (
        arr.shape != (width,)
        or np.any(arr < 0)
        or np.any(arr > 1)
        or not np.isclose(arr.sum(), 1, atol=_SIMPLEX_ATOL, rtol=0)
    ):
        raise ValueError(f"stacking_{name}_must_be_simplex")
    return arr


def _loss_and_gradient(
    weights,
    true_probabilities,
    normalized_sample_weight,
    prior,
    regularization,
    epsilon,
    n_classes,
):
    """Analytic objective/gradient, including the smoothing normalizer."""
    mixture = true_probabilities @ weights
    stabilized = mixture + epsilon
    nll = float(
        -normalized_sample_weight @ np.log(stabilized) + np.log1p(n_classes * epsilon)
    )
    delta = weights - prior
    penalty = float(regularization * np.dot(delta, delta))
    gradient = -(true_probabilities.T @ (normalized_sample_weight / stabilized)) + 2 * (
        regularization * delta
    )
    return nll + penalty, gradient, nll, penalty


def solve_simplex_weights(
    probabilities,
    y_indices,
    *,
    sample_weight=None,
    prior=None,
    regularization=0.1,
    max_iter=300,
    tol=1e-9,
    epsilon=1e-12,
):
    """Fit convex NLL plus positive squared shrinkage under simplex bounds.

    Inputs must be genuine finite normalized probabilities with shape n×M×C;
    no conversion of scores/hard labels or normalization of invalid inputs is
    performed. Zero individual row weights and missing observed classes are
    permitted here; the caller owns its predeclared sample/class safeguards.
    Weight mass is normalized robustly, so uniform rescaling has no effect.
    Array domains are checked in supplied precision before float64 conversion;
    scalar options must remain finite and strictly positive after conversion.

    SLSQP starts at the uniform interior point, even with a corner prior, to
    avoid unstable gradients from a zero-probability prior. Tiny optimizer
    feasibility roundoff (at most 1e-10) is projected back to the simplex;
    materially infeasible/nonfinite results fail. Failure carries empty weights
    and absent metrics; choosing or fitting a fallback belongs to the caller.
    """
    regularization = _positive_scalar(regularization, "regularization")
    tol = _positive_scalar(tol, "tol")
    epsilon = _positive_scalar(epsilon, "epsilon")
    if epsilon >= 1:
        raise ValueError("stacking_epsilon_must_be_less_than_one")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, Integral)
        or not 1 <= max_iter <= _MAX_ITERATIONS
    ):
        raise ValueError("stacking_max_iter_must_be_integer_in_1_10000")
    max_iter = int(max_iter)

    probabilities = _numeric_array(
        probabilities,
        name="probabilities",
        ndim=3,
        minimum=0,
        maximum=1,
        normalized_axis=2,
    )
    n_rows, n_members, n_classes = probabilities.shape
    if n_rows < 1 or n_members < 1 or n_classes < 2:
        raise ValueError("stacking_probabilities_require_rows_members_and_two_classes")
    if (
        np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(probabilities.sum(axis=2), 1, atol=_SIMPLEX_ATOL, rtol=0)
    ):
        raise ValueError("stacking_probabilities_must_be_normalized_nonnegative")

    if np.ma.isMaskedArray(y_indices):
        raise ValueError("stacking_targets_masked_values_unsupported")
    # Inspect Python sequences before NumPy can coerce mixed [True, 1] to ints.
    if not isinstance(y_indices, np.ndarray) and any(
        isinstance(label, (bool, np.bool_)) or not isinstance(label, Integral)
        for label in y_indices
    ):
        raise ValueError("stacking_targets_require_integer_class_indices")
    target = np.asarray(y_indices)
    if target.shape != (n_rows,) or target.dtype.kind not in "iu":
        raise ValueError("stacking_targets_require_aligned_integer_class_indices")
    if np.any(target < 0) or np.any(target >= n_classes):
        raise ValueError("stacking_target_class_index_out_of_bounds")

    if sample_weight is None:
        row_weight = np.full(n_rows, 1 / n_rows, dtype=float)
    else:
        row_weight = _numeric_array(
            sample_weight, name="sample_weight", ndim=1, minimum=0
        )
        if row_weight.shape != (n_rows,) or np.any(row_weight < 0):
            raise ValueError("stacking_sample_weight_must_be_aligned_nonnegative")
        maximum = row_weight.max()
        if maximum <= 0:
            raise ValueError("stacking_sample_weight_requires_positive_mass")
        row_weight = row_weight / maximum
        row_weight = row_weight / row_weight.sum()

    prior_array = (
        np.full(n_members, 1 / n_members, dtype=float)
        if prior is None
        else _simplex(prior, n_members, name="prior")
    )
    prior_tuple = tuple(float(value) for value in prior_array)
    true_probabilities = probabilities[np.arange(n_rows), :, target]

    def objective(weights):
        loss, gradient, _, _ = _loss_and_gradient(
            weights,
            true_probabilities,
            row_weight,
            prior_array,
            regularization,
            epsilon,
            n_classes,
        )
        return loss, gradient

    def failure(status, reason, n_iter=0):
        return SimplexWeightFit(
            (), prior_tuple, False, status, str(reason), n_iter, None, None, None
        )

    try:
        optimized = minimize(
            objective,
            np.full(n_members, 1 / n_members),
            method="SLSQP",
            jac=True,
            bounds=[(0.0, 1.0)] * n_members,
            constraints={
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0,
                "jac": lambda w: np.ones_like(w),
            },
            options={"maxiter": max_iter, "ftol": tol, "disp": False},
        )
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return failure("optimizer_exception", f"{type(exc).__name__}: {exc}")

    iterations = getattr(optimized, "nit", 0)
    if (
        isinstance(iterations, (bool, np.bool_))
        or not isinstance(iterations, Integral)
        or not 0 <= iterations <= max_iter
    ):
        return failure("invalid_optimizer_result", "invalid iteration count")
    iterations = int(iterations)
    if not isinstance(getattr(optimized, "success", None), (bool, np.bool_)):
        return failure(
            "invalid_optimizer_result", "missing boolean success", iterations
        )
    if not optimized.success:
        return failure(
            "optimizer_failed",
            getattr(optimized, "message", "optimization did not converge"),
            iterations,
        )
    try:
        weights = _numeric_array(optimized.x, name="optimized_weights", ndim=1)
        reported_objective = float(optimized.fun)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return failure(
            "invalid_optimizer_result", "non-numeric solver state", iterations
        )
    if (
        weights.shape != (n_members,)
        or np.any(weights < -_SIMPLEX_ATOL)
        or np.any(weights > 1 + _SIMPLEX_ATOL)
        or not np.isclose(weights.sum(), 1, atol=_SIMPLEX_ATOL, rtol=0)
        or not np.isfinite(reported_objective)
    ):
        return failure(
            "invalid_optimizer_result",
            "infeasible or nonfinite solver state",
            iterations,
        )
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum()
    loss, gradient, nll, penalty = _loss_and_gradient(
        weights,
        true_probabilities,
        row_weight,
        prior_array,
        regularization,
        epsilon,
        n_classes,
    )
    if not np.isfinite([loss, nll, penalty]).all() or not np.isfinite(gradient).all():
        return failure(
            "invalid_optimizer_result",
            "nonfinite final objective or gradient",
            iterations,
        )
    return SimplexWeightFit(
        tuple(float(value) for value in weights),
        prior_tuple,
        True,
        "converged",
        str(getattr(optimized, "message", "optimization converged")),
        iterations,
        float(loss),
        float(nll),
        float(penalty),
    )
