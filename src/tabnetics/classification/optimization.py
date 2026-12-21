"""Training-only direction, step and ranking controls for linear models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import expit
from sklearn.utils.multiclass import check_classification_targets

from ._control_inputs import (
    DecisionClassifier,
    count,
    identifiers,
    number,
    plane_indices,
    real_vector,
    row_weights,
    source_codes,
)


@dataclass(frozen=True)
class Repair:
    """Agreement is evaluated on the proposed descent vector after scaling."""

    direction: np.ndarray
    before: float
    after: float
    repair_norm: float
    accepted: bool
    reason: str


def repair_direction(
    main,
    attempted,
    *,
    floor: float = 0.0,
    max_repair_norm: float = 1.0,
    min_gradient_norm: float = 1e-12,
) -> Repair:
    """Project onto g·d >= floor or return an explicit rejected zero step."""
    g = real_vector(main, "main")
    v = real_vector(attempted, "attempted", len(g))
    floor = number(floor, "floor")
    budget = number(max_repair_norm, "max_repair_norm")
    threshold = number(min_gradient_norm, "min_gradient_norm")
    norm = float(np.linalg.norm(g))
    before = float(g @ v)
    if not np.isfinite(norm) or not np.isfinite(before):
        raise ValueError("nonfinite gradient norm or alignment")
    if norm <= threshold:
        return Repair(
            np.zeros_like(v), before, 0.0, 0.0, False, "insufficient_main_gradient"
        )
    if before >= floor:
        return Repair(v.copy(), before, before, 0.0, True, "already_aligned")
    length = (floor - before) / norm
    if length > budget:
        return Repair(np.zeros_like(v), before, 0.0, length, False, "repair_budget")
    corrected = v + length * (g / norm)
    after = float(g @ corrected)
    if not np.isfinite(after):
        raise ValueError("nonfinite repaired agreement")
    if after < floor:
        # A rounded projection can undershoot by a few ulps. Keep the
        # budget and the actual agreement as acceptance conditions.
        length = np.nextafter(length + (floor - after) / norm, np.inf)
        corrected = v + length * (g / norm)
        after = float(g @ corrected)
        if length > budget or not np.isfinite(after) or after < floor:
            return Repair(
                np.zeros_like(v), before, 0.0, length, False, "precision_limit"
            )
    return Repair(corrected, before, after, float(length), True, "repaired")


def adaptive_repair(
    main,
    auxiliary,
    *,
    clip_norm: float = 1.0,
    epsilon: float = 1e-8,
    floor: float = 0.0,
    max_repair_norm: float = 1.0,
) -> Repair:
    """Clip the sum, apply a first-step adaptive gain, then check agreement."""
    g = real_vector(main, "main")
    proposed = g + real_vector(auxiliary, "auxiliary", len(g))
    clip = number(clip_norm, "clip_norm", positive=True)
    eps = number(epsilon, "epsilon", positive=True)
    norm = np.linalg.norm(proposed)
    if not np.isfinite(norm):
        raise ValueError("nonfinite combined gradient")
    if norm > clip:
        proposed *= clip / norm
    attempted = proposed / (np.abs(proposed) + eps)
    return repair_direction(g, attempted, floor=floor, max_repair_norm=max_repair_norm)


def protected_step(agreements, curvatures, *, limit: float) -> float:
    """Bound a common descent step under positive quadratic upper models.

    Returns zero if any required positive-decrease condition is absent.
    """
    cap = number(limit, "limit", positive=True)
    a = real_vector(agreements, "agreements")
    b = real_vector(curvatures, "curvatures", len(a))
    if (a <= 0).any() or (b <= 0).any():
        return 0.0
    with np.errstate(over="ignore"):
        return min(cap, float(np.min(a / b)))


class PlaneAdam:
    """Bias-corrected Adam gains shared only on specified, disjoint planes.

    One second moment is stored per plane and per unpaired coordinate.
    update() returns the direction to subtract, before multiplying by a step.
    """

    def __init__(
        self,
        width: int,
        planes: Sequence[tuple[int, int]],
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        width = count(width, "width")
        self.planes = plane_indices(planes, width)
        self.beta1 = number(beta1, "beta1")
        self.beta2 = number(beta2, "beta2")
        self.epsilon = number(epsilon, "epsilon", positive=True)
        if max(self.beta1, self.beta2) >= 1:
            raise ValueError("Adam decay must be below one")
        indices = np.arange(width)
        indices[self.planes[:, 1]] = self.planes[:, 0]
        _, self.groups, self.sizes = np.unique(
            indices, return_inverse=True, return_counts=True
        )
        self.first = np.zeros(width)
        self.second = np.zeros(len(self.sizes))
        self.steps = 0

    def update(self, gradient) -> np.ndarray:
        g = real_vector(gradient, "gradient", len(self.first))
        with np.errstate(over="raise", invalid="raise"):
            mean_square = np.bincount(self.groups, weights=g * g) / self.sizes
            first = self.beta1 * self.first + (1 - self.beta1) * g
            second = self.beta2 * self.second + (1 - self.beta2) * mean_square
            step = self.steps + 1
            adjusted = first / (1 - self.beta1**step)
            denominator = np.sqrt(second / (1 - self.beta2**step)) + self.epsilon
            direction = adjusted / denominator[self.groups]
        if not np.isfinite(direction).all() or not np.isfinite(second).all():
            raise ValueError("nonfinite moment or gain")
        self.first, self.second, self.steps = first, second, step
        return direction


@dataclass(frozen=True)
class ProbeStep:
    step: float
    loss: float
    slope: float
    curvature: float
    residual: float
    evaluations: int
    accepted: bool
    reason: str


def symmetric_probe(
    loss: Callable[[float], float],
    *,
    h: float,
    tolerance: float = 1e-3,
    baseline: float | None = None,
) -> ProbeStep:
    """Suggest a bounded quadratic step, check a third point and the true loss.

    The caller must support a trial at -h on the same frozen training data.
    Passing the three-point check is only a local diagnostic.
    """
    h = number(h, "h", positive=True)
    tolerance = number(tolerance, "tolerance")
    calls = 0

    def evaluate(t):
        nonlocal calls
        calls += 1
        return float(real_vector([loss(float(t))], "trial loss", 1)[0])

    f0 = (
        evaluate(0.0)
        if baseline is None
        else float(real_vector([baseline], "baseline", 1)[0])
    )
    fm, fp, f2 = evaluate(-h), evaluate(h), evaluate(2 * h)
    slope = (fp - fm) / (2 * h)
    curvature = ((fp - f0) + (fm - f0)) / h / h
    residual = abs((f2 - f0) - 3 * (fp - f0) - (fm - f0))
    scale = max(abs(fm - f0), abs(fp - f0), abs(f2 - f0))
    slack = 64 * np.finfo(float).eps * max(abs(f0), scale)
    if not np.isfinite([slope, curvature, residual]).all():
        raise ValueError("nonfinite finite-difference estimate")
    if residual > tolerance * scale + slack:
        reason = "quadratic_mismatch"
    elif curvature <= 0:
        reason = "no_positive_curvature"
    else:
        step = float(np.clip(-slope / curvature, -h, h))
        actual = evaluate(step)
        if actual < f0:
            return ProbeStep(
                step, actual, slope, curvature, residual, calls, True, "decreased"
            )
        reason = "no_actual_decrease"
    return ProbeStep(0.0, f0, slope, curvature, residual, calls, False, reason)


class _PairLoss:
    """Fixed positive/negative source-cell budgets, reused across evaluations."""

    def __init__(self, y, w, groups, within_mass, margin):
        self.margin = number(margin, "margin", positive=True)
        if within_mass is None:
            # The explicit pooled comparator gives every row pair equal mass.
            groups = np.zeros(len(y), dtype=int)
            within_mass = 1.0
        else:
            within_mass = number(within_mass, "within_mass")
            if within_mass > 1:
                raise ValueError("within_mass must be in [0,1] or None")
        self.cells = 2 * groups + y
        totals = np.bincount(
            self.cells, weights=w, minlength=2 * (int(groups.max()) + 1)
        )
        self.w = w / totals[self.cells]
        self.positive = np.flatnonzero(totals[1::2] > 0)
        self.negative = np.flatnonzero(totals[::2] > 0)
        self.n_cells = len(totals)
        within = int(np.sum((totals[::2] > 0) & (totals[1::2] > 0)))
        cross = int(len(self.positive) * len(self.negative) - within)
        if (within == 0 and within_mass > 0) or (cross == 0 and within_mass < 1):
            raise ValueError("no eligible source pairs for a requested budget")
        self.same = within_mass / within if within else 0.0
        self.different = (1 - within_mass) / cross if cross else 0.0
        self.n_within = within
        self.n_cross = cross

    def evaluate(self, scores):
        means = np.bincount(self.cells, weights=self.w * scores, minlength=self.n_cells)
        residual = scores - means[self.cells]
        variances = np.bincount(
            self.cells, weights=self.w * residual**2, minlength=self.n_cells
        )
        marginal = np.zeros_like(means)
        mean_grad = np.zeros_like(means)
        loss = 0.0
        neg = 2 * self.negative
        block = max(1, 1_000_000 // len(neg))
        # Conditional on a source pair the loss is the squared mean gap
        # plus two variances. No n-positive by n-negative matrix is needed.
        for start in range(0, len(self.positive), block):
            pos_ids = self.positive[start : start + block]
            pos = 2 * pos_ids + 1
            q = np.where(pos_ids[:, None] == self.negative, self.same, self.different)
            gap = self.margin - (means[pos, None] - means[neg])
            loss += np.sum(q * gap**2)
            marginal[pos] = q.sum(axis=1)
            marginal[neg] += q.sum(axis=0)
            mean_grad[pos] = -2 * (q * gap).sum(axis=1)
            mean_grad[neg] += 2 * (q * gap).sum(axis=0)
        loss += marginal @ variances
        derivative = self.w * (
            mean_grad[self.cells] + 2 * marginal[self.cells] * residual
        )
        return float(loss), derivative


def pair_square_loss(
    scores,
    y,
    *,
    sources=None,
    sample_weight=None,
    within_mass: float | None = 0.5,
    margin: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Return a binary squared ranking loss and its gradient w.r.t. scores.

    The higher sorted class is positive. Each eligible ordered source pair
    has equal mass within its budget. Use within_mass=None for row pooling.
    """
    s = real_vector(scores, "scores")
    labels = identifiers(y, len(s), "targets")
    check_classification_targets(labels)
    classes, encoded = np.unique(labels, return_inverse=True)
    w = row_weights(sample_weight, len(s))
    if len(classes) != 2 or (np.bincount(encoded, weights=w) <= 0).any():
        raise ValueError("both binary classes must have positive mass")
    active = w > 0
    groups = source_codes(sources, active) if within_mass is not None else None
    objective = _PairLoss(encoded[active], w[active], groups, within_mass, margin)
    gradient = np.zeros_like(s)
    with np.errstate(over="raise", invalid="raise"):
        loss, gradient[active] = objective.evaluate(s[active])
    if not np.isfinite(loss) or not np.isfinite(gradient).all():
        raise ValueError("nonfinite pair loss or gradient")
    return loss, gradient


class ControlledLinearClassifier(DecisionClassifier):
    """Fit a score-only linear head with an explicit training objective.

    Use scaled, dense features. Logistic modes fit one score for two classes
    and one-vs-rest scores otherwise. Pair ranking requires two classes.
    Repair protects the row-weighted loss against an equal-source proposal.
    Protected steps require descent for every positive-mass training source.
    """

    def __init__(
        self,
        method: Literal["repair", "protected_step", "plane", "probes", "pair_square"],
        *,
        max_iter: int = 20,
        learning_rate: float = 1.0,
        penalty: float = 0.01,
        max_backtracks: int = 10,
        planes: tuple[tuple[int, int], ...] | None = None,
        agreement_fraction: float = 0.1,
        max_repair_norm: float = 1.0,
        clip_norm: float = 1.0,
        epsilon: float = 1e-8,
        probe_tolerance: float = 0.01,
        within_mass: float | None = 0.5,
        margin: float = 1.0,
    ):
        self.method = method
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.penalty = penalty
        self.max_backtracks = max_backtracks
        self.planes = planes
        self.agreement_fraction = agreement_fraction
        self.max_repair_norm = max_repair_norm
        self.clip_norm = clip_norm
        self.epsilon = epsilon
        self.probe_tolerance = probe_tolerance
        self.within_mass = within_mass
        self.margin = margin

    def fit(self, X, y, sample_weight=None, *, sources=None):
        x, c, w, classes, active = self._training(X, y, sample_weight)
        if self.method not in (
            "repair",
            "protected_step",
            "plane",
            "probes",
            "pair_square",
        ):
            raise ValueError("unknown training control")
        count(self.max_iter, "max_iter")
        count(self.max_backtracks, "max_backtracks")
        number(self.learning_rate, "learning_rate", positive=True)
        number(self.penalty, "penalty")
        if self.method == "pair_square" and len(classes) != 2:
            raise ValueError("pair ranking requires binary classes")
        groups = None
        if self.method in ("repair", "protected_step") or (
            self.method == "pair_square" and self.within_mass is not None
        ):
            groups = source_codes(sources, active)
        if self.method == "plane":
            plane_indices(self.planes, x.shape[1])
        if self.method == "repair":
            number(self.agreement_fraction, "agreement_fraction")
            number(self.clip_norm, "clip_norm", positive=True)
            number(self.epsilon, "epsilon", positive=True)
            number(self.max_repair_norm, "max_repair_norm")
        if self.method == "probes":
            number(self.probe_tolerance, "probe_tolerance")
        positive = (1,) if len(classes) == 2 else range(len(classes))
        design = np.column_stack([x, np.ones(len(x))])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fits = [
                self._fit_binary(design, (c == k).astype(int), w, groups)
                for k in positive
            ]
        params = np.stack([entry[0] for entry in fits])
        self.coef_ = params[:, :-1].copy()
        self.intercept_ = params[:, -1].copy()
        self.diagnostics_ = tuple(entry[1] for entry in fits)
        self.classes_ = classes
        return self

    def _fit_binary(self, x, y, w, groups):
        pair = (
            _PairLoss(y, w, groups, self.within_mass, self.margin)
            if self.method == "pair_square"
            else None
        )
        adam = (
            PlaneAdam(x.shape[1], self.planes, epsilon=self.epsilon)
            if self.method == "plane"
            else None
        )
        if groups is not None:
            totals = np.bincount(groups, weights=w)
            source_w = w / totals[groups]
        w = w / w.sum()
        theta = np.zeros(x.shape[1])
        penalty = np.full(x.shape[1], float(self.penalty))
        penalty[-1] = 0.0
        evaluations = 0

        def evaluate(at):
            nonlocal evaluations
            evaluations += 1
            scores = x @ at
            reg = 0.5 * ((penalty * at) @ at)
            values = None
            if pair is not None:
                unpenalized, delta = pair.evaluate(scores)
            else:
                losses = np.logaddexp(0.0, (1 - 2 * y) * scores)
                unpenalized = w @ losses
                delta = w * (expit(scores) - y)
                if self.method == "protected_step":
                    values = np.bincount(groups, weights=source_w * losses) + reg
            return float(unpenalized + reg), delta, values

        current, delta, values = evaluate(theta)
        initial = current
        history = []
        rejected = 0
        gradients = 0
        reason = "iteration_limit"
        for _ in range(self.max_iter):
            gradient = x.T @ delta + penalty * theta
            gradients += 1
            if np.linalg.norm(gradient) <= 1e-12:
                reason = "stationary"
                break
            info = {}
            direction = gradient
            if self.method == "repair":
                auxiliary = (
                    x.T @ (source_w * (expit(x @ theta) - y)) / len(totals)
                    + penalty * theta
                )
                gradients += 1
                repair = adaptive_repair(
                    gradient,
                    auxiliary,
                    clip_norm=self.clip_norm,
                    epsilon=self.epsilon,
                    floor=self.agreement_fraction * float(gradient @ gradient),
                    max_repair_norm=self.max_repair_norm,
                )
                if not repair.accepted:
                    reason = repair.reason
                    rejected += 1
                    break
                direction = repair.direction
                info.update(
                    agreement_before=repair.before,
                    agreement_after=repair.after,
                    repair_norm=repair.repair_norm,
                )
            elif adam is not None:
                direction = adam.update(gradient)

            step = float(self.learning_rate)
            if self.method == "protected_step":
                projection = x @ direction
                slopes = np.bincount(
                    groups, weights=source_w * (expit(x @ theta) - y) * projection
                )
                slopes += (penalty * theta) @ direction
                # Logistic curvature never exceeds 1/4 on the full real line.
                curvature = 0.25 * np.bincount(groups, weights=source_w * projection**2)
                curvature += (penalty * direction) @ direction
                step = protected_step(slopes, curvature, limit=step)
                info.update(
                    min_agreement=float(slopes.min()),
                    max_curvature=float(curvature.max()),
                )
                if step == 0:
                    reason = "incompatible_source_directions"
                    rejected += 1
                    break
            elif self.method == "probes":
                magnitude = np.max(np.abs(x @ direction))
                if magnitude > 0:
                    step = min(step, 0.125 / magnitude)
                probe = symmetric_probe(
                    lambda t, theta=theta, direction=direction: evaluate(
                        theta - t * direction
                    )[0],
                    h=step,
                    tolerance=self.probe_tolerance,
                    baseline=current,
                )
                if not probe.accepted:
                    reason = probe.reason
                    rejected += 1
                    break
                step = probe.step
                info.update(probe_residual=probe.residual)

            for _trial in range(self.max_backtracks + 1):
                trial = theta - step * direction
                next_loss, next_delta, next_values = evaluate(trial)
                accepted = next_loss < current
                if values is not None:
                    upper = values - 0.5 * step * slopes
                    slack = 32 * np.finfo(float).eps * np.maximum(1.0, np.abs(values))
                    accepted = (
                        accepted
                        and np.all(next_values < values)
                        and np.all(next_values <= upper + slack)
                    )
                if accepted:
                    if values is not None:
                        info.update(
                            max_source_change=float(np.max(next_values - values))
                        )
                    theta = trial
                    current, delta, values = next_loss, next_delta, next_values
                    history.append(dict(step=step, loss=current, **info))
                    break
                rejected += 1
                step *= 0.5
            else:
                reason = "backtracking_exhausted"
                break
        stats = {
            "method": self.method,
            "initial_loss": initial,
            "final_loss": current,
            "accepted_steps": len(history),
            "rejected_steps": rejected,
            "loss_evaluations": evaluations,
            "gradient_evaluations": gradients,
            "termination": reason,
            "history": tuple(history),
        }
        if pair is not None:
            stats.update(within_pairs=pair.n_within, cross_pairs=pair.n_cross)
        if adam is not None:
            stats.update(second_moments=len(adam.second))
        return theta, stats

    def _scores(self, x):
        logits = x @ self.coef_.T + self.intercept_
        if len(self.classes_) == 2:
            return np.column_stack([-logits[:, 0] / 2, logits[:, 0] / 2])
        return logits
