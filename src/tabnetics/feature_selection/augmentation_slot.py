"""Support-only nulls, feature proposal gates and JMI admission for classical augmentation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Mapping, Sequence

import numpy as np


class AugmentationSlotError(ValueError):
    """Raised when closeout evidence is missing, cross-wired, or malformed."""


@dataclass(frozen=True)
class AugmentationSlotConfig:
    """Mechanics-only thresholds frozen before downstream outcomes are read."""

    shadow_margin_min: float = 0.0
    label_null_margin_min: float = 0.0
    rank_std_max: float = 0.25
    selected_set_stability_min: float = 0.0
    proposal_pool_multiplier: int = 4
    discretization_bins: int = 5

    def validate(self) -> None:
        for name in (
            "shadow_margin_min",
            "label_null_margin_min",
            "rank_std_max",
            "selected_set_stability_min",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise AugmentationSlotError(f"{name} must be finite")
        if not 0.0 <= float(self.rank_std_max) <= 1.0:
            raise AugmentationSlotError("rank_std_max must be within [0, 1]")
        if not -1.0 <= float(self.selected_set_stability_min) <= 1.0:
            raise AugmentationSlotError(
                "selected_set_stability_min must be within [-1, 1]"
            )
        if int(self.proposal_pool_multiplier) < 1:
            raise AugmentationSlotError("proposal_pool_multiplier must be positive")
        if int(self.discretization_bins) < 2:
            raise AugmentationSlotError("discretization_bins must be at least two")


@dataclass(frozen=True)
class NativeNullDesign:
    """Support-only transformations for one deterministic producer emission."""

    shadow_support: np.ndarray
    label_null: np.ndarray
    shadow_permutations: tuple[tuple[int, ...], ...]
    label_permutation: tuple[int, ...]


@dataclass(frozen=True)
class AugmentationSlotDecision:
    arm: str
    protected_core: tuple[int, ...]
    additions: tuple[int, ...]
    final: tuple[int, ...]
    addition_budget: int
    realized_additions: int
    abstained: bool
    fallback_exact: bool
    reason: str
    diagnostics: Mapping[str, object]


def dynamic_addition_budget(protected_core_size: int) -> int:
    size = int(protected_core_size)
    if size < 1:
        raise AugmentationSlotError("protected core must contain at least one feature")
    return min(10, max(1, int(math.ceil(0.25 * size))))


def resolve_addition_budget(core_size: int, override: int | None = None) -> int:
    """Preserve historical dynamic budgets unless an explicit curve budget is supplied."""
    if override is None:
        return dynamic_addition_budget(core_size)
    if isinstance(override, bool) or int(override) != override or override < 0:
        raise AugmentationSlotError("addition_budget must be a nonnegative integer")
    return int(override)


def _seed(base_seed: int, namespace: str) -> int:
    # The frozen namespace preserves classical rank evidence across versions.
    digest = hashlib.sha256(
        f"diakrino-closeout-v1:{int(base_seed)}:{namespace}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _permutation(size: int, *, seed: int, namespace: str) -> np.ndarray:
    if size < 2:
        raise AugmentationSlotError("null diagnostics require at least two support rows")
    rng = np.random.Generator(np.random.PCG64(_seed(seed, namespace)))
    permutation = rng.permutation(size).astype(np.int64, copy=False)
    if np.array_equal(permutation, np.arange(size, dtype=np.int64)):
        permutation = np.roll(permutation, 1)
    return permutation


def build_support_only_null_design(
    X_support: np.ndarray,
    y_support: np.ndarray,
    *,
    seed: int,
) -> NativeNullDesign:
    """Construct independent row-shuffled shadows and a class-count null.

    The API accepts support arrays only.  Each shadow column receives its own
    deterministic row permutation.  The label null is a permutation of support
    labels, so its class multiset is exactly preserved.
    """

    X = np.asarray(X_support)
    y = np.asarray(y_support).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[1] < 1:
        raise AugmentationSlotError("support X/y dimensions are inconsistent")
    if X.shape[0] < 2 or np.unique(y).size < 2:
        raise AugmentationSlotError("native nulls require at least two rows and classes")
    shadow = np.empty_like(X)
    permutations: list[tuple[int, ...]] = []
    for feature_index in range(X.shape[1]):
        permutation = _permutation(
            X.shape[0], seed=seed, namespace=f"shadow:{feature_index}"
        )
        shadow[:, feature_index] = X[permutation, feature_index]
        permutations.append(tuple(int(value) for value in permutation.tolist()))
    label_permutation = _permutation(X.shape[0], seed=seed, namespace="label-null")
    label_null = y[label_permutation]
    if np.array_equal(label_null, y):
        for attempt in range(1, 17):
            candidate = _permutation(
                X.shape[0], seed=seed, namespace=f"label-null:{attempt}"
            )
            if not np.array_equal(y[candidate], y):
                label_permutation = candidate
                label_null = y[candidate]
                break
        else:
            # With at least two classes some cyclic row shift changes at least
            # one assignment.  This deterministic fallback avoids a false null.
            for shift in range(1, X.shape[0]):
                candidate = np.roll(np.arange(X.shape[0], dtype=np.int64), shift)
                if not np.array_equal(y[candidate], y):
                    label_permutation = candidate
                    label_null = y[candidate]
                    break
    if not np.array_equal(np.sort(label_null), np.sort(y)):
        raise AssertionError("label permutation did not preserve class counts")
    return NativeNullDesign(
        shadow_support=shadow,
        label_null=label_null,
        shadow_permutations=tuple(permutations),
        label_permutation=tuple(int(value) for value in label_permutation.tolist()),
    )


def nogueira_selected_set_stability(
    selected_sets: Sequence[Iterable[int]], *, n_features: int
) -> float | None:
    """Chance-corrected Nogueira stability using the full feature width.

    The feature denominator is ``n_features``, never the selected-set union.
    Returns ``None`` when fewer than two sets or a degenerate all/none selection
    makes the chance correction undefined.
    """

    width = int(n_features)
    if width < 1:
        raise AugmentationSlotError("n_features must be positive")
    sets = [set(int(value) for value in values) for values in selected_sets]
    if len(sets) < 2:
        return None
    if any(value < 0 or value >= width for values in sets for value in values):
        raise AugmentationSlotError("selected set contains an out-of-range feature")
    matrix = np.zeros((len(sets), width), dtype=np.float64)
    for row_index, values in enumerate(sets):
        if values:
            matrix[row_index, sorted(values)] = 1.0
    mean_size = float(np.mean(np.sum(matrix, axis=1)))
    expected = (mean_size / width) * (1.0 - mean_size / width)
    if expected <= 0.0:
        return None
    feature_variances = np.var(matrix, axis=0, ddof=1)
    return float(1.0 - float(np.mean(feature_variances)) / expected)


def _vector(values: Sequence[float], *, name: str, width: int) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.shape != (width,) or not np.all(np.isfinite(vector)):
        raise AugmentationSlotError(f"{name} is missing, non-finite, or misaligned")
    return vector


def native_null_proposals(
    *,
    real_rank: Sequence[float],
    shadow_rank: Sequence[float],
    label_null_rank: Sequence[float],
    rank_std: Sequence[float],
    ranks_by_view: Sequence[Sequence[float]],
    protected_core: Sequence[int],
    config: AugmentationSlotConfig,
    addition_budget: int | None = None,
) -> tuple[tuple[int, ...], dict[str, object]]:
    """Apply predeclared real/null/dispersion/stability proposal gates."""

    config.validate()
    width = len(real_rank)
    if width < 1:
        raise AugmentationSlotError("real_rank must not be empty")
    real = _vector(real_rank, name="real_rank", width=width)
    shadow = _vector(shadow_rank, name="shadow_rank", width=width)
    label_null = _vector(label_null_rank, name="label_null_rank", width=width)
    dispersion = _vector(rank_std, name="rank_std", width=width)
    views = np.asarray(ranks_by_view, dtype=np.float64)
    if (
        views.ndim != 2
        or views.shape[1] != width
        or views.shape[0] < 2
        or not np.all(np.isfinite(views))
    ):
        raise AugmentationSlotError("ranks_by_view is missing, non-finite, or misaligned")
    core = {int(value) for value in protected_core}
    if not core or any(value < 0 or value >= width for value in core):
        raise AugmentationSlotError("protected_core is empty or out of range")
    budget = resolve_addition_budget(len(core), addition_budget)
    pool_size = min(width, budget * int(config.proposal_pool_multiplier))
    ordered = np.argsort(-real, kind="mergesort")
    view_sets = [
        set(np.argsort(-views[row], kind="mergesort")[:pool_size].tolist())
        for row in range(views.shape[0])
    ]
    stability = nogueira_selected_set_stability(view_sets, n_features=width)
    stability_pass = stability is not None and stability >= float(
        config.selected_set_stability_min
    )
    feature_mask = (
        (real - shadow >= float(config.shadow_margin_min))
        & (real - label_null >= float(config.label_null_margin_min))
        & (dispersion <= float(config.rank_std_max))
    )
    proposal_pool = set(int(index) for index in ordered[:pool_size].tolist())
    proposals = tuple(
        int(index)
        for index in ordered.tolist()
        if int(index) in proposal_pool
        and int(index) not in core
        and bool(feature_mask[int(index)])
    )
    if not stability_pass:
        proposals = tuple()
    diagnostics: dict[str, object] = {
        "shadow_separation": float(np.mean(real - shadow)),
        "label_null_separation": float(np.mean(real - label_null)),
        "selected_set_stability": stability,
        "selected_set_stability_feature_width": width,
        "selected_set_stability_pass": bool(stability_pass),
        "proposal_count": len(proposals),
        "feature_gate_pass_count": int(np.sum(feature_mask)),
        "proposal_pool_size": int(pool_size),
    }
    return proposals, diagnostics


def _discretize(values: np.ndarray, bins: int) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = np.where(np.isfinite(vector), vector, np.nanmedian(vector))
    if np.ptp(finite) <= 1e-12:
        return np.zeros(vector.size, dtype=np.int64)
    edges = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, bins + 1))[1:-1])
    return np.searchsorted(edges, finite, side="right").astype(np.int64)


def _mutual_information(left: np.ndarray, right: np.ndarray) -> float:
    left_values, left_inverse = np.unique(left, return_inverse=True)
    right_values, right_inverse = np.unique(right, return_inverse=True)
    counts = np.zeros((left_values.size, right_values.size), dtype=np.float64)
    np.add.at(counts, (left_inverse, right_inverse), 1.0)
    joint = counts / float(left.size)
    px = np.sum(joint, axis=1, keepdims=True)
    py = np.sum(joint, axis=0, keepdims=True)
    mask = joint > 0.0
    return float(np.sum(joint[mask] * np.log(joint[mask] / (px @ py)[mask])))


def _conditional_mutual_information(
    left: np.ndarray, right: np.ndarray, labels: np.ndarray
) -> float:
    total = 0.0
    for label in np.unique(labels):
        mask = labels == label
        total += float(np.mean(mask)) * _mutual_information(left[mask], right[mask])
    return total


def jmi_admit(
    X_support: np.ndarray,
    y_support: np.ndarray,
    *,
    protected_core: Sequence[int],
    proposals: Sequence[int],
    real_rank: Sequence[float],
    budget: int,
    discretization_bins: int = 5,
    positive_only: bool = False,
) -> tuple[tuple[int, ...], tuple[dict[str, float | int], ...]]:
    """Admit proposals by greedy support-only three-term JMI."""

    X = np.asarray(X_support, dtype=np.float64)
    y = np.asarray(y_support).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.size or np.unique(y).size < 2:
        raise AugmentationSlotError("JMI support X/y dimensions are invalid")
    ranks = _vector(real_rank, name="real_rank", width=X.shape[1])
    _, class_counts = np.unique(y, return_counts=True)
    class_probabilities = class_counts.astype(np.float64) / float(y.size)
    label_entropy_nats = float(
        -np.sum(class_probabilities * np.log(class_probabilities))
    )
    relevance_nats = ranks * label_entropy_nats
    core = tuple(dict.fromkeys(int(value) for value in protected_core))
    candidates = tuple(
        value
        for value in dict.fromkeys(int(value) for value in proposals)
        if value not in set(core)
    )
    if any(value < 0 or value >= X.shape[1] for value in (*core, *candidates)):
        raise AugmentationSlotError("JMI feature index is out of range")
    count = min(max(0, int(budget)), len(candidates))
    discrete = [_discretize(X[:, index], int(discretization_bins)) for index in range(X.shape[1])]
    admitted: list[int] = []
    ledger: list[dict[str, float | int]] = []
    remaining = list(candidates)
    while remaining and len(admitted) < count:
        conditioning = [*core, *admitted]
        scored: list[tuple[float, int, float, float]] = []
        for candidate in remaining:
            if conditioning:
                redundancy = float(
                    np.mean(
                        [
                            _mutual_information(discrete[candidate], discrete[selected])
                            for selected in conditioning
                        ]
                    )
                )
                complementarity = float(
                    np.mean(
                        [
                            _conditional_mutual_information(
                                discrete[candidate], discrete[selected], y
                            )
                            for selected in conditioning
                        ]
                    )
                )
            else:
                redundancy = 0.0
                complementarity = 0.0
            score = float(relevance_nats[candidate] - redundancy + complementarity)
            scored.append((score, candidate, redundancy, complementarity))
        score, chosen, redundancy, complementarity = max(
            scored, key=lambda item: (item[0], -item[1])
        )
        if positive_only and score <= 0:
            break
        admitted.append(chosen)
        remaining.remove(chosen)
        ledger.append(
            {
                "feature_index": chosen,
                "criterion": score,
                # Historical field names are part of the classical JMI ledger schema.
                "diakrino_relevance_rank01": float(ranks[chosen]),
                "diakrino_relevance_nats": float(relevance_nats[chosen]),
                "label_entropy_nats": label_entropy_nats,
                "mean_redundancy_mi": redundancy,
                "mean_conditional_complementarity_mi": complementarity,
            }
        )
    return tuple(admitted), tuple(ledger)


def finalize_closeout_decision(
    arm: str,
    *,
    protected_core: Sequence[int],
    additions: Sequence[int],
    n_features: int,
    reason: str,
    diagnostics: Mapping[str, object] | None = None,
    addition_budget: int | None = None,
) -> AugmentationSlotDecision:
    """Seal retention, fallback, realized-budget, and output identity."""

    if arm not in {"protected_native_null_jmi", "protected_native_null_abstain"}:
        raise AugmentationSlotError(f"unsupported closeout arm: {arm!r}")
    core = tuple(dict.fromkeys(int(value) for value in protected_core))
    extras = tuple(dict.fromkeys(int(value) for value in additions))
    width = int(n_features)
    if not core or any(value < 0 or value >= width for value in (*core, *extras)):
        raise AugmentationSlotError("decision indices are empty, invalid, or out of range")
    if set(core) & set(extras):
        raise AugmentationSlotError("closeout additions overlap the protected core")
    budget = resolve_addition_budget(len(core), addition_budget)
    if len(extras) > budget:
        raise AugmentationSlotError("closeout additions exceed the dynamic budget")
    final = (*core, *extras)
    fallback = len(extras) == 0 and final == core
    return AugmentationSlotDecision(
        arm=arm,
        protected_core=core,
        additions=extras,
        final=final,
        addition_budget=budget,
        realized_additions=len(extras),
        abstained=len(extras) == 0,
        fallback_exact=fallback,
        reason=str(reason),
        diagnostics=dict(diagnostics or {}),
    )
