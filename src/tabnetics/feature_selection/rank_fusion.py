"""Aggregate completed, training-only rankings and incomplete selection schedules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _fraction(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
    ):
        raise ValueError(f"Expected finite {name}")
    return Fraction(str(value))


def _names(ids):
    if not ids or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Expected nonempty string identifiers")


def _indices(columns, width):
    if isinstance(columns, (set, frozenset, str)) or np.ma.isMaskedArray(columns):
        raise ValueError("Expected an ordered list of column indices")
    seen = set()
    for i in columns:
        if (
            isinstance(i, bool)
            or not isinstance(i, Integral)
            or not 0 <= i < width
            or i in seen
        ):
            raise ValueError("Expected distinct in-range integer column indices")
        seen.add(i)
        yield int(i)


@dataclass(frozen=True)
class RankFusion:
    """Positive-score columns in decision order and their full-width scores."""

    order: np.ndarray
    scores: np.ndarray
    coverage: dict


def family_rank_fusion(
    rankings: Mapping[str, Sequence[int] | Mapping[int, int] | None],
    families: Mapping[str, str],
    *,
    n_features: int,
    weights: Mapping[str, Real] | None = None,
    offset: Real = 1,
) -> RankFusion:
    """Sum the best reciprocal rank in each declared family.

    A ballot is a strict list of column positions or a mapping of column to
    one-based rank (ties allowed). Missing or failed runs have no contribution.
    Comparisons use exact rational scores with decimal inputs. The returned
    float scores are for reporting. Equal scores prefer lower column IDs.
    """
    width = _positive_integer(n_features, "n_features")
    c = _fraction(offset, "offset")
    _names(families)
    _names(families.values())
    if c <= 0 or set(rankings) - set(families):
        raise ValueError("Require positive offset and a declared family for each run")
    groups = sorted(set(families.values()))
    if weights is None:
        weights = dict.fromkeys(groups, 1)
    if set(weights) != set(groups):
        raise ValueError("Expected exactly one weight per declared family")
    best = {key: {} for key in groups}
    missing = []
    for name, family in families.items():
        ballot = rankings.get(name)
        if ballot is None:
            missing.append(name)
            continue
        for pos, index in enumerate(_indices(ballot, width), 1):
            rank = ballot[index] if isinstance(ballot, Mapping) else pos
            rank = _positive_integer(rank, "rank")
            if rank > width:
                raise ValueError("Rank exceeds input width")
            best[family][index] = min(rank, best[family].get(index, rank))
    total = {}
    observed = {}
    for family, ranks in best.items():
        weight = _fraction(weights[family], "weight")
        if weight < 0:
            raise ValueError("Expected nonnegative family weights")
        observed[family] = len(ranks)
        if weight:
            for index, rank in ranks.items():
                total[index] = total.get(index, 0) + weight / (c + rank)
    order = np.asarray(sorted(total, key=lambda i: (-total[i], i)), dtype=int)
    scores = np.zeros(width)
    for index, score in total.items():
        scores[index] = float(score)
    return RankFusion(
        order,
        scores,
        {
            "declared": len(families),
            "completed": len(families) - len(missing),
            "missing": sorted(missing),
            "family_columns": observed,
        },
    )


@dataclass(frozen=True)
class SelectionConsensus:
    """Column counts and three disjoint masks for an explicit schedule."""

    counts: np.ndarray
    missing: tuple[str, ...]
    accepted: np.ndarray
    rejected: np.ndarray
    unresolved: np.ndarray


def selection_consensus(
    schedule: Sequence[str],
    outcomes: Mapping[str, Sequence[int] | None],
    *,
    n_features: int,
    threshold: Real,
) -> SelectionConsensus:
    """Bound inclusion frequency over every completion of failed runs.

    Keep one final outcome per scheduled ID. An empty list is a completed
    selection of no features. A missing ID or None denotes failure.
    """
    width = _positive_integer(n_features, "n_features")
    tau = _fraction(threshold, "threshold")
    ids = tuple(schedule)
    _names(ids)
    if (
        isinstance(schedule, str)
        or len(set(ids)) != len(ids)
        or set(outcomes) - set(ids)
    ):
        raise ValueError("Expected distinct scheduled IDs and no extra outcomes")
    if not 0 <= tau <= 1:
        raise ValueError("Expected threshold in [0, 1]")
    counts = np.zeros(width, dtype=int)
    missing = []
    for name in ids:
        result = outcomes.get(name)
        if result is None:
            missing.append(name)
        else:
            counts[list(_indices(result, width))] += 1
    needed = -(-len(ids) * tau.numerator // tau.denominator)
    accepted = counts >= needed
    rejected = counts + len(missing) < needed
    return SelectionConsensus(
        counts, tuple(missing), accepted, rejected, ~(accepted | rejected)
    )


def _family_candidate(source_candidates, width, target, cap, declared):
    """Adapt eligible selected columns on the current fold to the MNPO contract."""
    from scipy.stats import rankdata

    from .registry import METHOD_REGISTRY

    ballots = {}
    families = {}
    for name in source_candidates if declared is None else declared:
        spec = METHOD_REGISTRY.get(name)
        families[name] = spec.paradigm if spec else name
    for name, result in source_candidates.items():
        indices = np.asarray(
            list(_indices(result["selected_indices"], width)), dtype=int
        )
        values = np.asarray(result["score_vector"], dtype=float)
        if values.shape != (width,) or not np.isfinite(values[indices]).all():
            raise ValueError("Invalid selector score vector")
        ranks = rankdata(-values[indices], method="min")
        ballots[name] = {
            i: int(r) for i, r in zip(indices, ranks, strict=True) if r <= cap
        }
    result = family_rank_fusion(ballots, families, n_features=width)
    selected = result.order[:target]
    if not len(selected):
        return None
    # Fixed scaling independent of the number of methods per family.
    scores = result.scores * (2 / len(set(families.values())))
    method = "rank_aggregate_family_rrf"
    return method, {
        "selected_indices": selected,
        "score_vector": scores,
        "runtime_sec": 0.0,
        "method_result": {
            "method": method,
            "rank_aggregation_mode": "family_rrf",
            "rank_aggregation_n_methods": len(ballots),
            "rank_aggregation_rank_cap": cap,
            "rank_aggregation_source_methods": sorted(ballots),
            "families": families,
            "coverage": result.coverage,
            "scores": {int(i): float(scores[i]) for i in selected},
            "selected_indices": selected,
        },
    }
