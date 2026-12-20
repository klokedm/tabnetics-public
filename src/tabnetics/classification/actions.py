"""Explicit decision costs, review budgets and ordered binary actions."""

from __future__ import annotations

import numpy as np

from tabnetics.core._checks import count, number, real_array
from tabnetics.core.rank_geometry import classification_labels


def common_action(lower, upper, *, costs):
    """Action minimizing expected cost at both endpoints, or -1 to defer.

    Supply costs[action, true class] for an ordered roster of actions.
    Stable lowest-index tie handling is applied to the common minimizers.
    """
    lo = real_array(lower, "probability lower bounds")
    hi = real_array(upper, "probability upper bounds", shape=lo.shape)
    table = real_array(costs, "action costs", 2)
    if table.shape[1] != 2 or lo.min() < 0 or hi.max() > 1 or np.any(lo > hi):
        raise ValueError("Expected binary class costs and valid probability intervals")

    def winners(p):
        r = (1 - p[:, None]) * table[:, 0] + p[:, None] * table[:, 1]
        return r == r.min(axis=1, keepdims=True)

    matches = winners(lo) & winners(hi)
    return np.where(matches.any(axis=1), matches.argmax(axis=1), -1)


def rejection_region(
    *,
    false_positive: float,
    false_negative: float,
    width: float | None = None,
    cost: float | None = None,
) -> dict:
    """Return a strictly preferred open rejection interval or None on ties."""
    a = number(false_positive, "false_positive", 0)
    b = number(false_negative, "false_negative", 0)
    if min(a, b) == 0 or (width is None) == (cost is None):
        raise ValueError("Give positive error costs and exactly one of width or cost")
    pivot = min(a, b) / (1 + min(a, b) / max(a, b))
    if cost is None:
        w = number(width, "width", 0, 1)
        if w in (0, 1):
            raise ValueError("Require a width strictly inside (0,1)")
        c = (1 - w) * pivot
    else:
        c = number(cost, "cost", 0)
    if c <= 0:
        raise ValueError("Require positive rejection cost")
    region = (c / b, 1 - c / a) if c < pivot else None
    return {"cost": c, "interval": region}


def allocate_reviews(ordinary_cost, review_cost, *, slots: int) -> dict:
    """Select a finite batch with equal slot cost. Costs include review error."""
    base = real_array(ordinary_cost, "ordinary expected cost")
    review = real_array(review_cost, "review expected cost", shape=base.shape)
    k = count(slots, "slots", 0)
    gain = base - review
    order = np.argsort(-gain, kind="stable")
    selected = order[gain[order] > 0][:k]
    take = np.zeros(len(base), dtype=bool)
    take[selected] = True
    price = float(gain[~take].max(initial=0.0))
    return {
        "indices": selected,
        "shadow_price": price,
        "saving": float(gain[take].sum()),
    }


def measurement_value(probability, low_difference, high_difference, *, price: float):
    """Return expected value and strict purchase decisions for two actions.

    Inputs are training-model branch probabilities and conditional cost
    differences. The measurement must be available before acting.
    """
    p = real_array(probability, "branch probabilities")
    if p.min() < 0 or p.max() > 1:
        raise ValueError("Branch probabilities must be in [0,1]")
    a = (1 - p) * real_array(
        low_difference, "low outcome cost differences", shape=p.shape
    )
    b = p * real_array(high_difference, "high outcome cost differences", shape=p.shape)
    # Equivalent to half the Jensen gap, without cancellation on equal signs.
    value = np.where(
        np.signbit(a) == np.signbit(b), 0.0, np.minimum(np.abs(a), np.abs(b))
    )
    return value, value > number(price, "price", 0)


def switching_actions(
    advantage,
    *,
    timestamps,
    units,
    initial: int,
    threshold: float,
    maximum_gap: float | None = None,
) -> np.ndarray:
    """Hysteresis in observation order. Reset after a gap or change of unit.

    Positive advantage favors action 1. Units must be contiguous and times
    strictly increasing within a unit. The initial state precedes the first
    observation. Equality to either switching threshold keeps the old state.
    """
    score = real_array(advantage, "action advantage")
    time = real_array(timestamps, "ordered time", shape=score.shape)
    ids = classification_labels(units)
    h = number(threshold, "threshold", 0)
    initial = count(initial, "initial", 0, 1)
    gap = np.inf if maximum_gap is None else number(maximum_gap, "maximum_gap", 0)
    if ids.shape != score.shape or h == 0 or gap == 0:
        raise ValueError(
            "Require aligned units, a positive threshold and positive gaps"
        )
    seen = set()
    out = np.empty(len(score), dtype=np.int8)
    state = initial
    for i, unit in enumerate(ids):
        if i == 0 or unit != ids[i - 1]:
            if unit in seen:
                raise ValueError("Unit rows must be contiguous")
            seen.add(unit)
            state = initial
        elif time[i] <= time[i - 1]:
            raise ValueError("Expected strictly increasing timestamps")
        elif time[i] - time[i - 1] > gap:
            state = initial
        if score[i] > h:
            state = 1
        elif score[i] < -h:
            state = 0
        out[i] = state
    return out
