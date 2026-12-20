"""Opt-in feature-budget rules for matched training views."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from tabnetics.core._checks import number, real_array


def priced_view(
    losses: Mapping[str, float],
    costs: Mapping[str, float],
    *,
    price: float,
    maximum_price: float | None = None,
) -> tuple[str, dict]:
    """Minimize training loss plus price times cost, reporting the lower envelope.

    Losses and costs must use identical keys and common measurement units.
    Intervals are closed, so coincident and tied lines remain visible.
    """
    price = number(price, "price", 0)
    upper = (
        np.inf
        if maximum_price is None
        else number(maximum_price, "maximum_price", price)
    )
    if not losses or losses.keys() != costs.keys():
        raise ValueError("Provide one measured cost per eligible view")
    a = {name: number(v, "loss") for name, v in losses.items()}
    c = {name: number(v, "cost", 0) for name, v in costs.items()}
    envelope = {}
    for i, left in a.items():
        lo, hi = 0.0, upper
        for j, right in a.items():
            slope = c[i] - c[j]
            if slope == 0:
                if left > right:
                    hi = -1.0
                    break
            elif slope > 0:
                hi = min(hi, (right - left) / slope)
            else:
                lo = max(lo, (right - left) / slope)
        if lo <= hi:
            envelope[i] = (lo, None if np.isinf(hi) else hi)
    selected = min(a, key=lambda i: (a[i] + price * c[i], c[i], i))
    return selected, {"price": price, "cost": c[selected], "envelope": envelope}


def view_interaction(loss, *, radii) -> dict:
    """Contrast two classifiers' full-minus-reduced losses with a 2×2 error box."""
    a = real_array(loss, "matched loss table", 2, shape=(2, 2))
    r = real_array(radii, "nonnegative error radii", 2, shape=a.shape)
    if r.min() < 0:
        raise ValueError("Error radii must be nonnegative")
    contrast = float((a[0, 0] - a[0, 1]) - (a[1, 0] - a[1, 1]))
    bound = float(r.sum())
    return {
        "contrast": contrast,
        "lower": contrast - bound,
        "upper": contrast + bound,
        "direction": int(np.sign(contrast)) if abs(contrast) > bound else 0,
    }


def omission_margin(gains, *, margin: float = 0.0) -> dict:
    """Require the cut to beat full input after each single-source omission."""
    g = real_array(gains, "source gains")
    margin = number(margin, "margin", 0)
    if len(g) < 2:
        raise ValueError("Need at least two matched sources")
    index = int(np.argmax(g))
    lowest = float(np.delete(g, index).mean())
    return {"admit": lowest > margin, "omitted": index, "minimum_gain": lowest}


@dataclass(frozen=True)
class BudgetLottery:
    """Randomize once per independent serving unit, only where the contract permits."""

    wide_probability: float
    maximum_expected_regret: float

    def draw(self, *, rng: np.random.Generator) -> bool:
        """True means use the wider model. Record the seed or realized choice."""
        return bool(rng.random() < self.wide_probability)


def minimax_budget(loss) -> BudgetLottery:
    """Fit narrow/wide allocation to two training regimes with opposite preferences."""
    costs = real_array(loss, "regime by width table", 2, shape=(2, 2))
    delta = costs[:, 1] - costs[:, 0]
    a, b = float(delta.max()), float(-delta.min())
    if min(a, b) <= 0:
        raise ValueError("Two strictly opposing regimes required")
    t = b / (a + b)
    return BudgetLottery(t, a * t)


def compensate_channel(retained, dropped, *, coefficient: float) -> dict:
    """Absorb one omitted linear term, adjusting a retained slope and the intercept.

    Returns the mean squared score change on this training matrix. This
    prioritizes refits and gives no bound on accuracy after retraining.
    """
    x = real_array(retained, "retained channel")
    y = real_array(dropped, "dropped channel", shape=x.shape)
    w = number(coefficient, "coefficient")
    u, v = x - x.mean(), y - y.mean()
    slope = float(w * (u @ v) / (u @ u)) if np.any(u) else 0.0
    err = w * v - slope * u
    return {
        "slope_change": slope,
        "intercept_change": float(w * y.mean() - slope * x.mean()),
        "residual_mse": float(err @ err / len(u)),
    }
