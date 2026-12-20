"""Selection rules on aligned, complete training scores and their limitations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from tabnetics.core._checks import number, real_array, unit_mass
from tabnetics.core.rank_geometry import classification_labels

from .view_budget import omission_margin, priced_view


def transported_gain(gains, *, moved_mass, weights=None) -> float:
    """Lower bound on mean gain after moving mass *among the observed sources*."""
    g = real_array(gains, "matched gains")
    budget = number(moved_mass, "moved_mass", 0, 1)
    if len(g) < 2:
        raise ValueError("Need at least two sources")
    return float(unit_mass(weights, len(g)) @ g - budget * np.ptp(g))


def triangle_choice(
    scores: Mapping[str, object], *, reference: str, max_cycle_fraction: float
) -> tuple[str, dict]:
    """Compare three finalists by signed wins on the same training units.

    Use the reference on excessive cycle energy or when there is no unique
    leader. A tied unit contributes zero to the corresponding signed edge.
    """
    limit = number(max_cycle_fraction, "max_cycle_fraction", 0, 1)
    if len(scores) != 3 or reference not in scores:
        raise ValueError(
            "A reference and exactly two eligible challengers are required"
        )
    names = sorted(scores)
    first = real_array(scores[names[0]], "training scores")
    a, b, c = (
        real_array(scores[name], "training scores", shape=first.shape) for name in names
    )
    edges = np.array([np.sign(a - b).sum(), np.sign(b - c).sum(), np.sign(c - a).sum()])
    # The divergence of the cyclic residual is zero. Integer win counts
    # preserve exact ties in the potentials without roundoff in the division.
    divergence = edges - np.roll(edges, 1)
    fraction = float(edges.sum() ** 2 / (3 * (edges @ edges))) if edges.any() else 0.0
    leaders = np.flatnonzero(divergence == divergence.max())
    reason = "cycle" if fraction > limit else "tie" if len(leaders) > 1 else None
    winner = reference if reason else names[leaders[0]]
    return winner, {
        "finalists": names,
        "edges": (edges / len(first)).tolist(),
        "cycle_fraction": fraction,
        "reason": reason,
        "potentials": (divergence / (3 * len(first))).tolist(),
    }


def plateau_choice(parameters, losses) -> tuple[int, dict]:
    """Choose a center by the worst neighbor on a symmetric log grid.

    Only convex triples qualify. The bound applies to each local quadratic
    interpolant, with no assertion about an unmeasured loss function.
    """
    x = real_array(parameters, "parameters")
    y = real_array(losses, "training losses", shape=x.shape)
    if len(x) < 3 or x.min() <= 0 or np.any(np.diff(x) <= 0):
        raise ValueError("Need increasing positive parameters and both neighbors")
    steps = np.diff(np.log(x))
    if not np.allclose(steps, steps[0], rtol=1e-8, atol=0):
        raise ValueError("Use a symmetric logarithmic grid")
    bounds = {}
    for i in range(1, len(x) - 1):
        left, right = float(y[i - 1]), float(y[i + 1])
        if (left + right) / 2 >= y[i]:
            bounds[i] = max(left, right)
    if not bounds:
        raise ValueError("No convex center has measured neighbors")
    winner = min(bounds, key=lambda i: (bounds[i], y[i], x[i]))
    return winner, {
        "parameter": float(x[winner]),
        "loss_ceiling": bounds[winner],
        "eligible_indices": list(bounds),
    }


def outage_gain(gain: float, *, fallback_penalty: float, outage_rate: float) -> dict:
    """Stress a qualified fallback with a fixed, nonnegative additional penalty."""
    g = number(gain, "gain")
    d = number(fallback_penalty, "fallback_penalty", 0)
    p = number(outage_rate, "outage_rate", 0, 1)
    threshold = g / (d + g) if g > 0 else 0.0
    return {
        "expected_gain": (1 - p) * g - p * d,
        "break_even": threshold,
        "admit": p < threshold,
    }


def switching_gap(loss_a, loss_b, *, gate_cost: float = 0.0) -> dict:
    """Training-only headroom for investigating a gate on another split.

    The retrospective switcher cannot supply a serving decision.
    """
    a = real_array(loss_a, "first loss")
    b = real_array(loss_b, "second loss", shape=a.shape)
    cost = number(gate_cost, "gate_cost", 0)
    d = a - b
    gap = float(min(np.maximum(d, 0).sum(), np.maximum(-d, 0).sum()) / len(d))
    return {"headroom": gap, "worth_testing": gap > cost}


@dataclass(frozen=True)
class ComparisonRule:
    """A single explicit, training-only decision in JointViewClassifier.

    Source rules require source-protected groups, with every class present in
    each source. Outage penalties must already include the cost of serving a
    permitted fallback. They do not relax fit or prediction requirements.
    """

    kind: Literal["source_shift", "cycle", "outage", "column_price", "omit_source"]
    reference: str = "lr/full"
    moved_mass: float = 0.1
    max_cycle_fraction: float = 0.1
    outage_rate: float | None = None
    fallback_penalty: float | None = None
    column_price: float | None = None
    margin: float = 0.0

    def choose(self, scores, probabilities, codes, *, source_ids=None, widths=None):
        """Use only the eligible candidates supplied by the existing OOF search."""
        ref = self.reference
        if ref not in scores:
            raise ValueError("The fixed reference must have complete predictions")
        means = {name: float(np.mean(v)) for name, v in scores.items()}
        others = sorted(
            (name for name in scores if name != ref),
            key=lambda name: (-means[name], name),
        )
        if self.kind == "cycle":
            if len(others) < 2:
                return ref, {"reason": "too_few_finalists"}
            return triangle_choice(
                {name: scores[name] for name in [ref, *others[:2]]},
                reference=ref,
                max_cycle_fraction=self.max_cycle_fraction,
            )
        if self.kind == "column_price":
            if widths is None:
                raise ValueError("Column pricing requires measured view widths")
            return priced_view(
                {k: 1 - v for k, v in means.items()}, widths, price=self.column_price
            )
        gains = {ref: 0.0}
        if self.kind == "outage":
            number(self.outage_rate, "outage_rate", 0, 1)
            number(self.fallback_penalty, "fallback_penalty", 0)
            for name in others:
                decision = outage_gain(
                    means[name] - means[ref],
                    fallback_penalty=self.fallback_penalty,
                    outage_rate=self.outage_rate,
                )
                if decision["admit"]:
                    gains[name] = decision["expected_gain"]
        elif self.kind in ("source_shift", "omit_source"):
            if source_ids is None:
                raise ValueError("Provide source-protected groups")
            source = classification_labels(source_ids)
            if source.shape != codes.shape:
                raise ValueError("Supply the aligned training sources")
            _, group = np.unique(source, return_inverse=True)
            n = int(group.max()) + 1
            if n < 2:
                raise ValueError("Need at least two sources")
            size = probabilities[ref].shape[1]
            cells = group * size + codes.astype(int)
            counts = np.bincount(cells, minlength=n * size)
            if not counts.all():
                raise ValueError(
                    "Each source needs every class for source-balanced comparisons"
                )
            weight = 1 / (size * counts[cells])

            def utility(name):
                correct = probabilities[name].argmax(axis=1) == codes
                return np.bincount(group, weights=weight * correct)

            base = utility(ref)
            for name in others:
                delta = utility(name) - base
                if self.kind == "source_shift":
                    gains[name] = transported_gain(delta, moved_mass=self.moved_mass)
                elif name.partition("/")[0] == ref.partition("/")[0] and ref.endswith(
                    "/full"
                ):
                    gains[name] = omission_margin(delta)["minimum_gain"]
            if self.kind == "omit_source" and not ref.endswith("/full"):
                raise ValueError(
                    "Single-source omission requires a full reference view"
                )
        else:
            raise ValueError("Unknown comparison rule")
        winner = max(gains, key=gains.get)
        if gains[winner] <= number(self.margin, "margin", 0):
            winner = ref
        return winner, {
            "training_gain": gains,
            "reason": "reference" if winner == ref else None,
        }
