"""Opt-in blends fitted on complete out-of-fold (OOF) probabilities.

Columns use the same declared class order throughout. The caller owns protected
OOF construction and capability checks. A missing input at fit is always an
error. Optional specialist outages apply only to a declared serving contract.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, product
from math import fsum
from typing import Literal

import numpy as np

from tabnetics.core._checks import (
    class_codes,
    count,
    number,
    probabilities,
    real_array,
    unit_mass,
)

from .stacking_weights import solve_simplex_weights


def protect_margin(reference, proposed, *, min_margin: float, reference_weight: float):
    """Keep the reference winner above a declared gap. Else use the proposal."""
    base = probabilities(reference)
    other = probabilities(proposed, shape=base.shape)
    m = number(min_margin, "min_margin", 0, 1)
    rho = number(reference_weight, "reference_weight", 0, 1)
    if rho <= 1 / (1 + m):
        raise ValueError("Reference weight must strictly protect the margin")
    top = np.partition(base, -2, axis=1)[:, -2:]
    keep = top[:, 1] - top[:, 0] >= m
    mixed = other.copy()
    mixed[keep] = rho * base[keep] + (1 - rho) * other[keep]
    # Do not let a rounded tie overturn the reference on a protected row.
    changed = keep & (mixed.argmax(axis=1) != base.argmax(axis=1))
    mixed[changed] = base[changed]
    return mixed


def _predictions(matrices: Mapping[str, object], names, *, classes=None):
    if not names or len(set(names)) != len(names) or set(names) != matrices.keys():
        raise ValueError("Need one complete probability matrix per named member")
    base = probabilities(matrices[names[0]])
    if classes is not None and base.shape[1] != classes:
        raise ValueError("Unexpected class count")
    return np.stack(
        [probabilities(matrices[n], shape=base.shape) for n in names], axis=1
    )


def _record_names(names):
    if (
        not isinstance(names, (list, tuple))
        or not names
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Expected distinct nonempty member names")
    return tuple(names)


def _record_weights(weights, size):
    if not isinstance(weights, (list, tuple)) or len(weights) != size:
        raise ValueError("Expected one weight per member")
    return tuple(number(w, "blend weight", 0, 1) for w in weights)


def _atoms(p, gram):
    """Attain the signed triangle bound by a feasible distribution over masks.

    Follows Gupte et al., doi:10.1016/j.disopt.2020.100569. The only
    non-marginal terms of the squared loss are the three pair inner products.
    """
    pairs = ((0, 1), (0, 2), (1, 2))
    for flips in product((0, 1), repeat=3):
        price = [gram[i, j] * (1 if flips[i] == flips[j] else -1) for i, j in pairs]
        if min(price) >= 0 or max(price) <= 0:
            break
    q = np.where(flips, 1 - p, p)
    if min(price) >= 0:
        both = [min(q[i], q[j]) for i, j in pairs]
        triple = min(q)
    else:
        both = [max(0.0, q[i] + q[j] - 1) for i, j in pairs]
        triple = max(0.0, sum(q) - 2)
        both[int(np.argmax(price))] += max(0.0, sum(q) - 1 + triple - sum(both))
    a, b, c = q
    ab, ac, bc = both
    # Bit order 000, 001, ..., 111. Undo any marginal complements.
    masses = np.array(
        [
            1 - a - b - c + sum(both) - triple,
            c - ac - bc + triple,
            b - ab - bc + triple,
            bc - triple,
            a - ab - ac + triple,
            ac - triple,
            ab - triple,
            triple,
        ]
    )
    return masses[np.arange(8) ^ (4 * flips[0] + 2 * flips[1] + flips[2])]


def _law(p, gram, dependence, joint):
    n = len(p)
    states = np.array(list(product((0, 1), repeat=n)))
    if dependence == "independent":
        raw = np.where(states, p, 1 - p).prod(axis=1)
    elif n == 2 and dependence in ("fixed", "worst"):
        p1, p2 = p
        lo, hi = max(0.0, p1 + p2 - 1), min(p1, p2)
        if dependence == "fixed":
            overlap = number(joint, "joint availability", lo, hi)
        else:
            overlap = hi if gram[0, 1] >= 0 else lo
        raw = np.array([1 - p1 - p2 + overlap, p2 - overlap, p1 - overlap, overlap])
    elif n == 3 and dependence == "worst":
        raw = _atoms(p, gram)
    else:
        raise ValueError(
            "Use two or three specialists and a compatible dependence rule"
        )
    if raw.min() < -1e-12:
        raise ArithmeticError("Infeasible joint availability table")
    mass = raw.clip(min=0.0)
    mass /= mass.sum()
    if not np.allclose(mass @ states, p, atol=1e-12, rtol=0):
        raise ArithmeticError("Joint availability table changed a marginal")
    return states, mass


def availability_risk(
    backup_error,
    corrections,
    availability,
    *,
    dependence: Literal["worst", "independent", "fixed"] = "worst",
    joint=None,
) -> dict:
    """Squared risk of a shared mask for two or three weighted specialist corrections.

    Supply flattened coordinates scaled by square roots of any row and class
    weights. For two switches, fixed dependence requires their joint uptime.
    A single mask distribution cannot represent outcome-dependent missingness.
    """
    e = real_array(backup_error, "backup error")
    p = real_array(availability, "availability")
    if len(p) not in (2, 3) or p.min() < 0 or p.max() > 1:
        raise ValueError("Expected two or three declared uptimes in [0,1]")
    if joint is not None and dependence != "fixed":
        raise ValueError("Specify joint availability only with fixed dependence")
    d = real_array(corrections, "specialist corrections", 2, shape=(len(p), len(e)))
    states, mass = _law(p, d @ d.T, dependence, joint)
    risk = float(mass @ np.square(e + states @ d).sum(axis=1))
    if not np.isfinite(risk):
        raise ValueError("Rescale the input errors")
    return {"risk": risk, "masks": states.tolist(), "mass": mass.tolist()}


@dataclass(frozen=True)
class SpecialistBlend:
    """Replay a fitted blend. Only listed specialists can declare an outage."""

    backup: str
    specialists: tuple[str, ...]
    weights: tuple[float, ...]
    classes: int
    stress_loss: float

    def __post_init__(self):
        names = _record_names(self.specialists)
        _record_names((self.backup, *names))
        if len(names) not in (2, 3):
            raise ValueError("Expected two or three specialists")
        weights = _record_weights(self.weights, len(names))
        if fsum(weights) > 1 + 1e-14:
            raise ValueError("Specialist weights exceed unit mass")
        count(self.classes, "classes", 2)
        number(self.stress_loss, "stress loss", 0)
        object.__setattr__(self, "specialists", names)
        object.__setattr__(self, "weights", weights)

    def predict_proba(
        self, matrices: Mapping[str, object], *, unavailable: tuple[str, ...] = ()
    ):
        """Explicitly transfer unavailable specialist mass to the required backup."""
        if not isinstance(unavailable, (list, tuple)):
            raise TypeError("Supply a sequence of unavailable specialists")
        missing = set(_record_names(unavailable)) if unavailable else set()
        if not missing.issubset(self.specialists):
            raise ValueError("Unknown or required member in outage declaration")
        names = [self.backup, *[n for n in self.specialists if n not in missing]]
        p = _predictions(matrices, names, classes=self.classes)
        w = [
            v
            for n, v in zip(self.specialists, self.weights, strict=True)
            if n not in missing
        ]
        total = fsum(w)
        # Rounding a grid point with no remaining backup mass can add an ulp.
        mix = [max(0.0, 1 - total), *w]
        result = np.einsum("nmc,m->nc", p, mix) / max(1.0, total)
        return result.clip(0, 1)


def fit_specialist_blend(
    oof: Mapping[str, object],
    y_indices,
    *,
    backup: str,
    availability: Mapping[str, float],
    dependence="worst",
    joint=None,
    steps: int = 8,
    sample_weight=None,
) -> SpecialistBlend:
    """Minimize stressed OOF Brier loss over a grid, including the backup alone.

    This opt-in assumes every subset of the two or three specialists may
    legally be absent. All members must score every training row. Grid work
    is O(steps**3) or less after one Gram calculation.
    """
    names = tuple(sorted(availability))
    if backup in names or len(names) not in (2, 3):
        raise ValueError("Declare two or three optional members besides the backup")
    p = _predictions(oof, (backup, *names))
    y = class_codes(y_indices, p[:, 0].shape)
    steps = count(steps, "steps", 1, 32)
    weights = np.sqrt(unit_mass(sample_weight, len(y)))[:, None]
    e = p[:, 0].copy()
    e[np.arange(len(y)), y] -= 1
    e = (e * weights).ravel()
    d = np.array(
        [((p[:, i] - p[:, 0]) * weights).ravel() for i in range(1, len(names) + 1)]
    )
    marginal = np.array([number(availability[n], "availability", 0, 1) for n in names])
    if joint is not None and dependence != "fixed":
        raise ValueError("Use joint only for a fixed two-specialist table")
    gram, linear, base = d @ d.T, 2 * (d @ e), float(e @ e)
    # The worst law depends on relative magnitudes of pair coefficients.
    # Cache only the states, never the optimum across changes in weights.
    best = None
    for cuts in combinations(range(steps + len(names)), len(names)):
        units = np.diff((-1, *cuts)) - 1
        w = units / steps
        states, mass = _law(marginal, gram * np.outer(w, w), dependence, joint)
        v = states * w
        risk = float(base + mass @ (v @ linear + np.sum((v @ gram) * v, axis=1)))
        candidate = (risk, int(units.sum()), tuple(w.tolist()))
        if best is None or candidate < best:
            best = candidate
    if best[0] < -1e-12 or not np.isfinite(best[0]):
        raise ArithmeticError("Invalid stressed loss")
    return SpecialistBlend(backup, names, best[2], p.shape[2], max(0.0, best[0]))


@dataclass(frozen=True)
class FamilyBlend:
    """Within-family budgets followed by fitted or equal family mass."""

    names: tuple[str, ...]
    weights: tuple[float, ...]
    classes: int
    within: float
    between: float
    training_loss: float

    def __post_init__(self):
        names = _record_names(self.names)
        weights = _record_weights(self.weights, len(names))
        if abs(fsum(weights) - 1) > 1e-14:
            raise ValueError("Family weights must have unit mass")
        count(self.classes, "classes", 2)
        for value in (self.within, self.between, self.training_loss):
            number(value, "loss or dispersion", 0)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "weights", weights)

    def predict_proba(self, matrices):
        p = _predictions(matrices, self.names, classes=self.classes)
        return np.einsum("nmc,m->nc", p, self.weights).clip(0, 1)


def fit_family_blend(
    oof, y_indices, *, families, member_mass=None, sample_weight=None, loss_band=0.0
) -> FamilyBlend:
    """Compare equal-family and simplex fits by Brier loss and dispersion.

    Use between-family dispersion to break ties within the declared loss band.
    Splitting a duplicated member's previous mass preserves its family mean.
    """
    names = tuple(sorted(families))
    p = _predictions(oof, names)
    y = class_codes(y_indices, p[:, 0].shape)
    band = number(loss_band, "loss_band", 0)
    w = unit_mass(sample_weight, len(y))
    groups = sorted(set(families.values()))
    if member_mass is not None and member_mass.keys() != families.keys():
        raise ValueError("Expected mass for every member")
    rows = np.zeros((len(groups), len(names)))
    for i, group in enumerate(groups):
        idx = [j for j, n in enumerate(names) if families[n] == group]
        mass = None if member_mass is None else [member_mass[names[j]] for j in idx]
        rows[i, idx] = unit_mass(mass, len(idx))
    means = np.einsum("gm,nmc->ngc", rows, p)
    candidates = [np.full(len(groups), 1 / len(groups))]
    if len(groups) > 1:
        fit = solve_simplex_weights(means, y, sample_weight=w)
        if not fit.success:
            raise ValueError(f"Unable to fit family weights: {fit.reason}")
        candidates.append(np.array(fit.weights))
    results = []
    for q in candidates:
        v = q @ rows
        center = np.einsum("ngc,g->nc", means, q)
        between = float(w @ (np.square(means - center[:, None, :]).sum(axis=2) @ q))
        within = 0.0
        for i in range(len(groups)):
            idx = np.flatnonzero(rows[i])
            within += q[i] * (
                w
                @ (
                    np.square(p[:, idx] - means[:, i : i + 1]).sum(axis=2)
                    @ rows[i, idx]
                )
            )
        center[np.arange(len(y)), y] -= 1
        loss = float(w @ np.square(center).sum(axis=1))
        results.append(
            FamilyBlend(
                names, tuple(v.tolist()), p.shape[2], float(within), between, loss
            )
        )
    limit = min(r.training_loss for r in results) + band
    return max(
        (r for r in results if r.training_loss <= limit),
        key=lambda r: (r.between, -r.training_loss),
    )


@dataclass(frozen=True)
class PairCorrection:
    """Conditional probabilities keyed by ordered, disjoint class-index pairs."""

    classes: int
    pairs: tuple[tuple[int, int], ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        classes = count(self.classes, "classes", 2)
        if not isinstance(self.pairs, (list, tuple)) or not self.pairs:
            raise ValueError("Expected at least one pair")
        pairs = []
        seen = set()
        for pair in self.pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Expected ordered class pairs")
            i, j = (count(v, "class", high=classes - 1) for v in pair)
            if i == j or i in seen or j in seen:
                raise ValueError("Use disjoint class pairs")
            seen.update((i, j))
            pairs.append((i, j))
        object.__setattr__(self, "pairs", tuple(pairs))
        object.__setattr__(self, "weights", _record_weights(self.weights, len(pairs)))

    def predict_proba(self, reference, conditional):
        base = probabilities(reference).copy()
        if base.shape[1] != self.classes or set(self.pairs) != conditional.keys():
            raise ValueError("Expected the fitted class order and ordered pairs")
        for (i, j), weight in zip(self.pairs, self.weights, strict=True):
            q = _conditional(conditional[i, j], len(base))
            mass = base[:, i] + base[:, j]
            # Keep interpolation inside the feasible interval even at a
            # rounded endpoint. Subtraction must not create negative mass.
            first = (1 - weight) * base[:, i] + weight * mass * q
            base[:, i] = np.clip(first, np.maximum(0, mass - 1), np.minimum(1, mass))
            base[:, j] = mass - base[:, i]
        return base


def _conditional(values, n):
    q = real_array(values, "conditional class probabilities", shape=(n,))
    if q.min() < 0 or q.max() > 1:
        raise ValueError("Expected probabilities in [0,1]")
    return q


def fit_pair_correction(
    reference, y_indices, conditional, *, sample_weight=None
) -> PairCorrection:
    """Fit bounded Brier corrections on training-only confusion pairs.

    The conditional probability is for the first class of each declared
    pair. Callers must align and freeze class order before fitting.
    """
    base = probabilities(reference)
    y = class_codes(y_indices, base.shape)
    w = unit_mass(sample_weight, len(y))
    used = set()
    fitted = []
    if not conditional:
        raise ValueError("Supply at least one pair")
    for (i, j), values in conditional.items():
        count(i, "class", high=base.shape[1] - 1)
        count(j, "class", high=base.shape[1] - 1)
        if i == j or i in used or j in used:
            raise ValueError("Use disjoint class pairs")
        used.update((i, j))
        q = _conditional(values, len(base))
        delta = (base[:, i] + base[:, j]) * q - base[:, i]
        residual = (base[:, i] - (y == i)) - (base[:, j] - (y == j))
        norm = 2 * float(w @ np.square(delta))
        fit = -float(w @ (delta * residual)) / norm if norm else 0.0
        fitted.append(float(np.clip(fit, 0, 1)))
    return PairCorrection(base.shape[1], tuple(conditional), tuple(fitted))
