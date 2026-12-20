"""Group concentration controls for a two-dimensional donor read."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import hypot, isfinite

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class DonorCap:
    """Limit a coalition's share after other groups leave.

    prior is a fixed external prediction independent of the deletable donors.
    Methods are constant, affine, pointwise or polygon. Polygon uses a fixed
    slope on unit-disk coordinates and rationally bounds its required intercept.
    """

    limit: float
    prior: float
    coalition: int = 1
    deletions: int = 0
    method: str = "constant"
    resolution: int = 16
    slope: tuple[float, float] = (0.0, 0.0)

    def validate(self, n):
        if not (0 < self.limit < 1 and isfinite(self.prior)):
            raise ValueError("Require a limit in (0,1) and finite independent prior")
        if (
            not isinstance(self.coalition, int)
            or not isinstance(self.deletions, int)
            or self.coalition < 1
            or self.deletions < 0
            or self.coalition + self.deletions > n
        ):
            raise ValueError(
                "Require enough positive-mass groups for the coalition and deletions"
            )
        if self.method not in {"constant", "affine", "pointwise", "polygon"}:
            raise ValueError("Unknown group reserve method")
        if len(self.slope) != 2 or not all(isfinite(a) for a in self.slope):
            raise ValueError("Require two finite slope coordinates")
        if self.method != "polygon" and any(self.slope):
            raise ValueError("A fixed slope requires the polygon method")
        if not isinstance(self.resolution, int) or self.resolution < 1:
            raise ValueError("Require positive integer resolution")


@dataclass(frozen=True)
class ReserveBounds:
    """Exact intercept bracket and feasible lower witness in unit coordinates."""

    lower: Fraction
    upper: Fraction
    witness: tuple[Fraction, Fraction]


def reserve_bounds(moments, radius, cap: DonorCap) -> ReserveBounds:
    """Bracket the least intercept for a fixed slope with 4 * resolution sorts.

    Each row is a group's total base mass and two mass-weighted direction sums.
    Pass integers or Fractions to avoid rounding inputs. Floating values denote
    their exact binary rationals. The bracket only certifies this input geometry.
    """
    cap.validate(len(moments))
    r, limit = Fraction(radius), Fraction(cap.limit)
    rows = [tuple(map(Fraction, row)) for row in moments]
    if not 0 <= r < 1 or any(m <= 0 or u * u + v * v > m * m for m, u, v in rows):
        raise ValueError("Require positive masses, disk moments and radius in [0,1)")
    k, s = cap.coalition, cap.deletions
    zx, zy = map(Fraction, cap.slope)

    def deficit(x, y):
        # Extrapolated masses may be negative. Prefix sizes remain fixed.
        masses = sorted((m + r * (x * u + y * v) for m, u, v in rows), reverse=True)
        return (
            max(0, (1 / limit - 1) * sum(masses[:k]) - sum(masses[k + s :]))
            - zx * x
            - zy * y
        )

    upper = Fraction(0)
    corner = (Fraction(0), Fraction(0))
    n = cap.resolution
    for i in range(n):
        low, high = Fraction(i, n), Fraction(i + 1, n)
        den = 1 + low * high
        for sx, sy in product((-1, 1), repeat=2):
            x = sx * (1 - low * high) / den
            y = sy * (low + high) / den
            value = deficit(x, y)
            if value > upper:
                upper, corner = value, (x, y)
    x, y = corner
    scale = (1 + x * x + y * y) / 2
    witness = (x / scale, y / scale)
    lower = deficit(*witness)
    if lower < 0:
        witness = (Fraction(0), Fraction(0))
        lower = deficit(*witness)
    return ReserveBounds(lower, upper, witness)


def _planes(rows, cap):
    """Return deficit planes active on the rim, including nonnegativity."""
    k, s = cap.coalition, cap.deletions
    total = rows.sum(axis=0)
    if k == 1 and s == 0:
        return np.vstack((np.zeros(3), rows / cap.limit - total))

    angles = [0.0, 2 * np.pi]
    for i, j in combinations(range(len(rows)), 2):
        intercept, x, y = rows[i] - rows[j]
        size = hypot(x, y)
        if size > 0 and abs(intercept) <= size:
            phase = np.arctan2(y, x)
            offset = np.arccos(-intercept / size)
            angles.extend(
                ((phase + offset) % (2 * np.pi), (phase - offset) % (2 * np.pi))
            )
    angles = np.unique(angles)
    choices = set()
    for theta in 0.5 * (angles[1:] + angles[:-1]):
        order = np.argsort(-(rows @ [1.0, np.cos(theta), np.sin(theta)]), kind="stable")
        choices.add((tuple(sorted(order[:k])), tuple(sorted(order[k : k + s]))))
    planes = [np.zeros(3)]
    for coal, deleted in sorted(choices):
        planes.append(
            rows[list(coal)].sum(axis=0) / cap.limit
            + rows[list(deleted)].sum(axis=0)
            - total
        )
    return np.asarray(planes)


def _floating_reserve(rows, cap):
    planes = _planes(rows, cap)
    # Normalize the mass scale for the numerical optimization.
    scale = rows[:, 0].sum()
    a = planes[:, 0] / scale
    b = planes[:, 1:] / scale

    def costs(slope):
        return a + np.linalg.norm(b - slope, axis=1)

    constant = costs(np.zeros(2)).max()
    result = np.array([constant, 0.0, 0.0])
    if cap.method == "affine" and constant > 0:
        # A plane that dominates the whole disk already attains the lower
        # bound max(a) at the origin. Its center is a nondifferentiable
        # optimum, so test this case before invoking a smooth optimizer.
        index = a.argmax()
        slope = b[index]
        at_center = costs(slope).max()
        if at_center <= a[index] + 8 * np.finfo(float).eps and at_center <= constant:
            return scale * np.array([at_center, *slope])
        optimum = minimize(
            lambda v: v[0],
            result,
            method="SLSQP",
            constraints={"type": "ineq", "fun": lambda v: v[0] - costs(v[1:])},
            options={"ftol": 1e-11, "maxiter": 500},
        )
        if not optimum.success:
            raise RuntimeError("Affine reserve optimization did not converge")
        # Re-evaluate the intercept against every plane after fitting the slope.
        slope = optimum.x[1:]
        intercept = costs(slope).max()
        if intercept < constant:
            result = np.array([intercept, *slope])
    return scale * result
