"""Opt-in rank, consensus and replay bounds on frozen prediction scores."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from tabnetics.core._checks import count, number, real_array


def _bounds(lower, upper, *, ndim):
    low = real_array(lower, "lower bounds", ndim)
    high = real_array(upper, "upper bounds", ndim, shape=low.shape)
    if np.any(low > high):
        raise ValueError("Reversed intervals")
    return low, high


@dataclass(frozen=True)
class RankEnvelope:
    """Sorted endpoints of calibration nonconformity scores. Small scores are included."""

    lower: tuple[float, ...]
    upper: tuple[float, ...]
    rank: int

    @classmethod
    def fit(cls, lower, upper, *, rank: int):
        """Rank n+1 gives the full set. Ties use a strict count below the candidate."""
        lo, hi = _bounds(lower, upper, ndim=1)
        k = count(rank, "rank", 1, len(lo) + 1)
        return cls(tuple(sorted(lo.tolist())), tuple(sorted(hi.tolist())), k)

    def sets(self, lower, upper):
        """Return inner and outer membership masks of shape (queries, classes)."""
        a, b = _bounds(lower, upper, ndim=2)
        return np.searchsorted(self.lower, b) < self.rank, np.searchsorted(
            self.upper, a
        ) < self.rank


def ambiguous_quantile(
    scores, weight_lower, weight_upper, *, query_upper: float, alpha: float
) -> float:
    """Worst weighted threshold over a box, including a query atom at infinity.

    The caller must establish support overlap and supply a valid ratio box.
    Uses exact binary float ratios and the decimal spelling of alpha in
    prefix comparisons, avoiding premature acceptance at a rounded boundary.
    """
    s = real_array(scores, "calibration scores")
    lo, hi = _bounds(weight_lower, weight_upper, ndim=1)
    if lo.shape != s.shape or lo.min() <= 0:
        raise ValueError("Every calibration row requires positive ratio bounds")
    cap = number(query_upper, "query_upper", 0)
    error = number(alpha, "alpha", 0, 1)
    if cap == 0 or error in (0, 1):
        raise ValueError("Require positive query reserve and interior alpha")
    alpha = Fraction(str(error))
    total = Fraction(cap) + sum(map(Fraction, hi.tolist()))
    prefix = Fraction()
    for i in np.argsort(s, kind="stable"):
        prefix += Fraction(float(lo[i]))
        total -= Fraction(float(hi[i]))
        if alpha * prefix >= (1 - alpha) * total:
            return float(s[i])
    return float("inf")


def tied_set(scores, candidates, *, rank: int, uniforms=None) -> np.ndarray:
    """Include all ties or use one externally recorded uniform per query.

    Randomization controls expected tie-block count only. Reuse the same
    uniform to replay a decision. No independent per-label draws.
    """
    s = np.sort(real_array(scores, "calibration scores"))
    a = real_array(candidates, "candidate scores", 2)
    k = count(rank, "rank", 1, len(s) + 1)
    left = np.searchsorted(s, a)
    if uniforms is None:
        return left < k
    u = real_array(uniforms, "uniforms", shape=(len(a),))
    if u.min() < 0 or u.max() >= 1:
        raise ValueError("Expected uniforms in [0,1)")
    tied = np.searchsorted(s, a, side="right") - left
    return (left < k) & ((left + tied <= k) | (u[:, None] * tied < k - left))


def consensus_sets(masks, *, misses: int) -> np.ndarray:
    """Select labels whose absence would require at least r producer misses."""
    a = np.asarray(masks)
    if (
        np.ma.isMaskedArray(masks)
        or a.dtype != bool
        or a.ndim != 3
        or not a.size
        or any(np.ma.isMaskedArray(mask) for mask in masks)
    ):
        raise ValueError("Supply complete boolean sets (producers, units, labels)")
    r = count(misses, "misses", 1, len(a))
    return a.sum(axis=0) >= len(a) - r + 1


def replay_interval(
    center,
    scale,
    *,
    quantile: float,
    center_error: float,
    scale_error: float,
    quantile_error: float,
):
    """Enclose perturbed center ± scale × quantile using all cross terms.

    Nonnegative absolute errors apply simultaneously. Operations are rounded
    outwards even at a zero scale. No statistical coverage is inferred.
    """
    c = real_array(center, "interval centers")
    s = real_array(scale, "scales", shape=c.shape)
    if s.min() < 0:
        raise ValueError("Negative scale")
    q = number(quantile, "quantile", 0)
    v = number(center_error, "center_error", 0)
    d = number(scale_error, "scale_error", 0)
    e = number(quantile_error, "quantile_error", 0)
    with np.errstate(over="raise"):
        product = np.nextafter(
            np.nextafter(s + d, np.inf) * np.nextafter(q + e, np.inf), np.inf
        )
        radius = np.nextafter(v + product, np.inf)
        lower, upper = (
            np.nextafter(c - radius, -np.inf),
            np.nextafter(c + radius, np.inf),
        )
    if not np.isfinite([lower, upper]).all():
        raise ValueError("Unrepresentable interval endpoints")
    return lower, upper
