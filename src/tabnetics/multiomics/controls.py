"""Opt-in diagnostics on explicitly aligned blocks and partial score exports."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import fsum

import numpy as np

from tabnetics.core._checks import number, real_array, unit_mass
from tabnetics.pipeline._training_units import aligned, codes


def _roster(ids, size, *, unique=True):
    encoded = codes(ids, size)
    if unique and np.unique(encoded).size != size:
        raise ValueError("Duplicate block identifiers")
    return tuple(np.asarray(ids).tolist())


def shrink_disagreement(a, b, *, penalty):
    """Project aligned score matrices. Supply one nonnegative penalty per row.

    Only rows with both predictions present can be projected. Use zero penalty
    for an unsupported stratum and handle unavailable blocks separately.
    """
    aligned(a, b, penalty)
    x = real_array(a, "first block scores", 2)
    y = real_array(b, "second block scores", 2, shape=x.shape)
    lam = real_array(penalty, "penalty", shape=(len(x),))
    if np.any(lam < 0):
        raise ValueError("Negative disagreement penalty")
    # Equivalent to lambda/(1+2*lambda), without doubling large penalties.
    weight = (0.5 * (lam / (lam + 0.5)))[:, None]
    return (1 - weight) * x + weight * y, (1 - weight) * y + weight * x


@dataclass(frozen=True)
class SourceAgreement:
    """Pooled versus within-source covariance for one scalar pair in training."""

    sources: tuple
    pooled: float
    within: float
    between: float
    correlation: float | None
    within_correlation: float | None

    @classmethod
    def fit(cls, a, b, sources, *, sample_weight=None):
        aligned(a, b, sources, sample_weight)
        x = real_array(a, "left scores")
        y = real_array(b, "right scores", shape=x.shape)
        labels = _roster(sources, len(x), unique=False)
        idx = codes(labels)
        w = unit_mass(sample_weight, len(x))
        support = np.bincount(idx, weights=(w > 0).astype(float))
        if len(support) < 2 or support.min() < 2:
            raise ValueError(
                "Need at least two sources with two positive-weight rows each"
            )
        mass = np.bincount(idx, weights=w)

        def means(v):
            return np.bincount(idx, weights=w * v) / mass

        def terms(u, v):
            cov = w @ (u * v)
            denom = np.sqrt(w @ u**2) * np.sqrt(w @ v**2)
            return float(cov), float(cov / denom) if denom > 0 else None

        with np.errstate(over="raise", invalid="raise"):
            xc, yc = x - w @ x, y - w @ y
            mx, my = means(xc), means(yc)
            pooled, corr = terms(xc, yc)
            within, wcorr = terms(xc - mx[idx], yc - my[idx])
            between = float(mass @ (mx * my))
        return cls(
            tuple(np.unique(labels).tolist()), pooled, within, between, corr, wcorr
        )

    def supports(self, sources, *, min_covariance=0.0):
        """Refuse a sign reversal, no within-source variation or unseen sources."""
        limit = number(min_covariance, "covariance floor", 0)
        labels = _roster(sources, len(sources), unique=False)
        supported = (
            self.correlation is not None
            and self.within_correlation is not None
            and abs(self.pooled) > limit
            and abs(self.within) > limit
            and np.sign(self.pooled) == np.sign(self.within)
        )
        return np.array(
            [supported and label in self.sources for label in labels], dtype=bool
        )


def disagreement_floor(a, b, *, left_classes, right_classes):
    """Lower bound on TV over completions of two nonnegative class-floor matrices."""
    aligned(a, b)
    x = real_array(a, "first probability floors", 2)
    y = real_array(b, "second probability floors", 2, shape=x.shape)
    left = _roster(left_classes, x.shape[1])
    right = _roster(right_classes, x.shape[1])
    if len(left) < 2 or any(
        type(i) is not type(j) or i != j for i, j in zip(left, right, strict=True)
    ):
        raise ValueError("Class vocabularies must be in the same typed order")
    if min(x.min(), y.min()) < 0 or any(fsum(row) > 1 for z in (x, y) for row in z):
        raise ValueError("Infeasible class floors")
    return np.array([max(0.0, fsum(row) - 1) for row in np.maximum(x, y)])


def local_assignment(
    costs, assignment, *, left_ids, right_ids, error: float, null_cost: float
):
    """Audit the supplied matches against one-row changes and two-row swaps.

    Each left row may pay the fixed null cost (assignment -1). Other columns
    are exclusive. Unclaimed right columns are free. Every real edge may
    change by the absolute error independently. No global optimum is asserted.
    """
    c = real_array(costs, "matching costs", 2)
    n, m = c.shape
    _roster(left_ids, n)
    _roster(right_ids, m)
    idx = np.asarray(assignment)
    if (
        np.ma.isMaskedArray(assignment)
        or idx.shape != (n,)
        or idx.dtype.kind not in "iu"
        or idx.min().item() < -1
        or idx.max().item() >= m
        or len(np.unique(idx[idx >= 0])) != (idx >= 0).sum()
    ):
        raise ValueError("Require one-to-one matches or -1 for no counterpart")
    idx = idx.tolist()
    price = Fraction(number(null_cost, "null cost", 0))
    radius = Fraction(number(error, "edge error", 0))

    def edge(i, j):
        return price if j < 0 else Fraction(float(c[i, j]))

    best = None
    count = 0

    def compare(value):
        nonlocal best, count
        count += 1
        if best is None or value < best:
            best = value

    free = sorted(set(range(m)) - set(idx))
    for i, j in enumerate(idx):
        for k in [*free, -1]:
            if k != j:
                compare(edge(i, k) - edge(i, j) - radius * ((j >= 0) + (k >= 0)))
    for i, k in combinations(range(n), 2):
        j, l = idx[i], idx[k]
        if j == l:
            continue
        margin = edge(i, l) + edge(k, j) - edge(i, j) - edge(k, l)
        compare(margin - 2 * radius * ((j >= 0) + (l >= 0)))
    return {
        "strictly_local": best is not None and best > 0,
        "worst_margin": float(best) if best is not None else None,
        "checks": count,
        "unmatched": idx.count(-1),
    }


def retained_direction(observed, *, full_norm=None):
    """Normalize retained coordinates and optionally price known training loss.

    No absent coordinate or unknown full norm may be replaced by an estimate
    when interpreting the movement as an identity. Zero rows have no direction.
    """
    aligned(observed, full_norm)
    x = real_array(observed, "retained coordinates", 2)
    norm = np.hypot.reduce(x, axis=1)
    if norm.min() <= 0 or not np.isfinite(norm).all():
        raise ValueError("Require finite positive retained norms")
    out = {"direction": x / norm[:, None], "norm": norm}
    if full_norm is not None:
        total = real_array(full_norm, "full norm", shape=norm.shape)
        if np.any(total < norm):
            raise ValueError("Full norm cannot be smaller than the retained norm")
        out["radius"] = norm / total
        out["squared_movement"] = 2 * (1 - out["radius"])
    return out
