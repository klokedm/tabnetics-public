"""Training-only feature selectors for redundancy and class-pair coverage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse

from tabnetics.core.rank_geometry import fit_centers

from .column_support import _centered, _ColumnSelector, _weights
from .rank_fusion import _fraction, _positive_integer


@dataclass(frozen=True)
class Coverage:
    order: np.ndarray
    gains: np.ndarray
    remaining: np.ndarray


def attenuated_cover(fractions, n_features: int, *, mass=None, costs=None) -> Coverage:
    """Greedily attenuate unmet mass from a cell-by-feature table.

    The inputs are fixed training fractions, optionally sparse. This objective
    represents diminishing marginal utility, without assuming independent hits.
    """
    if any(np.ma.isMaskedArray(x) for x in (fractions, mass, costs)):
        raise ValueError("Masked coverage tables are unsupported")
    if not sparse.issparse(fractions):
        fractions = np.asarray(fractions)
    if fractions.ndim != 2 or fractions.dtype.kind not in "biuf":
        raise ValueError("Expected a real cell-by-feature matrix")
    if mass is not None and np.asarray(mass).dtype.kind not in "iuf":
        raise ValueError("Expected real cell masses")
    table = sparse.csc_matrix(fractions, copy=True, dtype=float)
    table.sum_duplicates()
    cells, width = table.shape
    if (
        not cells
        or not width
        or not np.isfinite(table.data).all()
        or np.any((table.data < 0) | (table.data > 1))
    ):
        raise ValueError("Expected finite cell fractions in [0, 1]")
    cost = _weights(costs, width)
    remaining = np.ones(cells) if mass is None else np.asarray(mass, dtype=float).copy()
    if (
        remaining.shape != (cells,)
        or not np.isfinite(remaining).all()
        or np.any(remaining < 0)
        or not 0 < remaining.sum() < np.inf
    ):
        raise ValueError("Expected nonnegative cell mass with finite positive total")
    chosen = np.zeros(width, dtype=bool)
    order, gains = [], []
    for _ in range(min(width, _positive_integer(n_features, "n_features"))):
        raw = table.T @ remaining
        priority = raw / cost
        if not np.isfinite(priority).all():
            raise ValueError("Nonfinite gain per cost")
        priority[chosen] = -1
        j = int(np.argmax(priority))
        if raw[j] <= 0:
            break
        chosen[j] = True
        order.append(j)
        gains.append(raw[j])
        start, stop = table.indptr[j : j + 2]
        remaining[table.indices[start:stop]] *= 1 - table.data[start:stop]
    return Coverage(np.asarray(order, dtype=int), np.asarray(gains), remaining)


def _between(data, codes, weights):
    # Squared component along orthonormal, weighted class indicator vectors.
    total = np.zeros((codes.max() + 1, data.shape[1]))
    np.add.at(total, codes, data * np.sqrt(weights[:, None]))
    return np.sum(total**2 / np.bincount(codes, weights=weights)[:, None], axis=0)


def _project(z, j, chosen, overlap, max_loss):
    energy = np.einsum("ij,ij->j", z, z)
    norm = np.sqrt(energy[j])
    dot = (z[:, j] @ z) / norm
    dot[chosen] = 0
    # Maximum allowed loss is a fraction of each candidate's current energy.
    # Choose the least update meeting the target, clipping at that budget.
    desired = np.minimum(np.abs(dot), overlap)
    floor = np.sqrt(np.maximum(0, dot**2 - max_loss * energy))
    after = np.minimum(np.abs(dot), np.maximum(desired, floor))
    coeff = (dot - np.copysign(after, dot)) / norm
    z -= z[:, j, None] * coeff
    return (
        coeff,
        int(np.count_nonzero(floor > desired)),
        float(np.sum(dot**2 - after**2)),
    )


class ComplementarySelector(_ColumnSelector):
    """Select original columns by a train-only complementary score.

    Partial projection and area use weighted class separation in unit columns.
    Attenuation uses class-pair distances in the existing midrank geometry.
    The returned support can be smaller than requested when gains vanish.
    """

    def __init__(
        self,
        n_features: int = 16,
        *,
        method: Literal["partial", "area", "attenuation"] = "partial",
        overlap: float = 0.25,
        max_loss: float = 0.50,
    ):
        self.n_features = n_features
        self.method = method
        self.overlap = overlap
        self.max_loss = max_loss

    def fit(self, X, y, *, sample_weight=None, costs=None, pair_mass=None):
        """Learn a support in the current training partition only."""
        values, classes, codes, w = self._training(X, y, sample_weight)
        n, width = values.shape
        k = min(width, _positive_integer(self.n_features, "n_features"))
        if self.method == "attenuation":
            if sample_weight is not None:
                raise ValueError("Rank prototypes do not support sample weights")
            if len(classes) * (len(classes) - 1) // 2 * width > 4_000_000:
                raise ValueError(
                    "Shortlist features before constructing the class-pair table"
                )
            _, _, centers = fit_centers(self, values, y)
            left, right = np.triu_indices(len(classes), k=1)
            fractions = ((centers[left] - centers[right]) / (2 * n)) ** 2
            result = attenuated_cover(fractions, k, mass=pair_mass, costs=costs)
            self.marginal_gains_ = result.gains
            self.remaining_mass_ = result.remaining
            self.diagnostics_ = {
                "cells": len(left),
                "coverage": float(result.gains.sum()),
                "remaining": float(result.remaining.sum()),
            }
            return self._finish(X, width, classes, result.order)
        if self.method not in ("partial", "area"):
            raise ValueError("Expected partial, area or attenuation")
        if costs is not None or pair_mass is not None:
            raise ValueError("Costs and pair mass require attenuation")
        overlap = float(_fraction(self.overlap, "overlap"))
        loss = float(_fraction(self.max_loss, "max_loss"))
        if not (0 <= overlap <= 1 and 0 <= loss <= 1):
            raise ValueError("Expected overlap and max_loss in [0, 1]")
        w = w / w.max()
        w = w / w.sum()
        if (w <= 0).any():
            raise ValueError("Weights too disparate for normalized coordinates")
        z = _centered(values, w)
        chosen = np.zeros(width, dtype=bool)
        area = np.ones(width)
        self.relevance_ = _between(z, codes, w)
        order, trace, updates = [], [], []
        limited = 0
        removed = 0.0
        for _ in range(k):
            scores = (
                self.relevance_ * area
                if self.method == "area"
                else _between(z, codes, w)
            )
            scores[chosen] = -1
            j = int(scores.argmax())
            # Ignore numerical dust after annihilating duplicate directions.
            if scores[j] <= 64 * np.finfo(float).eps:
                break
            order.append(j)
            trace.append(scores[j])
            chosen[j] = True
            if len(order) == k:
                break
            if self.method == "partial":
                coeff, count, debit = _project(z, j, chosen, overlap, loss)
                updates.append((j, coeff))
                limited += count
                removed += debit
            else:
                # The smallest pairwise residual energy against any selected
                # anchor is a diversity heuristic, not a higher-order volume.
                dot = z[:, j] @ z
                energy = np.einsum("ij,ij->j", z, z)
                determinant = np.maximum(0, energy[j] * energy - dot**2)
                area = np.minimum(area, determinant)
        self.marginal_gains_ = np.asarray(trace)
        self.projection_steps_ = tuple(updates)
        self.diagnostics_ = {
            "limited_updates": limited,
            "energy_removed": removed,
            "selected_relevance": float(self.relevance_[order].sum()),
            "total_relevance": float(self.relevance_.sum()),
        }
        return self._finish(X, width, classes, order)
