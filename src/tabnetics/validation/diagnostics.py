"""Opt-in diagnostics on fixed, aligned evaluation predictions.

None of these functions fits a model. Align rows, class order and the
evaluation unit before calling. Report undefined conditional AUCs as None.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from tabnetics.core._checks import count, number, real_array
from tabnetics.core.rank_geometry import classification_labels


def _positive(y_true, positive_label):
    y = classification_labels(y_true)
    if len(np.unique(y)) != 2 or np.ndim(positive_label):
        raise ValueError("Expected two classes and a scalar positive label")
    mask = y == positive_label
    if not mask.any():
        raise ValueError("Positive label is absent")
    return mask


def _weights(weights, positive):
    w = (
        np.ones(positive.size)
        if weights is None
        else real_array(weights, "sample weights", shape=positive.shape)
    )
    if w.min() < 0 or not w[positive].any() or not w[~positive].any():
        raise ValueError("Need nonnegative weights with mass on both classes")
    total = w[positive].sum() * w[~positive].sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Rescale weights to give representable pair mass")
    return w


def _credit(scores, weights, pos, neg):
    """Weighted half-tie credit without a quadratic observation-pair table."""
    a, b = scores[pos], scores[neg]
    order = np.argsort(b, kind="stable")
    b = b[order]
    cumul = np.r_[0.0, np.cumsum(weights[neg][order])]
    left, right = np.searchsorted(b, a), np.searchsorted(b, a, side="right")
    return float(weights[pos] @ (0.5 * cumul[left] + 0.5 * cumul[right]))


def source_auc(
    y_true, scores, sources, *, positive_label=1, sample_weight=None, pair_matrix=False
) -> dict:
    """Decompose binary AUC by source, with optional positive × negative source tables.

    Sample weights induce product pair weights. The default uses sorted sweeps.
    The optional matrix takes quadratic storage in the number of sources.
    """
    pos = _positive(y_true, positive_label)
    s = real_array(scores, "scores", shape=pos.shape)
    w = _weights(sample_weight, pos)
    source = classification_labels(sources)
    if source.shape != pos.shape:
        raise ValueError("Expected one source per observation")
    names, codes = np.unique(source, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    groups = [(idx[pos[idx]], idx[~pos[idx]]) for idx in rows]
    pw, nw = np.array([(w[a].sum(), w[b].sum()) for a, b in groups]).T
    mass = pw * nw
    wins = np.array([_credit(s, w, a, b) for a, b in groups])
    within_mass = float(mass.sum())
    # Summing the other-source masses directly avoids a spurious nonzero
    # cross term if the only positive weight is confined to one source.
    other = np.r_[0, np.cumsum(nw[:-1])] + np.r_[np.cumsum(nw[:0:-1])[::-1], 0]
    across_mass = float(pw @ other)
    total = _credit(s, w, pos, ~pos)
    within = float(wins.sum() / within_mass) if within_mass else None
    across = float((total - wins.sum()) / across_mass) if across_mass else None
    pooled = total / (within_mass + across_mass)
    available = mass > 0
    report = {
        "sources": names.tolist(),
        "within_by_source": [float(x / m) if m else None for x, m in zip(wins, mass)],
        "within": within,
        "across": across,
        "pooled": pooled,
        "within_mass": within_mass,
        "across_mass": across_mass,
        "source_macro": float(np.mean(wins[available] / mass[available]))
        if available.any()
        else None,
        "pooled_minus_within": pooled - within if within is not None else None,
    }
    if pair_matrix:
        report["pair_mass"] = np.outer(pw, nw).tolist()
        report["pair_credit"] = [
            [_credit(s, w, a, b) for _, b in groups] for a, _ in groups
        ]
    return report


def auc_interval(
    y_true, lower, upper, *, positive_label=1, sample_weight=None
) -> tuple[float, float]:
    """Extrema for independent score intervals. Linked errors give only outer bounds."""
    pos = _positive(y_true, positive_label)
    low = real_array(lower, "lower endpoints", shape=pos.shape)
    high = real_array(upper, "upper endpoints", shape=pos.shape)
    if np.any(low > high):
        raise ValueError("Score interval is reversed")
    w = _weights(sample_weight, pos)
    mass = float(w[pos].sum() * w[~pos].sum())
    return (
        _credit(np.where(pos, low, high), w, pos, ~pos) / mass,
        _credit(np.where(pos, high, low), w, pos, ~pos) / mass,
    )


def accuracy_sensitivity(y_true, candidate, reference, *, max_flips: int) -> dict:
    """Attainable difference of ordinary accuracies after up to k binary label flips."""
    y = classification_labels(y_true)
    a, b = classification_labels(candidate), classification_labels(reference)
    k = count(max_flips, "max_flips", high=len(y))
    if len(np.unique(y)) != 2 or any(
        p.shape != y.shape or not np.isin(p, y).all() for p in (a, b)
    ):
        raise ValueError("Expected aligned predictions in two known classes")
    wins, losses = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    diff = wins - losses
    return {
        "wins": wins,
        "losses": losses,
        "difference": diff / len(y),
        "lower": (diff - 2 * min(k, wins)) / len(y),
        "upper": (diff + 2 * min(k, losses)) / len(y),
    }


def selection_regret(
    losses: Mapping[str, float | None],
    *,
    reference: str,
    selected: str,
    deployed_loss: float,
) -> dict:
    """Decompose retrospective opportunity, selection and execution on one matched panel.

    Include the fixed reference and eligible refits only. Use None for a
    failed refit. Never pass this report to a candidate-selection routine.
    """
    complete = {
        name: number(value, "loss")
        for name, value in losses.items()
        if value is not None
    }
    if reference not in complete or selected not in complete:
        raise ValueError("The fixed and selected refits must both be available")
    best = min(complete, key=lambda x: (complete[x], x))
    deployed = number(deployed_loss, "deployed loss")
    f, s, o = complete[reference], complete[selected], complete[best]
    return {
        "best_retrospective": best,
        "available_gain": f - o,
        "selection_regret": s - o,
        "execution_loss": deployed - s,
        "realized_gain": f - deployed,
        "failed": sorted(set(losses) - set(complete)),
        "eligible": len(complete),
    }


def harm_tail(loss_increase, *, k: int) -> dict:
    """Worst k matched units by loss increase, with the independent threshold sum."""
    harm = real_array(loss_increase, "loss increase")
    k = count(k, "tail size", low=1, high=len(harm))
    order = np.argsort(-harm, kind="stable")[:k]
    threshold = harm[order[-1]]
    bound = k * threshold + np.maximum(harm - threshold, 0).sum()
    return {
        "mean": float(harm.mean()),
        "median": float(np.median(harm)),
        "tail_mean": float(harm[order].mean()),
        "tail_rows": order.tolist(),
        "threshold": float(threshold),
        "threshold_sum": float(bound),
    }
