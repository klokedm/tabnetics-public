"""Conservative one- or two-member decisions on aligned training predictions."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real

import numpy as np

from .comparison import ComparisonRule
from .selection import paired_fold_choice

VIEW_RULES = ("mean", "paired", "paired_prefer_full")


def check_threshold(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite number in [0, 1]")


def _accuracy(probabilities, codes):
    correct = probabilities.argmax(axis=1) == codes
    counts = np.bincount(codes)
    present = counts > 0
    return float(
        (np.bincount(codes, weights=correct)[present] / counts[present]).mean()
    )


def _loss(probabilities, codes):
    # Squared distance to a one-hot target, with no dense indicator matrix.
    residual = probabilities.copy()
    residual[np.arange(len(codes)), codes] -= 1
    return np.square(residual).sum(axis=1)


def _prefer_full(paired):
    """Keep the paired classifier, changing its input only within the original band."""
    selected = paired["selected"]
    full = selected.partition("/")[0] + "/full"
    competitive = full in paired["contenders"]
    if selected == full:
        reason = "already_full"
    elif full not in paired["candidates"]:
        reason = "full_unavailable"
    elif not competitive:
        reason = "outside_paired_band"
    else:
        reason = "full_within_paired_band"
    winner = full if competitive else selected
    return winner, {
        "paired_choice": selected,
        "full_view": full,
        "competitive": competitive,
        "reason": reason,
    }


def choose_views(
    probabilities: Mapping[str, np.ndarray],
    codes: np.ndarray,
    fold_ids: np.ndarray,
    *,
    costs: Mapping[str, float],
    rule: str | ComparisonRule,
    blend: bool,
    min_gain: float,
    min_disagreement: float,
    source_ids=None,
    widths=None,
):
    """Choose from complete OOF matrices, using equal class mass for the pooled loss.

    A second member must be competitive on the same folds, correct at least
    one error and improve Brier loss in a majority of folds. Its weight is
    capped at one half. No held-out data or model objects enter this function.
    """
    check_threshold(min_gain, "min_gain")
    check_threshold(min_disagreement, "min_disagreement")
    custom = isinstance(rule, ComparisonRule)
    if (not custom and rule not in VIEW_RULES) or type(blend) is not bool:
        raise ValueError(
            f"Expected a selection rule in {VIEW_RULES} and a boolean blend"
        )
    codes, fold_ids = np.asarray(codes), np.asarray(fold_ids)
    if (
        not probabilities
        or codes.ndim != 1
        or codes.dtype.kind not in "iu"
        or fold_ids.shape != codes.shape
        or fold_ids.dtype.kind not in "iu"
    ):
        raise ValueError("Expected one integer class and fold per observation")
    labels, counts = np.unique(codes, return_counts=True)
    rows = [fold_ids == f for f in np.unique(fold_ids)]
    if (
        len(labels) < 2
        or not np.array_equal(labels, np.arange(len(labels)))
        or len(rows) < 2
    ):
        raise ValueError("Expected contiguous class codes and at least two folds")
    scores = {}
    for key, matrix in probabilities.items():
        if (
            np.ma.isMaskedArray(matrix)
            or matrix.shape != (len(codes), len(labels))
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
            or np.any(matrix > 1)
            or not np.allclose(matrix.sum(axis=1), 1.0, rtol=0, atol=1e-8)
        ):
            raise ValueError("Expected complete aligned out-of-fold probabilities")
        scores[key] = [_accuracy(matrix[valid], codes[valid]) for valid in rows]
    stable, paired = paired_fold_choice(scores, costs=costs)
    preference = None
    winner = stable
    if custom:
        if blend:
            raise ValueError("A constrained single choice requires blend=False")
        winner, decision = rule.choose(
            scores, probabilities, codes, source_ids=source_ids, widths=widths
        )
    elif rule == "mean":
        winner = max(scores, key=lambda key: np.mean(scores[key]))
    elif rule == "paired_prefer_full":
        winner, preference = _prefer_full(paired)
    base = probabilities[winner]
    base_loss = _loss(base, codes)
    base_correct = base.argmax(axis=1) == codes
    base_ba = _accuracy(base, codes)
    weights = 1.0 / (len(labels) * counts[codes])
    evidence = {
        "selection_rule": rule.kind if custom else rule,
        "fold_scores": scores,
        "paired": paired,
        "single": winner,
        "single_ba": base_ba,
        "single_brier": float(weights @ base_loss),
        "min_gain": float(min_gain),
        "min_disagreement": float(min_disagreement),
        "comparisons": {},
        "fallback": None,
    }
    if custom:
        evidence["comparison"] = decision
    if preference is not None:
        evidence["full_view_preference"] = preference
    single = {winner: 1.0}
    if not blend:
        evidence["fallback"] = "blend_disabled"
        return single, evidence
    # Prefer the largest reduction, then higher BA, then less mixing.
    options = []
    for key, other in probabilities.items():
        if key == winner:
            continue
        corrected = int(np.sum((other.argmax(axis=1) == codes) & ~base_correct))
        disagreement = float(np.mean(base.argmax(axis=1) != other.argmax(axis=1)))
        comparison = evidence["comparisons"][key] = {
            "disagreement": disagreement,
            "corrected": corrected,
            "trials": [],
        }
        if key not in paired["contenders"]:
            comparison["reason"] = "outside_paired_band"
            continue
        if corrected == 0 or disagreement < min_disagreement:
            comparison["reason"] = "insufficient_complementarity"
            continue
        for weight in (0.25, 0.5):
            mix = (1 - weight) * base + weight * other
            gain = base_loss - _loss(mix, codes)
            average = float(weights @ gain)
            by_fold = [float(np.average(gain[m], weights=weights[m])) for m in rows]
            ba = _accuracy(mix, codes)
            accepted = (
                average > 1e-12
                and average >= min_gain
                and ba >= base_ba
                and sum(value > 1e-12 for value in by_fold) > len(rows) / 2
            )
            comparison["trials"].append(
                {
                    "weight": weight,
                    "gain": average,
                    "by_fold": by_fold,
                    "ba": ba,
                    "accepted": accepted,
                }
            )
            if accepted:
                options.append((-average, -ba, weight, key))
        comparison["reason"] = (
            "eligible"
            if any(t["accepted"] for t in comparison["trials"])
            else "gain_guard"
        )
    if not options:
        evidence["fallback"] = (
            "single_candidate" if len(scores) == 1 else "no_supported_blend"
        )
        return single, evidence
    _, _, weight, partner = min(options)
    return {winner: 1 - weight, partner: weight}, evidence
