"""Budget and paired-fold policies for the numeric classifier search."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from numbers import Integral

import numpy as np

from .registry import DEFAULT_CLASSIFIER_REGISTRY

# Prefer a different mechanism before a second variant of the same family.
# Unlisted candidates remain eligible in their own canonical family.
_FAMILIES = {
    name: family
    for family, members in (
        ("linear", ("lr", "elastic_net_lr", "elastic_net_path_lr", "ridge")),
        ("linear_margin", ("svm_linear", "bc_svm_linear", "dwd_classifier")),
        ("kernel", ("svm_rbf", "gpc", "rff_lr", "rbf_kernel_ridge")),
        (
            "discriminant",
            (
                "dlda",
                "hdrda",
                "dbda",
                "gqda",
                "diagonal_shrinkage",
                "spatial_median_da",
            ),
        ),
        ("subspace", ("near_subspace", "pls_da_classifier", "spls_da_classifier")),
        ("trees", ("rf", "extra_tree")),
        ("boosting", ("hist_gradient_boosting", "catboost", "xgb", "lgbm")),
        ("neural", ("tabm", "tabm_official", "realmlp", "realmlp_td", "sglnn")),
        ("ecoc", ("ecoc_hdrda", "ecoc_svm_linear", "ecoc_dwd")),
        ("copula", ("copula_da", "cpda", "cada_tent1", "cada_tent2", "cada_hinge2")),
    )
    for name in members
}
__tabnetics_execution_isolated_state__ = {
    "_FAMILIES": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}


def allocate_candidates(eligible: Sequence[str], limit: int) -> list[str]:
    """Visit families round-robin in request order, retaining the first alias.

    Pass only admissible, constructed candidates. A limit of zero means uncapped.
    Preserve request order whenever the full list fits.
    """
    if not isinstance(limit, Integral) or isinstance(limit, bool) or limit < 0:
        raise ValueError("The classifier budget must be a nonnegative integer")
    seen = set()
    counts: Counter[str] = Counter()
    ordered = []
    for spelling in eligible:
        canonical = DEFAULT_CLASSIFIER_REGISTRY.canonical_name(spelling)
        if canonical in seen:
            continue
        seen.add(canonical)
        family = _FAMILIES.get(canonical, canonical)
        ordered.append((counts[family], spelling))
        counts[family] += 1
    if 0 < limit < len(ordered):
        ordered = sorted(ordered, key=lambda pair: pair[0])[:limit]
    return [name for _, name in ordered]


def paired_fold_choice(
    fold_scores: Mapping[str, Sequence[float]],
    *,
    costs: Mapping[str, float] | None = None,
    margin: float = 0.0,
) -> tuple[str, dict]:
    """Pick a stable candidate within one paired standard error of the leader.

    Scores must be higher-is-better on identical ordered splits. Use the
    larger of the practical margin and paired standard error. Within that
    band prefer lower fold dispersion, lower declared cost, higher mean,
    then name. This is a selection heuristic. Overlapping training folds
    preclude treating the band as a confidence interval.
    """
    if not fold_scores or not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected fold scores and a finite nonnegative margin")
    names = sorted(fold_scores)
    values = np.asarray([fold_scores[name] for name in names], dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Every candidate needs the same complete finite folds")
    complexity = np.asarray(
        [1.0 if costs is None else costs[name] for name in names], dtype=float
    )
    if not np.isfinite(complexity).all() or np.any(complexity < 0):
        raise ValueError("Costs must be finite and nonnegative")
    means = values.mean(axis=1)
    spread = values.std(axis=1, ddof=1)
    leader = int(np.argmax(means))
    differences = values[leader] - values
    loss = differences.mean(axis=1)
    se = differences.std(axis=1, ddof=1) / np.sqrt(values.shape[1])
    close = np.flatnonzero(loss <= np.maximum(margin, se) + 1e-12)
    chosen = min(close, key=lambda i: (spread[i], complexity[i], -means[i], names[i]))
    details = {
        "leader": names[leader],
        "selected": names[chosen],
        "folds": int(values.shape[1]),
        "margin": float(margin),
        "contenders": [names[i] for i in close],
        "candidates": {
            name: {
                "mean": float(means[i]),
                "sd": float(spread[i]),
                "mean_deficit": float(loss[i]),
                "paired_se": float(se[i]),
                "cost": float(complexity[i]),
            }
            for i, name in enumerate(names)
        },
    }
    return names[chosen], details
