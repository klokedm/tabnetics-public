"""Post-selection classical augmentation of a feature-selection core.

After the selector chooses its core, extra features ranked by a classical
selector (default mRMR-JMI) are proposed through the shared augmentation slot:
three stratified training views with shuffled shadows and a label-null pass
(``classical_controls.build_rank_evidence``), native-null proposal gates, and
core-conditional JMI admission (``augmentation_slot.jmi_admit``) up to a fixed
budget. Everything uses the selector's training data only.

Evidence: exploration (d) on #309 / ``reviews/EXPLORATION-2026-09-28/d_outcome.md``.
On a portfolio core of 10 features, mRMR-JMI extras raised balanced accuracy by
about +0.02 to +0.04 for LR, RBF-SVC and RF on 12 HDLSS datasets; random extras
did not. Enabled by default in the DFFS pipeline by owner decision (2026-10-03)
before final-stage validation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SUPPORTED_RANKERS = ("mrmr_jmi", "cluster_stability", "anova_f")


def augment_selection(X, y, core, *, ranker: str = "mrmr_jmi", budget: int = 10,
                      seed: int = 0, positive_only: bool = False,
                      resampling_policy: str = "iid") -> tuple[tuple[int, ...], dict[str, Any]]:
    """Return (additions, diagnostics); additions are column indices of ``X`` not in ``core``.

    Fails safe: any problem returns no additions with the reason recorded.
    """
    diagnostics: dict[str, Any] = {"ranker": ranker, "budget": int(budget), "applied": False,
                                   "positive_only": positive_only, "resampling_policy": resampling_policy}
    core = tuple(int(i) for i in core)
    try:
        if ranker not in SUPPORTED_RANKERS:
            raise ValueError(f"unsupported augmentation ranker {ranker!r}")
        if budget <= 0 or not core:
            diagnostics["reason"] = "zero_budget_or_empty_core"
            return (), diagnostics
        if resampling_policy not in {"iid", "stratified"}:
            # Rank evidence uses row-level label and shadow permutations.
            diagnostics["reason"] = "unsupported_resampling_policy"
            return (), diagnostics
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        from .augmentation_slot import jmi_admit, native_null_proposals
        from .classical_controls import ClassicalControlConfig, build_rank_evidence

        X = np.asarray(X, dtype=float)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.size or X.shape[1] <= len(core):
            diagnostics["reason"] = "no_candidate_features"
            return (), diagnostics
        Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X))
        config = ClassicalControlConfig(rankers=(ranker,), seed=int(seed))
        evidence = build_rank_evidence(Xs, y, name=ranker, seed=int(seed), config=config)
        proposals, _ = native_null_proposals(
            **evidence, protected_core=core, config=config.slot, addition_budget=int(budget))
        additions, _ = jmi_admit(
            Xs, y, protected_core=core, proposals=proposals, real_rank=evidence["real_rank"],
            budget=int(budget), discretization_bins=config.slot.discretization_bins,
            positive_only=positive_only)
        additions = tuple(int(i) for i in additions if int(i) not in set(core))
        diagnostics.update(applied=True, n_added=len(additions), additions=list(additions),
                           n_proposals=len(proposals))
        if positive_only and len(additions) < min(len(proposals), budget):
            diagnostics["reason"] = "nonpositive_jmi"
        return additions, diagnostics
    except Exception as exc:  # fail safe: keep the selector's core
        diagnostics["reason"] = f"{type(exc).__name__}: {exc}"
        return (), diagnostics
