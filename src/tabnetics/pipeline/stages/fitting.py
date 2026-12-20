"""Per-feature family selection, confidence sets and goodness-of-fit decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import scipy.stats as sps

from tabnetics.distribution.selector import UnifiedDistributionSelectorV6

from .audit import (
    _POSITIVE_ONLY_FAMILIES,
    _UNIT_INTERVAL_ONLY_FAMILIES,
    DataAudit,
    DataAuditReport,
)


@dataclass
class DistributionFitSummary:
    feature_index: int
    family: Optional[str]
    params: Optional[Tuple[float, ...]]
    cvm_p: float
    ks_p: float
    simple_score: float
    confidence_set: Tuple[str, ...]
    rejected: bool
    audit: DataAuditReport
    # Optional extended diagnostics (opt-in via DistributionFitterConfig).
    ad_stat: Optional[float] = None
    ad_p: Optional[float] = None
    qq_r2: Optional[float] = None
    pp_r2: Optional[float] = None
    pp_mae: Optional[float] = None
    aic: Optional[float] = None
    aicc: Optional[float] = None
    bic: Optional[float] = None
    loglik: Optional[float] = None
    crps: Optional[float] = None
    # Opt-in CRPS uncertainty decomposition (Gaussian ensemble surrogate):
    # total = aleatoric + epistemic.
    crps_uq_total: Optional[float] = None
    crps_uq_aleatoric: Optional[float] = None
    crps_uq_epistemic: Optional[float] = None
    preq_loglik_mean: Optional[float] = None
    cv_loglik_mean: Optional[float] = None
    cv_loglik_std: Optional[float] = None
    cv_score: Optional[float] = None
    fit_method: Optional[str] = None
    mnpo_weight: Optional[float] = None
    rejection_reason: Optional[str] = None
    selected_family_support: Optional[str] = None
    candidates_pre_filter: Optional[int] = None
    candidates_post_filter: Optional[int] = None


def _gaussian_expected_abs(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """E|Z| for Z ~ Normal(mu, sigma^2) (vectorized)."""
    mu_arr = np.asarray(mu, dtype=float)
    sig_arr = np.asarray(sigma, dtype=float)
    out = np.full_like(mu_arr, np.nan, dtype=float)
    finite = np.isfinite(mu_arr) & np.isfinite(sig_arr) & (sig_arr >= 0.0)
    if not np.any(finite):
        return out

    mu2 = mu_arr[finite]
    sig2 = sig_arr[finite]

    # Degenerate normal (sigma=0): |mu|.
    out2 = np.abs(mu2)
    mask = sig2 > 0.0
    if np.any(mask):
        m = mu2[mask]
        s = sig2[mask]
        a = m / s
        pdf = sps.norm.pdf(a)
        cdf = sps.norm.cdf(a)
        out2[mask] = 2.0 * s * pdf + m * (2.0 * cdf - 1.0)

    out[finite] = out2
    return out


def decompose_gaussian_ensemble(
    means: Sequence[float],
    stds: Sequence[float],
    weights: Optional[Sequence[float]],
    *,
    expected_abs,
) -> Tuple[float, float, float]:
    """CRPS-based uncertainty decomposition for a Gaussian ensemble surrogate.

    Uses the CRPS entropy identity:
      H_CRPS(P) = E_{Y~P}[CRPS(P, Y)] = 0.5 * E|X - X'|, X,X'~P i.i.d.

    For a Gaussian mixture surrogate with weights w_i and components N(mu_i, std_i^2),
    the entropy is:
      H_mix = 0.5 * sum_{i,j} w_i w_j E|N(mu_i-mu_j, std_i^2+std_j^2)|.

    Aleatoric is the mixture-of-entropies:
      H_alea = sum_i w_i * (std_i / sqrt(pi)).

    Epistemic is the residual:
      H_epi = H_mix - H_alea.

    Reference: Fishkov et al. (2025), arXiv:2509.26610.
    """
    mu = np.asarray(list(means), dtype=float).ravel()
    sig = np.asarray(list(stds), dtype=float).ravel()
    if mu.size == 0 or sig.size == 0 or mu.size != sig.size:
        raise ValueError("means/stds must be non-empty arrays of the same length")

    keep = np.isfinite(mu) & np.isfinite(sig) & (sig >= 0.0)
    if not np.any(keep):
        raise ValueError("no finite Gaussian surrogate members")
    mu = mu[keep]
    sig = sig[keep]

    m = int(mu.size)
    if weights is None:
        w = np.full(m, 1.0 / float(m), dtype=float)
    else:
        w = np.asarray(list(weights), dtype=float).ravel()
        if w.size != int(keep.size):
            raise ValueError("weights length must match means/stds length")
        w = w[keep]
        if not np.all(np.isfinite(w)):
            raise ValueError("weights must be finite")
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            w = np.full(m, 1.0 / float(m), dtype=float)
        else:
            w = w / w_sum

    # Aleatoric: E[H(N(mu_i, sig_i^2))] = sum w_i * sig_i / sqrt(pi).
    alea = float(np.sum(w * (sig / math.sqrt(math.pi))))

    # Total entropy of the mixture surrogate via pairwise E|Normal(mu_ij, sig_ij^2)|.
    mu_ij = mu[:, None] - mu[None, :]
    sig_ij = np.sqrt(np.maximum(0.0, sig[:, None] ** 2 + sig[None, :] ** 2))
    e_abs = expected_abs(mu_ij, sig_ij)
    e_abs = np.nan_to_num(e_abs, nan=0.0, posinf=0.0, neginf=0.0)
    total = 0.5 * float(np.sum((w[:, None] * w[None, :]) * e_abs))

    epi = float(max(0.0, total - alea))
    return float(total), float(alea), float(epi)


class FamilySelection(DataAudit):
    """Select and score admissible families using the configured budget."""

    @staticmethod
    def _scipy_family_param_count(dist: Any) -> int:
        """Count scipy continuous family params as shape args + loc + scale."""
        shapes = getattr(dist, "shapes", None)
        if shapes is None:
            return 2
        shape_text = str(shapes).strip()
        if not shape_text:
            return 2
        shape_count = len([part for part in shape_text.split(",") if str(part).strip()])
        return int(shape_count + 2)

    def _family_param_count(self, family_name: str) -> int:
        dist = self._base_distributions.get(str(family_name))
        if dist is None:
            return 0
        return self._scipy_family_param_count(dist)

    def _apply_distinct_value_family_gate(
        self,
        families: Set[str],
        audit: DataAuditReport,
    ) -> Set[str]:
        if not bool(getattr(self.config, "flex_family_distinct_gate_enabled", False)):
            return set(families)

        min_distinct = int(max(1, int(getattr(self.config, "flex_family_min_distinct", 15) or 15)))
        n_unique = int(getattr(audit, "n_unique", 0) or 0)
        if n_unique >= min_distinct:
            return set(families)

        gated = {
            str(name)
            for name in set(families)
            if self._family_param_count(str(name)) < 3
        }
        if gated:
            return gated

        # Defensive fallback for unusual custom candidate sets: keep any simple
        # family from the active library rather than reintroducing gated families.
        return {
            str(name)
            for name in self._base_distributions
            if self._family_param_count(str(name)) < 3
        } or set(families)

    def _apply_flexible_family_retention_margin(
        self,
        best_name: Optional[str],
        best_result: Optional[Any],
        all_results: Sequence[Any],
        *,
        criterion: str,
    ) -> Tuple[Optional[str], Optional[Any]]:
        margin = float(max(0.0, float(getattr(self.config, "flex_family_retention_margin", 0.0) or 0.0)))
        if margin <= 0.0 or best_name is None or best_result is None:
            return best_name, best_result
        crit = str(criterion or "simple").strip().lower()
        if crit not in {"", "simple"}:
            return best_name, best_result
        if self._family_param_count(str(best_name)) < 3:
            return best_name, best_result

        best_score = float(getattr(best_result, "simple_score", np.inf))
        if not np.isfinite(best_score):
            return best_name, best_result

        simple_candidates: List[Tuple[float, int, str, Any]] = []
        for result in all_results or []:
            if not getattr(result, "success", False):
                continue
            name = str(getattr(result, "name", "") or "")
            if not name or self._family_param_count(name) >= 3:
                continue
            score = float(getattr(result, "simple_score", np.inf))
            if not np.isfinite(score):
                continue
            simple_candidates.append((float(score), self._family_param_count(name), name, result))

        if not simple_candidates:
            return best_name, best_result

        simple_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        simple_score, _, simple_name, simple_result = simple_candidates[0]
        if simple_score <= best_score + margin:
            return simple_name, simple_result
        return best_name, best_result

    def generate_candidates(self, audit: DataAuditReport, feature_index: int = -1) -> Dict[str, sps.rv_continuous]:
        families = set(self._base_distributions.keys())

        if not self.config.use_support_filtering:
            if not bool(getattr(self.config, "flex_family_distinct_gate_enabled", False)):
                return dict(self._base_distributions)
            families = self._apply_distinct_value_family_gate(families, audit)
            return {
                name: self._base_distributions[name]
                for name in self._base_distributions
                if name in families
            }

        support = audit.support.inferred_support

        if support == "unit_interval":
            allowed = {"beta", "uniform", "triang", "powerlaw", "johnsonsb", "norm", "t", "laplace"}
            families = families.intersection(allowed)
        elif support == "positive":
            banned = {"johnsonsb"}
            families = families.difference(banned)
        else:
            # Real support: keep everything except hard unit-interval-only families when ranges are broad.
            if audit.support.max_value - audit.support.min_value > 2.5:
                families = families.difference(set(_UNIT_INTERVAL_ONLY_FAMILIES))
            # Real-valued features with meaningful negative mass should not evaluate
            # positive-only families (e.g., proteomics M-values).
            if float(getattr(audit, "frac_negative", 0.0) or 0.0) >= 0.05:
                families = families.difference(set(_POSITIVE_ONLY_FAMILIES))

        # Heaped data: keep families with smoother CDF shape flexibility.
        if audit.has_heaping:
            families.update({"norm", "laplace", "t", "johnsonsu"})

        if not families:
            families = set(self._base_distributions.keys())

        families = self._apply_distinct_value_family_gate(families, audit)

        return {name: self._base_distributions[name] for name in sorted(families)}

    def _build_selector(
        self,
        distributions: Dict[str, sps.rv_continuous],
        *,
        random_state: Optional[int] = None,
        compute_crps: Optional[bool] = None,
        interval_likelihood: bool = False,
        interval_delta: float = 0.0,
    ) -> UnifiedDistributionSelectorV6:
        compute_crps_effective = bool(getattr(self.config, "compute_crps", False)) if compute_crps is None else bool(compute_crps)
        return self._distribution_selector(
            distributions=distributions,
            robust_mode=self.config.robust_mode,
            use_adaptive_strategy=self.config.use_adaptive_strategy,
            use_lrt=self.config.use_lrt,
            use_cv=self.config.use_cv,
            n_jobs=int(getattr(self.config, "n_jobs", 1) or 1),
            use_lmoment_prescreen=bool(getattr(self.config, "use_lmoment_prescreen", False)),
            lmoment_prescreen_max_candidates=int(getattr(self.config, "lmoment_prescreen_max_candidates", 0) or 0),
            fit_estimator=str(getattr(self.config, "estimator", "mle") or "mle"),
            mps_maxiter=int(getattr(self.config, "mps_maxiter", 250) or 250),
            mps_tol=float(getattr(self.config, "mps_tol", 1e-6) or 1e-6),
            compute_ad=bool(getattr(self.config, "compute_ad", False)),
            ad_bootstrap_samples=int(getattr(self.config, "ad_bootstrap_samples", 0) or 0),
            compute_qq_pp=bool(getattr(self.config, "compute_qq_pp", False)),
            interval_likelihood=bool(interval_likelihood),
            interval_delta=float(max(0.0, interval_delta)),
            compute_crps=compute_crps_effective,
            crps_mc_samples=int(getattr(self.config, "crps_mc_samples", 96) or 96),
            crps_data_subsample=int(getattr(self.config, "crps_data_subsample", 256) or 256),
            random_state=random_state,
            mnpo_use_tritrust=bool(getattr(self.config, "mnpo_use_tritrust", True)),
            mnpo_include_crps=bool(getattr(self.config, "mnpo_include_crps", False)),
            mnpo_include_preq=bool(getattr(self.config, "mnpo_include_preq", False)),
            mnpo_use_qre_smoothing=bool(getattr(self.config, "mnpo_use_qre_smoothing", False)),
            mnpo_qre_temperature_gamma=float(getattr(self.config, "mnpo_qre_temperature_gamma", 1.0) or 1.0),
            mnpo_use_oracle_redundancy_penalty=bool(
                getattr(self.config, "mnpo_use_oracle_redundancy_penalty", False)
            ),
            mnpo_compute_tremble_sensitivity=bool(
                getattr(self.config, "mnpo_compute_tremble_sensitivity", False)
            ),
            preq_holdout_fraction=float(getattr(self.config, "preq_holdout_fraction", 0.20) or 0.20),
            preq_min_train=int(getattr(self.config, "preq_min_train", 20) or 20),
            preq_max_test_points=int(getattr(self.config, "preq_max_test_points", 128) or 128),
        )

    def select_best_distribution(
        self,
        data: np.ndarray,
        criterion: str = "simple",
        feature_index: int = -1,
        audit: Optional[DataAuditReport] = None,
    ) -> DistributionFitSummary:
        audit = self.audit_data(data) if audit is None else audit
        candidates_pre_filter = int(len(self._base_distributions))

        if audit.n_clean < 10 or audit.support.is_near_constant:
            if audit.n_clean < 10:
                reason = "insufficient_clean"
            elif bool(audit.support.is_near_constant):
                reason = "near_constant"
            else:
                reason = "fit_failed"
            return self._distribution_summary(
                feature_index=int(feature_index),
                family=None,
                params=None,
                cvm_p=float("nan"),
                ks_p=float("nan"),
                simple_score=float("nan"),
                confidence_set=tuple(),
                rejected=True,
                audit=audit,
                rejection_reason=reason,
                selected_family_support=None,
                candidates_pre_filter=candidates_pre_filter,
                candidates_post_filter=None,
            )

        candidates = self.generate_candidates(audit, feature_index=int(feature_index))
        candidates_post_filter = int(len(candidates))
        selector_seed = None
        if getattr(self.config, "random_state", None) is not None:
            base = int(getattr(self.config, "random_state"))
            # Derive a stable per-feature seed for bootstrap diagnostics.
            stride = 997
            offset = int(max(0, int(feature_index))) if int(feature_index) >= 0 else 0
            selector_seed = base + stride * offset
        crit = str(criterion).strip().lower()
        want_crps = bool(getattr(self.config, "compute_crps", False)) or crit == "crps" or (
            crit == "mnpo_oracle" and bool(getattr(self.config, "mnpo_include_crps", False))
        )
        interval_enabled = bool(getattr(self.config, "interval_likelihood", False))
        interval_delta = float(getattr(self.config, "interval_delta_override", 0.0) or 0.0)
        if interval_enabled and interval_delta <= 0.0:
            if bool(getattr(audit, "has_heaping", False)) and getattr(audit, "heaping_delta", None) is not None:
                try:
                    interval_delta = float(getattr(audit, "heaping_delta"))
                except Exception:
                    interval_delta = 0.0
            elif bool(getattr(audit, "is_integer_like", False)):
                interval_delta = 1.0
        interval_enabled = bool(interval_enabled and interval_delta > 0.0)

        selector = self._build_selector(
            candidates,
            random_state=selector_seed,
            compute_crps=want_crps,
            interval_likelihood=interval_enabled,
            interval_delta=interval_delta,
        )
        best_name, best_result, all_results = selector.select_best_distribution(data, criterion=criterion, verbose=False)
        best_name, best_result = self._apply_flexible_family_retention_margin(
            best_name,
            best_result,
            all_results,
            criterion=criterion,
        )

        if best_name is None or best_result is None:
            return self._distribution_summary(
                feature_index=int(feature_index),
                family=None,
                params=None,
                cvm_p=float("nan"),
                ks_p=float("nan"),
                simple_score=float("nan"),
                confidence_set=tuple(),
                rejected=True,
                audit=audit,
                rejection_reason="fit_failed",
                selected_family_support=None,
                candidates_pre_filter=candidates_pre_filter,
                candidates_post_filter=candidates_post_filter,
            )

        score_best = float(getattr(best_result, "simple_score", np.nan))
        confidence_set = self._build_confidence_set(all_results, score_best)

        cvm_p = float(getattr(best_result, "cvm_p", np.nan))
        ks_p = float(getattr(best_result, "ks_p", np.nan))
        selected_family_support = self._family_support_class(best_name)
        support_conflict = self._is_support_conflict(audit, selected_family_support)
        rejected = self._is_rejected(best_name, cvm_p, ks_p)
        rejection_reason: Optional[str] = None
        if rejected:
            rejection_reason = "support_conflict" if support_conflict else "gof_reject"

        cv_meta = getattr(best_result, "cv_result", None)
        cv_loglik_mean = None
        cv_loglik_std = None
        cv_score = None
        if cv_meta is not None and int(getattr(cv_meta, "successful_folds", 0) or 0) > 0:
            try:
                cv_loglik_mean = float(getattr(cv_meta, "cv_loglik_mean", float("nan")))
                cv_loglik_std = float(getattr(cv_meta, "cv_loglik_std", float("nan")))
                cv_score = float(getattr(cv_meta, "cv_score", float("nan")))
            except Exception:
                cv_loglik_mean = None
                cv_loglik_std = None
                cv_score = None

        crps_uq_total = None
        crps_uq_aleatoric = None
        crps_uq_epistemic = None
        if bool(getattr(self.config, "compute_crps_uq_decomposition", False)):
            try:
                member_names = list(confidence_set) if confidence_set else [str(best_name)]
                means: List[float] = []
                stds: List[float] = []
                weights: List[float] = []
                for name in member_names:
                    fr = None
                    for r in all_results:
                        if not getattr(r, "success", False):
                            continue
                        if str(getattr(r, "name", "")) != str(name):
                            continue
                        if getattr(r, "params", None) is None:
                            continue
                        fr = r
                        break
                    if fr is None:
                        continue
                    dist_obj = candidates.get(str(name))
                    if dist_obj is None:
                        continue
                    params = tuple(getattr(fr, "params"))
                    try:
                        mu = float(dist_obj.mean(*params))
                        std = float(dist_obj.std(*params))
                    except Exception:
                        continue
                    if not (np.isfinite(mu) and np.isfinite(std) and std >= 0.0):
                        continue
                    means.append(float(mu))
                    stds.append(float(std))
                    w_raw = getattr(fr, "mnpo_weight", None)
                    w_val = float("nan")
                    if w_raw is not None:
                        try:
                            w_val = float(w_raw)
                        except Exception:
                            w_val = float("nan")
                    weights.append(w_val)

                if means:
                    w = None
                    if crit == "mnpo_oracle":
                        w_arr = np.asarray(weights, dtype=float)
                        if np.all(np.isfinite(w_arr)) and float(np.sum(w_arr)) > 0.0:
                            w = w_arr.tolist()
                    crps_uq_total, crps_uq_aleatoric, crps_uq_epistemic = self._decompose_uncertainty(
                        means, stds, weights=w
                    )
            except Exception:
                crps_uq_total = None
                crps_uq_aleatoric = None
                crps_uq_epistemic = None

        return self._distribution_summary(
            feature_index=int(feature_index),
            family=str(best_name),
            params=tuple(best_result.params) if getattr(best_result, "params", None) is not None else None,
            cvm_p=cvm_p,
            ks_p=ks_p,
            simple_score=score_best,
            confidence_set=confidence_set,
            rejected=rejected,
            audit=audit,
            ad_stat=(None if getattr(best_result, "ad_stat", None) is None else float(getattr(best_result, "ad_stat"))),
            ad_p=(None if getattr(best_result, "ad_p", None) is None else float(getattr(best_result, "ad_p"))),
            qq_r2=(None if getattr(best_result, "qq_r2", None) is None else float(getattr(best_result, "qq_r2"))),
            pp_r2=(None if getattr(best_result, "pp_r2", None) is None else float(getattr(best_result, "pp_r2"))),
            pp_mae=(None if getattr(best_result, "pp_mae", None) is None else float(getattr(best_result, "pp_mae"))),
            aic=(None if not np.isfinite(getattr(best_result, "aic", np.nan)) else float(getattr(best_result, "aic"))),
            aicc=(None if not np.isfinite(getattr(best_result, "aicc", np.nan)) else float(getattr(best_result, "aicc"))),
            bic=(None if not np.isfinite(getattr(best_result, "bic", np.nan)) else float(getattr(best_result, "bic"))),
            loglik=(None if not np.isfinite(getattr(best_result, "loglik", np.nan)) else float(getattr(best_result, "loglik"))),
            crps=(None if getattr(best_result, "crps", None) is None or not np.isfinite(float(getattr(best_result, "crps"))) else float(getattr(best_result, "crps"))),
            crps_uq_total=None if crps_uq_total is None or not np.isfinite(float(crps_uq_total)) else float(crps_uq_total),
            crps_uq_aleatoric=None
            if crps_uq_aleatoric is None or not np.isfinite(float(crps_uq_aleatoric))
            else float(crps_uq_aleatoric),
            crps_uq_epistemic=None
            if crps_uq_epistemic is None or not np.isfinite(float(crps_uq_epistemic))
            else float(crps_uq_epistemic),
            preq_loglik_mean=(
                None
                if getattr(best_result, "preq_loglik_mean", None) is None
                or not np.isfinite(float(getattr(best_result, "preq_loglik_mean")))
                else float(getattr(best_result, "preq_loglik_mean"))
            ),
            cv_loglik_mean=(None if cv_loglik_mean is None or not np.isfinite(cv_loglik_mean) else float(cv_loglik_mean)),
            cv_loglik_std=(None if cv_loglik_std is None or not np.isfinite(cv_loglik_std) else float(cv_loglik_std)),
            cv_score=(None if cv_score is None or not np.isfinite(cv_score) else float(cv_score)),
            fit_method=(None if getattr(best_result, "fit_method", None) is None else str(getattr(best_result, "fit_method"))),
            mnpo_weight=(None if getattr(best_result, "mnpo_weight", None) is None else float(getattr(best_result, "mnpo_weight"))),
            rejection_reason=rejection_reason,
            selected_family_support=selected_family_support,
            candidates_pre_filter=candidates_pre_filter,
            candidates_post_filter=candidates_post_filter,
        )

    def _build_confidence_set(self, all_results: Sequence[Any], score_best: float) -> Tuple[str, ...]:
        if not np.isfinite(score_best):
            return tuple()

        margin = max(1e-6, float(self.config.confidence_margin))
        keep: List[str] = []
        for r in all_results:
            if not getattr(r, "success", False):
                continue
            score = float(getattr(r, "simple_score", np.inf))
            if np.isfinite(score) and score <= score_best + margin:
                keep.append(str(getattr(r, "name", "")))
        return tuple(sorted(set(keep)))

    def _is_rejected(self, family: Optional[str], cvm_p: float, ks_p: float) -> bool:
        if family is None:
            return True
        if not self.config.rejection_gate:
            return False
        thr = float(self.config.rejection_p_threshold)
        cvm_bad = (not np.isfinite(cvm_p)) or cvm_p < thr
        ks_bad = (not np.isfinite(ks_p)) or ks_p < thr
        return bool(cvm_bad and ks_bad)
