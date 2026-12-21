"""Univariate training-data audits and distribution support inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set, Tuple

import numpy as np

_POSITIVE_ONLY_FAMILIES: Set[str] = {
    "expon",
    "gamma",
    "lognorm",
    "weibull_min",
    "pareto",
    "invweibull",
    "invgauss",
    "geninvgauss",
    "invgamma",
    "fisk",
    "genpareto",
    "gengamma",
}
_UNIT_INTERVAL_ONLY_FAMILIES: Set[str] = {"beta", "powerlaw", "triang", "johnsonsb"}


@dataclass
class SupportProfile:
    inferred_support: str
    frac_zero: float
    min_value: float
    max_value: float
    unique_ratio: float
    is_near_constant: bool


@dataclass
class DataAuditReport:
    n_raw: int
    n_clean: int
    n_missing: int
    n_unique: int
    support: SupportProfile
    has_heaping: bool
    heaping_delta: Optional[float]
    outlier_fraction: float
    # Optional diagnostics flags (opt-in via DistributionFitterConfig).
    frac_negative: float = 0.0
    is_integer_like: bool = False
    zero_inflated: bool = False
    dip_stat: Optional[float] = None
    mode_count: Optional[int] = None
    is_multimodal: Optional[bool] = None
    too_few_unique: bool = False


class DataAudit:
    """Summarize observed support and flag incompatible distribution families."""

    def audit_data(self, data: np.ndarray) -> DataAuditReport:
        arr = np.asarray(data, dtype=float).ravel()
        finite_mask = np.isfinite(arr)
        clean = arr[finite_mask]

        if clean.size == 0:
            support = self._support_profile(
                inferred_support="unknown",
                frac_zero=0.0,
                min_value=float("nan"),
                max_value=float("nan"),
                unique_ratio=0.0,
                is_near_constant=True,
            )
            return self._audit_report(
                n_raw=int(arr.size),
                n_clean=0,
                n_missing=int(arr.size),
                n_unique=0,
                support=support,
                has_heaping=False,
                heaping_delta=None,
                outlier_fraction=0.0,
            )

        min_val = float(np.min(clean))
        max_val = float(np.max(clean))
        frac_zero = float(np.mean(np.isclose(clean, 0.0, atol=1e-12)))
        frac_negative = float(np.mean(clean < -1e-12))
        n_unique = int(np.unique(clean).size)
        unique_ratio = float(n_unique / max(1, clean.size))
        is_near_constant = bool(np.std(clean) < 1e-10 or unique_ratio < 0.01)
        too_few_unique = bool(n_unique <= 5 and int(clean.size) >= 50)
        is_integer_like = self._is_integer_like(clean, n_unique=n_unique)
        zero_inflated = bool(frac_zero >= 0.10 and min_val >= -1e-10 and max_val > 0.0 and int(clean.size) >= 30)

        inferred_support = "real"
        if min_val >= -1e-10:
            inferred_support = "positive"
        if min_val >= -1e-10 and max_val <= 1.0 + 1e-10:
            inferred_support = "unit_interval"

        has_heaping, heaping_delta = self._detect_heaping(clean)
        outlier_fraction = self._estimate_outlier_fraction(clean)
        dip_stat = None
        mode_count = None
        is_multimodal = None
        if bool(getattr(self.config, "compute_dip", False)):
            dip_stat = self._compute_simple_dip_stat(clean)
            bins = int(getattr(self.config, "dip_hist_bins", 40) or 40)
            mode_count = self._estimate_mode_count(clean, bins=bins)
            is_multimodal = bool(int(mode_count or 0) >= 2)

        support = self._support_profile(
            inferred_support=inferred_support,
            frac_zero=frac_zero,
            min_value=min_val,
            max_value=max_val,
            unique_ratio=unique_ratio,
            is_near_constant=is_near_constant,
        )

        return self._audit_report(
            n_raw=int(arr.size),
            n_clean=int(clean.size),
            n_missing=int(arr.size - clean.size),
            n_unique=n_unique,
            support=support,
            has_heaping=has_heaping,
            heaping_delta=heaping_delta,
            outlier_fraction=float(outlier_fraction),
            frac_negative=float(frac_negative),
            is_integer_like=bool(is_integer_like),
            zero_inflated=bool(zero_inflated),
            dip_stat=None if dip_stat is None else float(dip_stat),
            mode_count=None if mode_count is None else int(mode_count),
            is_multimodal=None if is_multimodal is None else bool(is_multimodal),
            too_few_unique=bool(too_few_unique),
        )

    @staticmethod
    def _detect_heaping(clean: np.ndarray) -> Tuple[bool, Optional[float]]:
        if clean.size < 30:
            return False, None

        best_delta = None
        best_score = 0.0
        # Heuristic deltas; extend as needed.
        for delta in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            snapped = np.isclose(clean / delta, np.round(clean / delta), atol=0.02)
            score = float(np.mean(snapped))
            if score > best_score:
                best_score = score
                best_delta = float(delta)

        # Signal strong heaping when a large fraction lands on grid points.
        return bool(best_score >= 0.40), best_delta

    @staticmethod
    def _estimate_outlier_fraction(clean: np.ndarray) -> float:
        if clean.size < 10:
            return 0.0
        q1, q3 = np.percentile(clean, [25, 75])
        iqr = q3 - q1
        if iqr < 1e-12:
            return 0.0
        lower = q1 - 3.0 * iqr
        upper = q3 + 3.0 * iqr
        frac = float(np.mean((clean < lower) | (clean > upper)))
        return frac

    @staticmethod
    def _is_integer_like(clean: np.ndarray, *, n_unique: Optional[int] = None) -> bool:
        """Heuristic: detect discrete/integer-like values masquerading as continuous."""
        if clean.size < 10:
            return False
        if n_unique is None:
            n_unique = int(np.unique(clean).size)
        if int(n_unique) <= 2:
            return True
        # Only consider it integer-like when most values are close to an integer.
        atol = 1e-8
        frac_int = float(np.mean(np.isclose(clean, np.round(clean), atol=atol)))
        return bool(frac_int >= 0.98 and int(n_unique) <= int(max(12, 0.10 * clean.size)))

    @staticmethod
    def _compute_simple_dip_stat(clean: np.ndarray) -> float:
        """Cheap dip-like statistic (not Hartigan's exact dip): max |F_n - U| on [min, max]."""
        if clean.size < 10:
            return 0.0
        x = np.sort(np.asarray(clean, dtype=float).ravel())
        if x.size < 2:
            return 0.0
        x0 = float(x[0])
        x1 = float(x[-1])
        if not np.isfinite(x0) or not np.isfinite(x1) or x1 <= x0:
            return 0.0
        n = int(x.size)
        empirical = (np.arange(1, n + 1, dtype=float) / float(n))
        uniform = (x - x0) / (x1 - x0)
        stat = float(np.max(np.abs(empirical - uniform)))
        if not np.isfinite(stat):
            return 0.0
        return float(np.clip(stat, 0.0, 1.0))

    @staticmethod
    def _estimate_mode_count(clean: np.ndarray, *, bins: int = 40) -> int:
        """Count histogram modes using light smoothing; intended as a cheap mixture flag."""
        if clean.size < 30:
            return 1
        x = np.asarray(clean, dtype=float).ravel()
        if x.size < 2 or not np.isfinite(np.min(x)) or not np.isfinite(np.max(x)):
            return 1
        if float(np.max(x)) <= float(np.min(x)):
            return 1

        nbins = int(max(10, min(120, bins)))
        hist, _ = np.histogram(x, bins=nbins)
        if hist.size < 3 or int(np.sum(hist)) <= 0:
            return 1

        # Smooth to reduce spurious local maxima on small samples.
        kernel = np.array([1.0, 2.0, 1.0], dtype=float)
        smooth = np.convolve(hist.astype(float), kernel / float(np.sum(kernel)), mode="same")
        peak_thr = 0.05 * float(np.max(smooth))
        if not np.isfinite(peak_thr) or peak_thr <= 0.0:
            return 1

        peaks = 0
        for i in range(1, smooth.size - 1):
            if smooth[i] >= peak_thr and smooth[i] > smooth[i - 1] and smooth[i] > smooth[i + 1]:
                peaks += 1
        return int(max(1, peaks))

    @staticmethod
    def _family_support_class(family: Optional[str]) -> Optional[str]:
        if family is None:
            return None
        name = str(family)
        if name in _POSITIVE_ONLY_FAMILIES:
            return "positive"
        if name in _UNIT_INTERVAL_ONLY_FAMILIES:
            return "unit_interval"
        return "real"

    @staticmethod
    def _is_support_conflict(audit: DataAuditReport, family_support: Optional[str]) -> bool:
        if family_support is None:
            return False
        if str(getattr(audit.support, "inferred_support", "")) != "real":
            return False
        if str(family_support) != "positive":
            return False
        return bool(float(getattr(audit, "frac_negative", 0.0) or 0.0) >= 0.05)
