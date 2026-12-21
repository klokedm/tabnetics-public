"""Seeded samples and expected outcomes for distribution-fitting validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.stats as sps

from .registry import DatasetSpec as ValidationDatasetSpec


@dataclass
class DistributionCase:
    case_id: str
    data: np.ndarray
    true_family: Optional[str] = None
    true_params: Optional[Tuple[float, ...]] = None
    acceptable_families: Optional[Tuple[str, ...]] = None
    expect_rejection: bool = False
    notes: str = ""


def _random_params_for_family(family: str, rng: np.random.Generator) -> Tuple[Tuple[float, ...], np.ndarray]:
    n = 1
    if family == "norm":
        loc = float(rng.normal(0.0, 2.0))
        scale = float(rng.uniform(0.8, 3.0))
        params = (loc, scale)
        data = sps.norm.rvs(*params, size=n)
    elif family == "expon":
        loc = 0.0
        scale = float(rng.uniform(0.4, 3.0))
        params = (loc, scale)
        data = sps.expon.rvs(*params, size=n)
    elif family == "gamma":
        a = float(rng.uniform(1.2, 6.0))
        loc = 0.0
        scale = float(rng.uniform(0.5, 3.0))
        params = (a, loc, scale)
        data = sps.gamma.rvs(*params, size=n)
    elif family == "weibull_min":
        c = float(rng.uniform(0.8, 3.5))
        loc = 0.0
        scale = float(rng.uniform(0.6, 3.0))
        params = (c, loc, scale)
        data = sps.weibull_min.rvs(*params, size=n)
    elif family == "lognorm":
        s = float(rng.uniform(0.35, 1.2))
        loc = 0.0
        scale = float(rng.uniform(0.8, 2.5))
        params = (s, loc, scale)
        data = sps.lognorm.rvs(*params, size=n)
    elif family == "beta":
        a = float(rng.uniform(0.8, 4.0))
        b = float(rng.uniform(0.8, 4.0))
        loc = 0.0
        scale = 1.0
        params = (a, b, loc, scale)
        data = sps.beta.rvs(*params, size=n)
    elif family == "t":
        df = float(rng.uniform(2.5, 12.0))
        loc = float(rng.normal(0.0, 0.25))
        scale = float(rng.uniform(0.9, 2.0))
        params = (df, loc, scale)
        data = sps.t.rvs(*params, size=n)
    elif family == "uniform":
        loc = float(rng.uniform(-3.0, 2.0))
        scale = float(rng.uniform(1.0, 6.0))
        params = (loc, scale)
        data = sps.uniform.rvs(*params, size=n)
    elif family == "laplace":
        loc = float(rng.normal(0.0, 0.2))
        scale = float(rng.uniform(0.8, 1.6))
        params = (loc, scale)
        data = sps.laplace.rvs(*params, size=n)
    elif family == "pareto":
        b = float(rng.uniform(1.2, 3.5))
        loc = 0.0
        scale = float(rng.uniform(0.8, 3.0))
        params = (b, loc, scale)
        data = sps.pareto.rvs(*params, size=n)
    else:
        raise ValueError(f"Unsupported family for synthetic sampling: {family}")

    return params, np.asarray(data, dtype=float)


def _generate_distribution_cases(spec: ValidationDatasetSpec, seed: int) -> List[DistributionCase]:
    rng = np.random.default_rng(seed)
    profile = str(spec.params.get("profile", ""))

    def sample_family_case(case_id: str, family: str, n: int, notes: str = "") -> DistributionCase:
        params, _ = _random_params_for_family(family, rng)
        data = np.asarray(getattr(sps, family).rvs(*params, size=n, random_state=rng), dtype=float)
        return DistributionCase(
            case_id=case_id,
            data=data,
            true_family=family,
            true_params=params,
            notes=notes,
        )

    cases: List[DistributionCase] = []

    if profile == "synthetic_parametric":
        families = ["norm", "expon", "gamma", "weibull_min", "lognorm", "beta", "t", "uniform"]
        for n in (50, 100, 500):
            for family in families:
                params, _ = _random_params_for_family(family, rng)
                data = np.asarray(getattr(sps, family).rvs(*params, size=n, random_state=rng), dtype=float)
                cases.append(
                    DistributionCase(
                        case_id=f"{family}_n{n}",
                        data=data,
                        true_family=family,
                        true_params=params,
                    )
                )
        return cases

    if profile == "actuarial":
        families = ["lognorm", "pareto", "gamma", "weibull_min"]
        for family in families:
            for n in (300, 1200):
                params, _ = _random_params_for_family(family, rng)
                data = np.asarray(getattr(sps, family).rvs(*params, size=n, random_state=rng), dtype=float)
                cases.append(
                    DistributionCase(
                        case_id=f"{family}_loss_n{n}",
                        data=data,
                        true_family=family,
                        true_params=params,
                    )
                )
        return cases

    if profile == "reliability":
        for family, n in (("weibull_min", 45), ("expon", 90), ("lognorm", 180)):
            params, _ = _random_params_for_family(family, rng)
            data = np.asarray(getattr(sps, family).rvs(*params, size=n, random_state=rng), dtype=float)
            cases.append(
                DistributionCase(
                    case_id=f"{family}_reliability_n{n}",
                    data=data,
                    true_family=family,
                    true_params=params,
                )
            )
        return cases

    if profile == "financial":
        for n, df in ((500, 8.0), (1000, 5.0), (2000, 3.5)):
            data = sps.t.rvs(df=df, loc=0.0, scale=1.0, size=n, random_state=rng)
            # Mild volatility clustering proxy.
            vol = np.abs(rng.normal(1.0, 0.18, size=n))
            data = data * vol
            cases.append(
                DistributionCase(
                    case_id=f"returns_t_df{df:.1f}_n{n}",
                    data=np.asarray(data, dtype=float),
                    true_family="t",
                    true_params=(df, 0.0, 1.0),
                    notes="Synthetic heavy-tailed returns proxy",
                )
            )
        return cases

    if profile == "hydrology":
        for n in (120, 365 * 4):
            gamma_part = sps.gamma.rvs(2.0, 0.0, 4.0, size=n, random_state=rng)
            zero_mask = rng.random(n) < 0.18
            gamma_part = np.asarray(gamma_part, dtype=float)
            gamma_part[zero_mask] = 0.0
            cases.append(
                DistributionCase(
                    case_id=f"rain_gamma_zero_inflated_n{n}",
                    data=gamma_part,
                    true_family="gamma",
                    true_params=(2.0, 0.0, 4.0),
                    notes="Zero-inflated rainfall proxy",
                )
            )
        return cases

    if profile == "internet":
        for n in (2000, 6000):
            mix = rng.random(n)
            pareto = sps.pareto.rvs(1.8, 0.0, 1.2, size=n, random_state=rng)
            logn = sps.lognorm.rvs(1.0, 0.0, 1.8, size=n, random_state=rng)
            data = np.where(mix < 0.65, pareto, logn)
            cases.append(
                DistributionCase(
                    case_id=f"traffic_heavy_tail_n{n}",
                    data=np.asarray(data, dtype=float),
                    acceptable_families=("pareto", "lognorm", "t"),
                    notes="Heavy-tailed traffic/file-size proxy",
                )
            )
        return cases

    if profile == "contaminated":
        base_families = ["norm", "gamma", "weibull_min"]
        for family in base_families:
            params, _ = _random_params_for_family(family, rng)
            base = np.asarray(getattr(sps, family).rvs(*params, size=500, random_state=rng), dtype=float)
            for eps in (0.05, 0.10, 0.20):
                n = base.size
                contam_mask = rng.random(n) < eps
                contam_vals = sps.t.rvs(df=1.0, loc=0.0, scale=max(1.0, np.std(base) * 4), size=n, random_state=rng)
                mixed = base.copy()
                mixed[contam_mask] = contam_vals[contam_mask]
                cases.append(
                    DistributionCase(
                        case_id=f"{family}_eps{int(eps*100)}",
                        data=mixed,
                        true_family=family,
                        true_params=params,
                        notes=f"{family} contaminated with heavy-tailed outliers ({eps:.0%})",
                    )
                )
        return cases

    if profile == "heaped":
        for family in ("norm", "expon", "lognorm"):
            params, _ = _random_params_for_family(family, rng)
            raw = np.asarray(getattr(sps, family).rvs(*params, size=800, random_state=rng), dtype=float)
            for delta in (1.0, 5.0, 10.0):
                rounded = np.round(raw / delta) * delta
                cases.append(
                    DistributionCase(
                        case_id=f"{family}_rounded_{delta:g}",
                        data=rounded,
                        true_family=family,
                        true_params=params,
                        notes=f"Rounded to nearest {delta:g}",
                    )
                )
        return cases

    if profile == "tail_discrimination":
        for n in (50, 100, 200):
            for family in ("gamma", "lognorm", "weibull_min"):
                params, _ = _random_params_for_family(family, rng)
                data = np.asarray(getattr(sps, family).rvs(*params, size=n, random_state=rng), dtype=float)
                cases.append(
                    DistributionCase(
                        case_id=f"tail_{family}_n{n}",
                        data=data,
                        true_family=family,
                        true_params=params,
                    )
                )
        return cases

    if profile == "near_symmetric":
        for n in (30, 50, 75):
            # Logistic is not in the default selector library; include near-equivalent acceptable families.
            logistic_data = sps.logistic.rvs(loc=0.0, scale=1.0, size=n, random_state=rng)
            cases.append(
                DistributionCase(
                    case_id=f"near_symmetric_logistic_n{n}",
                    data=np.asarray(logistic_data, dtype=float),
                    acceptable_families=("norm", "t", "laplace", "johnsonsu"),
                    notes="True logistic; accepted nearest in candidate library",
                )
            )
            for family in ("norm", "t", "laplace"):
                params, _ = _random_params_for_family(family, rng)
                data = np.asarray(getattr(sps, family).rvs(*params, size=n, random_state=rng), dtype=float)
                cases.append(
                    DistributionCase(
                        case_id=f"near_symmetric_{family}_n{n}",
                        data=data,
                        true_family=family,
                        true_params=params,
                    )
                )
        return cases

    if profile == "out_of_library":
        for n in (120, 500, 1000):
            # Stable distribution (alpha=1.5) is out of default selector library.
            stable = sps.levy_stable.rvs(1.5, 0.1, loc=0.0, scale=1.0, size=n, random_state=rng)
            cases.append(
                DistributionCase(
                    case_id=f"stable_alpha1.5_n{n}",
                    data=np.asarray(stable, dtype=float),
                    expect_rejection=True,
                    notes="Out-of-library stable distribution",
                )
            )
            # Sinh-arcsinh transform proxy (also out-of-library functional form).
            z = rng.normal(0.0, 1.0, size=n)
            sas = np.sinh(np.arcsinh(z) + 0.8)
            cases.append(
                DistributionCase(
                    case_id=f"sinh_arcsinh_n{n}",
                    data=np.asarray(sas, dtype=float),
                    expect_rejection=True,
                    notes="Out-of-library sinh-arcsinh style sample",
                )
            )
        return cases

    if profile == "mixtures":
        for n in (100, 300):
            for separation in (1.0, 2.0, 3.0):
                mix = rng.random(n)
                comp_a = rng.normal(loc=-0.5 * separation, scale=1.0, size=n)
                comp_b = rng.normal(loc=0.5 * separation, scale=1.0, size=n)
                data = np.where(mix < 0.5, comp_a, comp_b)
                cases.append(
                    DistributionCase(
                        case_id=f"gaussian_mix_sep{separation:.1f}_n{n}",
                        data=np.asarray(data, dtype=float),
                        expect_rejection=True,
                        notes="Two-component Gaussian mixture",
                    )
                )
        return cases

    raise ValueError(f"Unsupported distribution benchmark profile: {profile}")
