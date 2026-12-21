"""Paired classifier comparisons after training and prediction are complete.

Only this reporting layer sees held-out scores. The resampling unit is a
dataset, with repeated draws averaged inside each dataset. Bootstrap ranges
describe panel sensitivity, not population-level uncertainty.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np
from scipy.stats import wilcoxon

from tabnetics.datasets.source_families import source_family_coverage

from .diagnostics import harm_tail


def _ba(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError("Balanced accuracy must be finite in [0, 1]")
    return float(value)


def _mean(values):
    return float(np.mean(list(values)))


def _panel(cells, datasets, seeds):
    expected = {(dataset, seed) for dataset in datasets for seed in seeds}
    if not expected or len(expected) != len(datasets) * len(seeds):
        raise ValueError("Expected distinct datasets and seeds")
    rows, tiers, seen = [], {}, set()
    for row in cells:
        key = (row["dataset"], row["seed"])
        if key in seen or key not in expected:
            raise ValueError(f"Duplicate or unexpected draw {key}")
        if not row.get("tier") or tiers.setdefault(key[0], row["tier"]) != row["tier"]:
            raise ValueError(f"Inconsistent tier for {key[0]}")
        if not row.get("split_fingerprint") or not row.get("inner_split_sha256"):
            raise ValueError(f"Missing split identity for {key}")
        seen.add(key)
        rows.append(row)
    if seen != expected:
        raise ValueError(f"Missing draws: {sorted(expected - seen)}")
    rows.sort(key=lambda r: (r["dataset"], r["seed"]))
    return rows, tiers


def _contrast(scores, control, rows, tiers, coverage):
    paired = [
        (value, ref, row)
        for value, ref, row in zip(scores, control, rows, strict=True)
        if value is not None and ref is not None
    ]
    counts = Counter(row["dataset"] for _, _, row in paired)
    expected = Counter(row["dataset"] for row in rows)
    # A missing draw removes the entire dataset from the comparison. Report
    # excluded rows and never pass the screen with partial coverage.
    complete = sorted(d for d in expected if counts[d] == expected[d])
    partial = sorted(set(expected) - set(complete))
    result = {
        "paired_draws": len(paired),
        "datasets": len(complete),
        "excluded_datasets": partial,
        "follow_up": False,
    }
    if not complete:
        return result
    by_dataset = {}
    for d in complete:
        x = [(a, b) for a, b, row in paired if row["dataset"] == d]
        score, ref = np.mean(x, axis=0)
        by_dataset[d] = {
            "ba": float(score),
            "control": float(ref),
            "delta": float(score - ref),
        }
    delta = {d: item["delta"] for d, item in by_dataset.items()}
    differences = np.array(list(delta.values()))
    rng = np.random.default_rng(42)
    boot = rng.choice(differences, size=(5000, len(complete))).mean(axis=1)
    per_tier = {
        tier: _mean(delta[d] for d in complete if tiers[d] == tier)
        for tier in sorted({tiers[d] for d in complete})
    }
    resolved = {
        r["dataset_id"]: r["family_id"]
        for r in coverage["records"]
        if r["dataset_id"] in complete and r["status"] == "known_catalog_relation"
    }
    families = {
        family: _mean(delta[d] for d, f in resolved.items() if f == family)
        for family in sorted(set(resolved.values()))
    }
    signed = np.round(differences, 12)
    result.update(
        by_dataset=by_dataset,
        by_tier=per_tier,
        catalog_family_deltas=families,
        unresolved_datasets=sorted(set(complete) - set(resolved)),
        catalog_family_mean_delta=_mean(families.values()) if families else None,
        ba=_mean(d["ba"] for d in by_dataset.values()),
        control_ba=_mean(d["control"] for d in by_dataset.values()),
        delta=_mean(differences),
        median_delta=float(np.median(differences)),
        bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        wilcoxon_two_sided=float(wilcoxon(signed).pvalue) if np.any(signed) else 1.0,
        wins=int(sum(signed > 0)),
        losses=int(sum(signed < 0)),
        ties=int(sum(signed == 0)),
        losses_at_least_005=int(sum(signed <= -0.05)),
        worst_dataset=min(delta, key=delta.get),
        follow_up=not partial
        and _mean(differences) >= 0.01
        and min(per_tier.values()) >= -0.005,
    )
    return result


def summarize_panel(
    cells: Sequence[Mapping],
    *,
    datasets: Sequence[str],
    seeds: Sequence[int],
    profiles: Sequence[str],
    control: str,
    pools: Mapping[str, Sequence[str]] | None = None,
    harm_tail_size: int | None = None,
):
    """Compare predeclared decisions and, separately, optimistic hindsight scores.

    The first pool is the original roster. Optional pools use a common set
    of candidate refits. An admissible ceiling is undefined if every trial
    was rejected, even when the real policy returned a fallback.
    """
    if not profiles or control not in profiles or len(set(profiles)) != len(profiles):
        raise ValueError("Expected unique profiles including the control")
    rows, tiers = _panel(cells, datasets, seeds)
    if harm_tail_size is not None:
        from tabnetics.core._checks import count

        count(harm_tail_size, "harm_tail_size", low=1, high=len(tiers))
    coverage = source_family_coverage(sorted(tiers))
    values = {}
    for name in profiles:
        values[name] = [
            _ba(p["outer_ba"])
            if (p := row["profiles"][name])["status"] == "complete"
            else None
            for row in rows
        ]

    def compare(vector):
        return _contrast(vector, values[control], rows, tiers, coverage)

    report = {
        "draws": len(rows),
        "control": control,
        "source_coverage": coverage,
        "policies": {},
    }
    for name in profiles:
        trials = [r["profiles"][name] for r in rows]
        successful = [t for t in trials if t["status"] == "complete"]
        summary = compare(values[name])
        if harm_tail_size is not None:
            summary["harm_tail"] = None
            if not summary["excluded_datasets"]:
                matched = summary["by_dataset"]
                tail = harm_tail(
                    [-d["delta"] for d in matched.values()], k=harm_tail_size
                )
                tail["datasets"] = [list(matched)[i] for i in tail.pop("tail_rows")]
                summary["harm_tail"] = tail
        summary.update(
            failures=len(trials) - len(successful),
            winners=dict(Counter(t["winner"] for t in successful)),
            fallbacks=dict(
                Counter(t["fallback"] for t in successful if t.get("fallback"))
            ),
            seconds=sum(float(t["seconds"]) for t in trials),
        )
        report["policies"][name] = summary
    if not pools:
        return report
    report["retrospective"] = {}
    for label, names in pools.items():
        if not names or len(set(names)) != len(names):
            raise ValueError("Expected nonempty distinct candidates per pool")
        fixed, candidate_counts = {}, {}
        for name in names:
            refits = [row["refits"][name] for row in rows]
            scores = [
                _ba(t["outer_ba"]) if t["status"] == "complete" else None
                for t in refits
            ]
            candidate_counts[name] = {
                "complete": len(rows) - scores.count(None),
                "admissible": sum(
                    t.get("admissible", False) and t["status"] == "complete"
                    for t in refits
                ),
                "failures": dict(
                    Counter(t["status"] for t in refits if t["status"] != "complete")
                ),
                "cv_seconds": sum(float(t.get("cv_seconds", 0.0)) for t in refits),
                "refit_seconds": sum(float(t.get("seconds", 0.0)) for t in refits),
            }
            if None not in scores:
                fixed[name] = _mean(scores)
        best = min(fixed, key=lambda n: (-fixed[n], n)) if fixed else None
        section = {"fixed_ba": fixed, "best_fixed": best, "coverage": candidate_counts}
        for key, gated in (("all_scored", False), ("admissible", True)):
            maxima, winners = [], Counter()
            for row in rows:
                eligible = {
                    n: t["outer_ba"]
                    for n in names
                    if (t := row["refits"][n])["status"] == "complete"
                    and (t["admissible"] or not gated)
                }
                winner = (
                    min(eligible, key=lambda n: (-eligible[n], n)) if eligible else None
                )
                winners[winner or "unavailable"] += 1
                maxima.append(eligible.get(winner))
            hindsight = compare(maxima)
            hindsight.pop("follow_up")
            valid = [v for v in maxima if v is not None]
            hindsight["available_draw_mean"] = _mean(valid) if valid else None
            hindsight["available_draws"] = len(valid)
            hindsight["maximizers_first_tie_by_name"] = dict(winners)
            hindsight["mean_regret_by_policy"] = {
                name: _contrast(maxima, vals, rows, tiers, coverage).get("delta")
                for name, vals in values.items()
            }
            section[key] = hindsight
        report["retrospective"][label] = section
    return report
