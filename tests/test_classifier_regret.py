"""Reporting must keep trained choices separate from retrospective maxima."""

import pytest
from tabnetics.validation.classifier_regret import summarize_panel


def draws():
    for d, tier in [("srbct_khan", "easy"), ("unknown_dataset", "hard")]:
        for seed in (1, 2):
            yield {
                "dataset": d,
                "tier": tier,
                "seed": seed,
                "split_fingerprint": str(seed),
                "inner_split_sha256": str(seed),
                "profiles": {
                    "base": {
                        "status": "complete",
                        "outer_ba": 0.6,
                        "winner": "lr",
                        "seconds": 1.0,
                    },
                    "new": {
                        "status": "complete",
                        "outer_ba": 0.7 if tier == "easy" else 0.59,
                        "winner": "kernel",
                        "seconds": 2.0,
                        "fallback": "gate" if seed == 1 else None,
                    },
                },
                "refits": {
                    "lr": {"status": "complete", "outer_ba": 0.6, "admissible": True},
                    "kernel": {
                        "status": "complete",
                        "outer_ba": 1.0 if seed == 1 else 0.1,
                        "admissible": False,
                    },
                    "tree": {"status": "not_scored", "admissible": False},
                },
            }


def report(cells):
    return summarize_panel(
        cells,
        datasets=["srbct_khan", "unknown_dataset"],
        seeds=[1, 2],
        profiles=["base", "new"],
        control="base",
        pools={"all": ("lr", "kernel", "tree")},
    )


def test_dataset_level_differences_and_optimistic_references():
    cells = list(draws())
    result = report(cells)
    assert result == report(list(reversed(cells)))
    new = result["policies"]["new"]
    assert new["delta"] == pytest.approx(0.045)
    assert new["by_tier"] == pytest.approx({"easy": 0.1, "hard": -0.01})
    assert new["fallbacks"] == {"gate": 2}
    assert "unknown_dataset" in new["unresolved_datasets"]
    assert not new["follow_up"]  # harm on the hard tier
    best = result["retrospective"]["all"]
    assert best["fixed_ba"] == pytest.approx({"lr": 0.6, "kernel": 0.55})
    assert best["best_fixed"] == "lr"
    assert best["all_scored"]["ba"] == pytest.approx(0.8)
    assert best["admissible"]["ba"] == pytest.approx(0.6)
    assert best["all_scored"]["mean_regret_by_policy"]["base"] == pytest.approx(0.2)
    assert "follow_up" not in best["all_scored"]


def test_partial_results_never_pass_or_fill_hindsight_with_fallbacks():
    rows = list(draws())
    rows[-1]["profiles"]["new"]["status"] = "failed"
    rows[-1]["refits"]["lr"]["admissible"] = False
    result = report(rows)
    new = result["policies"]["new"]
    assert new["datasets"] == 1 and new["paired_draws"] == 3
    assert new["delta"] == pytest.approx(0.1) and not new["follow_up"]
    upper = result["retrospective"]["all"]["admissible"]
    assert upper["available_draws"] == 3 and upper["excluded_datasets"] == [
        "unknown_dataset"
    ]


def test_duplicate_missing_invalid_and_mismatched_results():
    rows = list(draws())
    with pytest.raises(ValueError, match="Duplicate"):
        report(rows + rows[:1])
    with pytest.raises(ValueError, match="Missing draws"):
        report(rows[1:])
    for field, value, error in [
        ("tier", "other", "tier"),
        ("split_fingerprint", "", "identity"),
    ]:
        with pytest.raises(ValueError, match=error):
            report([{**rows[0], field: value}, *rows[1:]])
    for score in [True, float("nan"), -1, 1.1]:
        rows[0]["profiles"]["new"]["outer_ba"] = score
        with pytest.raises(ValueError, match="Balanced"):
            report(rows)
