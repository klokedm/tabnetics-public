import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_ipf_bagging as pilot


def test_bootstraps_are_reproducible_train_only_and_preserve_counts():
    y = np.tile([0, 1], 50)
    train = np.arange(80)
    validation = np.arange(80, 100)
    for member in range(pilot.MEMBERS):
        sample = pilot.bootstrap_positions(train, y, 0, member)
        np.testing.assert_array_equal(
            sample, pilot.bootstrap_positions(train, y, 0, member)
        )
        assert not np.isin(sample, validation).any()
        np.testing.assert_array_equal(np.bincount(y[sample]), np.bincount(y[train]))
        assert len(np.unique(sample)) < len(sample)
    assert not np.array_equal(
        pilot.bootstrap_positions(train, y, 0, 0),
        pilot.bootstrap_positions(train, y, 0, 1),
    )


def members():
    return [
        {
            "config": f"bag_member{i:02d}",
            "fold": 0,
            "status": "complete",
            "score_kind": "logistic_margin",
            "validation_rows": [8, 9],
            "scores": [0.0, np.log(3)],
        }
        for i in range(pilot.MEMBERS)
    ]


def test_bag_averages_probabilities_and_rejects_partial_duplicate_failed_or_misaligned_members():
    rows = members()
    np.testing.assert_allclose(
        pilot.bag_probability(rows, 0, np.array([8, 9])), [0.5, 0.75]
    )
    cases = [
        rows[:-1],
        rows[:-1] + [rows[0]],
        rows[:-1] + [{**rows[-1], "status": "failed"}],
        rows[:-1] + [{**rows[-1], "validation_rows": [9, 8]}],
    ]
    for values in cases:
        with pytest.raises(ValueError):
            pilot.bag_probability(values, 0, np.array([8, 9]))


def test_average_is_probability_average_not_average_of_margins():
    rows = members()
    for i, r in enumerate(rows):
        r["scores"] = [0.0, 0.0] if i < 8 else [10.0, 10.0]
    expected = (0.5 + 1 / (1 + np.exp(-10))) / 2
    np.testing.assert_allclose(
        pilot.bag_probability(rows, 0, np.array([8, 9])), expected
    )
    assert abs(expected - 1 / (1 + np.exp(-5))) > 0.2
