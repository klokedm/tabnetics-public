"""Fixed prediction sensitivity against literal leave-one-out scoring."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from tabnetics.validation.auc import roc_auc_after_deletion


def _brute(y, scores, positive):
    values = []
    for i in range(len(y)):
        labels = np.delete(y, i) == positive
        if np.unique(labels).size == 1:
            values.append(np.nan)
        else:
            values.append(roc_auc_score(labels, np.delete(scores, i)))
    return values


@pytest.mark.parametrize("positive", ["low", "high"])
def test_tied_scores_match_sklearn_after_deleting_every_row(positive):
    rng = np.random.default_rng(396)
    y = np.array(["high"] * 19 + ["low"] * 32)
    scores = rng.integers(-2, 3, len(y))
    order = rng.permutation(len(y))
    before = roc_auc_after_deletion(y, scores, positive_label=positive)
    np.testing.assert_allclose(before, _brute(y, scores, positive), atol=1e-14, rtol=0)
    np.testing.assert_array_equal(
        roc_auc_after_deletion(y[order], scores[order], positive_label=positive),
        before[order],
    )


@pytest.mark.parametrize("y", [[1, 0, 0], [1, 1, 0], [1, 0]])
def test_singleton_deletions_only_are_undefined(y):
    scores = np.arange(len(y))
    np.testing.assert_allclose(
        roc_auc_after_deletion(y, scores), _brute(y, scores, 1), equal_nan=True
    )


def test_ties_and_integer_order_without_conversion():
    y = [0, 1, 0, 1]
    np.testing.assert_array_equal(roc_auc_after_deletion(y, [1] * 4), 0.5)
    big = 2**53
    np.testing.assert_array_equal(
        roc_auc_after_deletion(y, [big, big + 1, big, big + 1]), 1.0
    )
    np.testing.assert_array_equal(
        roc_auc_after_deletion(y, [big, big + 1, big, big + 1], positive_label=0), 0.0
    )


def test_many_rows_need_no_pair_matrix():
    # 2.5 billion concordant pairs. The score vectors occupy less than 2 MiB.
    y = np.repeat([0, 1], 50000)
    np.testing.assert_array_equal(roc_auc_after_deletion(y, y), 1.0)


@pytest.mark.parametrize(
    ("labels", "scores", "label"),
    [
        ([0, 0], [0.1, 0.2], 1),
        ([1, 0, 2], [0.1, 0.2, 0.3], 1),
        ([1, 0], [0.1, 0.2], 2),
        ([1, 0], [0.1, 0.2], [1]),
        ([1, 0], [0.1], 1),
        ([[1], [0]], [0.1, 0.2], 1),
        ([1, 0], [[0.1], [0.2]], 1),
        ([1, 0], [0.1, np.inf], 1),
        ([1, 0], [0.1, np.nan], 1),
        ([1, 0], [".1", ".2"], 1),
        ([1, 0], np.ma.array([1.0, 0.0], mask=[True, False]), 1),
    ],
)
def test_reject_invalid_inputs(labels, scores, label):
    with pytest.raises(ValueError):
        roc_auc_after_deletion(labels, scores, positive_label=label)
