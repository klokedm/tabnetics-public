"""Exact oracle checks for T-307-CORR-MEM; execute on public_cpu_host_2."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tabnetics.feature_selection import preprocessing as prep


def legacy(frame, threshold):
    if frame.shape[1] == 0 or frame.shape[0] < 2:
        return frame.copy(), []
    corr = frame.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    dropped = [column for column in upper.columns if any(upper[column] > threshold)]
    return frame[[col for col in frame.columns if col not in dropped]], dropped


@pytest.mark.parametrize("block_size", [1, 2, 3, 8, 512])
@pytest.mark.parametrize("threshold", [-1, -0.01, 0, .5, .9, 1, 1.1, np.nan, np.inf])
def test_matches_legacy(block_size, threshold, monkeypatch):
    rng = np.random.default_rng(316)
    values = rng.normal(size=(31, 13))
    values[:, 4] = -values[:, 0]
    values[:, 8] = values[:, 1]
    values[:, 9] = 1
    values[:, 10] = np.nan
    values[::3, 2] = np.nan
    values[::4, 3] = np.inf
    frame = pd.DataFrame(values, columns=[f"f{i}" for i in range(13)], index=np.arange(31)*3)
    monkeypatch.setattr(prep, "_CORRELATION_BLOCK_SIZE", block_size)
    actual, drops = prep.remove_correlated_features(frame, threshold)
    expected, expected_drops = legacy(frame, threshold)
    assert drops == expected_drops
    assert_frame_equal(actual, expected)


@pytest.mark.parametrize("labels", [["a", "a", "b", "c"], [0, 0, 1, 2], ["", "", "x", "y"]])
@pytest.mark.parametrize("threshold", [-.1, .9, np.nan])
def test_duplicate_labels_preserve_legacy_expansion(labels, threshold, monkeypatch):
    frame = pd.DataFrame(np.random.default_rng(2).normal(size=(17,4)), columns=labels)
    monkeypatch.setattr(prep, "_CORRELATION_BLOCK_SIZE", 2)
    actual, dropped = prep.remove_correlated_features(frame, threshold)
    expected, expected_dropped = legacy(frame, threshold)
    assert dropped == expected_dropped
    assert_frame_equal(actual, expected)


def test_dropped_columns_still_sources(monkeypatch):
    # Orthogonal centered vectors: corr(A,B)=corr(B,C)=sqrt(.5), corr(A,C)=0.
    a = np.array([-1., -1., 1., 1.])
    c = np.array([-1., 1., -1., 1.])
    frame = pd.DataFrame({"A": a, "B": a+c, "C": c})
    monkeypatch.setattr(prep, "_CORRELATION_BLOCK_SIZE", 1)
    actual, dropped = prep.remove_correlated_features(frame, .7)
    assert dropped == ["B", "C"]
    assert list(actual.columns) == ["A"]


@pytest.mark.parametrize("block_size", [1, 2, 5])
def test_exact_pair_values_and_nextafter_boundaries(block_size, monkeypatch):
    frame = pd.DataFrame(np.random.default_rng(5).normal(size=(37, 9)))
    frame.iloc[::3, 4] = np.nan
    full = frame.corr().to_numpy()
    for left, right, tile in prep._correlation_blocks(frame, block_size):
        np.testing.assert_array_equal(tile, full[left:left+tile.shape[0], right:right+tile.shape[1]])
    monkeypatch.setattr(prep, "_CORRELATION_BLOCK_SIZE", block_size)
    for value in np.abs(full[np.triu_indices(9, 1)]):
        for threshold in (value, np.nextafter(value, -np.inf), np.nextafter(value, np.inf)):
            expected, drops = legacy(frame, threshold)
            actual, actual_drops = prep.remove_correlated_features(frame, threshold)
            assert drops == actual_drops
            assert_frame_equal(actual, expected)


@pytest.mark.parametrize("shape", [(0,0), (0,3), (1,3), (7,0), (7,1)])
def test_degenerate(shape):
    frame = pd.DataFrame(np.ones(shape))
    actual, dropped = prep.remove_correlated_features(frame)
    expected, expected_dropped = legacy(frame, .9)
    assert dropped == expected_dropped
    assert_frame_equal(actual, expected)


def test_permutations_and_integer_dtype(monkeypatch):
    frame = pd.DataFrame(np.random.default_rng(9).integers(-9, 9, size=(22,11)))
    monkeypatch.setattr(prep, "_CORRELATION_BLOCK_SIZE", 3)
    for candidate in (frame, frame.iloc[::-1], frame.iloc[:, ::-1]):
        expected, dropped = legacy(candidate, .3)
        actual, actual_dropped = prep.remove_correlated_features(candidate, .3)
        assert actual_dropped == dropped
        assert_frame_equal(actual, expected)


def test_correlation_calls_are_bounded(monkeypatch):
    original = pd.DataFrame.corr
    widths = []

    def measured(frame, *args, **kwargs):
        widths.append(frame.shape[1])
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "corr", measured)
    monkeypatch.setattr(prep, "_CORRELATION_BLOCK_SIZE", 16)
    prep.remove_correlated_features(pd.DataFrame(np.random.default_rng(4).normal(size=(19,101))))
    assert widths
    assert max(widths) <= 32
