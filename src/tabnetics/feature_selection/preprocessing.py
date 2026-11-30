"""Preprocessing utilities for feature selection."""
import numpy as np

_CORRELATION_BLOCK_SIZE = 512


def _correlation_blocks(X_df, block_size):
    """Yield upper-triangle tiles using pandas' original pairwise kernel.

    Column order and row order are unchanged within each pair. In particular,
    this does not substitute a BLAS correlation formula with different rounding.
    Workspace is O(n*block_size + block_size**2), excluding the input/output.
    """
    width = X_df.shape[1]
    for right in range(0, width, block_size):
        stop = min(width, right + block_size)
        for left in range(0, right + 1, block_size):
            left_stop = min(width, left + block_size)
            if left == right:
                corr = X_df.iloc[:, right:stop].corr().to_numpy()
            else:
                positions = list(range(left, left_stop)) + list(range(right, stop))
                joint = X_df.iloc[:, positions].corr().to_numpy()
                corr = joint[:left_stop-left, left_stop-left:]
            yield left, right, corr


def remove_correlated_features(X_df, threshold=0.90):
    """Apply the legacy all-earlier-columns rule with bounded correlation tiles.

    A dropped column still participates as an earlier source for later columns.
    Thresholds, pandas pairwise missing-value behavior, and label slicing retain
    their historical semantics. Runtime remains quadratic in feature count.
    """
    if X_df.shape[1] == 0:
        return X_df.copy(), []
    if X_df.shape[0] < 2:
        # Correlation is undefined for <2 rows; keep all columns.
        return X_df.copy(), []

    dropped = np.zeros(X_df.shape[1], dtype=bool)
    for left, right, corr in _correlation_blocks(X_df, _CORRELATION_BLOCK_SIZE):
        exceeds = np.abs(corr) > threshold
        if left == right:
            exceeds &= np.triu(np.ones(exceeds.shape, dtype=bool), k=1)
        dropped[right:right + corr.shape[1]] |= exceeds.any(axis=0)

    # Legacy upper[column] returns a DataFrame for duplicate labels; Python
    # any then inspects its column labels, not its boolean values. Preserve this
    # behavior, including repeated names and final label-based slice expansion.
    to_drop_names = []
    for index, column in enumerate(X_df.columns):
        selected = X_df[column]
        should_drop = any(selected) if selected.ndim == 2 else dropped[index]
        if should_drop:
            to_drop_names.append(column)
    remaining_names = [col for col in X_df.columns if col not in to_drop_names]
    return X_df[remaining_names], to_drop_names
