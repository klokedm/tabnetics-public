"""Normalize selector options shared by construction and reporting."""

from __future__ import annotations

import warnings
from typing import Any

_SPARSE_SCREENING_MODE_ALIAS = {
    "strong": "prefilter_aggressive",
    "gap_safe": "prefilter_balanced",
    "slores": "prefilter_conservative",
}
_SPARSE_SCREENING_MODE_VALID = {
    "none",
    "prefilter_aggressive",
    "prefilter_balanced",
    "prefilter_conservative",
}


def _canonicalize_sparse_screening_mode(mode: Any, *, warn_deprecated: bool = False) -> str:
    raw = str(mode if mode is not None else "none").strip().lower()
    if raw in _SPARSE_SCREENING_MODE_ALIAS:
        canonical = _SPARSE_SCREENING_MODE_ALIAS[raw]
        if warn_deprecated:
            warnings.warn(
                f"fs_sparse_multinomial_screening_mode='{raw}' is deprecated; "
                f"use '{canonical}' instead.",
                DeprecationWarning,
            )
        raw = canonical
    if raw not in _SPARSE_SCREENING_MODE_VALID:
        raw = "none"
    return raw
