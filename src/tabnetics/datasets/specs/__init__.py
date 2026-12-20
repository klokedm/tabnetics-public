"""Dataset specification shared by source-specific catalog builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    display_name: str
    pipeline: str
    tier: str
    loader_kind: str
    params: Dict[str, Any] = field(default_factory=dict)
    # Registry/benchmark metadata (filled in finalize step)
    source_kind: str = "validation_catalog"  # synthetic | validation_catalog | dist_benchmark
    domain: str = "genomics"  # genomics | non_genomic | synthetic
    platform: str = "cDNA"  # Affy HG-U95 | Affy HG-U133A | cDNA | mass-spec | synthetic
    sota_holdout_bal_acc: Optional[Tuple[float, float]] = None
    sota_inflated_bal_acc: Optional[Tuple[float, float]] = None
    provenance: str = ""
    extended_only: bool = False  # True = only included in the expanded/extended catalog
