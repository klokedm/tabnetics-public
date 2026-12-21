"""Immutable records shared by campaign builders, shard placement and serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class Job:
    job_id: str
    kind: str
    params: Dict[str, Any]
    weight: float


@dataclass(frozen=True)
class BenchmarkProfile:
    profile_id: str
    fs_method_set: str
    extra_args: Tuple[str, ...] = tuple()
    weight_mult: float = 1.0
    notes: str = ""
    job_params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TabArenaPlanProfile:
    profile_id: str
    profile: str
    dataset_sets: Tuple[str, ...] = tuple()
    datasets: Tuple[str, ...] = tuple()
    exclude_datasets: Tuple[str, ...] = tuple()
    seeds: Tuple[int, ...] = (42,)
    protocol: str = "openml_task"
    official_fold_limit: int = 0
    extra_args: Tuple[str, ...] = tuple()
    weight_mult: float = 1.0
    notes: str = ""
    quiet: bool = False
    skip_official_leaderboard: bool = True
    leaderboard_method_name: str = ""
    job_params: Dict[str, Any] = field(default_factory=dict)


VALIDATION20_TABARENA_PLAN_KINDS: Tuple[str, ...] = (
    "validation20_tabarena_w1",
    "validation20_tabarena_w2",
    "validation20_tabarena_w3",
)

VALIDATION21_PLAN_KINDS: Tuple[str, ...] = (
    "validation21_phase1",
    "validation21_phase2",
)
