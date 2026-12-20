"""Host capacities and worker recommendations recorded for archived campaigns.

The host names describe the historical plans and are never contacted here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from .core.host_calibration import merge_worker_targets_with_catalog
from .plan_balancing import _shard_weight_totals
from .plan_models import Job, VALIDATION20_TABARENA_PLAN_KINDS, VALIDATION21_PLAN_KINDS


__tabnetics_execution_isolated_state__ = {
    "VAL20_TABARENA_HOSTS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "VAL21_HOST_CAPACITY_CORES": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
    "VAL21_HOST_WORKER_TARGETS": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}


VAL18_CPU_HOSTS: Tuple[str, ...] = (
    "host1.example.com",
    "host2.example.com",
    "host3.example.com",
    "host4.example.com",
)

VAL18_CPU_HOST_CAPACITY_CORES: Dict[str, int] = {
    "host1.example.com": 64,
    "host2.example.com": 32,
    "host3.example.com": 64,
    "host4.example.com": 64,
}

VAL18_GPU_HOSTS: Tuple[str, ...] = ("public-gpu-host",)

VAL18_HOST_WORKER_TARGETS: Dict[str, Dict[str, int]] = {
    "host1.example.com": {"pods_per_host": 2, "max_workers_per_pod": 32, "target_total_workers": 64},
    "host2.example.com": {"pods_per_host": 1, "max_workers_per_pod": 32, "target_total_workers": 32},
    "host3.example.com": {"pods_per_host": 2, "max_workers_per_pod": 32, "target_total_workers": 64},
    "host4.example.com": {"pods_per_host": 2, "max_workers_per_pod": 32, "target_total_workers": 64},
    "public-gpu-host": {"pods_per_host": 2, "max_workers_per_pod": 10, "target_total_workers": 20},
}

# Val-19 is a memory-sensitive CPU-only rerun surface. Keep the recorded host
# targets conservative so the generated work split matches the shard-level RAM
# guidance (`MAX_WORKERS<=4`) and the recent Val-18 OOM envelope.
VAL19_HOST_WORKER_TARGETS: Dict[str, Dict[str, int]] = {
    "host1.example.com": {"pods_per_host": 2, "max_workers_per_pod": 2, "target_total_workers": 4},
    "host2.example.com": {"pods_per_host": 1, "max_workers_per_pod": 4, "target_total_workers": 4},
    "host3.example.com": {"pods_per_host": 2, "max_workers_per_pod": 2, "target_total_workers": 4},
    "host4.example.com": {"pods_per_host": 2, "max_workers_per_pod": 2, "target_total_workers": 4},
}

VAL20_CPU_HOSTS: Tuple[str, ...] = (
    "host1.example.com",
)

VAL20_GPU_HOSTS: Tuple[str, ...] = ("public-gpu-host",)
VAL20_TABARENA_HOSTS: Tuple[str, ...] = (*VAL20_CPU_HOSTS, *VAL20_GPU_HOSTS)

VAL20_HOST_CAPACITY_CORES: Dict[str, int] = {
    "host1.example.com": 64,
    "public-gpu-host": 24,
}

VAL20_HOST_WORKER_TARGETS: Dict[str, Dict[str, int]] = {
    "host1.example.com": {"pods_per_host": 4, "max_workers_per_pod": 7, "target_total_workers": 28},
    "public-gpu-host": {"pods_per_host": 2, "max_workers_per_pod": 5, "target_total_workers": 10},
}

VAL21_CPU_HOSTS: Tuple[str, ...] = VAL20_CPU_HOSTS
VAL21_GPU_HOSTS: Tuple[str, ...] = VAL20_GPU_HOSTS
VAL21_HOST_CAPACITY_CORES: Dict[str, int] = dict(VAL20_HOST_CAPACITY_CORES)
VAL21_HOST_WORKER_TARGETS: Dict[str, Dict[str, int]] = {
    str(host): dict(targets) for host, targets in VAL20_HOST_WORKER_TARGETS.items()
}


def _job_execution_lane(job: Job) -> str:
    """Infer the execution lane for a generated job."""
    params = dict(job.params or {})
    lane = str(params.get("execution_lane", "") or "").strip().lower()
    if lane:
        return lane
    return "tabpfn" if "tabpfn" in str(job.job_id).lower() else "cpu"


def _job_preferred_hosts(job: Job) -> Tuple[str, ...]:
    """Return preferred hosts for a generated job, filling Val-18 defaults when omitted."""
    params = dict(job.params or {})
    hosts = tuple(str(host).strip() for host in list(params.get("preferred_hosts") or []) if str(host).strip())
    if hosts:
        return hosts
    return VAL18_GPU_HOSTS if _job_execution_lane(job) == "tabpfn" else VAL18_CPU_HOSTS


def _recommended_host_assignment(
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    cpu_hosts: Sequence[str],
    gpu_hosts: Sequence[str],
    cpu_host_capacity_cores: Dict[str, int],
    host_worker_targets: Dict[str, Dict[str, int]],
    host_calibration_path: Path | None = None,
    cpu_calibration_method_family: str = "cpu",
    gpu_calibration_method_family: str = "tabpfn",
    calibration_dataset_tier: str = "mixed",
) -> Dict[str, Any]:
    """Recommend a host mapping that balances CPU shard weight by host capacity."""
    resolved_worker_targets, worker_target_sources = merge_worker_targets_with_catalog(
        defaults=host_worker_targets,
        catalog_path=host_calibration_path,
        cpu_method_family=cpu_calibration_method_family,
        gpu_hosts=gpu_hosts,
        gpu_method_family=gpu_calibration_method_family,
        dataset_tier=calibration_dataset_tier,
    )
    shard_totals = _shard_weight_totals(shards, jobs_by_id)
    host_to_shards: Dict[str, List[int]] = {
        host: [] for host in (*cpu_hosts, *gpu_hosts)
    }
    host_assigned_weight: Dict[str, float] = {host: 0.0 for host in host_to_shards}
    shard_to_host: Dict[int, str] = {}

    cpu_shards: List[Tuple[float, int]] = []
    tabpfn_shards: List[Tuple[float, int]] = []
    for shard_id, job_ids in shards.items():
        if not job_ids:
            continue
        shard_jobs = [jobs_by_id[jid] for jid in job_ids if jid in jobs_by_id]
        lanes = {_job_execution_lane(job) for job in shard_jobs}
        weight = float(shard_totals.get(int(shard_id), 0.0))
        if lanes == {"tabpfn"}:
            tabpfn_shards.append((weight, int(shard_id)))
        else:
            cpu_shards.append((weight, int(shard_id)))

    for weight, shard_id in sorted(cpu_shards, key=lambda x: float(x[0]), reverse=True):
        target = min(
            cpu_hosts,
            key=lambda host: (
                float(host_assigned_weight[host]) / float(cpu_host_capacity_cores[host]),
                float(host_assigned_weight[host]),
                host,
            ),
        )
        host_to_shards[target].append(int(shard_id))
        host_assigned_weight[target] += float(weight)
        shard_to_host[int(shard_id)] = str(target)

    for weight, shard_id in sorted(tabpfn_shards, key=lambda x: float(x[0]), reverse=True):
        if not gpu_hosts:
            continue
        target = gpu_hosts[0]
        host_to_shards[target].append(int(shard_id))
        host_assigned_weight[target] += float(weight)
        shard_to_host[int(shard_id)] = str(target)

    host_summary: Dict[str, Dict[str, Any]] = {}
    for host in (*cpu_hosts, *gpu_hosts):
        assigned_weight = float(host_assigned_weight[host])
        capacity_cores = int(cpu_host_capacity_cores.get(host, 0))
        normalized = assigned_weight / float(capacity_cores) if capacity_cores > 0 else assigned_weight
        host_summary[host] = {
            "shards": list(host_to_shards[host]),
            "assigned_weight": assigned_weight,
            "capacity_cores": capacity_cores,
            "normalized_weight_per_core": normalized,
            "worker_target": dict(resolved_worker_targets.get(host, {})),
            "worker_target_source": dict(worker_target_sources.get(host, {})),
        }

    return {
        "shard_to_host": {str(k): v for k, v in shard_to_host.items()},
        "host_summary": host_summary,
    }


def _worker_targets_from_assignment(assignment: Mapping[str, Any]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for host, summary in dict(assignment.get("host_summary") or {}).items():
        target = dict(dict(summary).get("worker_target") or {})
        if target:
            out[str(host)] = {
                "pods_per_host": int(target.get("pods_per_host", 0) or 0),
                "max_workers_per_pod": int(target.get("max_workers_per_pod", 0) or 0),
                "target_total_workers": int(target.get("target_total_workers", 0) or 0),
            }
    return out


def _validation18_recommended_host_assignment(
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    host_calibration_path: Path | None = None,
) -> Dict[str, Any]:
    """Recommend a Val-18 host mapping that balances CPU shard weight by host capacity."""
    return _recommended_host_assignment(
        shards,
        jobs_by_id,
        cpu_hosts=VAL18_CPU_HOSTS,
        gpu_hosts=VAL18_GPU_HOSTS,
        cpu_host_capacity_cores=VAL18_CPU_HOST_CAPACITY_CORES,
        host_worker_targets=VAL18_HOST_WORKER_TARGETS,
        host_calibration_path=host_calibration_path,
    )


def _validation19_recommended_host_assignment(
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    host_calibration_path: Path | None = None,
) -> Dict[str, Any]:
    """Recommend a Val-19 CPU-only host mapping with conservative worker caps."""
    return _recommended_host_assignment(
        shards,
        jobs_by_id,
        cpu_hosts=VAL18_CPU_HOSTS,
        gpu_hosts=(),
        cpu_host_capacity_cores=VAL18_CPU_HOST_CAPACITY_CORES,
        host_worker_targets=VAL19_HOST_WORKER_TARGETS,
        host_calibration_path=host_calibration_path,
    )


def _validation20_recommended_host_assignment(
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    host_calibration_path: Path | None = None,
) -> Dict[str, Any]:
    """Recommend a Val-20 host mapping for the 3-host mixed CPU/GPU setup."""
    return _recommended_host_assignment(
        shards,
        jobs_by_id,
        cpu_hosts=VAL20_CPU_HOSTS,
        gpu_hosts=VAL20_GPU_HOSTS,
        cpu_host_capacity_cores=VAL20_HOST_CAPACITY_CORES,
        host_worker_targets=VAL20_HOST_WORKER_TARGETS,
        host_calibration_path=host_calibration_path,
    )


def _validation20_tabarena_recommended_host_assignment(
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    host_calibration_path: Path | None = None,
) -> Dict[str, Any]:
    """Recommend a Val-20 TabArena host mapping across the 3-host CPU companion lane."""
    return _recommended_host_assignment(
        shards,
        jobs_by_id,
        cpu_hosts=VAL20_TABARENA_HOSTS,
        gpu_hosts=(),
        cpu_host_capacity_cores=VAL20_HOST_CAPACITY_CORES,
        host_worker_targets=VAL20_HOST_WORKER_TARGETS,
        host_calibration_path=host_calibration_path,
        cpu_calibration_method_family="tabarena",
    )


def _validation21_recommended_host_assignment(
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    host_calibration_path: Path | None = None,
) -> Dict[str, Any]:
    return _recommended_host_assignment(
        shards,
        jobs_by_id,
        cpu_hosts=VAL21_CPU_HOSTS,
        gpu_hosts=VAL21_GPU_HOSTS,
        cpu_host_capacity_cores=VAL21_HOST_CAPACITY_CORES,
        host_worker_targets=VAL21_HOST_WORKER_TARGETS,
        host_calibration_path=host_calibration_path,
    )


def host_policy_notes(
    plan_kind: str,
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    *,
    host_calibration_path: Path | None,
) -> Dict[str, Dict[str, Any]]:
    """Build the host policies included in plan notes, including empty historical fields."""
    validation18_assignment = (
        _validation18_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        if str(plan_kind).startswith("validation18_")
        else {}
    )
    validation19_assignment = (
        _validation19_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        if plan_kind == "validation19_classifiers"
        else {}
    )
    validation20_assignment = (
        _validation20_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        if plan_kind in {"validation20_wave1", "validation20_ensemble"}
        else {}
    )
    validation20_tabarena_assignment = (
        _validation20_tabarena_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        if plan_kind in VALIDATION20_TABARENA_PLAN_KINDS
        else {}
    )
    validation21_assignment = (
        _validation21_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        if plan_kind in set(VALIDATION21_PLAN_KINDS)
        else {}
    )
    return {
        "validation18_host_policy": (
            {
                "available_hosts": [*VAL18_CPU_HOSTS, *VAL18_GPU_HOSTS],
                "cpu_hosts": list(VAL18_CPU_HOSTS),
                "tabpfn_hosts": list(VAL18_GPU_HOSTS),
                "arch_ml_reserved_for": "tabpfn",
                "cpu_host_capacity_cores": dict(VAL18_CPU_HOST_CAPACITY_CORES),
                "host_worker_targets": _worker_targets_from_assignment(validation18_assignment),
                "recommended_host_assignment": validation18_assignment,
            }
            if str(plan_kind).startswith("validation18_")
            else {}
        ),
        "validation19_host_policy": (
            {
                "available_hosts": list(VAL18_CPU_HOSTS),
                "cpu_hosts": list(VAL18_CPU_HOSTS),
                "cpu_only": True,
                "tabpfn_hosts": [],
                "cpu_host_capacity_cores": dict(VAL18_CPU_HOST_CAPACITY_CORES),
                "host_worker_targets": _worker_targets_from_assignment(validation19_assignment),
                "recommended_host_assignment": validation19_assignment,
            }
            if plan_kind == "validation19_classifiers"
            else {}
        ),
        "validation20_host_policy": (
            {
                "available_hosts": [*VAL20_CPU_HOSTS, *VAL20_GPU_HOSTS],
                "cpu_hosts": list(VAL20_CPU_HOSTS),
                "tabpfn_hosts": list(VAL20_GPU_HOSTS),
                "cpu_host_capacity_cores": dict(VAL20_HOST_CAPACITY_CORES),
                "host_worker_targets": _worker_targets_from_assignment(validation20_assignment),
                "recommended_host_assignment": validation20_assignment,
            }
            if plan_kind in {"validation20_wave1", "validation20_ensemble"}
            else {}
        ),
        "validation20_tabarena_host_policy": (
            {
                "available_hosts": list(VAL20_TABARENA_HOSTS),
                "cpu_hosts": list(VAL20_TABARENA_HOSTS),
                "cpu_only": True,
                "cpu_host_capacity_cores": dict(VAL20_HOST_CAPACITY_CORES),
                "host_worker_targets": _worker_targets_from_assignment(validation20_tabarena_assignment),
                "recommended_host_assignment": validation20_tabarena_assignment,
            }
            if plan_kind in VALIDATION20_TABARENA_PLAN_KINDS
            else {}
        ),
        "validation21_host_policy": (
            {
                "available_hosts": [*VAL21_CPU_HOSTS, *VAL21_GPU_HOSTS],
                "cpu_hosts": list(VAL21_CPU_HOSTS),
                "tabpfn_hosts": list(VAL21_GPU_HOSTS),
                "cpu_host_capacity_cores": dict(VAL21_HOST_CAPACITY_CORES),
                "host_worker_targets": _worker_targets_from_assignment(validation21_assignment),
                "recommended_host_assignment": validation21_assignment,
            }
            if plan_kind in set(VALIDATION21_PLAN_KINDS)
            else {}
        ),
    }
