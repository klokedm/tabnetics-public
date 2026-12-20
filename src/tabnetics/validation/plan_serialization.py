"""Serialize version 1 validation plans, shard assignments and human-readable work splits."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from .plan_hosts import (
    VAL18_CPU_HOSTS,
    VAL18_GPU_HOSTS,
    VAL20_CPU_HOSTS,
    VAL20_GPU_HOSTS,
    VAL20_TABARENA_HOSTS,
    _job_execution_lane,
    _job_preferred_hosts,
    _validation18_recommended_host_assignment,
    _validation19_recommended_host_assignment,
    _validation20_recommended_host_assignment,
    _validation20_tabarena_recommended_host_assignment,
)
from .plan_models import Job


def build_plan_documents(
    jobs: Sequence[Job],
    shards: Dict[int, List[str]],
    *,
    repo_root: Path,
    generated_at: str,
    ideal_pods: int,
    notes: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Share the generation stamp and recorded host recommendations across both files."""
    common = {
        "schema_version": 1,
        "generated_at": generated_at,
        "repo_root": str(repo_root),
        "num_shards": len(shards),
    }
    plan = {
        **common,
        "job_count": len(jobs),
        "ideal_pods": ideal_pods,
        "notes": notes,
        "jobs": [asdict(job) for job in jobs],
    }
    shard_doc = {
        **common,
        "shards": {str(key): ids for key, ids in shards.items()},
    }
    for family in ("validation18", "validation19", "validation20", "validation20_tabarena", "validation21"):
        policy = notes.get(f"{family}_host_policy", {})
        shard_doc[f"{family}_recommended_host_assignment"] = policy.get("recommended_host_assignment", {})
    return plan, shard_doc


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_work_split_md(
    path: Path,
    *,
    shards: Dict[int, List[str]],
    jobs_by_id: Dict[str, Job],
    host_calibration_path: Path | None = None,
) -> None:
    lines: List[str] = []
    lines.append("# Work Split\n")
    lines.append("")
    lines.append("Each shard is intended to run on exactly one pod.")
    lines.append("")
    recommended_host_assignment: Dict[str, Any] = {}
    host_order: Tuple[str, ...] = tuple()
    all_job_ids = [jid for shard_job_ids in shards.values() for jid in shard_job_ids]
    if all_job_ids and all(str(jid).startswith("val20_tabarena_") for jid in all_job_ids):
        recommended_host_assignment = _validation20_tabarena_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        host_order = tuple(VAL20_TABARENA_HOSTS)
    elif all_job_ids and all(str(jid).startswith("val20_") for jid in all_job_ids):
        recommended_host_assignment = _validation20_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        host_order = tuple((*VAL20_CPU_HOSTS, *VAL20_GPU_HOSTS))
    elif all_job_ids and all(str(jid).startswith("val19_") for jid in all_job_ids):
        recommended_host_assignment = _validation19_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        host_order = tuple(VAL18_CPU_HOSTS)
    elif all_job_ids and all(
        str(jid).startswith("val18_") or str(jid).startswith("val19_")
        for jid in all_job_ids
    ):
        recommended_host_assignment = _validation18_recommended_host_assignment(
            shards, jobs_by_id, host_calibration_path=host_calibration_path,
        )
        host_order = tuple((*VAL18_CPU_HOSTS, *VAL18_GPU_HOSTS))
    if recommended_host_assignment:
        host_summary = dict(recommended_host_assignment.get("host_summary") or {})
        if host_summary:
            lines.append("## Recommended Host Assignment")
            lines.append("")
            for host in host_order:
                summary = dict(host_summary.get(host) or {})
                assigned_shards = [int(s) for s in list(summary.get("shards") or [])]
                worker_target = dict(summary.get("worker_target") or {})
                worker_source = dict(summary.get("worker_target_source") or {})
                shards_txt = ", ".join(f"`{sid}`" for sid in assigned_shards) if assigned_shards else "none"
                bits: List[str] = []
                if worker_target:
                    bits.append(f"`PODS_PER_HOST={int(worker_target.get('pods_per_host', 0) or 0)}`")
                    bits.append(f"`MAX_WORKERS={int(worker_target.get('max_workers_per_pod', 0) or 0)}`")
                    bits.append(f"`target_total_workers={int(worker_target.get('target_total_workers', 0) or 0)}`")
                if str(worker_source.get("source") or "") == "host_calibration_catalog":
                    bits.append("source `host_calibration_catalog`")
                norm = float(summary.get("normalized_weight_per_core", 0.0) or 0.0)
                line = f"- `{host}`: shards {shards_txt}"
                if bits:
                    line += "; " + ", ".join(bits)
                if assigned_shards:
                    line += f"; normalized shard weight/core `{norm:.1f}`"
                line += "."
                lines.append(line)
            lines.append("")
    for shard_id in sorted(shards.keys()):
        shard_job_ids = list(shards[shard_id])
        shard_has_hsic = any("hsic_lasso" in jid for jid in shard_job_ids)
        shard_has_tabpfn = False
        shard_has_eval_proxy = False
        shard_has_screening = False
        shard_has_df_mnpo_oracle = False
        shard_has_pls_da = False
        shard_worker_targets: List[Tuple[str, int]] = []
        shard_execution_lanes: Set[str] = set()
        shard_dataset_panels: Set[str] = set()
        shard_preferred_hosts: Set[str] = set()

        for jid in shard_job_ids:
            job = jobs_by_id.get(jid)
            if job is None:
                continue

            extra = list(job.params.get("extra_args") or [])
            if "--include-tabpfn-model" in extra or "tabpfn" in str(jid):
                shard_has_tabpfn = True
            lane = _job_execution_lane(job)
            if lane:
                shard_execution_lanes.add(lane)
            panel = str(dict(job.params or {}).get("dataset_panel", "") or "").strip().lower()
            if panel:
                shard_dataset_panels.add(panel)
            for host_txt in _job_preferred_hosts(job):
                shard_preferred_hosts.add(str(host_txt))
            if "--eval-models-enabled" in extra:
                shard_has_eval_proxy = True
            if "--screening-enabled" in extra:
                shard_has_screening = True
            if "--dist-criterion" in extra:
                try:
                    idx = extra.index("--dist-criterion")
                    if idx + 1 < len(extra) and str(extra[idx + 1]).strip().lower() == "mnpo_oracle":
                        shard_has_df_mnpo_oracle = True
                except ValueError:
                    pass
            if "--folding-method" in extra:
                try:
                    idx = extra.index("--folding-method")
                    if idx + 1 < len(extra) and str(extra[idx + 1]).strip().lower() == "pls_da":
                        shard_has_pls_da = True
                except ValueError:
                    pass
            if job.kind == "validation_suite":
                if str(job.params.get("df_criterion", "") or "").strip().lower() == "mnpo_oracle":
                    shard_has_df_mnpo_oracle = True
            if job.kind == "run_df_fs_sota_benchmark":
                raw_workers = job.params.get("max_workers")
                if raw_workers is not None:
                    try:
                        workers = int(raw_workers)
                    except Exception:
                        workers = 0
                    if workers > 0:
                        shard_worker_targets.append((jid, workers))
        lines.append(f"## Shard {shard_id}")
        has_explicit_workers = bool(shard_worker_targets)
        if shard_has_eval_proxy:
            if has_explicit_workers:
                lines.append("- Resources: CPU-heavy. RAM: 64 GB recommended.")
            else:
                lines.append("- Resources: CPU-heavy. RAM: 64 GB recommended. Suggested `MAX_WORKERS<=4` (set `MAX_WORKERS=2` if <=32 GB).")
        elif shard_has_hsic:
            if has_explicit_workers:
                lines.append("- Resources: CPU-heavy. RAM: 64 GB recommended (HSIC Lasso present).")
            else:
                lines.append("- Resources: CPU-heavy. RAM: 64 GB recommended (HSIC Lasso present). Suggested `MAX_WORKERS<=2` (set `MAX_WORKERS=1` if <=32 GB).")
        elif shard_has_df_mnpo_oracle or shard_has_screening or shard_has_pls_da:
            if has_explicit_workers:
                lines.append("- Resources: CPU-medium. RAM: 32 GB recommended.")
            else:
                lines.append("- Resources: CPU-medium. RAM: 32 GB recommended. Suggested `MAX_WORKERS<=4` (16 GB OK for `MAX_WORKERS<=2`).")
        else:
            if shard_has_tabpfn:
                if has_explicit_workers:
                    lines.append("- Resources: GPU recommended (TabPFN present); CPU-only will work but may be slow. RAM: 32 GB recommended.")
                else:
                    lines.append("- Resources: GPU recommended (TabPFN present); CPU-only will work but may be slow. RAM: 32 GB recommended. Suggested `MAX_WORKERS<=4`.")
            else:
                if has_explicit_workers:
                    lines.append("- Resources: CPU-only (no GPU). RAM: 32 GB recommended.")
                else:
                    lines.append("- Resources: CPU-only (no GPU). RAM: 32 GB recommended. Suggested `MAX_WORKERS<=4` (16 GB OK for `MAX_WORKERS<=2`).")
        if shard_execution_lanes:
            lines.append("- Execution lane: " + ", ".join(f"`{lane}`" for lane in sorted(shard_execution_lanes)) + ".")
        if shard_dataset_panels:
            lines.append("- Dataset panel: " + ", ".join(f"`{panel}`" for panel in sorted(shard_dataset_panels)) + ".")
        if shard_preferred_hosts:
            lines.append("- Preferred hosts: " + ", ".join(f"`{host}`" for host in sorted(shard_preferred_hosts)) + ".")
        if recommended_host_assignment:
            shard_to_host = dict(recommended_host_assignment.get("shard_to_host") or {})
            recommended_host = str(shard_to_host.get(str(shard_id), "") or "").strip()
            if recommended_host:
                lines.append(f"- Recommended host: `{recommended_host}`.")
        if shard_worker_targets:
            targets_txt = ", ".join(f"`{jid}`→`{workers}`" for jid, workers in shard_worker_targets)
            lines.append(
                "- Plan worker targets: "
                f"{targets_txt}. `run_shard.py` applies these per-job values; "
                "if `MAX_WORKERS` is set, it acts as a cap."
            )
        for job_id in shards[shard_id]:
            job = jobs_by_id.get(job_id)
            kind = job.kind if job is not None else "unknown"
            lines.append(f"- `{job_id}` ({kind})")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
