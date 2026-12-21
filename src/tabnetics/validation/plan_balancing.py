"""Weighted dataset partitioning and shard placement for historical validation jobs."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .plan_models import Job


def _balanced_partition(items: Sequence[Tuple[str, float]], n_parts: int) -> List[List[str]]:
    """Greedy bin-pack items into n_parts lists by weight."""
    parts: List[List[str]] = [[] for _ in range(int(n_parts))]
    totals: List[float] = [0.0 for _ in range(int(n_parts))]
    weight_by_id: Dict[str, float] = {}
    for item_id, w in sorted(items, key=lambda kv: float(kv[1]), reverse=True):
        idx = int(min(range(len(totals)), key=lambda i: totals[i]))
        parts[idx].append(str(item_id))
        w_f = float(w)
        totals[idx] += w_f
        weight_by_id[str(item_id)] = w_f

    # Local search refinement: deterministic move/swap pass to reduce max/min spread.
    # This is small (<=67 datasets, <=12 parts in our usage), so a bounded O(N^2) search
    # per pass is fast and yields materially tighter shard balance.
    def _ratio(ts: Sequence[float]) -> float:
        min_t = float(min(ts)) if ts else 0.0
        max_t = float(max(ts)) if ts else 0.0
        return float(max_t / min_t) if min_t > 0 else float("inf")

    max_passes = 200
    for _ in range(max_passes):
        current = _ratio(totals)
        best_ratio = current
        best_op: Optional[Tuple[str, int, int, str, Optional[str], float, float]] = None

        # Candidate moves: move one item i -> j.
        for i in range(len(parts)):
            if not parts[i]:
                continue
            for item in parts[i]:
                wi = float(weight_by_id.get(item, 0.0))
                if wi <= 0.0:
                    continue
                for j in range(len(parts)):
                    if i == j:
                        continue
                    new_i = float(totals[i] - wi)
                    new_j = float(totals[j] + wi)
                    if new_i <= 0.0:
                        continue
                    trial = list(totals)
                    trial[i] = new_i
                    trial[j] = new_j
                    rr = _ratio(trial)
                    if rr + 1e-12 < best_ratio:
                        best_ratio = rr
                        best_op = ("move", i, j, item, None, new_i, new_j)

        # Candidate swaps: swap one item between i and j.
        for i in range(len(parts)):
            if not parts[i]:
                continue
            for j in range(i + 1, len(parts)):
                if not parts[j]:
                    continue
                for item_i in parts[i]:
                    wi = float(weight_by_id.get(item_i, 0.0))
                    if wi <= 0.0:
                        continue
                    for item_j in parts[j]:
                        wj = float(weight_by_id.get(item_j, 0.0))
                        if wj <= 0.0:
                            continue
                        new_i = float(totals[i] - wi + wj)
                        new_j = float(totals[j] - wj + wi)
                        if new_i <= 0.0 or new_j <= 0.0:
                            continue
                        trial = list(totals)
                        trial[i] = new_i
                        trial[j] = new_j
                        rr = _ratio(trial)
                        if rr + 1e-12 < best_ratio:
                            best_ratio = rr
                            best_op = ("swap", i, j, item_i, item_j, new_i, new_j)

        if best_op is None:
            break

        op, i, j, item_i, item_j, new_i, new_j = best_op
        if op == "move":
            parts[i].remove(item_i)
            parts[j].append(item_i)
            totals[i] = new_i
            totals[j] = new_j
            continue

        # swap
        assert item_j is not None
        idx_i = parts[i].index(item_i)
        idx_j = parts[j].index(item_j)
        parts[i][idx_i] = item_j
        parts[j][idx_j] = item_i
        totals[i] = new_i
        totals[j] = new_j
    return parts


def _balanced_shard_assign(jobs: Sequence[Job], num_shards: int) -> Dict[int, List[str]]:
    """Greedy bin-pack by weight (good enough for 20 shards)."""
    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals: Dict[int, float] = {i: 0.0 for i in range(1, num_shards + 1)}

    for job in sorted(jobs, key=lambda j: float(j.weight), reverse=True):
        target = min(totals.items(), key=lambda kv: kv[1])[0]
        shards[target].append(job.job_id)
        totals[target] += float(job.weight)
    return shards


def _shard_weight_totals(shards: Dict[int, List[str]], jobs_by_id: Dict[str, Job]) -> Dict[int, float]:
    totals: Dict[int, float] = {}
    for shard_id, job_ids in shards.items():
        totals[int(shard_id)] = float(
            sum(float(jobs_by_id[jid].weight) for jid in job_ids if jid in jobs_by_id)
        )
    return totals


def _balanced_shard_assign_profile_bundles(
    jobs: Sequence[Job],
    num_shards: int,
    *,
    run_family: str,
    profile_ids: Iterable[str],
) -> Dict[int, List[str]]:
    """Shard a validation family by dataset partitions (group all profile bundles per partition)."""
    profile_re = re.compile(
        r"^"
        + re.escape(run_family)
        + r"/("
        + "|".join(re.escape(p) for p in sorted(profile_ids))
        + r")/(ds\d+)$"
    )
    grouped: Dict[str, Dict[str, Job]] = {}
    unpaired: List[Job] = []

    for job in jobs:
        m = profile_re.match(str(job.job_id))
        if m is None:
            unpaired.append(job)
            continue
        profile_id, part_id = str(m.group(1)), str(m.group(2))
        grouped.setdefault(part_id, {})[profile_id] = job

    bundle_items: List[Tuple[float, List[Job]]] = []
    for _, bundle in grouped.items():
        bundle_weight = sum(float(j.weight) for j in bundle.values())
        bundle_items.append((bundle_weight, list(bundle.values())))

    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals: Dict[int, float] = {i: 0.0 for i in range(1, num_shards + 1)}

    for bundle_weight, bundle_jobs in sorted(bundle_items, key=lambda x: float(x[0]), reverse=True):
        target = min(totals.items(), key=lambda kv: kv[1])[0]
        for j in sorted(bundle_jobs, key=lambda j: j.job_id):
            shards[target].append(j.job_id)
        totals[target] += float(bundle_weight)

    if unpaired:
        for job in sorted(unpaired, key=lambda j: float(j.weight), reverse=True):
            target = min(totals.items(), key=lambda kv: kv[1])[0]
            shards[target].append(job.job_id)
            totals[target] += float(job.weight)

    return shards


def _assign_pairs(
    jobs: Sequence[Job],
    num_shards: int,
    *,
    family: str,
    baseline: str,
    candidate: str,
) -> Dict[int, List[str]]:
    """Schedule complete pairs candidate first, then place unmatched jobs individually."""
    pair_re = re.compile(
        rf"^{re.escape(family)}/({re.escape(baseline)}|{re.escape(candidate)})/(ds\d+)$"
    )
    pairs: Dict[str, Dict[str, Job]] = {}
    unpaired: List[Job] = []
    for job in jobs:
        match = pair_re.match(str(job.job_id))
        if match is None:
            unpaired.append(job)
            continue
        profile, partition = match.groups()
        pairs.setdefault(partition, {})[profile] = job

    complete: List[Tuple[float, Job, Job]] = []
    for pair in pairs.values():
        if baseline not in pair or candidate not in pair:
            unpaired.extend(pair.values())
            continue
        weight = float(pair[baseline].weight) + float(pair[candidate].weight)
        complete.append((weight, pair[candidate], pair[baseline]))

    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals = {i: 0.0 for i in shards}
    for weight, first, second in sorted(complete, key=lambda item: item[0], reverse=True):
        target = min(totals, key=totals.__getitem__)
        shards[target].extend((first.job_id, second.job_id))
        totals[target] += weight
    for job in sorted(unpaired, key=lambda item: float(item.weight), reverse=True):
        target = min(totals, key=totals.__getitem__)
        shards[target].append(job.job_id)
        totals[target] += float(job.weight)
    return shards


def _balanced_shard_assign_validation5_pairs(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-5 by paired dataset partitions (baseline + new_baseline_bcd)."""
    return _assign_pairs(
        jobs, num_shards, family="val5", baseline="baseline", candidate="new_baseline_bcd",
    )


def _balanced_shard_assign_validation6_pairs(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-6 by paired dataset partitions (baseline + full)."""
    return _assign_pairs(
        jobs, num_shards, family="val6", baseline="baseline", candidate="full",
    )


def _balanced_shard_assign_validation7_pairs(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-7 by paired dataset partitions (baseline + candidate)."""
    return _assign_pairs(
        jobs, num_shards, family="val7", baseline="baseline", candidate="candidate",
    )


def _balanced_shard_assign_validation8_pairs(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-8 by paired dataset partitions (baseline + candidate)."""
    return _assign_pairs(
        jobs, num_shards, family="val8", baseline="baseline", candidate="candidate",
    )


def _balanced_shard_assign_validation9_pairs(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-9 by paired dataset partitions (legacy_full + mnpo_hybrid)."""
    return _assign_pairs(
        jobs, num_shards, family="val9", baseline="legacy_full", candidate="mnpo_hybrid",
    )


def _balanced_shard_assign_validation10_pairs(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-10 by paired dataset partitions (simple_all_stages + mnpo_all_stages)."""
    return _assign_pairs(
        jobs, num_shards, family="val10", baseline="simple_all_stages", candidate="mnpo_all_stages",
    )


def _balanced_shard_assign_validation11_triples(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-11 by dataset partitions (group all 7 profiles per partition together)."""
    _VAL11_PROFILES = {
        "simple_control", "mnpo_improved", "simple_fs_mnpo_clf",
        "mnpo_fs_simple_clf", "mnpo_improved_cvar",
        "mnpo_improved_experimental_fs", "mnpo_improved_alt_screening",
    }
    return _balanced_shard_assign_profile_bundles(
        jobs, num_shards, run_family="val11", profile_ids=_VAL11_PROFILES,
    )


def _balanced_shard_assign_validation12_triples(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-12 by dataset partitions (group all profile bundles per partition)."""
    _VAL12_PROFILES = {
        "a_control",
        "d_default",
        "d_gated",
        "d_gated_cvar",
        "d_gated_oracle_slim",
        "d_gated_oracle_slim_fs030",
        "d_gated_oracle_slim_fs055",
    }
    return _balanced_shard_assign_profile_bundles(
        jobs, num_shards, run_family="val12", profile_ids=_VAL12_PROFILES,
    )


def _balanced_shard_assign_validation13_bundles(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-13 by dataset partitions (group all profile bundles per partition)."""
    _VAL13_PROFILES = {
        "a_control",
        "d_default",
        "d_v13",
        "d_v13_gates_only",
        "d_v13_no_stability",
        "d_v13_no_bh",
        "d_v13_pareto",
        "d_v13_multiclass",
        "g_alt_screening",
        "f_experimental_fs",
        "d_v13_fs025",
        "d_v13_fs040",
        "d_v13_fs055",
    }
    return _balanced_shard_assign_profile_bundles(
        jobs, num_shards, run_family="val13", profile_ids=_VAL13_PROFILES,
    )


def _balanced_shard_assign_validation13_clf_oracle_bundles(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-13 clf-oracle by dataset partitions (group all 4 profiles per partition)."""
    _CLF_ORACLE_PROFILES = {
        "clf_legacy_pool8",
        "clf_legacy_pool16",
        "clf_mnpo_pool8",
        "clf_mnpo_pool16",
    }
    return _balanced_shard_assign_profile_bundles(
        jobs, num_shards, run_family="val13_clf", profile_ids=_CLF_ORACLE_PROFILES,
    )


def assign_classifier_lanes(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Keep CPU classifier work separate from TabPFN-only lanes across multiple shards."""
    grouped: Dict[Tuple[str, str, str], List[Job]] = {}
    ungrouped: List[Job] = []
    for job in jobs:
        parts = str(job.job_id).split("/")
        if len(parts) != 3 or parts[0] != "val18_classifiers":
            ungrouped.append(job)
            continue
        params = dict(job.params or {})
        lane = str(params.get("execution_lane", "") or "").strip().lower()
        panel = str(params.get("dataset_panel", "") or "").strip().lower()
        if not lane:
            lane = "tabpfn" if "tabpfn" in str(job.job_id).lower() else "cpu"
        if not panel:
            panel = "full64" if str(parts[1]).endswith("_full64") else "diag24"
        grouped.setdefault((lane, panel, str(parts[2])), []).append(job)

    cpu_bundles: List[Tuple[float, List[Job]]] = []
    tabpfn_bundles: List[Tuple[float, List[Job]]] = []
    for (lane, _panel, _part), bundle_jobs in grouped.items():
        bundle_weight = sum(float(j.weight) for j in bundle_jobs)
        record = (bundle_weight, sorted(bundle_jobs, key=lambda j: j.job_id))
        if lane == "tabpfn":
            tabpfn_bundles.append(record)
        else:
            cpu_bundles.append(record)

    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals: Dict[int, float] = {i: 0.0 for i in range(1, num_shards + 1)}

    cpu_weight = sum(float(w) for w, _ in cpu_bundles)
    tabpfn_weight = sum(float(w) for w, _ in tabpfn_bundles)
    if cpu_bundles and tabpfn_bundles:
        total_weight = float(cpu_weight + tabpfn_weight)
        tabpfn_shards = int(round(float(num_shards) * float(tabpfn_weight / total_weight)))
        tabpfn_shards = max(1, min(int(num_shards) - 1, tabpfn_shards))
        cpu_shards = int(num_shards) - tabpfn_shards
        cpu_shard_ids = list(range(1, cpu_shards + 1))
        tabpfn_shard_ids = list(range(cpu_shards + 1, int(num_shards) + 1))
    elif tabpfn_bundles:
        cpu_shard_ids = []
        tabpfn_shard_ids = list(range(1, int(num_shards) + 1))
    else:
        cpu_shard_ids = list(range(1, int(num_shards) + 1))
        tabpfn_shard_ids = []

    def _assign(bundle_items: Sequence[Tuple[float, List[Job]]], shard_ids: Sequence[int]) -> None:
        if not shard_ids:
            return
        for bundle_weight, bundle_jobs in sorted(bundle_items, key=lambda x: float(x[0]), reverse=True):
            target = min(((sid, totals[sid]) for sid in shard_ids), key=lambda kv: kv[1])[0]
            for bundle_job in bundle_jobs:
                shards[target].append(bundle_job.job_id)
            totals[target] += float(bundle_weight)

    _assign(cpu_bundles, cpu_shard_ids)
    _assign(tabpfn_bundles, tabpfn_shard_ids)

    if ungrouped:
        fallback_ids = cpu_shard_ids or tabpfn_shard_ids or list(range(1, int(num_shards) + 1))
        for job in sorted(ungrouped, key=lambda j: float(j.weight), reverse=True):
            target = min(((sid, totals[sid]) for sid in fallback_ids), key=lambda kv: kv[1])[0]
            shards[target].append(job.job_id)
            totals[target] += float(job.weight)

    return shards


def _balanced_shard_assign_validation19_classifiers_bundles(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-19 by panel-aware dataset bundles to keep matched surfaces aligned."""
    grouped: Dict[Tuple[str, str], List[Job]] = {}
    ungrouped: List[Job] = []
    for job in jobs:
        parts = str(job.job_id).split("/")
        if len(parts) != 3 or parts[0] != "val19_classifiers":
            ungrouped.append(job)
            continue
        panel = str(dict(job.params or {}).get("dataset_panel", "") or "").strip().lower() or "diag24"
        grouped.setdefault((panel, str(parts[2])), []).append(job)

    bundles: List[Tuple[float, List[Job]]] = []
    for bundle_jobs in grouped.values():
        bundle_weight = sum(float(j.weight) for j in bundle_jobs)
        bundles.append((bundle_weight, sorted(bundle_jobs, key=lambda j: j.job_id)))

    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals: Dict[int, float] = {i: 0.0 for i in range(1, num_shards + 1)}

    for bundle_weight, bundle_jobs in sorted(bundles, key=lambda x: float(x[0]), reverse=True):
        target = min(totals.items(), key=lambda kv: kv[1])[0]
        for bundle_job in bundle_jobs:
            shards[target].append(bundle_job.job_id)
        totals[target] += float(bundle_weight)

    for job in sorted(ungrouped, key=lambda j: float(j.weight), reverse=True):
        target = min(totals.items(), key=lambda kv: kv[1])[0]
        shards[target].append(job.job_id)
        totals[target] += float(job.weight)

    return shards


def _balanced_shard_assign_validation20_wave1_bundles(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-20 Wave 1 by lane/panel dataset bundles for aligned comparisons."""
    grouped: Dict[Tuple[str, str, str], List[Job]] = {}
    ungrouped: List[Job] = []
    for job in jobs:
        parts = str(job.job_id).split("/")
        if len(parts) != 3 or not str(parts[0]).startswith("val20_"):
            ungrouped.append(job)
            continue
        params = dict(job.params or {})
        lane = str(params.get("execution_lane", "") or "").strip().lower() or "cpu"
        panel = str(params.get("dataset_panel", "") or "").strip().lower() or "diag24"
        grouped.setdefault((lane, panel, str(parts[2])), []).append(job)

    cpu_bundles: List[Tuple[float, List[Job]]] = []
    gpu_bundles: List[Tuple[float, List[Job]]] = []
    for (lane, _panel, _part), bundle_jobs in grouped.items():
        bundle_weight = sum(float(j.weight) for j in bundle_jobs)
        record = (bundle_weight, sorted(bundle_jobs, key=lambda j: j.job_id))
        if lane == "tabpfn":
            gpu_bundles.append(record)
        else:
            cpu_bundles.append(record)

    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals: Dict[int, float] = {i: 0.0 for i in range(1, num_shards + 1)}

    cpu_weight = sum(float(w) for w, _ in cpu_bundles)
    gpu_weight = sum(float(w) for w, _ in gpu_bundles)
    if cpu_bundles and gpu_bundles:
        total_weight = float(cpu_weight + gpu_weight)
        gpu_shards = int(round(float(num_shards) * float(gpu_weight / max(total_weight, 1.0))))
        gpu_shards = max(1, min(int(num_shards) - 1, gpu_shards))
        cpu_shards = int(num_shards) - gpu_shards
        cpu_shard_ids = list(range(1, cpu_shards + 1))
        gpu_shard_ids = list(range(cpu_shards + 1, int(num_shards) + 1))
    elif gpu_bundles:
        cpu_shard_ids = []
        gpu_shard_ids = list(range(1, int(num_shards) + 1))
    else:
        cpu_shard_ids = list(range(1, int(num_shards) + 1))
        gpu_shard_ids = []

    def _assign(bundle_items: Sequence[Tuple[float, List[Job]]], shard_ids: Sequence[int]) -> None:
        if not shard_ids:
            return
        for bundle_weight, bundle_jobs in sorted(bundle_items, key=lambda x: float(x[0]), reverse=True):
            target = min(((sid, totals[sid]) for sid in shard_ids), key=lambda kv: kv[1])[0]
            for bundle_job in bundle_jobs:
                shards[target].append(bundle_job.job_id)
            totals[target] += float(bundle_weight)

    _assign(cpu_bundles, cpu_shard_ids)
    _assign(gpu_bundles, gpu_shard_ids)

    fallback_ids = cpu_shard_ids or gpu_shard_ids or list(range(1, int(num_shards) + 1))
    for job in sorted(ungrouped, key=lambda j: float(j.weight), reverse=True):
        target = min(((sid, totals[sid]) for sid in fallback_ids), key=lambda kv: kv[1])[0]
        shards[target].append(job.job_id)
        totals[target] += float(job.weight)

    return shards


def _balanced_shard_assign_validation20_tabarena_bundles(
    jobs: Sequence[Job], num_shards: int
) -> Dict[int, List[str]]:
    """Shard Val-20 TabArena wave jobs by task-shard bundle for aligned profile comparisons."""
    grouped: Dict[Tuple[str, str], List[Job]] = {}
    ungrouped: List[Job] = []
    for job in jobs:
        parts = str(job.job_id).split("/")
        if len(parts) != 3 or not str(parts[0]).startswith("val20_tabarena_"):
            ungrouped.append(job)
            continue
        panel = str(dict(job.params or {}).get("dataset_panel", "") or "").strip().lower() or "full38"
        grouped.setdefault((panel, str(parts[2])), []).append(job)

    bundles: List[Tuple[float, List[Job]]] = []
    for bundle_jobs in grouped.values():
        bundle_weight = sum(float(j.weight) for j in bundle_jobs)
        bundles.append((bundle_weight, sorted(bundle_jobs, key=lambda j: j.job_id)))

    shards: Dict[int, List[str]] = {i: [] for i in range(1, num_shards + 1)}
    totals: Dict[int, float] = {i: 0.0 for i in range(1, num_shards + 1)}

    for bundle_weight, bundle_jobs in sorted(bundles, key=lambda x: float(x[0]), reverse=True):
        target = min(totals.items(), key=lambda kv: kv[1])[0]
        for bundle_job in bundle_jobs:
            shards[target].append(bundle_job.job_id)
        totals[target] += float(bundle_weight)

    for job in sorted(ungrouped, key=lambda j: float(j.weight), reverse=True):
        target = min(totals.items(), key=lambda kv: kv[1])[0]
        shards[target].append(job.job_id)
        totals[target] += float(job.weight)

    return shards
