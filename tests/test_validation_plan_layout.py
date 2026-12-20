"""Cross-module contracts for the archived plan and shard formats."""

from __future__ import annotations

import json

from tabnetics.validation import generate_plan, plan_balancing, plan_hosts, plan_serialization


def test_complete_pairs_keep_run_order_and_partial_pairs_are_independent():
    jobs = [
        generate_plan.Job(f"val6/{name}", "benchmark", {}, weight)
        for name, weight in [
            ("baseline/ds01", 1),
            ("full/ds01", 2),
            ("baseline/ds02", 4),
            ("full/ds03", 2),
            ("other/ds01", 1),
        ]
    ]
    assert generate_plan._balanced_shard_assign_validation6_pairs(jobs, 2) == {
        1: ["val6/full/ds01", "val6/baseline/ds01", "val6/full/ds03"],
        2: ["val6/baseline/ds02", "val6/other/ds01"],
    }


def test_plan_and_shard_documents_share_stamp_and_host_policy(tmp_path):
    job = generate_plan.Job("val19_cpu/profile/ds01", "benchmark", {"datasets": ["a"]}, 2.5)
    shards = plan_balancing._balanced_shard_assign([job], 2)
    notes = plan_hosts.host_policy_notes(
        "validation19_classifiers", shards, {job.job_id: job}, host_calibration_path=None,
    )
    plan, shard_doc = plan_serialization.build_plan_documents(
        [job], shards, repo_root=tmp_path, generated_at="fixed", ideal_pods=1, notes=notes,
    )
    assert plan["generated_at"] == shard_doc["generated_at"] == "fixed"
    assert plan["schema_version"] == shard_doc["schema_version"] == 1
    assert plan["repo_root"] == shard_doc["repo_root"] == str(tmp_path)
    assert plan["num_shards"] == shard_doc["num_shards"] == 2
    assert shard_doc["shards"] == {"1": [job.job_id], "2": []}
    assert shard_doc["validation18_recommended_host_assignment"] == {}
    assert shard_doc["validation20_tabarena_recommended_host_assignment"] == {}
    assert shard_doc["validation19_recommended_host_assignment"] == (
        notes["validation19_host_policy"]["recommended_host_assignment"]
    )
    assert notes["validation19_host_policy"]["cpu_only"] is True
    assert plan["job_count"] == 1
    assert plan["jobs"] == [
        {"job_id": job.job_id, "kind": job.kind, "params": {"datasets": ["a"]}, "weight": 2.5}
    ]
    output = tmp_path / "archived" / "plan.json"
    generate_plan._write_json(output, plan)
    assert output.read_text(encoding="utf-8") == json.dumps(plan, indent=2, sort_keys=True) + "\n"
