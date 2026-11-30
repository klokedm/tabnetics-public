"""Compare TabBench-Bio classification source accessions with the development catalog."""

from hashlib import sha256
import json
from pathlib import Path
import re

from .registry import DATASET_REGISTRY
from .source_families import source_family_coverage


def _accessions(text):
    return set(re.findall(r"(?<![A-Z0-9])GSE[0-9]+(?![0-9])|TCGA-[A-Z0-9]+", text.upper().replace("_", "-")))


def source_overlap(panel, registry=None):
    """Find declared source matches. Lack of a match leaves specimen overlap unresolved."""
    registry = DATASET_REGISTRY if registry is None else registry
    resource = Path(__file__).with_name("tabbench_bio_v1_6_sources.json")
    resource_bytes = resource.read_bytes()
    audit = json.loads(resource_bytes)
    source_fields = ("base_dataset", "default_local_path", "local_path_env", "mat_url_options",
                     "openml_options", "tab_url_options", "source_policy")
    signature = {
        dataset: [spec.display_name, spec.source_kind, spec.loader_kind, spec.provenance,
                  {key: spec.params[key] for key in source_fields if key in spec.params}]
        for dataset, spec in registry.items()
    }
    catalog_hash = sha256(json.dumps(signature, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
    pinned = (panel.get("release") == audit["release"] and panel.get("source") == audit["upstream_revision"]
              and panel.get("reference_sha256") == audit["reference_sha256"]
              and catalog_hash == audit["catalog_identity_sha256"])
    sources = {}
    for dataset, spec in registry.items():
        if spec.source_kind == "synthetic" or spec.loader_kind == "integrated":
            continue
        evidence = " ".join([dataset, spec.display_name, spec.provenance, str(spec.params)])
        accessions = _accessions(evidence)
        for option in spec.params.get("openml_options", ()):
            if "data_id" in option:
                accessions.add("OPENML-" + str(option["data_id"]))
        for accession in accessions:
            sources.setdefault(accession, set()).add(dataset)
    result = []
    for task in panel["datasets"]:
        if task["task"] != "classification":
            continue
        # fetch_id has the originating accession even where the dataset name has prefixes.
        ids = _accessions(task["fetch_id"])
        if task["source"] == "openml":
            ids.add("OPENML-" + task["fetch_id"])
        matches = sorted({dataset for accession in ids for dataset in sources.get(accession, ())})
        row = dict(dataset=task["dataset"], target=task["target"], source=task["source"],
                   fetch_id=task["fetch_id"], matched_accessions=sorted(ids & sources.keys()),
                   source_overlap="declared_source_match" if matches else "unresolved",
                   family_relation="overlapping_source" if matches else "unresolved", specimen_overlap="unresolved")
        verified = audit["targets"].get(task["dataset"]) if pinned else None
        if verified and all(verified[field] == task[field] for field in ("target", "source", "fetch_id")):
            row.update(verified)
            row["source_overlap"] = verified["family_relation"]
            row["audit_resource_sha256"] = sha256(resource_bytes).hexdigest()
            row["audit_reference_sha256"] = audit["reference_sha256"]
            row["development_catalog_sha256"] = catalog_hash
            matches = sorted(set(matches).union(verified.get("development_matches", [])))
        row["development_datasets"] = matches
        row["catalog_family_records"] = source_family_coverage(matches)["records"] if matches else []
        if "folds" in task:
            row["reference_eligible_folds"] = sum(fold["status"] == "pass" for fold in task["folds"])
        result.append(row)
    return result
