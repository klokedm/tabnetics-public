"""Source-backed family grouping with explicit unresolved coverage.

An unlisted dataset is NOT inferred to be an independent singleton. These
catalog relations must also be bound to each run's actual source/artifact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

SCHEMA = "tabnetics_source_family_aliases_v1"
DEFAULT_MAP = Path(__file__).with_name("source_family_aliases.json")
_TOKEN = re.compile(r"[a-z][a-z0-9_]*\Z")


__tabnetics_execution_isolated_state__ = {
    "DEFAULT_MAP": {"provider": "clean_isolated_reference_v1", "dependencies": ()},
    "_TOKEN": {"provider": "clean_isolated_reference_v1", "dependencies": ("re",)},
}


def _ids(values, field):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{field} must be a nonempty list")
    if any(not isinstance(v, str) or not _TOKEN.fullmatch(v) for v in values):
        raise ValueError(f"{field} contains an invalid identifier")
    if len(set(values)) != len(values):
        raise ValueError(f"{field} contains duplicate identifiers")
    return values


def validate_source_family_map(payload: dict) -> dict:
    """Reject ambiguous membership and unsupported assertions at load time."""
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ValueError("Unsupported source-family schema")
    if not isinstance(payload.get("scope"), str) or not payload["scope"].strip():
        raise ValueError("A scope/limitations statement is required")
    if not isinstance(payload.get("families"), list) or not isinstance(payload.get("unresolved_relations"), list):
        raise ValueError("Families and unresolved relations must be lists")
    families, members = set(), set()
    for section in ("families", "unresolved_relations"):
        for row in payload[section]:
            if not isinstance(row, dict):
                raise ValueError("Source-family entries must be objects")
            ids = _ids(row.get("dataset_ids"), "dataset_ids")
            if not isinstance(row.get("reason"), str) or not row["reason"].strip():
                raise ValueError("A source-backed reason is required")
            if not isinstance(row.get("evidence"), list) or not row["evidence"] or any(
                not isinstance(item, str) or not item.strip() for item in row["evidence"]
            ):
                raise ValueError("Nonempty evidence pointers are required")
            if section == "families":
                family = row.get("family_id")
                if not isinstance(family, str) or not _TOKEN.fullmatch(family) or family in families:
                    raise ValueError("Invalid or duplicate family_id")
                if members.intersection(ids):
                    raise ValueError("Dataset assigned to multiple source families")
                if not isinstance(row.get("relation"), str) or not row["relation"].strip():
                    raise ValueError("Family relation must be explicit")
                members.update(ids)
                families.add(family)
    return payload


def load_source_family_map(path: str | Path = DEFAULT_MAP) -> dict:
    return validate_source_family_map(json.loads(Path(path).read_text()))


def source_family_coverage(dataset_ids: Iterable[str], *, path: str | Path = DEFAULT_MAP,
                           require_resolved: bool = False) -> dict:
    """Return campaign grouping and unresolved denominators; never drop unknowns.

    Group members share equal analysis-unit weight only after run-level source
    verification. ``require_resolved`` rejects all missing/uncertain mappings.
    """
    requested = _ids(list(dataset_ids), "requested dataset_ids")
    data = Path(path).read_bytes()
    payload = validate_source_family_map(json.loads(data))
    lookup = {dataset: row for row in payload["families"] for dataset in row["dataset_ids"]}
    unresolved = [row for row in payload["unresolved_relations"] if set(row["dataset_ids"]).intersection(requested)]
    uncertain_ids = {item for row in unresolved for item in row["dataset_ids"]}
    groups, records = {}, []
    for dataset in requested:
        family = lookup.get(dataset)
        status = "unmapped" if family is None else "known_catalog_relation"
        if dataset in uncertain_ids:
            status = "unresolved_overlap"
        family_id = family["family_id"] if family else None
        if family_id is not None:
            groups.setdefault(family_id, []).append(dataset)
        records.append({"dataset_id": dataset, "family_id": family_id, "status": status})
    complete = all(row["status"] == "known_catalog_relation" for row in records)
    result = {"schema": SCHEMA, "map_sha256": hashlib.sha256(data).hexdigest(),
              "scope": payload["scope"], "records": records, "groups": groups,
              "unresolved_relations": unresolved, "complete_catalog_mapping": complete,
              "actual_source_verified": False}
    if require_resolved and not complete:
        raise ValueError("Unresolved source-family coverage; inspect records before confirmatory grouping")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_ids", nargs="+")
    parser.add_argument("--map", type=Path, default=DEFAULT_MAP)
    parser.add_argument("--require-resolved", action="store_true")
    args = parser.parse_args()
    print(json.dumps(source_family_coverage(args.dataset_ids, path=args.map,
                     require_resolved=args.require_resolved), indent=2))


if __name__ == "__main__":
    main()
