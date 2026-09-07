"""Declared source-lineage closure for router training (T-AUDIT-SOURCE-01).

This validates a provenance declaration, not biological/sample disjointness.
No dataset downloads, model fitting, or runtime routing happen in this module.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


SCHEMA = "tabnetics_router_source_lineage_v1"
SCOPE = "declared_source_lineage_not_sample_identity"


class SourceIdentityError(ValueError):
    """Missing or conflicting declared source provenance."""


def identity_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _token(value):
    if not isinstance(value, str) or not value or value != value.strip() or any(c.isspace() for c in value):
        raise SourceIdentityError("Dataset/source identity must be a nonempty whitespace-free string")
    return value


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise SourceIdentityError(f"Duplicate source manifest key: {key}")
        out[key] = value
    return out


def registry_lineage_edges():
    """Known input-source edges, not similarities of endpoints/feature counts."""
    from tabnetics.datasets.registry import DATASET_REGISTRY
    edges = [(key, str(spec.params["base_dataset"])) for key, spec in DATASET_REGISTRY.items()
             if spec.params.get("base_dataset")]
    # Both resolve to the same Rdatasets ISLR/NCI60 input; audited at e6278289.
    edges.append(("nci60_strict_holdout", "nci60_ross"))
    return tuple(sorted(tuple(sorted(edge)) for edge in edges))


@dataclass(frozen=True)
class SourceLineage:
    source_by_dataset: Mapping[str, str]
    manifest_sha256: str
    closure_sha256: str
    authority: str
    evidence_refs: tuple[str, ...]
    known_edges: tuple[tuple[str, str], ...]

    @classmethod
    def load(cls, path, *, known_edges=None):
        raw = Path(path).read_bytes()
        try:
            manifest = json.loads(raw, object_pairs_hook=_unique_object)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceIdentityError("Invalid source manifest JSON") from exc
        return cls.from_manifest(manifest, manifest_sha256=hashlib.sha256(raw).hexdigest(), known_edges=known_edges)

    @classmethod
    def from_manifest(cls, manifest, *, manifest_sha256=None, known_edges=None):
        if not isinstance(manifest, dict) or set(manifest) != {"schema", "attestation", "dataset_sources", "aliases"}:
            raise SourceIdentityError("Source manifest requires schema, attestation, dataset_sources and aliases only")
        if manifest["schema"] != SCHEMA:
            raise SourceIdentityError("Unsupported source manifest schema")
        attestation = manifest["attestation"]
        if not isinstance(attestation, dict) or set(attestation) != {"authority", "evidence_refs", "scope"}:
            raise SourceIdentityError("Source attestation requires authority, evidence_refs and scope")
        authority = _token(attestation["authority"])
        refs = attestation["evidence_refs"]
        if (attestation["scope"] != SCOPE or not isinstance(refs, list) or not refs
                or any(not isinstance(ref, str) or not ref.strip() for ref in refs)):
            raise SourceIdentityError("Source attestation must document evidence and the declaration-only scope")
        assignments = manifest["dataset_sources"]
        if not isinstance(assignments, dict) or not assignments:
            raise SourceIdentityError("Source manifest requires dataset source anchors")
        assignments = {_token(key): _token(value) for key, value in assignments.items()}
        aliases = manifest["aliases"]
        if not isinstance(aliases, list):
            raise SourceIdentityError("aliases must be a list of same-source dataset pairs")
        edges = set()
        for edge in aliases:
            if not isinstance(edge, list) or len(edge) != 2:
                raise SourceIdentityError("Each alias edge must contain two dataset IDs")
            a, b = map(_token, edge)
            if a == b or tuple(sorted((a, b))) in edges:
                raise SourceIdentityError("Duplicate or self source edge")
            edges.add(tuple(sorted((a, b))))
        nodes = set(assignments) | {node for edge in edges for node in edge}
        known = registry_lineage_edges() if known_edges is None else known_edges
        included_known = set()
        changed = True
        while changed:
            changed = False
            for a, b in known:
                if a in nodes or b in nodes:
                    before = len(nodes)
                    nodes.update((a, b))
                    included_known.add(tuple(sorted((a, b))))
                    changed |= len(nodes) != before
        edges |= included_known
        neighbours = {node: set() for node in nodes}
        for a, b in edges:
            neighbours[a].add(b)
            neighbours[b].add(a)
        resolved = {}
        for start in sorted(nodes):
            if start in resolved:
                continue
            component, pending = set(), [start]
            while pending:
                node = pending.pop()
                if node not in component:
                    component.add(node)
                    pending.extend(neighbours[node] - component)
            sources = {assignments[node] for node in component if node in assignments}
            if len(sources) != 1:
                raise SourceIdentityError(f"Source component has missing/conflicting anchors: {sorted(component)}")
            source = next(iter(sources))
            resolved.update({node: source for node in component})
        closure_hash = identity_sha256({"dataset_sources": resolved, "edges": sorted(edges), "scope": SCOPE})
        return cls(MappingProxyType(resolved), manifest_sha256 or identity_sha256(manifest), closure_hash,
                   authority, tuple(refs), tuple(sorted(included_known)))

    def sources(self, dataset_ids):
        ids = {_token(value) for value in dataset_ids}
        unknown = ids - self.source_by_dataset.keys()
        if unknown:
            raise SourceIdentityError(f"Unrecognized dataset source identity: {sorted(unknown)}")
        return {self.source_by_dataset[value] for value in ids}

    def excluded_ids(self, holdout_ids):
        held_sources = self.sources(holdout_ids)
        return tuple(sorted(key for key, value in self.source_by_dataset.items() if value in held_sources))

    def evidence(self, *, training_ids, holdout_ids):
        training_ids, holdout_ids = sorted(set(training_ids)), sorted(set(holdout_ids))
        train_sources, held_sources = self.sources(training_ids), self.sources(holdout_ids)
        if train_sources & held_sources:
            raise SourceIdentityError("Holdout source appears in router training")
        return {
            "schema": SCHEMA, "scope": SCOPE, "authority": self.authority,
            "evidence_refs": list(self.evidence_refs), "manifest_sha256": self.manifest_sha256,
            "closure_sha256": self.closure_sha256,
            "known_lineage_sha256": identity_sha256(self.known_edges),
            "training_dataset_sources": {key: self.source_by_dataset[key] for key in training_ids},
            "training_membership_sha256": identity_sha256(training_ids),
            "holdout_dataset_ids": holdout_ids,
            "excluded_source_closure_ids": list(self.excluded_ids(holdout_ids)),
            "n_training_sources": len(train_sources), "n_holdout_sources": len(held_sources),
            "evaluation_claim": "source_group_oof_development_not_nested_or_frozen_confirmation",
        }
