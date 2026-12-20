"""Compose and finalize the ordered dataset catalog used by validation and benchmarks."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

from tabnetics.sota_protocols import sota_comparison_exclusion

from tabnetics.datasets.specs import DatasetSpec
from tabnetics.datasets.specs import (
    cumida as _cumida,
    genomics as _genomics,
    holdout as _holdout,
    non_genomic as _non_genomic,
    synthetic as _synthetic,
    validation as _validation,
    xena as _xena,
)


def _build_dataset_registry() -> Dict[str, DatasetSpec]:
    # Preserve the published order used by dataset sets and archived shard plans.
    return {
        **_genomics.openml_and_microarrays(),
        **_non_genomic.faces(),
        **_genomics.breast_and_lymphoma(),
        **_non_genomic.nips03(),
        **_genomics.classic_studies(),
        **_cumida.datasets(),
        **_xena.datasets(),
        **_holdout.datasets(),
        **_validation.distribution_cases(),
        **_validation.integrated(),
    }


TIER_SOTA_DEFAULTS_STRICT: Dict[str, Tuple[float, float]] = {
    "easy": (0.90, 1.00),
    "medium": (0.75, 0.89),
    "hard": (0.50, 0.74),
    "very_hard": (0.00, 0.49),
}

TIER_SOTA_DEFAULTS_INFLATED: Dict[str, Tuple[float, float]] = {
    "easy": (0.95, 1.00),
    "medium": (0.85, 0.97),
    "hard": (0.65, 0.90),
    "very_hard": (0.45, 0.75),
}

# strict_holdout vs inflated protocol families (source: the validation guide)
__tabnetics_execution_isolated_state__ = {
    "KNOWN_SOTA_PROTOCOL_RANGES": {
        "provider": "clean_isolated_reference_v1",
        "dependencies": (),
    },
}

KNOWN_SOTA_PROTOCOL_RANGES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "synthetic_easy_dfshift": {"strict_holdout": (0.90, 1.00), "inflated": (0.95, 1.00)},
    "synthetic_medium_mixed": {"strict_holdout": (0.72, 0.88), "inflated": (0.80, 0.93)},
    "synthetic_very_hard_sparse": {"strict_holdout": (0.30, 0.55), "inflated": (0.40, 0.65)},
    "leukemia_golub": {"strict_holdout": (0.93, 1.00), "inflated": (0.98, 1.00)},
    "dlbcl_shipp": {"strict_holdout": (0.90, 0.98), "inflated": (0.95, 1.00)},
    "colon_alon": {"strict_holdout": (0.80, 0.93), "inflated": (0.88, 0.96)},
    "gli_85": {"strict_holdout": (0.75, 0.87), "inflated": (0.90, 1.00)},
    "cns_pomeroy": {"strict_holdout": (0.74, 0.86), "inflated": (0.80, 0.98)},
    "breast_vantveer": {"strict_holdout": (0.75, 0.87), "inflated": (0.80, 0.90)},
    "ovarian_petricoin": {"strict_holdout": (0.95, 1.00), "inflated": (0.99, 1.00)},
    "srbct_khan": {"strict_holdout": (0.92, 1.00), "inflated": (0.97, 1.00)},
    "prostate_singh": {"strict_holdout": (0.88, 0.95), "inflated": (0.92, 1.00)},
    "smk_can_187": {"strict_holdout": (0.65, 0.80), "inflated": (0.75, 0.90)},
    "mll_microarray": {"strict_holdout": (0.88, 0.96), "inflated": (0.95, 1.00)},
    "lymphoma_3": {"strict_holdout": (0.80, 0.90), "inflated": (0.87, 0.97)},
    "lung_gordon": {"strict_holdout": (0.75, 0.88), "inflated": (0.82, 0.95)},
    "gcm_ramaswamy": {"strict_holdout": (0.50, 0.65), "inflated": (0.60, 0.78)},
    "tumor11_su": {"strict_holdout": (0.55, 0.80), "inflated": (0.65, 0.98)},
    "lymphoma_9": {"strict_holdout": (0.50, 0.70), "inflated": (0.65, 0.85)},
    "lymphoma_11": {"strict_holdout": (0.45, 0.65), "inflated": (0.60, 0.80)},
    "hf_breast_ge_mubashir1837": {"strict_holdout": (0.50, 0.70), "inflated": (0.75, 0.89)},
    "cumida_brain_gse50161": {"strict_holdout": (0.88, 0.98), "inflated": (0.92, 1.00)},
    "cumida_breast_gse45827": {"strict_holdout": (0.82, 0.95), "inflated": (0.90, 0.98)},
    "cumida_leukemia_subtypes": {"strict_holdout": (0.85, 0.97), "inflated": (0.95, 1.00)},
    "nci60_ross": {"strict_holdout": (0.40, 0.55), "inflated": (0.60, 0.79)},
    "nci60_strict_holdout": {"strict_holdout": (0.30, 0.50), "inflated": (0.60, 0.79)},
    "tumor9_openml": {"strict_holdout": (0.45, 0.65), "inflated": (0.65, 0.84)},
    "cll_sub_111": {"strict_holdout": (0.78, 0.90), "inflated": (0.85, 0.95)},
    "tox_171": {"strict_holdout": (0.84, 0.93), "inflated": (0.93, 0.98)},
    "gla_bra_180": {"strict_holdout": (0.58, 0.72), "inflated": (0.68, 0.89)},
    "carcinom_11class": {"strict_holdout": (0.72, 0.88), "inflated": (0.90, 0.98)},
    "glioma_50_4class": {"strict_holdout": (0.88, 0.97), "inflated": (0.96, 1.00)},
    "brain_tumor_2_50_4class": {"strict_holdout": (0.86, 0.95), "inflated": (0.95, 1.00)},
    "leukemia_1_72_3class": {"strict_holdout": (0.85, 0.96), "inflated": (0.95, 1.00)},
    "nci9_60_9class": {"strict_holdout": (0.50, 0.70), "inflated": (0.66, 0.78)},
    "nci_61_8class": {"strict_holdout": (0.50, 0.68), "inflated": (0.65, 0.75)},
    "orlraws10p": {"strict_holdout": (0.95, 1.00), "inflated": (0.98, 1.00)},
    "warp_pie10p": {"strict_holdout": (0.95, 1.00), "inflated": (0.98, 1.00)},
    "pixraw10p": {"strict_holdout": (0.96, 1.00), "inflated": (0.99, 1.00)},
    "arcene_nips03": {"strict_holdout": (0.75, 0.89), "inflated": (0.85, 0.97)},
    "madelon_nips03": {"strict_holdout": (0.75, 0.89), "inflated": (0.85, 0.97)},
    "gisette_nips03": {"strict_holdout": (0.75, 0.89), "inflated": (0.85, 0.97)},
    "dexter_nips03": {"strict_holdout": (0.75, 0.89), "inflated": (0.85, 0.97)},
    "dorothea_nips03": {"strict_holdout": (0.50, 0.74), "inflated": (0.65, 0.90)},
    # Extended-only CuMiDa datasets
    "cumida_prostate_gse6919": {"strict_holdout": (0.62, 0.78), "inflated": (0.72, 0.85)},
    "cumida_ovarian_gse26712": {"strict_holdout": (0.90, 0.98), "inflated": (0.95, 1.00)},
    "cumida_lung_gse19804": {"strict_holdout": (0.85, 0.95), "inflated": (0.92, 0.99)},
    "cumida_colorectal_gse44861": {"strict_holdout": (float("nan"), float("nan")), "inflated": (float("nan"), float("nan"))},
    "cumida_gastric_gse54129": {"strict_holdout": (0.90, 0.98), "inflated": (0.95, 1.00)},
    "cumida_pancreatic_gse16515": {"strict_holdout": (0.80, 0.92), "inflated": (0.88, 0.97)},
    "cumida_renal_gse53757": {"strict_holdout": (0.80, 0.92), "inflated": (0.88, 0.98)},
    "cumida_headneck_gse12452": {"strict_holdout": (0.78, 0.90), "inflated": (0.85, 0.95)},
    # Extended-only UCSC Xena / TCGA datasets
    "xena_tcga_brca": {"strict_holdout": (0.55, 0.72), "inflated": (0.65, 0.85)},
    "xena_tcga_luad": {"strict_holdout": (0.55, 0.70), "inflated": (0.65, 0.82)},
    "xena_tcga_ucec": {"strict_holdout": (0.50, 0.68), "inflated": (0.60, 0.80)},
    "xena_tcga_lgg": {"strict_holdout": (0.55, 0.72), "inflated": (0.65, 0.85)},
    "xena_tcga_kirc": {"strict_holdout": (0.50, 0.68), "inflated": (0.60, 0.80)},
    # Extended-only UCSC Xena / TCGA expansion (Phase 2)
    "xena_tcga_hnsc_hpv": {"strict_holdout": (0.82, 0.93), "inflated": (0.90, 0.99)},
    "xena_tcga_skcm": {"strict_holdout": (0.78, 0.90), "inflated": (0.85, 0.95)},
    "xena_tcga_gbm": {"strict_holdout": (0.55, 0.72), "inflated": (0.70, 0.90)},
    "xena_tcga_stad": {"strict_holdout": (0.58, 0.75), "inflated": (0.72, 0.90)},
    "xena_tcga_lihc": {"strict_holdout": (0.52, 0.68), "inflated": (0.65, 0.82)},
    "xena_tcga_ov": {"strict_holdout": (0.48, 0.65), "inflated": (0.62, 0.80)},
    "xena_tcga_prad": {"strict_holdout": (0.45, 0.65), "inflated": (0.60, 0.80)},
    "xena_tcga_coad_cms": {"strict_holdout": (0.58, 0.75), "inflated": (0.72, 0.90)},
    # Results-validation datasets (rv_ prefix) — VALIDATION_RESULTS.md
    "rv_warpar10p": {"strict_holdout": (0.70, 0.85), "inflated": (0.80, 0.92)},
    "rv_yale": {"strict_holdout": (0.55, 0.72), "inflated": (0.65, 0.85)},
    "rv_lung_discrete": {"strict_holdout": (0.60, 0.78), "inflated": (0.72, 0.90)},
    "rv_coil20": {"strict_holdout": (0.92, 0.99), "inflated": (0.98, 1.00)},
    "rv_relathe": {"strict_holdout": (0.82, 0.92), "inflated": (0.88, 0.96)},
    "rv_pcmac": {"strict_holdout": (0.80, 0.90), "inflated": (0.86, 0.95)},
    "rv_isolet": {"strict_holdout": (0.85, 0.95), "inflated": (0.92, 0.98)},
    "rv_basehock": {"strict_holdout": (0.85, 0.93), "inflated": (0.90, 0.94)},
    "rv_usps": {"strict_holdout": (0.90, 0.97), "inflated": (0.95, 0.99)},
    "rv_xena_tcga_thca": {"strict_holdout": (0.55, 0.72), "inflated": (0.65, 0.85)},
    "rv_xena_tcga_blca": {"strict_holdout": (0.50, 0.68), "inflated": (0.60, 0.82)},
    "rv_xena_tcga_cesc": {"strict_holdout": (0.75, 0.88), "inflated": (0.82, 0.95)},
}


def sota_ranges_for_dataset(dataset_id: str, tier: str) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    ds_id = str(dataset_id)
    if sota_comparison_exclusion(ds_id):
        return (float("nan"), float("nan")), (float("nan"), float("nan"))
    tier_norm = str(tier).strip().lower()
    ranges = KNOWN_SOTA_PROTOCOL_RANGES.get(ds_id)
    if ranges is None:
        strict = TIER_SOTA_DEFAULTS_STRICT.get(tier_norm, (0.0, 1.0))
        inflated = TIER_SOTA_DEFAULTS_INFLATED.get(tier_norm, strict)
        return strict, inflated
    strict = tuple(ranges.get("strict_holdout") or TIER_SOTA_DEFAULTS_STRICT.get(tier_norm, (0.0, 1.0)))
    inflated = tuple(ranges.get("inflated") or TIER_SOTA_DEFAULTS_INFLATED.get(tier_norm, strict))
    return (float(strict[0]), float(strict[1])), (float(inflated[0]), float(inflated[1]))


def infer_domain(spec: DatasetSpec) -> str:
    ds_id = str(spec.dataset_id).strip().lower()
    kind = str(spec.loader_kind)
    if str(spec.source_kind) == "synthetic":
        return "synthetic"
    if kind == "face_proxy_or_synth":
        return "non_genomic"
    if ds_id.endswith("_nips03"):
        return "non_genomic"
    explicit = str((spec.params or {}).get("domain", "")).strip().lower()
    if explicit in {"genomics", "non_genomic", "synthetic"}:
        return explicit
    return "genomics"



def infer_platform(spec: DatasetSpec) -> str:
    ds_id = str(spec.dataset_id).strip().lower()
    params = dict(spec.params or {})

    explicit = str(params.get("platform", "") or "").strip()
    if explicit:
        return explicit

    if str(spec.source_kind) == "synthetic":
        return "synthetic"
    if ds_id == "ovarian_petricoin":
        return "mass-spec"

    affy_hgu95 = {
        "leukemia_golub",
        "dlbcl_shipp",
        "prostate_singh",
        "mll_microarray",
        "nci60_ross",
        "nci60_strict_holdout",
    }
    if ds_id in affy_hgu95:
        return "Affy HG-U95"

    affy_hgu133a = {
        "colon_alon",
        "gli_85",
        "smk_can_187",
        "lymphoma_3",
        "lung_gordon",
        "gcm_ramaswamy",
        "tumor11_su",
        "lymphoma_9",
        "lymphoma_11",
    }
    if ds_id in affy_hgu133a:
        return "Affy HG-U133A"

    return "cDNA"


def infer_provenance(spec: DatasetSpec) -> str:
    kind = str(spec.loader_kind)
    params = dict(spec.params or {})
    if kind == "openml_or_synth":
        opts = list(params.get("openml_options", []) or [])
        if opts:
            return f"openml:{opts[0]}"
        return "openml"
    if kind in {"mat_url_or_synth", "tab_url_or_synth"}:
        key = "mat_url_options" if kind == "mat_url_or_synth" else "tab_url_options"
        opts = list(params.get(key, []) or [])
        if opts and isinstance(opts[0], dict) and opts[0].get("url"):
            return str(opts[0].get("url"))
        return kind
    if kind in {"nci60_url_or_synth", "nci60_proxy_or_synth"}:
        return kind
    if kind == "face_proxy_or_synth":
        return "sklearn:olivetti_faces"
    if kind == "manual_or_synth":
        env_name = params.get("local_path_env")
        if env_name:
            return f"env:{env_name}"
        default_path = params.get("default_local_path")
        if default_path:
            return f"local:{default_path}"
        return "manual"
    if kind == "integrated":
        base = params.get("base_dataset")
        return f"integrated_base:{base}"
    if kind == "dist_benchmark":
        return "dist_benchmark"
    return kind


def _finalize_spec(spec: DatasetSpec) -> DatasetSpec:
    prov = infer_provenance(spec)
    dom = infer_domain(spec)
    platform = infer_platform(spec)
    out = replace(spec, provenance=str(prov), domain=str(dom), platform=str(platform))
    if out.pipeline in {"fs", "integrated"} and out.source_kind in {"synthetic", "validation_catalog"}:
        sota_id = out.dataset_id
        if out.pipeline == "integrated":
            # Keep benchmark behavior stable: integrated datasets inherit their parent
            # dataset's SOTA ranges when available (per the validation guide / benchmark runner).
            base = None
            try:
                base = out.params.get("base_dataset")
            except Exception:
                base = None
            base = str(base).strip() if base else ""
            if base and (base in KNOWN_SOTA_PROTOCOL_RANGES or sota_comparison_exclusion(base)):
                sota_id = base

        strict, inflated = sota_ranges_for_dataset(sota_id, out.tier)
        out = replace(out, sota_holdout_bal_acc=strict, sota_inflated_bal_acc=inflated)
    return out


def _build_registry() -> Dict[str, DatasetSpec]:
    reg = _build_dataset_registry()
    reg.update(_synthetic.datasets())
    return {k: _finalize_spec(v) for k, v in reg.items()}


DATASET_REGISTRY: Dict[str, DatasetSpec] = _build_registry()
