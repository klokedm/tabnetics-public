"""Gene-expression and proteomics datasets from the original feature-selection catalog."""

from __future__ import annotations

from . import DatasetSpec


def openml_and_microarrays() -> dict[str, DatasetSpec]:
    return {
        "leukemia_golub": DatasetSpec(
            dataset_id="leukemia_golub",
            display_name="Leukemia (Golub)",
            pipeline="fs",
            tier="easy",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "leukemia", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 72,
                    "n_features": 7129,
                    "n_classes": 2,
                    # OpenML `leukemia` v1: 47/25 class split.
                    "weights": [47 / 72.0, 25 / 72.0],
                    "difficulty": "easy",
                },
                "n_final_features": 50,
            },
        ),
        "dlbcl_shipp": DatasetSpec(
            dataset_id="dlbcl_shipp",
            display_name="DLBCL (Shipp)",
            pipeline="fs",
            tier="easy",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "DLBCL", "version": 1},
                    {"name": "dlbcl", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 77,
                    # OpenML `DLBCL` v1 uses 5,469 genes in the published-preprocessed variant.
                    "n_features": 5469,
                    "n_classes": 2,
                    "weights": [58 / 77.0, 19 / 77.0],
                    "difficulty": "easy",
                },
                "n_final_features": 50,
            },
        ),
        "ovarian_petricoin": DatasetSpec(
            dataset_id="ovarian_petricoin",
            display_name="Ovarian Cancer (Petricoin)",
            pipeline="fs",
            tier="easy",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "ovarian", "version": 1},
                    {"name": "Ovarian", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 253,
                    "n_features": 15154,
                    "n_classes": 2,
                    "weights": [162 / 253.0, 91 / 253.0],
                    "difficulty": "easy",
                },
                "n_final_features": 60,
            },
        ),
        "srbct_khan": DatasetSpec(
            dataset_id="srbct_khan",
            display_name="SRBCT (Khan)",
            pipeline="fs",
            tier="easy",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "SRBCT", "version": 1},
                    {"name": "srbct", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 83,
                    "n_features": 2308,
                    "n_classes": 4,
                    # OpenML `SRBCT` v1: [29, 11, 18, 25] class split.
                    "weights": [29 / 83.0, 11 / 83.0, 18 / 83.0, 25 / 83.0],
                    "difficulty": "easy",
                },
                "n_final_features": 50,
            },
        ),
        "prostate_singh": DatasetSpec(
            dataset_id="prostate_singh",
            display_name="Prostate Cancer (Singh)",
            pipeline="fs",
            tier="easy",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "prostate", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 102,
                    "n_features": 12600,
                    "n_classes": 2,
                    "weights": [52 / 102.0, 50 / 102.0],
                    "difficulty": "easy",
                },
                "n_final_features": 50,
            },
        ),
        "mll_microarray": DatasetSpec(
            dataset_id="mll_microarray",
            display_name="MLL (OpenML)",
            pipeline="fs",
            tier="easy",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "MLL", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 72,
                    "n_features": 12582,
                    "n_classes": 3,
                    # OpenML `MLL` v1: 24/28/20 class split.
                    "weights": [24 / 72.0, 28 / 72.0, 20 / 72.0],
                    "difficulty": "easy",
                },
                "n_final_features": 60,
            },
        ),
        "gli_85": DatasetSpec(
            dataset_id="gli_85",
            display_name="Glioma (GLI_85)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "GLI", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `GLI` v1: (85, 22283), binary.
                    "n_samples": 85,
                    "n_features": 22283,
                    "n_classes": 2,
                    # OpenML target split: 26 / 59.
                    "weights": [26 / 85.0, 59 / 85.0],
                    "difficulty": "medium",
                },
                "n_final_features": 60,
            },
        ),
        "smk_can_187": DatasetSpec(
            dataset_id="smk_can_187",
            display_name="SMK_CAN_187 (Smoking)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "SMK", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `SMK` v1: (187, 19993), binary.
                    "n_samples": 187,
                    "n_features": 19993,
                    "n_classes": 2,
                    # OpenML target split: 90 / 97.
                    "weights": [90 / 187.0, 97 / 187.0],
                    "difficulty": "medium",
                },
                "n_final_features": 60,
            },
        ),
        # --- Scikit-feature/ASU expansion candidates (2026-02): multiclass HDLSS ---
        "cll_sub_111": DatasetSpec(
            dataset_id="cll_sub_111",
            display_name="CLL_SUB_111 (Scikit-feature)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/CLL-SUB-111.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/CLL-SUB-111.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 111,
                    "n_features": 11340,
                    "n_classes": 3,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
        ),
        "tox_171": DatasetSpec(
            dataset_id="tox_171",
            display_name="TOX_171 (Scikit-feature)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/TOX-171.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/TOX-171.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 171,
                    "n_features": 5748,
                    "n_classes": 4,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
        ),
        "gla_bra_180": DatasetSpec(
            dataset_id="gla_bra_180",
            display_name="GLA-BRA-180 (Scikit-feature)",
            pipeline="fs",
            tier="hard",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/GLA-BRA-180.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/GLA-BRA-180.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 180,
                    "n_features": 49151,
                    "n_classes": 4,
                    "difficulty": "hard",
                },
                "n_final_features": 120,
            },
        ),
        "carcinom_11class": DatasetSpec(
            dataset_id="carcinom_11class",
            display_name="Carcinom 11-class (Scikit-feature)",
            pipeline="fs",
            tier="hard",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/Carcinom.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 174,
                    "n_features": 9182,
                    "n_classes": 11,
                    "difficulty": "hard",
                },
                "n_final_features": 90,
            },
        ),
        "glioma_50_4class": DatasetSpec(
            dataset_id="glioma_50_4class",
            display_name="Glioma (50 x 4434, 4-class)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/GLIOMA.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 50,
                    "n_features": 4434,
                    "n_classes": 4,
                    "difficulty": "medium",
                },
                "n_final_features": 70,
            },
        ),
        # Nutt et al. 2003, Cancer Research 63(7):1602-1607.
        # 50 samples, 12625 genes (Affymetrix U95Av2), 4 classes: CG/CO/NG/NO.
        # Source: biolab.si (University of Ljubljana / Orange Data Mining).
        "brain_tumor_2_50_4class": DatasetSpec(
            dataset_id="brain_tumor_2_50_4class",
            display_name="Brain Tumor 2 — Nutt 2003 (50 x 12625, 4-class)",
            pipeline="fs",
            tier="medium",
            loader_kind="tab_url_or_synth",
            params={
                "tab_url_options": [
                    {
                        "url": "https://file.biolab.si/biolab/supp/bi-cancer/projections/_datasets/glioblastoma.tab",
                    },
                ],
                "openml_options": [
                    {"name": "Brain_Tumor2", "version": 1},
                    {"name": "Brain_Tumor_2", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 50,
                    "n_features": 12625,
                    "n_classes": 4,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
        ),
        # Armstrong et al. 2002, Nature Genetics 30(1):41-47 (MLL leukemia).
        # 72 samples, 12533 genes (Affymetrix U95Av2), 3 classes: ALL/AML/MLL.
        # Source: biolab.si (University of Ljubljana / Orange Data Mining).
        "leukemia_1_72_3class": DatasetSpec(
            dataset_id="leukemia_1_72_3class",
            display_name="MLL Leukemia — Armstrong 2002 (72 x 12533, 3-class)",
            pipeline="fs",
            tier="medium",
            loader_kind="tab_url_or_synth",
            params={
                "tab_url_options": [
                    {
                        "url": "https://file.biolab.si/biolab/supp/bi-cancer/projections/_datasets/MLL.tab",
                    },
                ],
                "openml_options": [
                    {"name": "Leukemia1", "version": 1},
                    {"name": "leukemia1", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 72,
                    "n_features": 12533,
                    "n_classes": 3,
                    "difficulty": "medium",
                },
                "n_final_features": 70,
            },
        ),
        # NOTE: A legacy duplicate leukemia variant was removed from the catalog.
        # (same Armstrong 2002 MLL data with a different feature-filtering threshold
        # from the GEMS benchmark, which is now dead: gems-system.org).
        "nci9_60_9class": DatasetSpec(
            dataset_id="nci9_60_9class",
            display_name="NCI9 (60 x 9712, 9-class)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "NCI9", "version": 1},
                    {"name": "9_Tumors", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 60,
                    "n_features": 9712,
                    "n_classes": 9,
                    "difficulty": "hard",
                },
                "n_final_features": 80,
            },
        ),
        "nci_61_8class": DatasetSpec(
            dataset_id="nci_61_8class",
            display_name="NCI (61 x 5244, 8-class proxy)",
            pipeline="fs",
            tier="hard",
            loader_kind="nci60_proxy_or_synth",
            params={
                # OpenML no longer exposes the legacy NCI-61 dataset. We build a
                # deterministic real-data proxy from ISLR NCI60 by:
                # - mapping K562* to LEUKEMIA and MCF7* to BREAST,
                # - dropping UNKNOWN and PROSTATE,
                # - retaining top-variance genes to 5,244 features.
                "proxy_target_features": 5244,
                "synthetic_profile": {
                    "n_samples": 61,
                    "n_features": 5244,
                    "n_classes": 8,
                    "difficulty": "hard",
                },
                "n_final_features": 80,
            },
        ),
    }


def breast_and_lymphoma() -> dict[str, DatasetSpec]:
    return {
        "hf_breast_ge_mubashir1837": DatasetSpec(
            dataset_id="hf_breast_ge_mubashir1837",
            display_name="Breast Cancer Gene Expression (HF: mubashir1837)",
            pipeline="fs",
            # Routed to hard: tiny-n (51) HDLSS RNA-seq benchmark with no protocol-stable
            # published SOTA under strict holdout (placeholder strict range ~0.50–0.70).
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "local_path_env": "HF_BREAST_GE_PATH",
                "default_local_path": "train_data/huggingface/mubashir1837_breast_cancer_ge/cleaned_expression.csv",
                "synthetic_profile": {
                    # HuggingFace dataset: 51 samples, ~28k genes, binary response label.
                    "n_samples": 51,
                    "n_features": 28278,
                    "n_classes": 2,
                    "weights": [26 / 51.0, 25 / 51.0],
                    "difficulty": "hard",
                },
                "n_final_features": 80,
                "source_policy": "real_only",
            },
        ),
        "lymphoma_3": DatasetSpec(
            dataset_id="lymphoma_3",
            display_name="Lymphoma-3 (OpenML)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "Lymphoma-3", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `Lymphoma-3` v1: (66, 4026), 3 classes.
                    "n_samples": 66,
                    "n_features": 4026,
                    "n_classes": 3,
                    # OpenML target split: 11 / 46 / 9.
                    "weights": [11 / 66.0, 46 / 66.0, 9 / 66.0],
                    "difficulty": "medium",
                },
                "n_final_features": 60,
            },
        ),
        "lymphoma_9": DatasetSpec(
            dataset_id="lymphoma_9",
            display_name="Lymphoma-9 (OpenML)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "Lymphoma-9", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `Lymphoma-9` v1: (96, 4026), 9 classes.
                    "n_samples": 96,
                    "n_features": 4026,
                    "n_classes": 9,
                    # OpenML target split: 10/11/46/9/2/2/6/4/6 (ABB/CLL/DLBCL/FL/GCB/NIL/RAT/RBB/TCL).
                    "weights": [
                        10 / 96.0,
                        11 / 96.0,
                        46 / 96.0,
                        9 / 96.0,
                        2 / 96.0,
                        2 / 96.0,
                        6 / 96.0,
                        4 / 96.0,
                        6 / 96.0,
                    ],
                    "difficulty": "hard",
                },
                "n_final_features": 70,
            },
        ),
        "lymphoma_11": DatasetSpec(
            dataset_id="lymphoma_11",
            display_name="Lymphoma-11 (OpenML)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "Lymphoma-11", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `Lymphoma-11` v1: (96, 4026), 11 classes.
                    "n_samples": 96,
                    "n_features": 4026,
                    "n_classes": 11,
                    # OpenML target split: 10/23/11/1/9/2/22/2/6/4/6
                    # (ABB/ACL/CLL/DLBCL/FL/GCB/GCL/NIL/RAT/RBB/TCL).
                    "weights": [
                        10 / 96.0,
                        23 / 96.0,
                        11 / 96.0,
                        1 / 96.0,
                        9 / 96.0,
                        2 / 96.0,
                        22 / 96.0,
                        2 / 96.0,
                        6 / 96.0,
                        4 / 96.0,
                        6 / 96.0,
                    ],
                    "difficulty": "hard",
                },
                "n_final_features": 70,
            },
        ),
        "tumor9_openml": DatasetSpec(
            dataset_id="tumor9_openml",
            display_name="9-Tumors (OpenML)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "9_Tumors", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `9_Tumors` v1: (60, 5726), 9 classes.
                    "n_samples": 60,
                    "n_features": 5726,
                    "n_classes": 9,
                    "difficulty": "hard",
                },
                "n_final_features": 60,
            },
        ),
    }


def classic_studies() -> dict[str, DatasetSpec]:
    return {
        "colon_alon": DatasetSpec(
            dataset_id="colon_alon",
            display_name="Colon Cancer (Alon)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "colon", "version": 1},
                    {"name": "Colon", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 62,
                    "n_features": 2000,
                    "n_classes": 2,
                    "weights": [40 / 62.0, 22 / 62.0],
                    "difficulty": "medium",
                },
                "n_final_features": 40,
            },
        ),
        "cns_pomeroy": DatasetSpec(
            dataset_id="cns_pomeroy",
            display_name="CNS / Brain Tumors (Pomeroy)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "CNS", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 60,
                    "n_features": 7129,
                    "n_classes": 2,
                    # OpenML `CNS` v1: 39/21 class split.
                    "weights": [39 / 60.0, 21 / 60.0],
                    "difficulty": "medium",
                },
                "n_final_features": 45,
            },
        ),
        "lung_gordon": DatasetSpec(
            dataset_id="lung_gordon",
            # NOTE: `lung_gordon` is a legacy id retained for compatibility.
            # The automatically-loadable OpenML dataset is a 5-class lung benchmark.
            display_name="Lung Cancer (OpenML Lung, 5-class)",
            pipeline="fs",
            # Routed to hard: 5-class with a 6-sample minority class makes strict 80/20
            # holdout gate-unreliable (single-error ΔBA ≈ 0.20 when n_test(min)=1).
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "lung", "version": 1},
                ],
                "synthetic_profile": {
                    # OpenML `Lung` v1: (203, 12600), 5 classes with heavy imbalance.
                    "n_samples": 203,
                    "n_features": 12600,
                    "n_classes": 5,
                    "weights": [139 / 203.0, 17 / 203.0, 6 / 203.0, 21 / 203.0, 20 / 203.0],
                    "difficulty": "hard",
                },
                "n_final_features": 60,
            },
        ),
        "breast_vantveer": DatasetSpec(
            dataset_id="breast_vantveer",
            display_name="Breast Cancer Prognosis (van 't Veer)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    # Microarray-tagged OpenML dataset; matches (97, 24481) profile.
                    {"name": "Breast", "version": 3},
                ],
                "synthetic_profile": {
                    "n_samples": 97,
                    "n_features": 24481,
                    "n_classes": 2,
                    "weights": [46 / 97.0, 51 / 97.0],
                    "difficulty": "medium",
                },
                "n_final_features": 60,
            },
        ),
        "nci60_ross": DatasetSpec(
            dataset_id="nci60_ross",
            display_name="NCI60 (Ross)",
            pipeline="fs",
            tier="hard",
            loader_kind="nci60_url_or_synth",
            params={
                "synthetic_profile": {
                    "n_samples": 60,
                    "n_features": 6830,
                    "n_classes": 9,
                    "weights": [0.18, 0.15, 0.12, 0.12, 0.11, 0.1, 0.09, 0.08, 0.05],
                    "difficulty": "hard",
                },
                "n_final_features": 50,
            },
        ),
        "gcm_ramaswamy": DatasetSpec(
            dataset_id="gcm_ramaswamy",
            display_name="GCM (Ramaswamy)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "GCM", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 198,
                    "n_features": 16063,
                    "n_classes": 14,
                    "weights": [
                        0.11,
                        0.1,
                        0.09,
                        0.08,
                        0.08,
                        0.07,
                        0.07,
                        0.07,
                        0.06,
                        0.06,
                        0.06,
                        0.05,
                        0.05,
                        0.05,
                    ],
                    "difficulty": "hard",
                },
                "n_final_features": 70,
            },
        ),
        "tumor11_su": DatasetSpec(
            dataset_id="tumor11_su",
            display_name="11-Tumor (Su)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "11_Tumors", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 174,
                    "n_features": 12533,
                    "n_classes": 11,
                    "weights": [
                        0.13,
                        0.12,
                        0.1,
                        0.1,
                        0.09,
                        0.09,
                        0.08,
                        0.08,
                        0.07,
                        0.07,
                        0.07,
                    ],
                    "difficulty": "hard",
                },
                "n_final_features": 65,
            },
        ),
        "nci60_strict_holdout": DatasetSpec(
            dataset_id="nci60_strict_holdout",
            display_name="NCI60 Strict Holdout",
            pipeline="fs",
            tier="very_hard",
            loader_kind="nci60_url_or_synth",
            params={
                "synthetic_profile": {
                    "n_samples": 60,
                    "n_features": 6830,
                    "n_classes": 9,
                    "weights": [0.2, 0.15, 0.13, 0.12, 0.1, 0.09, 0.08, 0.07, 0.06],
                    "difficulty": "very_hard",
                },
                "fs_fraction": 0.4,
                "n_final_features": 24,
            },
        ),
    }
