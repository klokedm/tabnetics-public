"""UCSC Xena gene-expression datasets in the extended catalog."""

from __future__ import annotations

from . import DatasetSpec


def datasets() -> dict[str, DatasetSpec]:
    return {
        # ---------------------------------------------------------------
        # Extended-only UCSC Xena / TCGA datasets (gene expression, tabular)
        # Pre-compiled NPZ files in train_data/extended/ from UCSC Xena TCGA hub
        # ---------------------------------------------------------------
        "xena_tcga_brca": DatasetSpec(
            dataset_id="xena_tcga_brca",
            display_name="TCGA-BRCA Breast Cancer (Xena, PAM50 5-subtype)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_brca.npz",
                "synthetic_profile": {
                    "n_samples": 956,
                    "n_features": 20530,
                    "n_classes": 5,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_luad": DatasetSpec(
            dataset_id="xena_tcga_luad",
            display_name="TCGA-LUAD Lung Adenocarcinoma (Xena, 3-subtype)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_luad.npz",
                "synthetic_profile": {
                    "n_samples": 275,
                    "n_features": 20530,
                    "n_classes": 3,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_ucec": DatasetSpec(
            dataset_id="xena_tcga_ucec",
            display_name="TCGA-UCEC Uterine (Xena, histological 3-type)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_ucec.npz",
                "synthetic_profile": {
                    "n_samples": 190,
                    "n_features": 20530,
                    "n_classes": 3,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_lgg": DatasetSpec(
            dataset_id="xena_tcga_lgg",
            display_name="TCGA-LGG Lower Grade Glioma (Xena, 3-subtype)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_lgg.npz",
                "synthetic_profile": {
                    "n_samples": 529,
                    "n_features": 20530,
                    "n_classes": 3,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_kirc": DatasetSpec(
            dataset_id="xena_tcga_kirc",
            display_name="TCGA-KIRC Kidney Clear Cell (Xena, stage-based)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_kirc.npz",
                "synthetic_profile": {
                    "n_samples": 606,
                    "n_features": 20530,
                    "n_classes": 4,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        # ---------------------------------------------------------------
        # Extended-only UCSC Xena / TCGA expansion (Phase 2)
        # ---------------------------------------------------------------
        "xena_tcga_hnsc_hpv": DatasetSpec(
            dataset_id="xena_tcga_hnsc_hpv",
            display_name="TCGA-HNSC Head & Neck (Xena, HPV binary)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_hnsc_hpv.npz",
                "synthetic_profile": {
                    "n_samples": 114,
                    "n_features": 20530,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_skcm": DatasetSpec(
            dataset_id="xena_tcga_skcm",
            display_name="TCGA-SKCM Melanoma (Xena, primary vs metastatic)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_skcm.npz",
                "synthetic_profile": {
                    "n_samples": 472,
                    "n_features": 20530,
                    "n_classes": 2,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_gbm": DatasetSpec(
            dataset_id="xena_tcga_gbm",
            display_name="TCGA-GBM Glioblastoma (Xena, 4-subtype)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_gbm.npz",
                "synthetic_profile": {
                    "n_samples": 164,
                    "n_features": 20530,
                    "n_classes": 4,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_stad": DatasetSpec(
            dataset_id="xena_tcga_stad",
            display_name="TCGA-STAD Stomach (Xena, histological 3-group)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_stad.npz",
                "synthetic_profile": {
                    "n_samples": 448,
                    "n_features": 20530,
                    "n_classes": 3,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_lihc": DatasetSpec(
            dataset_id="xena_tcga_lihc",
            display_name="TCGA-LIHC Liver (Xena, histologic grade 3-class)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_lihc.npz",
                "synthetic_profile": {
                    "n_samples": 415,
                    "n_features": 20530,
                    "n_classes": 3,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_ov": DatasetSpec(
            dataset_id="xena_tcga_ov",
            display_name="TCGA-OV Ovarian (Xena, histologic grade G2 vs G3)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_ov.npz",
                "synthetic_profile": {
                    "n_samples": 299,
                    "n_features": 20530,
                    "n_classes": 2,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_prad": DatasetSpec(
            dataset_id="xena_tcga_prad",
            display_name="TCGA-PRAD Prostate (Xena, Gleason score)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_prad.npz",
                "synthetic_profile": {
                    "n_samples": 550,
                    "n_features": 20530,
                    "n_classes": 5,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "xena_tcga_coad_cms": DatasetSpec(
            dataset_id="xena_tcga_coad_cms",
            display_name="TCGA-COAD Colorectal (Xena, histological 2-class)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/xena_tcga_coad_cms.npz",
                "synthetic_profile": {
                    "n_samples": 323,
                    "n_features": 20530,
                    "n_classes": 2,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
    }
