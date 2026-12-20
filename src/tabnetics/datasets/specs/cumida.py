"""CuMiDa microarray datasets, including the extended local files."""

from __future__ import annotations

from . import DatasetSpec


def datasets() -> dict[str, DatasetSpec]:
    return {
        "cumida_leukemia_subtypes": DatasetSpec(
            dataset_id="cumida_leukemia_subtypes",
            display_name="CuMiDa Leukemia Subtypes",
            pipeline="fs",
            tier="very_hard",
            loader_kind="manual_or_synth",
            params={
                "local_path_env": "CUMIDA_LEUKEMIA_PATH",
                "default_local_path": "train_data/cumida/Leukemia_GSE28497.arff",
                "synthetic_profile": {
                    # CuMiDa Leukemia GSE28497 export shipped in-repo.
                    "n_samples": 281,
                    "n_features": 22283,
                    "n_classes": 7,
                    "weights": [0.24, 0.2, 0.16, 0.14, 0.1, 0.09, 0.07],
                    "difficulty": "very_hard",
                },
                "n_final_features": 70,
            },
        ),
        "cumida_brain_gse50161": DatasetSpec(
            dataset_id="cumida_brain_gse50161",
            display_name="CuMiDa Brain Subtypes (GSE50161)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "local_path_env": "CUMIDA_BRAIN_PATH",
                "default_local_path": "train_data/cumida/Brain_GSE50161.arff",
                # Real-data profile reference:
                # 108 valid samples, 4 classes (ependymoma=46, glioblastoma=34,
                # medulloblastoma=22, normal=6).
                "synthetic_profile": {
                    "n_samples": 108,
                    "n_features": 54675,
                    "n_classes": 4,
                    "weights": [46 / 108.0, 34 / 108.0, 22 / 108.0, 6 / 108.0],
                    "difficulty": "hard",
                },
                "n_final_features": 120,
            },
        ),
        "cumida_breast_gse45827": DatasetSpec(
            dataset_id="cumida_breast_gse45827",
            display_name="CuMiDa Breast Subtypes (GSE45827)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "local_path_env": "CUMIDA_BREAST_PATH",
                "default_local_path": "train_data/cumida/Breast_GSE45827.arff",
                "synthetic_profile": {
                    # CuMiDa Breast GSE45827: 151 samples, 54,675 probes, 6 classes
                    # (basal, HER, cell_line, normal, luminal_A, luminal_B).
                    "n_samples": 151,
                    "n_features": 54675,
                    "n_classes": 6,
                    # Class counts from CuMiDa `Breast_GSE45827_classes.txt`:
                    # basal=41, HER=30, cell_line=14, normal=7, luminal_A=29, luminal_B=30.
                    "weights": [
                        41 / 151.0,
                        30 / 151.0,
                        14 / 151.0,
                        7 / 151.0,
                        29 / 151.0,
                        30 / 151.0,
                    ],
                    "difficulty": "hard",
                },
                "n_final_features": 140,
            },
        ),
        # ---------------------------------------------------------------
        # Extended-only CuMiDa datasets (not in original validation bundle)
        # Each uses a pre-compiled NPZ file in train_data/extended/
        # ---------------------------------------------------------------
        "cumida_prostate_gse6919": DatasetSpec(
            dataset_id="cumida_prostate_gse6919",
            display_name="CuMiDa Prostate (GSE6919)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_prostate_gse6919.npz",
                "synthetic_profile": {
                    "n_samples": 171,
                    "n_features": 12625,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "cumida_ovarian_gse26712": DatasetSpec(
            dataset_id="cumida_ovarian_gse26712",
            display_name="CuMiDa Ovarian (GSE26712)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_ovarian_gse26712.npz",
                "synthetic_profile": {
                    "n_samples": 195,
                    "n_features": 22283,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "cumida_lung_gse19804": DatasetSpec(
            dataset_id="cumida_lung_gse19804",
            display_name="CuMiDa Lung (GSE19804)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_lung_gse19804.npz",
                "synthetic_profile": {
                    "n_samples": 120,
                    "n_features": 54675,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "cumida_colorectal_gse44861": DatasetSpec(
            dataset_id="cumida_colorectal_gse44861",
            display_name="CuMiDa Colorectal (GSE44861)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_colorectal_gse44861.npz",
                "synthetic_profile": {
                    "n_samples": 111,
                    "n_features": 22277,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "cumida_gastric_gse54129": DatasetSpec(
            dataset_id="cumida_gastric_gse54129",
            display_name="CuMiDa Gastric (GSE54129)",
            pipeline="fs",
            tier="easy",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_gastric_gse54129.npz",
                "synthetic_profile": {
                    "n_samples": 132,
                    "n_features": 54675,
                    "n_classes": 2,
                    "difficulty": "easy",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "cumida_pancreatic_gse16515": DatasetSpec(
            dataset_id="cumida_pancreatic_gse16515",
            display_name="CuMiDa Pancreatic (GSE16515)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_pancreatic_gse16515.npz",
                "synthetic_profile": {
                    "n_samples": 52,
                    "n_features": 54613,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "cumida_renal_gse53757": DatasetSpec(
            dataset_id="cumida_renal_gse53757",
            display_name="CuMiDa Renal (GSE53757)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_renal_gse53757.npz",
                "synthetic_profile": {
                    "n_samples": 144,
                    "n_features": 54675,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "cumida_headneck_gse12452": DatasetSpec(
            dataset_id="cumida_headneck_gse12452",
            display_name="CuMiDa Head/Neck (GSE12452)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/extended/cumida_headneck_gse12452.npz",
                "synthetic_profile": {
                    "n_samples": 41,
                    "n_features": 54675,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
    }
