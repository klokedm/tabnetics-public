"""Independent results-validation datasets from scikit-feature and Xena."""

from __future__ import annotations

from . import DatasetSpec


def datasets() -> dict[str, DatasetSpec]:
    return {
        # ── Results-validation datasets (rv_ prefix) ────────────────────────
        # Independent hold-out catalog for final results validation.
        # Not used in development tuning; see VALIDATION_RESULTS.md.

        # Group A: HDLSS small-n (scikit-feature)
        "rv_warpar10p": DatasetSpec(
            dataset_id="rv_warpar10p",
            display_name="warpAR10P (Scikit-feature, Face)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/warpAR10P.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/warpAR10P.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 130,
                    "n_features": 2400,
                    "n_classes": 10,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "rv_yale": DatasetSpec(
            dataset_id="rv_yale",
            display_name="Yale Faces (Scikit-feature)",
            pipeline="fs",
            tier="hard",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/Yale.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/Yale.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 165,
                    "n_features": 1024,
                    "n_classes": 15,
                    "difficulty": "hard",
                },
                "n_final_features": 60,
            },
            extended_only=True,
        ),
        "rv_lung_discrete": DatasetSpec(
            dataset_id="rv_lung_discrete",
            display_name="Lung Discrete (Scikit-feature)",
            pipeline="fs",
            tier="hard",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/lung_discrete.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/lung_discrete.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 73,
                    "n_features": 325,
                    "n_classes": 7,
                    "difficulty": "hard",
                },
                "n_final_features": 50,
            },
            extended_only=True,
        ),

        # Group B: Moderate-scale datasets (scikit-feature)
        "rv_coil20": DatasetSpec(
            dataset_id="rv_coil20",
            display_name="COIL20 Objects (Scikit-feature)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/COIL20.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/COIL20.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 1440,
                    "n_features": 1024,
                    "n_classes": 20,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "rv_relathe": DatasetSpec(
            dataset_id="rv_relathe",
            display_name="RELATHE Text (Scikit-feature)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/RELATHE.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/RELATHE.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 1427,
                    "n_features": 4322,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "rv_pcmac": DatasetSpec(
            dataset_id="rv_pcmac",
            display_name="PCMAC Text (Scikit-feature)",
            pipeline="fs",
            tier="medium",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/PCMAC.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/PCMAC.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 1943,
                    "n_features": 3289,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "rv_isolet": DatasetSpec(
            dataset_id="rv_isolet",
            display_name="ISOLET Audio (Scikit-feature)",
            pipeline="fs",
            tier="hard",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/Isolet.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/Isolet.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 1560,
                    "n_features": 617,
                    "n_classes": 26,
                    "difficulty": "hard",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),
        "rv_basehock": DatasetSpec(
            dataset_id="rv_basehock",
            display_name="BASEHOCK Text (Scikit-feature)",
            pipeline="fs",
            tier="easy",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/BASEHOCK.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/BASEHOCK.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 1993,
                    "n_features": 4862,
                    "n_classes": 2,
                    "difficulty": "easy",
                },
                "n_final_features": 80,
            },
            extended_only=True,
        ),

        # Group C: Large-scale dataset (scikit-feature)
        "rv_usps": DatasetSpec(
            dataset_id="rv_usps",
            display_name="USPS Handwritten Digits (Scikit-feature)",
            pipeline="fs",
            tier="easy",
            loader_kind="mat_url_or_synth",
            params={
                "mat_url_options": [
                    {
                        "url": "https://jundongl.github.io/scikit-feature/OLD/datasets/USPS.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                    {
                        "url": "https://raw.githubusercontent.com/jundongl/scikit-feature/master/skfeature/data/USPS.mat",
                        "x_key": "X",
                        "y_key": "Y",
                    },
                ],
                "synthetic_profile": {
                    "n_samples": 9298,
                    "n_features": 256,
                    "n_classes": 10,
                    "difficulty": "easy",
                },
                "n_final_features": 60,
            },
            extended_only=True,
        ),

        # Group D: UCSC Xena / TCGA RNA-seq (manual NPZ)
        "rv_xena_tcga_thca": DatasetSpec(
            dataset_id="rv_xena_tcga_thca",
            display_name="TCGA-THCA Thyroid Cancer (Xena, 3-subtype)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/results_validation/xena_tcga_thca.npz",
                "synthetic_profile": {
                    "n_samples": 500,
                    "n_features": 20530,
                    "n_classes": 3,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "rv_xena_tcga_blca": DatasetSpec(
            dataset_id="rv_xena_tcga_blca",
            display_name="TCGA-BLCA Bladder Cancer (Xena, 5-subtype)",
            pipeline="fs",
            tier="hard",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/results_validation/xena_tcga_blca.npz",
                "synthetic_profile": {
                    "n_samples": 400,
                    "n_features": 20530,
                    "n_classes": 5,
                    "difficulty": "hard",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
        "rv_xena_tcga_cesc": DatasetSpec(
            dataset_id="rv_xena_tcga_cesc",
            display_name="TCGA-CESC Cervical Cancer (Xena, 2-class)",
            pipeline="fs",
            tier="medium",
            loader_kind="manual_or_synth",
            params={
                "default_local_path": "train_data/results_validation/xena_tcga_cesc.npz",
                "synthetic_profile": {
                    "n_samples": 300,
                    "n_features": 20530,
                    "n_classes": 2,
                    "difficulty": "medium",
                },
                "n_final_features": 100,
            },
            extended_only=True,
        ),
    }
