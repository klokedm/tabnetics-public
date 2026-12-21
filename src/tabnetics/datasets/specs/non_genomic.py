"""Image proxies and NIPS 2003 feature-selection datasets."""

from __future__ import annotations

from . import DatasetSpec


def faces() -> dict[str, DatasetSpec]:
    return {
        # --- Non-genomics HDLSS additions used in recent FS papers ---
        "orlraws10p": DatasetSpec(
            dataset_id="orlraws10p",
            display_name="ORLraws10P (Face)",
            pipeline="fs",
            tier="easy",
            loader_kind="face_proxy_or_synth",
            params={
                "domain": "face",
                "face_resize_shape": (112, 92),
                "synthetic_profile": {
                    "n_samples": 100,
                    "n_features": 10304,
                    "n_classes": 10,
                    "difficulty": "easy",
                },
                "n_final_features": 90,
            },
        ),
        "warp_pie10p": DatasetSpec(
            dataset_id="warp_pie10p",
            display_name="warpPIE10P (Face)",
            pipeline="fs",
            tier="easy",
            loader_kind="face_proxy_or_synth",
            params={
                "domain": "face",
                "face_resize_shape": (55, 44),
                "synthetic_profile": {
                    "n_samples": 210,
                    "n_features": 2420,
                    "n_classes": 10,
                    "difficulty": "easy",
                },
                "n_final_features": 80,
            },
        ),
        "pixraw10p": DatasetSpec(
            dataset_id="pixraw10p",
            display_name="pixraw10P (Face)",
            pipeline="fs",
            tier="easy",
            loader_kind="face_proxy_or_synth",
            params={
                "domain": "face",
                "face_resize_shape": (100, 100),
                "synthetic_profile": {
                    "n_samples": 100,
                    "n_features": 10000,
                    "n_classes": 10,
                    "difficulty": "easy",
                },
                "n_final_features": 90,
            },
        ),
    }


def nips03() -> dict[str, DatasetSpec]:
    return {
        "arcene_nips03": DatasetSpec(
            dataset_id="arcene_nips03",
            display_name="ARCENE (NIPS 2003 FS Challenge)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "arcene", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 200,
                    "n_features": 10000,
                    "n_classes": 2,
                    "weights": [0.5, 0.5],
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
        ),
        "madelon_nips03": DatasetSpec(
            dataset_id="madelon_nips03",
            display_name="MADELON (NIPS 2003 FS Challenge)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "madelon", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 2600,
                    "n_features": 500,
                    "n_classes": 2,
                    "weights": [0.5, 0.5],
                    "difficulty": "medium",
                },
                "n_final_features": 50,
            },
        ),
        "gisette_nips03": DatasetSpec(
            dataset_id="gisette_nips03",
            display_name="GISETTE (NIPS 2003 FS Challenge)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    # OpenML `gisette` v1 is inactive/retired; prefer active v2 mirror.
                    {"name": "gisette", "version": 2},
                    {"data_id": 41026},
                ],
                "synthetic_profile": {
                    "n_samples": 7000,
                    "n_features": 5001,
                    "n_classes": 2,
                    "weights": [0.5, 0.5],
                    "difficulty": "medium",
                },
                "n_final_features": 80,
            },
        ),
        "dexter_nips03": DatasetSpec(
            dataset_id="dexter_nips03",
            display_name="DEXTER (NIPS 2003 FS Challenge)",
            pipeline="fs",
            tier="medium",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"name": "dexter", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 600,
                    "n_features": 20001,
                    "n_classes": 2,
                    "weights": [0.5, 0.5],
                    "difficulty": "medium",
                },
                "openml_feature_cap": 20001,
                "n_final_features": 120,
                "source_policy": "real_only",
            },
        ),
        "dorothea_nips03": DatasetSpec(
            dataset_id="dorothea_nips03",
            display_name="DOROTHEA (NIPS 2003 FS Challenge)",
            pipeline="fs",
            tier="hard",
            loader_kind="openml_or_synth",
            params={
                "openml_options": [
                    {"data_id": 4137},
                    {"name": "dorothea", "version": 1},
                ],
                "synthetic_profile": {
                    "n_samples": 1150,
                    "n_features": 100001,
                    "n_classes": 2,
                    # OpenML `Dorothea` v1: 1038/112 class split.
                    "weights": [1038 / 1150.0, 112 / 1150.0],
                    "difficulty": "hard",
                },
                # Dorothea is extremely sparse and very wide; cap features before densifying.
                "openml_feature_cap": 25000,
                "n_final_features": 200,
            },
        ),
    }
