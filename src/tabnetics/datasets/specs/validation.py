"""Distribution-fitting and integrated validation scenarios."""

from __future__ import annotations

from . import DatasetSpec


def distribution_cases() -> dict[str, DatasetSpec]:
    return {
        "df_synthetic_parametric": DatasetSpec(
            dataset_id="df_synthetic_parametric",
            display_name="Synthetic Controlled Parametric",
            pipeline="df",
            tier="easy",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "synthetic_parametric"},
        ),
        "df_actuarial_losses": DatasetSpec(
            dataset_id="df_actuarial_losses",
            display_name="Actuarial Loss Distributions",
            pipeline="df",
            tier="easy",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "actuarial"},
        ),
        "df_reliability_survival": DatasetSpec(
            dataset_id="df_reliability_survival",
            display_name="Reliability / Survival",
            pipeline="df",
            tier="easy",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "reliability"},
        ),
        "df_financial_returns": DatasetSpec(
            dataset_id="df_financial_returns",
            display_name="Financial Returns",
            pipeline="df",
            tier="medium",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "financial"},
        ),
        "df_hydrology_rainfall": DatasetSpec(
            dataset_id="df_hydrology_rainfall",
            display_name="Hydrology / Rainfall",
            pipeline="df",
            tier="medium",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "hydrology"},
        ),
        "df_internet_traffic": DatasetSpec(
            dataset_id="df_internet_traffic",
            display_name="Internet Traffic / File Sizes",
            pipeline="df",
            tier="medium",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "internet"},
        ),
        "df_contaminated_samples": DatasetSpec(
            dataset_id="df_contaminated_samples",
            display_name="Contaminated / Outlier-Heavy Samples",
            pipeline="df",
            tier="hard",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "contaminated"},
        ),
        "df_heaped_data": DatasetSpec(
            dataset_id="df_heaped_data",
            display_name="Heaped / Rounded Data",
            pipeline="df",
            tier="hard",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "heaped"},
        ),
        "df_tail_discrimination": DatasetSpec(
            dataset_id="df_tail_discrimination",
            display_name="Short vs Long Tail Discrimination",
            pipeline="df",
            tier="hard",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "tail_discrimination"},
        ),
        "df_near_symmetric_small_n": DatasetSpec(
            dataset_id="df_near_symmetric_small_n",
            display_name="Near-Symmetric Heavy-Tailed (Small n)",
            pipeline="df",
            tier="very_hard",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "near_symmetric"},
        ),
        "df_out_of_library": DatasetSpec(
            dataset_id="df_out_of_library",
            display_name="Misspecified / Out-of-Library",
            pipeline="df",
            tier="very_hard",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "out_of_library"},
        ),
        "df_multimodal_mixtures": DatasetSpec(
            dataset_id="df_multimodal_mixtures",
            display_name="Multi-Modal / Mixtures",
            pipeline="df",
            tier="very_hard",
            loader_kind="dist_benchmark",
            source_kind="dist_benchmark",
            params={"profile": "mixtures"},
        ),
    }


def integrated() -> dict[str, DatasetSpec]:
    return {
        "int_cdf_leukemia": DatasetSpec(
            dataset_id="int_cdf_leukemia",
            display_name="Integrated: Leukemia with CDF Transform",
            pipeline="integrated",
            tier="easy",
            loader_kind="integrated",
            params={"base_dataset": "leukemia_golub", "scenario": "cdf_transform"},
        ),
        "int_cdf_colon": DatasetSpec(
            dataset_id="int_cdf_colon",
            display_name="Integrated: Colon with CDF Transform",
            pipeline="integrated",
            tier="medium",
            loader_kind="integrated",
            params={"base_dataset": "colon_alon", "scenario": "cdf_transform"},
        ),
        "int_cdf_nci60": DatasetSpec(
            dataset_id="int_cdf_nci60",
            display_name="Integrated: NCI60 with CDF Transform",
            pipeline="integrated",
            tier="hard",
            loader_kind="integrated",
            params={"base_dataset": "nci60_ross", "scenario": "cdf_transform"},
        ),
        "int_low_gof_downweighting": DatasetSpec(
            dataset_id="int_low_gof_downweighting",
            display_name="Integrated: Low-GOF Downweighting",
            pipeline="integrated",
            tier="hard",
            loader_kind="integrated",
            params={"base_dataset": "colon_alon", "scenario": "low_gof_downweighting"},
        ),
        "int_distribution_stability_confidence": DatasetSpec(
            dataset_id="int_distribution_stability_confidence",
            display_name="Integrated: Distribution Stability Confidence",
            pipeline="integrated",
            tier="very_hard",
            loader_kind="integrated",
            params={"base_dataset": "nci60_ross", "scenario": "stability_signal"},
        ),
    }
