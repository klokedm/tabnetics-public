"""Dataset, configuration and domain aggregates for validation-suite rows."""

from __future__ import annotations

from typing import Tuple

import pandas as pd


def _summarize_runs(runs_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    group_cols = ["pipeline", "dataset_id", "config_name"]
    if "domain" in runs_df.columns:
        group_cols.append("domain")
    if "platform" in runs_df.columns:
        group_cols.append("platform")
    metric_cols = [
        c
        for c in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "hybrid_score",
            "selected_features",
            "family_correct",
            "parameter_rel_error",
            "rejected",
            "best_cvm_p",
            "best_ks_p",
            "simple_score",
            "fit_time_sec",
            "fs_time_sec",
            "transform_time_sec",
            "n_transformed_features",
            "n_downweighted_low_gof",
            "mean_stability_weight",
        ]
        if c in runs_df.columns
    ]

    if not metric_cols:
        return pd.DataFrame(), pd.DataFrame()

    summary = runs_df.groupby(group_cols, dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col)
        for col in summary.columns
    ]

    by_config = runs_df.groupby(["pipeline", "config_name"], dropna=False)[metric_cols].agg(["mean", "std"]).reset_index()
    by_config.columns = [
        "_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col)
        for col in by_config.columns
    ]

    return summary, by_config


def summarize_domains(runs_df: pd.DataFrame) -> pd.DataFrame:
    """An empty frame indicates no domain report should be written."""
    domain_summary_df = pd.DataFrame()
    if "domain" in runs_df.columns:
        metric_cols = [
            c for c in ("accuracy", "balanced_accuracy", "macro_f1", "hybrid_score")
            if c in runs_df.columns
        ]
        if metric_cols:
            domain_summary_df = (
                runs_df.groupby(["pipeline", "domain", "config_name"], dropna=False)[metric_cols]
                .agg(["mean", "std"])
                .reset_index()
            )
            domain_summary_df.columns = [
                "_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col)
                for col in domain_summary_df.columns
            ]
    return domain_summary_df
