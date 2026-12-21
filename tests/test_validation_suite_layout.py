"""Contracts between dataset readers, validation orchestration and suite reports."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tabnetics.datasets import loaders
from tabnetics.validation import suite


def test_suite_and_direct_loaders_share_the_same_seeded_fallback():
    spec = suite.ValidationDatasetSpec(
        "fixture", "Fixture", "fs", "easy", "synthetic_only",
        params={"synthetic_profile": {"n_samples": 40, "n_features": 50}},
    )
    kwargs = dict(seed=11, sample_cap=40, feature_cap=50, allow_synthetic_fallback=True)
    direct = loaders.load_feature_selection_dataset(spec, **kwargs)
    via_suite = suite.load_feature_selection_dataset(spec, **kwargs)
    assert type(direct) is type(via_suite) is suite.LoadedTabularDataset
    np.testing.assert_array_equal(direct.X, via_suite.X)
    np.testing.assert_array_equal(direct.y, via_suite.y)
    assert direct.data_source == via_suite.data_source == "synthetic_fallback"
    assert direct.notes == via_suite.notes


def test_suite_writes_distribution_reports_without_domain_metrics(monkeypatch, tmp_path):
    dataset = "df_synthetic_parametric"
    args = suite.build_arg_parser().parse_args([
        "--output-dir", str(tmp_path), "--pipelines", "df", "--datasets", dataset,
        "--seeds", "11", "--ablation-profile", "none",
    ])
    monkeypatch.setattr(
        suite, "_fit_single_distribution_case",
        lambda case, **kwargs: {"case_id": case.case_id, "family_correct": 1.0},
    )
    monkeypatch.setattr(suite, "build_code_provenance", lambda **kwargs: {"fixture": True})
    directory = suite.run_validation_suite(args)
    metadata = json.loads((directory / "validation_metadata.json").read_text())
    assert metadata["selected_datasets"] == [dataset]
    assert metadata["code_provenance"] == {"fixture": True}
    assert metadata["output_files"]["summary_by_domain"] == ""
    assert not (directory / "validation_summary_by_domain.csv").exists()
    assert json.loads((directory / "validation_failures.json").read_text()) == []
    manifest = json.loads((directory / "validation_dataset_manifest.json").read_text())
    assert manifest[dataset]["loader_kind"] == "dist_benchmark"
    rows = pd.read_csv(directory / "validation_runs.csv")
    assert len(rows) == len(suite._generate_distribution_cases(suite.CATALOG[dataset], seed=11))
    summary = pd.read_csv(directory / "validation_summary_by_dataset.csv")
    assert summary["family_correct_mean"].tolist() == [1.0]
