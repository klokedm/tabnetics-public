"""T-DIAKRINO-IMP-01: MNPO DIAKRINO pick-frequency logging in the NN validation harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

nnfs = pytest.importorskip("run_nn_fs_tabnetics_validation")


def _entry() -> nnfs.PlanEntry:
    return nnfs.PlanEntry(
        dataset_id="ds",
        seed=11,
        role_id="probe",
        profile_id="mnpo_diakrino_probe",
        nn_mode="none",
        planned_action="run",
    )


def _pipeline_result() -> SimpleNamespace:
    return SimpleNamespace(
        balanced_accuracy=0.75,
        macro_f1=0.72,
        hybrid_score=0.73,
        accuracy=0.76,
        model_name="svm_linear",
        selected_features_count=8,
        n_features_total=100,
        n_samples_total=40,
        selected_feature_indices_original=(1, 3, 5),
        run_diagnostics={
            "pipeline_stages": {
                "feature_selection": {
                    "detailed": {
                        "mnpo_diagnostics": {
                            "candidate_names": (
                                "gradient_boosting",
                                "diakrino_prior",
                                "diakrino_screening_prior",
                            ),
                            "candidate_weights": {
                                "gradient_boosting": 0.625,
                                "diakrino_prior": 0.25,
                                "diakrino_screening_prior": 0.125,
                            },
                            "portfolio_candidates": ("diakrino_prior", "linear_svm"),
                            "portfolio_weights": {"diakrino_prior": 0.8, "linear_svm": 0.2},
                            "oracle_weights": {"diakrino_relevance": 0.4, "performance": 0.6},
                        }
                    }
                }
            }
        },
    )


def test_pipeline_result_row_logs_diakrino_mnpo_diagnostics():
    row = nnfs._result_row_from_pipeline(_entry(), _pipeline_result(), status="ran")

    assert row["diakrino_prior_weight"] == pytest.approx(0.25)
    assert row["diakrino_screening_weight"] == pytest.approx(0.125)
    assert row["diakrino_prior_in_portfolio"] is True
    assert row["diakrino_screening_prior_in_portfolio"] is False
    assert row["diakrino_prior_portfolio_weight"] == pytest.approx(0.8)
    assert row["diakrino_screening_prior_portfolio_weight"] == pytest.approx(0.0)
    assert row["diakrino_relevance_oracle_weight"] == pytest.approx(0.4)
    assert json.loads(row["mnpo_candidate_names"]) == [
        "gradient_boosting",
        "diakrino_prior",
        "diakrino_screening_prior",
    ]
    assert json.loads(row["mnpo_diagnostics"])["candidate_weights"]["diakrino_prior"] == pytest.approx(0.25)


def test_history_result_row_defaults_diakrino_mnpo_diagnostics():
    hist = nnfs.HistoryRow(
        dataset_id="ds",
        seed=11,
        profile_id="strict_plus_mrmr",
        csv_path="history.csv",
        balanced_accuracy=0.5,
        macro_f1=0.4,
        hybrid_score=0.45,
        row={
            "accuracy": 0.55,
            "model": "lr",
            "selected_features": 5,
            "n_features_total": 20,
            "n_samples_total": 30,
        },
    )
    row = nnfs._result_row_from_history(_entry(), hist)

    assert row["diakrino_prior_weight"] == 0.0
    assert row["diakrino_screening_weight"] == 0.0
    assert row["diakrino_prior_in_portfolio"] is False
    assert row["diakrino_screening_prior_in_portfolio"] is False
    assert row["diakrino_prior_portfolio_weight"] == 0.0
    assert row["diakrino_screening_prior_portfolio_weight"] == 0.0
    assert row["diakrino_relevance_oracle_weight"] == 0.0
    assert row["mnpo_candidate_names"] == ""
    assert row["mnpo_diagnostics"] == ""
