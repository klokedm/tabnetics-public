"""The scoring contract runs in the separately installed, pinned TabBench-Bio environment."""

import json
from pathlib import Path

import pandas as pd
import pytest


def test_official_probability_metrics_preserve_class_order_and_reject_wrong_patients(tmp_path, monkeypatch):
    pytest.importorskip("tabbench_bio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/validation"))
    from score_tabbench_bio import score_predictions

    pred = pd.DataFrame({"prediction": ["b", "a"], "p0": [0.02, 0.96], "p1": [0.98, 0.04]},
                        index=[9, 5])
    truth = pd.DataFrame({"target": ["a", "b"]}, index=[5, 9])
    path = tmp_path / "p.parquet"
    pred.to_parquet(path)
    scores = score_predictions(path, ["a", "b"], truth)
    assert scores["f1_macro"] == 1 and scores["log_loss"] < 0.04
    unseen = truth.replace({"b": "unseen"})
    scores = score_predictions(path, ["a", "b"], unseen)
    assert "f1_macro" in scores and "log_loss" not in scores
    pred.index = [19, 5]
    pred.to_parquet(path)
    with pytest.raises(ValueError, match="row IDs"):
        score_predictions(path, ["a", "b"], truth)


def test_scope_reports_only_selected_targets_and_keeps_missing_audits_unresolved(monkeypatch):
    pytest.importorskip("tabbench_bio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/validation"))
    from score_tabbench_bio import source_scope

    tasks = [dict(dataset="A", target="disease", key="A_1"), dict(dataset="A", target="sex", key="A_2"),
             dict(dataset="B", target="disease", key="B_0")]
    plan = {"reference_sha256": "release", "datasets": tasks}
    audit = [dict(dataset="A", target="disease", family_relation="overlapping_source",
                  specimen_overlap="verified_shared_ids", row_evidence={"shared_participants": 12},
                  audit_reference_sha256="release")]
    result = source_scope(plan, {"A_1", "A_2"}, audit)
    assert result["specimen_overlap_verified"]
    assert result["source_audit_summary"]["verified_shared_row_targets"] == ["A_1"]
    assert result["source_audit_summary"]["unresolved_specimen_targets"] == ["A_2"]
    assert [r["key"] for r in result["accession_audit"]] == ["A_1", "A_2"]
    assert not source_scope(plan, {"B_0"}, audit)["specimen_overlap_verified"]
    with pytest.raises(ValueError, match="Duplicate"):
        source_scope(plan, {"A_1"}, audit * 2)
    with pytest.raises(ValueError, match="different reference"):
        source_scope(dict(plan, reference_sha256="changed"), {"A_1"}, audit)

def test_combining_fit_directories_preserves_inputs_and_denominators(tmp_path, monkeypatch):
    pytest.importorskip("tabbench_bio")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/validation"))
    from score_tabbench_bio import load_fitted_runs

    prep = [dict(key="a", seed=i, status="prepared") for i in (0, 1)]
    runs = [tmp_path / name for name in ("lr", "selector")]
    for directory in runs:
        directory.mkdir()
        settings = dict(source_digest="same", profiles=[directory.name])
        (directory / "settings.json").write_text(json.dumps(settings))
        rows = [dict(key=r["key"], seed=r["seed"], model=directory.name,
                     input_fold={**r, "files": {"train.parquet": str(r["seed"])}},
                     status="pass" if r["seed"] else "fail") for r in prep]
        (directory / "attempts.jsonl").write_text("\n".join(map(json.dumps, rows)))
    settings, directories, attempts = load_fitted_runs(runs, prep)
    assert settings["profiles"] == ["lr", "selector"] and len(attempts) == 4
    assert list(directories.values()) == runs
    with pytest.raises(ValueError, match="only one"):
        load_fitted_runs([*runs, runs[0]], prep)
    with pytest.raises(ValueError, match="differs from the preparation manifest"):
        load_fitted_runs(runs, [dict(prep[0], status="failed"), prep[1]])
    settings_file = runs[1] / "settings.json"
    saved_settings = settings_file.read_bytes()
    settings_file.write_text(json.dumps(dict(profiles=["selector"], source_digest="changed")))
    with pytest.raises(ValueError, match="different input, source"):
        load_fitted_runs(runs, prep)
    settings_file.write_bytes(saved_settings)
    log = runs[1] / "attempts.jsonl"
    lines = log.read_text().splitlines()
    log.write_text(lines[0])
    with pytest.raises(ValueError, match="Missing"):
        load_fitted_runs(runs, prep)
    row = json.loads(lines[1])
    row["input_fold"]["files"]["train.parquet"] = "changed"
    log.write_text(lines[0] + "\n" + json.dumps(row))
    with pytest.raises(ValueError, match="different fold inputs"):
        load_fitted_runs(runs, prep)
