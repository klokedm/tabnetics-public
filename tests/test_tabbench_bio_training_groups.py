"""Regression checks for the upstream fold producer. Run in the official environment."""
import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("tabbench_bio")


@pytest.mark.parametrize("ids,count,protocol", [
    (None, None, "iid"),
    (["A", "B", "C"], 3, "iid"),
    (["A", "B", "A"], 2, "biological_groups_v1"),
])
def test_group_sidecar_roundtrip_and_input_binding(tmp_path, monkeypatch, ids, count, protocol):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/validation"))
    from tabbench_bio_reference import export_training_groups, sha256_file

    train = pd.DataFrame({"target": [0, 1, 1]}, index=pd.Index([23, 5, 9], name="sample"))
    train_file = tmp_path / "train.parquet"
    train.to_parquet(train_file)
    groups = None if ids is None else pd.Series(ids, index=train.index)
    export_training_groups(tmp_path, "task_0", 2, train, groups)
    receipt = tmp_path / "training_groups.json"
    group_file = tmp_path / "train_groups.parquet"
    record = json.loads(receipt.read_text())
    assert record == {
        "schema_version": 1, "key": "task_0", "seed": 2, "n_train": 3,
        "train_sha256": sha256_file(train_file), "groups_sha256": sha256_file(group_file) if ids else None,
        "n_training_groups": count, "inner_validation_protocol": protocol,
    }
    if groups is not None:
        pd.testing.assert_frame_equal(pd.read_parquet(group_file), groups.rename("group").to_frame())
        with pytest.raises(ValueError, match="index or missing"):
            export_training_groups(tmp_path, "task_0", 2, train, groups.iloc[::-1])
    else:
        assert not group_file.exists()
    mtime = receipt.stat().st_mtime_ns
    export_training_groups(tmp_path, "task_0", 2, train, groups)
    assert receipt.stat().st_mtime_ns == mtime
    train.assign(target=[1, 1, 1]).to_parquet(train_file)
    with pytest.raises(ValueError, match="record differs"):
        export_training_groups(tmp_path, "task_0", 2, train, groups)
