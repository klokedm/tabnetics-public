import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/validation"))
import explore_bioendocar_best_site_cv as pilot


def fixture():
    groups = np.array([0, 0, 1, 1, 2, 2, 2, 2])
    y = np.array([0, 1, 1, 1, 0, 0, 1, 1])
    pred = np.array([0.9, 0.1, 0.4, 0.5, 0.1, 0.2, 0.8, 0.9])
    rows = []
    for f, site in enumerate(np.unique(groups)):
        tr, va = np.flatnonzero(groups != site), np.flatnonzero(groups == site)
        rows.append(
            {
                "config": "a",
                "fold": f,
                "site": float(site),
                "status": "complete",
                "score_kind": "native_probability",
                "n_train": len(tr),
                "n_validation": len(va),
                "train_rows": tr.tolist(),
                "validation_rows": va.tolist(),
                "scores": pred[va].tolist(),
            }
        )
    return y, groups, rows


def test_single_class_site_is_explicit_and_weights_count_pairs():
    y, groups, rows = fixture()
    result = pilot.summarize(rows, y, groups)
    assert result["complete"] and result["valid_site_count"] == 2
    assert result["single_class_site_count"] == 1
    assert result["sites"][1]["auc"] is None
    assert result["sites"][1]["auc_status"] == "single_class_site"
    assert result["macro_site_auc"] == 0.5
    assert result["pair_weighted_site_auc"] == 0.8
    assert np.isfinite(result["pooled_oof_auc"])


def test_contract_plan_keeps_whole_sites_and_single_class_validation():
    y, groups, _ = fixture()
    folds = pilot.shared.site_splits(y, groups)
    seen = np.zeros(len(y), int)
    for tr, va in folds:
        assert not set(groups[tr]) & set(groups[va])
        assert len(np.unique(groups[va])) == 1
        seen[va] += 1
    np.testing.assert_array_equal(seen, 1)
    assert len(folds) == 3


def test_summary_rejects_overlap_and_duplicate_fold_coverage():
    y, groups, rows = fixture()
    bad = [{**r} for r in rows]
    bad[0]["train_rows"] = bad[0]["train_rows"] + [0]
    with pytest.raises(ValueError, match="one whole site"):
        pilot.summarize(bad, y, groups)
    with pytest.raises(ValueError, match="exactly once"):
        pilot.summarize([rows[0], rows[1], rows[1]], y, groups)


def test_blend_requires_complete_aligned_probabilities():
    _, _, rows = fixture()
    a = rows[0]
    b = {**a, "config": "b", "scores": [0.3, 0.5]}
    result = pilot.blend_rows({"a": a, "b": b}, "blend", ("a", "b"))
    np.testing.assert_allclose(result["scores"], [0.6, 0.3])
    failed = pilot.blend_rows(
        {"a": a, "b": {**b, "status": "failed"}}, "blend", ("a", "b")
    )
    assert failed["status"] == "failed"
    with pytest.raises(ValueError, match="matching"):
        pilot.blend_rows(
            {"a": a, "b": {**b, "validation_rows": [1, 0]}}, "blend", ("a", "b")
        )
    with pytest.raises(ValueError, match="probability"):
        pilot.blend_rows(
            {"a": a, "b": {**b, "score_kind": "margin"}}, "blend", ("a", "b")
        )
