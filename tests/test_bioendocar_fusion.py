import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/explore_bioendocar_fusion.py"
sys.path.insert(0, str(_path.parent))
_spec = importlib.util.spec_from_file_location("bio_fusion", _path)
fusion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fusion)
sys.path.pop(0)


def test_absent_block_cannot_influence_available_only_blend():
    probs = np.array([[.2, .6, .99], [.1, .9, .5]])
    present = np.array([[True, True, False], [False, True, False]])
    np.testing.assert_allclose(fusion.blend(probs, present, True), [.4, .9])
    np.testing.assert_allclose(fusion.blend(probs, present, False), probs.mean(axis=1))
    with pytest.raises(ValueError, match="without a measured block"):
        fusion.blend(probs, np.zeros_like(present), True)


def test_partial_assay_counts_as_available_without_imputation():
    X = np.array([[np.nan, 1., np.nan, 2.], [np.nan, np.nan, 3., np.nan]])
    names = np.array(["PROT_ab1", "PROT_ab2", "META_TG_a", "META_UT_a"])
    np.testing.assert_array_equal(fusion.availability(X, names), [[True, False, True], [False, True, False]])


def test_component_rejects_misaligned_rows_and_margins(tmp_path):
    path = tmp_path / "fold.json"
    row = dict(identity={"a": 1}, status="complete", score_kind="native_probability",
               validation_rows=[3, 7], scores=[.2, .8])
    path.write_text(json.dumps(row))
    np.testing.assert_array_equal(fusion.read_component(path, {"a": 1}, [3, 7]), [.2, .8])
    with pytest.raises(ValueError, match="row order"):
        fusion.read_component(path, {"a": 1}, [7, 3])
    row["score_kind"] = "uncalibrated_margin"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="margins"):
        fusion.read_component(path, {"a": 1}, [3, 7])
