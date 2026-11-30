import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

_path = Path(__file__).resolve().parents[2] / "scripts/validation/prepare_bioendocar_clinical.py"
sys.path.insert(0, str(_path.parent))
_spec = importlib.util.spec_from_file_location("bio_clinical_export", _path)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)
sys.path.pop(0)


def fixture():
    table = pd.DataFrame({f:[1.,2.,3.] for f in export.CLINICAL_FIELDS},index=["a","b","c"])
    table["EC_STAGE"] = [4,1,2]
    table["CHEMO THERAPY"] = [1,0,1]
    labels = pd.DataFrame({"PROT_EcRiskNew":[0,1,0]},index=table.index)
    return table,labels


def test_export_uses_frozen_train_order_and_allowlist():
    table,labels=fixture()
    X=export.align_clinical(table.iloc[::-1],labels,["b","a"],np.array([1,0]))
    assert X.shape==(2,21)
    np.testing.assert_array_equal(X[:,0],[2,1])
    assert "EC_STAGE" not in export.CLINICAL_FIELDS and "CHEMO THERAPY" not in export.CLINICAL_FIELDS


def test_export_rejects_label_order_mismatch_and_duplicate_keys():
    table,labels=fixture()
    with pytest.raises(ValueError,match="label order"):
        export.align_clinical(table,labels,["b","a"],np.array([0,1]))
    with pytest.raises(ValueError,match="unique"):
        export.align_clinical(table,labels,["a","a"],np.array([0,0]))


def test_export_preserves_missing_values_and_categorical_codes():
    table,labels=fixture()
    table.loc["b","BMI"]=np.nan
    table.loc["b","MENEPASUE"]=3
    X=export.align_clinical(table,labels,["b"],np.array([1]))
    assert np.isnan(X[0,export.CLINICAL_FIELDS.index("BMI")])
    assert X[0,export.CLINICAL_FIELDS.index("MENEPASUE")]==3
