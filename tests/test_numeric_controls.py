import pickle

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from tabnetics.pipeline.imputation import DonorCap, PhaseImputer, SharedErrorImputer
from tabnetics.pipeline.normalization import MissingVarianceScaler, SlopeScaler
from tabnetics.pipeline.numeric_stages import make_numeric_controls


def test_composition_clones_prototypes_inside_outer_folds():
    x = np.arange(100, dtype=float).reshape(-1, 2)
    x[::5, 0] = np.nan
    y = np.arange(len(x)) % 2
    imputer = SharedErrorImputer()
    normalizer = SlopeScaler()
    controls = make_numeric_controls(imputer=imputer, normalizer=normalizer)
    pipeline = make_pipeline(controls, LogisticRegression())
    scores = cross_val_predict(pipeline, x, y, cv=3, method="predict_proba")
    assert scores.shape == (50, 2)
    pipeline.fit(x[:25], y[:25])
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(pipeline)).predict(x[25:]), pipeline.predict(x[25:])
    )
    assert not hasattr(imputer, "center_") and not hasattr(normalizer, "center_")
    np.testing.assert_array_equal(make_numeric_controls().fit_transform(x), x)
    with pytest.raises(ValueError, match="original NaN mask"):
        make_numeric_controls(imputer=imputer, normalizer=MissingVarianceScaler())


def test_composition_routes_training_groups_and_weights():
    controls = make_numeric_controls(
        imputer=PhaseImputer(0, (1, 2), radius=0.5, cap=DonorCap(0.6, 0.5))
    )
    controls.fit(
        [[1, 1, 0], [0, -1, 0]],
        imputer__groups=[0, 1],
        imputer__sample_weight=[3.0, 1.0],
    )
    assert controls.transform([[np.nan, 1, 0]])[0, 0] == pytest.approx(5.75 / 7.5)
