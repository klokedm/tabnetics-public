import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri
from sklearn.base import clone
from tabnetics.distribution import ObservedGaussianizer


def test_observed_sd_ties_and_missing_columns():
    frame = pd.DataFrame(
        {"flat": [1, 1, 1, np.nan], "signal": [0, 0, np.nan, 2], "empty": [np.nan] * 4}
    )
    model = ObservedGaussianizer().fit(frame)
    assert model.get_feature_names_out().tolist() == ["signal"]
    expected = ndtri([1 / 3, 1 / 3, 5 / 6])
    values = model.transform(frame)[:, 0]
    assert np.isnan(values[2])
    np.testing.assert_allclose(
        values[[0, 1, 3]], (expected - expected.mean()) / expected.std()
    )
    filled = clone(model).set_params(fill_zero=True).fit_transform(frame)
    np.testing.assert_allclose(filled[:, 0], np.nan_to_num(values))
    assert filled.std() == pytest.approx(np.sqrt(0.75))
    with pytest.raises(ValueError):
        model.transform(frame.iloc[:, ::-1])


def test_queries_are_inductive_and_extreme_values_clip():
    model = ObservedGaussianizer().fit([[0], [2], [3]])
    query = [[9], [np.nan], [-8]]
    result = pickle.loads(pickle.dumps(model)).transform(query)
    np.testing.assert_array_equal(result[:1], model.transform([[999]]))
    assert np.isfinite(result[[0, 2]]).all() and np.isnan(result[1, 0])
    assert model.get_feature_names_out().tolist() == ["x0"]
    with pytest.raises(ValueError):
        model.transform([[np.inf]])
    with pytest.raises(ValueError, match="varying"):
        model.fit([[1], [1], [np.nan]])
    with pytest.raises(ValueError, match="clip"):
        ObservedGaussianizer(clip=0.5).fit([[1], [2]])
