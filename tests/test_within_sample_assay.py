import numpy as np
import pytest
from scipy.special import ndtri

from tabnetics.pipeline.preprocessing import WithinSampleAssayTransformer


@pytest.mark.parametrize("mode", ["rank", "quantile", "log", "log_contrast"])
def test_patient_transform_ignores_other_rows_and_preserves_missing_blocks(mode):
    x = np.array([[2., 2., 8., -4.], [np.nan, np.nan, np.nan, 5.]])
    transform = WithinSampleAssayTransformer(mode, groups=[(0, 1, 2)]).fit(x)
    expected = {
        "rank": [1/3, 1/3, 5/6], "quantile": ndtri([1/3, 1/3, 5/6]),
        "log": [1, 1, 3], "log_contrast": [-2/3, -2/3, 4/3],
    }[mode]
    together = transform.transform(x)
    np.testing.assert_allclose(together[0, :3], expected)
    np.testing.assert_allclose(together[0], transform.transform(x[:1])[0])
    assert np.isnan(together[1, :3]).all()
    np.testing.assert_array_equal(together[:, 3], x[:, 3])
    if mode != "log":
        scaled = x[:1].copy()
        scaled[:, :3] *= 11
        np.testing.assert_allclose(transform.transform(scaled), together[:1])


def test_invalid_group_or_concentration_is_rejected():
    matrix = np.ones((2, 3))
    with pytest.raises(ValueError, match="nonoverlapping"):
        WithinSampleAssayTransformer(groups=[(0, 1), (1, 2)]).fit(matrix)
    transform = WithinSampleAssayTransformer("log_contrast").fit(matrix)
    with pytest.raises(ValueError, match="positive observed"):
        transform.transform([[0., 1., 2.]])
    with pytest.raises(ValueError, match="width"):
        transform.transform([[1.]])
