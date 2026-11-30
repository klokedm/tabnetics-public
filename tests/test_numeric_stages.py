"""Legacy-equivalence checks for the private numeric stage primitives."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

from tabnetics.pipeline.numeric_stages import (
    BaseScaleStage, MedianStage, replay_folding, replay_stage2_ratios,
)
from tabnetics.pipeline.pipeline import DFFSConfig, DistributionFeatureSelectionPipeline


@pytest.mark.parametrize("keep_empty", [False, True])
def test_median_preserves_missing_column_policy_and_source_positions(keep_empty):
    X = np.asarray([[np.nan, 1, 7], [np.nan, np.nan, 9], [np.nan, 5, 11]])
    heldout = np.asarray([[999, np.nan, 13], [-999, 80, np.nan]])
    legacy = SimpleImputer(strategy="median", **({"keep_empty_features": True} if keep_empty else {}))
    expected = legacy.fit_transform(X)
    stage, actual = MedianStage.fit(X, keep_empty_features=keep_empty)
    np.testing.assert_array_equal(actual, expected)
    assert stage.source_positions == ((0, 1, 2) if keep_empty else (1, 2))
    np.testing.assert_array_equal(stage.transform(heldout), legacy.transform(heldout))
    stats = stage.estimator.statistics_.copy()
    stage.transform(heldout * -100)
    np.testing.assert_array_equal(stage.estimator.statistics_, stats)


def test_all_empty_median_preserves_downstream_failure():
    stage, train = MedianStage.fit(np.full((5, 3), np.nan))
    assert train.shape == (5, 0)
    assert stage.source_positions == ()
    with pytest.raises(ValueError, match="0 feature"):
        BaseScaleStage.fit(train)


@pytest.mark.parametrize("mode", ["standard", "robust", "quantile", "unknown"])
def test_scaler_fit_and_heldout_replay_match_legacy(mode):
    rng = np.random.default_rng(307)
    X = rng.normal(size=(31, 7))
    heldout = rng.normal(size=(9, 7)) * 20
    legacy = {
        "standard": StandardScaler(), "robust": RobustScaler(),
        "quantile": QuantileTransformer(output_distribution="normal", random_state=307),
        "unknown": StandardScaler(),
    }[mode]
    expected = legacy.fit_transform(X)
    stage, actual = BaseScaleStage.fit(X, mode=mode, seed=307)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(stage.transform(heldout), legacy.transform(heldout))


def test_active_pls_and_ratio_fit_outputs_match_shared_replay():
    rng = np.random.default_rng(327)
    y = np.repeat(np.arange(5), 12)
    X = rng.normal(size=(60, 8)) + y[:, None] * np.linspace(-1, 1, 8)
    heldout = rng.normal(size=(13, 8)) * 30
    pipe = DistributionFeatureSelectionPipeline(DFFSConfig())
    train_fold, test_fold, folding = pipe._apply_folding_stage(X, heldout, y, 327)
    state = pipe._last_folding_state
    assert folding["folding_applied"]
    assert isinstance(state["transformer"], PLSRegression)
    for source, expected in ((X, train_fold), (heldout, test_fold)):
        np.testing.assert_array_equal(
            replay_folding(source, metadata=folding, transformer=state["transformer"],
                           mean=state["standardize_mean"], scale=state["standardize_scale"]),
            expected,
        )
    train_ratio, test_ratio, ratios = pipe._stage2_ratio_augmentation(
        train_fold, y, test_fold, seed=327,
    )
    assert ratios["stage2_ratio_features_applied"]
    np.testing.assert_array_equal(replay_stage2_ratios(train_fold, metadata=ratios), train_ratio)
    np.testing.assert_array_equal(replay_stage2_ratios(test_fold, metadata=ratios), test_ratio)


def test_disabled_and_missing_folding_state_preserve_legacy_behavior():
    X = np.asarray([[1.0, 2.0]])
    np.testing.assert_array_equal(
        replay_folding(X, metadata={}, transformer=None, mean=None, scale=None), X,
    )
    with pytest.raises(RuntimeError, match="transformer state is missing"):
        replay_folding(X, metadata={"folding_applied": True}, transformer=None, mean=None, scale=None)
    np.testing.assert_array_equal(replay_stage2_ratios(X, metadata={}), X)
