import numpy as np
import pandas as pd
import pytest
from shared.feature_extraction import FEATURE_NAMES, SIGNALS, WINDOW_SECONDS, extract_features


def test_feature_values_and_order():
    window = pd.DataFrame({'timestamp': np.arange(30), **{s: np.arange(30, dtype=float) for s in SIGNALS}})
    features = extract_features(window)
    assert list(features.columns) == list(FEATURE_NAMES)
    assert features.shape == (1,20)
    assert features.iloc[0]['eda_mean'] == 14.5
    assert features.iloc[0]['eda_min'] == 0
    assert features.iloc[0]['eda_max'] == 29
    assert features.iloc[0]['eda_std'] == pytest.approx(np.arange(30).std())


def test_incomplete_gap_and_nonfinite():
    window = pd.DataFrame({'timestamp': np.arange(WINDOW_SECONDS), **{s: np.ones(WINDOW_SECONDS) for s in SIGNALS}})
    with pytest.raises(ValueError): extract_features(window.iloc[:-1])
    gap = window.copy(); gap.loc[15:, 'timestamp'] += 1
    with pytest.raises(ValueError): extract_features(gap)
    window.loc[0, 'eda'] = np.nan
    with pytest.raises(ValueError): extract_features(window)
