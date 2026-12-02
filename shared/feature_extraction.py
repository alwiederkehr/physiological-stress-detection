"""Shared, versioned contract for offline training and online inference.
One row represents one second of wrist measurements summarized at native rates.
"""
import numpy as np
import pandas as pd

CONTRACT_VERSION = 'wesad-wrist-1hz-v1'
WINDOW_SECONDS = 30
SIGNALS = ('bvp_mean', 'bvp_std', 'eda', 'temperature', 'acceleration')
STATISTICS = ('mean', 'std', 'min', 'max')
FEATURE_NAMES = tuple(f'{s}_{stat}' for s in SIGNALS for stat in STATISTICS)
CLASSES = {0: 'No Stress', 1: 'Stress'}


def extract_features(window):
    """Return one ordered feature row; reject incomplete or discontinuous windows."""
    frame = pd.DataFrame(window)
    if len(frame) != WINDOW_SECONDS:
        raise ValueError(f'Expected {WINDOW_SECONDS} one-second rows')
    t = frame['timestamp'].to_numpy(dtype=float)
    if not np.isfinite(t).all() or not np.allclose(np.diff(t), 1, rtol=0, atol=1e-8):
        raise ValueError('Window timestamps must be consecutive seconds')
    values = frame.loc[:, list(SIGNALS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite signal values')
    result = {}
    for i, signal in enumerate(SIGNALS):
        x = values[:, i]
        for stat, value in zip(STATISTICS, (x.mean(), x.std(ddof=0), x.min(), x.max())):
            result[f'{signal}_{stat}'] = float(value)
    return pd.DataFrame([result], columns=list(FEATURE_NAMES))
