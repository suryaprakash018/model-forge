"""
tests/data_science/ds_01_feature_eng/test_ds_01_01.py

Unit tests for the outlier‑detection transformers defined in
`src/data_science/ds_01_feature_eng/ds_01_01.py`.

The tests cover:
* classic z‑score detection,
* robust modified z‑score detection,
* inter‑quartile‑range detection,
* handling of empty inputs and inputs that contain only NaNs.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data_science.ds_01_feature_eng.ds_01_01 import (
    IQRDetector,
    ModifiedZScoreOutlierDetector,
    ZScoreOutlierDetector,
)


def _as_bool_array(arr: np.ndarray) -> np.ndarray:
    """Utility: ensure a boolean NumPy array with the same shape as *arr*."""
    return np.asarray(arr, dtype=bool)


@pytest.fixture
def normal_data() -> np.ndarray:
    """
    Return a 1‑D array consisting of 100 zeros and a single outlier (10.0).

    The outlier is far enough from the bulk of the data to be flagged by all
    three detectors with their default thresholds.
    """
    return np.concatenate([np.zeros(100, dtype=float), np.array([10.0])])


def test_z_score_detector(normal_data: np.ndarray) -> None:
    """Classic z‑score should flag only the extreme value."""
    X = normal_data[:, None]  # make it 2‑D to test column handling
    detector = ZScoreOutlierDetector()
    detector.fit(X)  # fit calculates mean / std
    out = detector.transform(X)

    expected = np.zeros_like(X, dtype=bool)
    expected[-1, 0] = True
    assert np.array_equal(out, expected), "Z‑score detector mis‑identified outliers"


def test_modified_z_score_detector(normal_data: np.ndarray) -> None:
    """Robust modified z‑score should also flag the extreme value."""
    X = normal_data[:, None]
    detector = ModifiedZScoreOutlierDetector()
    detector.fit(X)
    out = detector.transform(X)

    expected = np.zeros_like(X, dtype=bool)
    expected[-1, 0] = True
    assert np.array_equal(out, expected), "Modified Z‑score detector mis‑identified outliers"


def test_iqr_detector(normal_data: np.ndarray) -> None:
    """IQR detector should flag the extreme value with the default multiplier."""
    X = normal_data[:, None]
    detector = IQRDetector()
    detector.fit(X)
    out = detector.transform(X)

    expected = np.zeros_like(X, dtype=bool)
    expected[-1, 0] = True
    assert np.array_equal(out, expected), "IQR detector mis‑identified outliers"


def test_edge_cases_empty_nan() -> None:
    """
    Verify that empty arrays and arrays consisting solely of NaNs return
    a boolean mask of the same shape filled with ``False`` and never raise.
    """
    # Empty 1‑D array
    empty_1d = np.array([], dtype=float)
    for Cls in (ZScoreOutlierDetector, ModifiedZScoreOutlierDetector, IQRDetector):
        det = Cls()
        det.fit(empty_1d)
        out = det.transform(empty_1d)
        assert out.shape == empty_1d.shape
        assert out.dtype == bool
        assert out.size == 0

    # Empty 2‑D array (0 rows, 3 columns)
    empty_2d = np.empty((0, 3), dtype=float)
    for Cls in (ZScoreOutlierDetector, ModifiedZScoreOutlierDetector, IQRDetector):
        det = Cls()
        det.fit(empty_2d)
        out = det.transform(empty_2d)
        assert out.shape == empty_2d.shape
        assert out.dtype == bool
        assert out.size == 0

    # Array of only NaNs (2‑D)
    nan_arr = np.full((5, 2), np.nan, dtype=float)
    for Cls in (ZScoreOutlierDetector, ModifiedZScoreOutlierDetector, IQRDetector):
        det = Cls()
        det.fit(nan_arr)
        out = det.transform(nan_arr)
        expected = _as_bool_array(np.zeros_like(nan_arr))
        assert np.array_equal(out, expected), f"{Cls.__name__} incorrectly flagged NaNs as outliers"
