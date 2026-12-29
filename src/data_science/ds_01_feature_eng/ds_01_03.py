"""Data profiling utilities.

The module provides a :class:`DataProfiler` that computes a statistical
summary (mean, median, std, skewness, kurtosis) and runs normality
hypothesis tests (Shapiro‑Wilk and Anderson‑Darling) on a one‑dimensional
numeric dataset.

Typical usage
-------------
>>> from src.data_science.ds_01_feature_eng.ds_01_03 import DataProfiler
>>> profiler = DataProfiler().fit([1, 2, 3, 4, 5])
>>> profiler.summary()
{'count': 5, 'mean': 3.0, ...}
>>> profiler.normality_tests()
{'shapiro': {'statistic': 0.975, 'p_value': 0.95},
 'anderson': {'statistic': 0.322,
              'critical_values': [0.576, 0.654, 0.788, 0.915, 1.092],
              'significance_levels': [15, 10, 5, 2.5, 1]}}
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__: list[str] = [
    "DataProfiler",
    "generate_summary",
    "perform_normality_tests",
    "_calculate_skewness",
    "_calculate_kurtosis",
]


def _to_numpy_1d(data: Iterable[Any] | np.ndarray | pd.Series) -> np.ndarray:
    """Convert *data* to a 1‑D ``np.ndarray`` of ``float``.

    Parameters
    ----------
    data:
        Iterable, ``np.ndarray`` or ``pd.Series`` containing numeric values.

    Returns
    -------
    np.ndarray
        1‑D array with ``np.float64`` dtype, ``np.nan`` removed.

    Raises
    ------
    ValueError
        If *data* cannot be converted to a numeric 1‑D array or is empty.
    """
    if isinstance(data, pd.Series):
        arr = data.to_numpy(dtype=np.float64, copy=True)
    else:
        arr = np.asarray(data, dtype=np.float64)

    if arr.ndim != 1:
        raise ValueError("Data must be one‑dimensional.")
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("Data array is empty after removing NaNs.")
    return arr


def _calculate_skewness(arr: np.ndarray) -> float:
    """Return Fisher's skewness of *arr*.

    Parameters
    ----------
    arr:
        1‑D numeric ``np.ndarray`` with at least three non‑NaN values.

    Returns
    -------
    float
        Skewness; ``0.0`` for a constant array.
    """
    if arr.size < 3:
        return 0.0
    return float(stats.skew(arr, bias=False, nan_policy="omit"))


def _calculate_kurtosis(arr: np.ndarray) -> float:
    """Return Fisher’s excess kurtosis of *arr*.

    Parameters
    ----------
    arr:
        1‑D numeric ``np.ndarray`` with at least four non‑NaN values.

    Returns
    -------
    float
        Excess kurtosis; ``0.0`` for a normal distribution.
    """
    if arr.size < 4:
        return 0.0
    return float(stats.kurtosis(arr, bias=False, fisher=True, nan_policy="omit"))


def generate_summary(
    data: Iterable[Any] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute a statistical summary for *data*.

    The result contains count, mean, median, standard deviation,
    minimum, maximum, skewness and excess kurtosis.

    Parameters
    ----------
    data:
        Numeric 1‑D data.

    Returns
    -------
    dict
        Summary statistics.

    Raises
    ------
    ValueError
        If *data* is not numeric or is empty.
    """
    arr = _to_numpy_1d(data)

    count = int(arr.size)
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    std = float(np.std(arr, ddof=1)) if count > 1 else 0.0
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    skew = _calculate_skewness(arr)
    kurt = _calculate_kurtosis(arr)

    return {
        "count": count,
        "mean": mean,
        "median": median,
        "std": std,
        "min": min_val,
        "max": max_val,
        "skewness": skew,
        "kurtosis": kurt,
    }


def perform_normality_tests(
    data: Iterable[Any] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Run Shapiro‑Wilk and Anderson‑Darling normality tests.

    Parameters
    ----------
    data:
        Numeric 1‑D data.

    Returns
    -------
    dict
        ``'shapiro'`` and ``'anderson'`` test results.

    Raises
    ------
    ValueError
        If *data* has fewer than 3 non‑NaN values (required by Shapiro‑Wilk).
    """
    arr = _to_numpy_1d(data)

    if arr.size < 3:
        raise ValueError("At least 3 non‑NaN observations are required for Shapiro‑Wilk test.")

    shapiro_stat, shapiro_p = stats.shapiro(arr)
    anderson_res = stats.anderson(arr, dist="norm")

    return {
        "shapiro": {"statistic": float(shapiro_stat), "p_value": float(shapiro_p)},
        "anderson": {
            "statistic": float(anderson_res.statistic),
            "critical_values": [float(v) for v in anderson_res.critical_values],
            "significance_levels": [float(v) for v in anderson_res.significance_level],
        },
    }


class DataProfiler:
    """Convenient wrapper that stores a dataset and provides summary & tests.

    The class follows a scikit‑learn‑like interface: ``fit`` stores the data,
    ``summary`` returns the statistical summary, and ``normality_tests``
    runs the hypothesis checks.

    Examples
    --------
    >>> profiler = DataProfiler().fit([1, 2, 3, 4, 5])
    >>> profiler.summary()["mean"]
    3.0
    >>> profiler.normality_tests()["shapiro"]["p_value"] > 0.05
    True
    """

    _data: np.ndarray | None = None

    def fit(
        self,
        X: Iterable[Any] | np.ndarray | pd.Series,
        y: Any = None,
    ) -> DataProfiler:
        """Store *X* for later analysis.

        Parameters
        ----------
        X:
            Numeric 1‑D data.
        y:
            Ignored (present for compatibility with scikit‑learn).

        Returns
        -------
        DataProfiler
            ``self`` for method chaining.
        """
        _ = y  # noqa: ARG002
        self._data = _to_numpy_1d(X)
        return self

    def summary(self) -> dict[str, Any]:
        """Return the statistical summary of the fitted data.

        Raises
        ------
        RuntimeError
            If ``fit`` has not been called.
        """
        if self._data is None:
            raise RuntimeError("DataProfiler must be fitted before calling summary().")
        return generate_summary(self._data)

    def normality_tests(self) -> dict[str, Any]:
        """Run normality hypothesis tests on the fitted data.

        Raises
        ------
        RuntimeError
            If ``fit`` has not been called.
        """
        if self._data is None:
            raise RuntimeError("DataProfiler must be fitted before calling normality_tests().")
        return perform_normality_tests(self._data)
