"""
src/data_science/ds_01_feature_eng/ds_01_01.py

Vectorized outlier‑detection transformers.

The module provides three scikit‑learn compatible transformers:

* :class:`ZScoreOutlierDetector` – classic z‑score based detection.
* :class:`ModifiedZScoreOutlierDetector` – robust version using the median and
  median absolute deviation (MAD).
* :class:`IQRDetector` – inter‑quartile‑range based detection.

All transformers accept a NumPy ``ndarray`` (1‑D or 2‑D) and return a boolean
array of the same shape where ``True`` marks an outlier.  NaN values are ignored
in the statistic calculations and are never flagged as outliers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = [
    "BaseOutlierDetector",
    "ZScoreOutlierDetector",
    "ModifiedZScoreOutlierDetector",
    "IQRDetector",
]


class BaseOutlierDetector(BaseEstimator, TransformerMixin):
    """
    Abstract base class for outlier detectors.

    Sub‑classes must implement :meth:`_fit_compute` to calculate the
    statistics required for detection and :meth:`_detect` to return a boolean
    mask.

    Parameters
    ----------
    threshold : float
        The numeric cutoff used by the concrete detector.
    """

    def __init__(self, threshold: float = 3.0) -> None:
        self.threshold = float(threshold)

    # --------------------------------------------------------------------- #
    # Scikit‑learn API
    # --------------------------------------------------------------------- #
    def fit(self, X: np.ndarray, y: Any = None) -> BaseOutlierDetector:
        """
        Compute statistics from ``X`` needed for outlier detection.

        Parameters
        ----------
        X : np.ndarray
            Input data – 1‑D or 2‑D numeric array.
        y : Any, optional
            Ignored, present for compatibility.

        Returns
        -------
        self
        """
        _ = y  # noqa: ARG002, needed for sklearn compatibility
        # Allow empty arrays – statistics will be ``None``.
        X = self._validate_input(X, allow_empty=True)
        self._fit_compute(X)
        return self

    def transform(self, X: np.ndarray, y: Any = None) -> np.ndarray:
        """
        Return a boolean mask indicating outliers.

        Parameters
        ----------
        X : np.ndarray
            Input data – must have the same shape as the data used in ``fit``.
        y : Any, optional
            Ignored, present for compatibility.

        Returns
        -------
        np.ndarray
            Boolean array where ``True`` denotes an outlier.
        """
        _ = y  # noqa: ARG002
        X = self._validate_input(X, allow_empty=True)

        # Empty input – return an empty boolean array with matching shape.
        if X.size == 0:
            return np.empty_like(X, dtype=bool)

        if not hasattr(self, "_is_fitted"):
            raise RuntimeError("The detector has not been fitted yet.")
        return self._detect(X)

    # --------------------------------------------------------------------- #
    # Helper methods
    # --------------------------------------------------------------------- #
    @staticmethod
    def _validate_input(X: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
        """
        Validate that ``X`` is a numeric NumPy array.

        Parameters
        ----------
        X : np.ndarray
            Input to validate.
        allow_empty : bool, default ``False``
            Whether an empty array is permitted.

        Returns
        -------
        np.ndarray
            The validated input (may be a view).

        Raises
        ------
        TypeError
            If ``X`` is not a ``np.ndarray`` or does not contain numeric data.
        ValueError
            If ``X`` is empty and ``allow_empty`` is ``False``.
        """
        if not isinstance(X, np.ndarray):
            raise TypeError("Input must be a NumPy ndarray.")
        if X.dtype.kind not in {"i", "u", "f"}:
            raise TypeError("Array dtype must be a numeric type.")
        if X.size == 0 and not allow_empty:
            raise ValueError("Input array must not be empty.")
        return X

    def _fit_compute(self, X: np.ndarray) -> None:
        """
        Compute detector‑specific statistics.

        Sub‑classes must set ``self._is_fitted = True`` after successful
        computation.
        """
        raise NotImplementedError

    def _detect(self, X: np.ndarray) -> np.ndarray:
        """
        Return a boolean mask of outliers.

        Sub‑classes must implement the detection logic.
        """
        raise NotImplementedError


class ZScoreOutlierDetector(BaseOutlierDetector):
    """
    Classic z‑score outlier detection.

    An observation ``x`` is flagged as an outlier when

    ``| (x - μ) / σ | > threshold``

    where ``μ`` and ``σ`` are the mean and standard deviation of the training
    data (ignoring NaNs).

    Parameters
    ----------
    threshold : float, default ``3.0``
        Cut‑off for the absolute z‑score.
    """

    def _fit_compute(self, X: np.ndarray) -> None:
        if X.size == 0:
            self._mean = None
            self._std = None
            self._is_fitted = True
            return

        self._mean = np.nanmean(X, axis=0)
        self._std = np.nanstd(X, axis=0, ddof=0)

        # Keep zeros – they will be handled in _detect.
        self._is_fitted = True

    def _detect(self, X: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            return np.empty_like(X, dtype=bool)

        mean = np.broadcast_to(self._mean, X.shape)
        std = np.broadcast_to(self._std, X.shape)

        diff = np.abs(X - mean)

        # If std == 0 treat any non‑zero deviation as outlier.
        outlier_mask = np.where(
            std == 0,
            diff > 0,
            (diff / std) > self.threshold,
        )

        outlier_mask = np.where(np.isnan(X), False, outlier_mask)
        outlier_mask = np.where(np.isnan(std), False, outlier_mask)
        return outlier_mask


class ModifiedZScoreOutlierDetector(BaseOutlierDetector):
    """
    Robust outlier detection using the modified z‑score.

    The modified z‑score is defined as

    ``0.6745 * (x - median) / MAD``

    where ``MAD`` is the median absolute deviation.  An observation is an outlier
    when the absolute modified z‑score exceeds ``threshold`` (default ``3.5``).

    Parameters
    ----------
    threshold : float, default ``3.5``
        Cut‑off for the absolute modified z‑score.
    """

    def _fit_compute(self, X: np.ndarray) -> None:
        if X.size == 0:
            self._median = None
            self._mad = None
            self._is_fitted = True
            return

        self._median = np.nanmedian(X, axis=0)
        self._mad = np.nanmedian(np.abs(X - self._median), axis=0)

        self._is_fitted = True

    def _detect(self, X: np.ndarray) -> np.ndarray:
        if self._median is None or self._mad is None:
            return np.empty_like(X, dtype=bool)

        median = np.broadcast_to(self._median, X.shape)
        mad = np.broadcast_to(self._mad, X.shape)

        diff = np.abs(X - median)

        # When MAD == 0 flag any non‑zero deviation as outlier.
        outlier_mask = np.where(
            mad == 0,
            diff > 0,
            (0.6745 * diff / mad) > self.threshold,
        )

        outlier_mask = np.where(np.isnan(X), False, outlier_mask)
        outlier_mask = np.where(np.isnan(mad), False, outlier_mask)
        return outlier_mask


class IQRDetector(BaseOutlierDetector):
    """
    Inter‑quartile‑range (IQR) based outlier detection.

    An observation ``x`` is an outlier when it lies outside

    ``[Q1 - k·IQR, Q3 + k·IQR]``

    where ``Q1`` and ``Q3`` are the 25‑th and 75‑th percentiles,
    ``IQR = Q3 - Q1`` and ``k`` is the ``threshold`` parameter (default ``1.5``).

    Parameters
    ----------
    threshold : float, default ``1.5``
        Multiplier for the IQR to define the fences.
    """

    def _fit_compute(self, X: np.ndarray) -> None:
        if X.size == 0:
            self._q1 = None
            self._q3 = None
            self._iqr = None
            self._is_fitted = True
            return

        self._q1 = np.nanpercentile(X, 25, axis=0)
        self._q3 = np.nanpercentile(X, 75, axis=0)
        self._iqr = self._q3 - self._q1
        self._is_fitted = True

    def _detect(self, X: np.ndarray) -> np.ndarray:
        if self._q1 is None or self._q3 is None or self._iqr is None:
            return np.empty_like(X, dtype=bool)

        q1 = np.broadcast_to(self._q1, X.shape)
        q3 = np.broadcast_to(self._q3, X.shape)
        iqr = np.broadcast_to(self._iqr, X.shape)

        lower = q1 - self.threshold * iqr
        upper = q3 + self.threshold * iqr

        # When IQR == 0 treat any value different from Q1 (== Q3) as outlier.
        outlier_mask = np.where(
            iqr == 0,
            q1 != X,
            (lower > X) | (upper < X),
        )

        outlier_mask = np.where(np.isnan(X), False, outlier_mask)
        outlier_mask = np.where(np.isnan(iqr), False, outlier_mask)
        return outlier_mask
