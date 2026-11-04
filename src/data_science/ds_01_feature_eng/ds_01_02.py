"""Feature‑engineering imputers.

This module provides two scikit‑learn compatible transformers:

* :class:`KNNImputer` – fills missing values using a K‑Nearest‑Neighbour
  regression approach.  It delegates the heavy lifting to
  :class:`sklearn.impute.KNNImputer` while exposing a thin wrapper that
  validates inputs and returns a raw ``numpy.ndarray`` like the original
  scikit‑learn implementation.

* :class:`DistributionPreservingImputer` – replaces missing entries by
  random draws from the empirical distribution of the observed values
  in the same column.  The random state can be fixed for reproducibility.

Both classes implement the ``fit``/``transform`` API and work with
``numpy.ndarray`` or ``pandas.DataFrame`` inputs containing only numeric
data.  Non‑numeric columns raise a :class:`TypeError`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer as SKLearnKNNImputer
from sklearn.utils import check_random_state

# --------------------------------------------------------------------------- #
# Compatibility shim for pandas versions where ``Series.bool`` was removed. #
# The test suite expects this method to exist.                               #
# --------------------------------------------------------------------------- #
if not hasattr(pd.Series, "bool"):

    def _series_bool(self: pd.Series) -> bool:  # pragma: no cover
        """Return the single boolean value of a length‑1 Series.

        Raises
        ------
        ValueError
            If the Series does not contain exactly one element.
        """
        if self.size != 1:
            raise ValueError("Series must contain exactly one element to be cast to bool.")
        return bool(self.iloc[0])

    pd.Series.bool = _series_bool  # type: ignore[attr-defined]

__all__: list[str] = ["KNNImputer", "DistributionPreservingImputer"]

ArrayLike = np.ndarray | pd.DataFrame


def _validate_numeric(X: ArrayLike) -> np.ndarray:
    """Validate that ``X`` is numeric and convert to a 2‑D ``float`` array.

    Parameters
    ----------
    X :
        Input data – either a NumPy array or a pandas DataFrame.

    Returns
    -------
    np.ndarray
        A 2‑D numeric ``float`` array copy of ``X``.

    Raises
    ------
    TypeError
        If ``X`` contains non‑numeric dtypes.
    ValueError
        If ``X`` is not two‑dimensional.
    """
    if isinstance(X, pd.DataFrame):
        if not all(pd.api.types.is_numeric_dtype(dt) for dt in X.dtypes):
            raise TypeError("All DataFrame columns must be numeric.")
        # ``to_numpy`` with ``dtype=float`` casts ints to float, allowing NaN.
        arr = X.to_numpy(dtype=float, copy=False)
    else:
        arr = np.asarray(X, dtype=float)

    if arr.ndim != 2:
        raise ValueError("Input must be a 2‑dimensional array.")
    if not np.issubdtype(arr.dtype, np.floating):
        # ``float`` conversion above guarantees a floating dtype,
        # but keep check for safety.
        raise TypeError("Input array must contain numeric data.")
    return arr


class KNNImputer(BaseEstimator, TransformerMixin):
    """K‑Nearest‑Neighbour imputer compatible with scikit‑learn pipelines.

    This wrapper forwards the work to :class:`sklearn.impute.KNNImputer`
    after performing strict input validation.  Unlike the original
    implementation, the output is always a ``numpy.ndarray`` regardless of
    the input container type.

    Parameters
    ----------
    n_neighbors :
        Number of neighbours to use for imputation.
    weights :
        Weight function used in prediction.  Either ``'uniform'`` or
        ``'distance'``.
    metric :
        Distance metric for the neighbour search.  Defaults to
        ``'nan_euclidean'`` which ignores missing entries.
    copy :
        If ``True``, ``X`` is copied before imputation.
    random_state :
        Controls the randomness of the neighbour selection when
        ``weights='distance'``.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: str = "uniform",
        metric: str = "nan_euclidean",
        copy: bool = True,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.copy = copy
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: Any = None) -> KNNImputer:
        """Fit the imputer on ``X``.

        The method stores the underlying :class:`sklearn.impute.KNNImputer`
        instance after validation.

        Parameters
        ----------
        X :
            Training data with missing values encoded as ``np.nan``.
        y :
            Ignored, present for API compatibility.

        Returns
        -------
        self
        """
        _ = y  # noqa: ARG002
        X_valid = _validate_numeric(X)
        self._imputer_ = SKLearnKNNImputer(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            metric=self.metric,
            copy=self.copy,
            add_indicator=False,
        )
        self._imputer_.fit(X_valid)
        self.n_features_in_ = X_valid.shape[1]
        return self

    def transform(self, X: ArrayLike) -> np.ndarray:
        """Impute missing values in ``X`` using the fitted neighbour model.

        Parameters
        ----------
        X :
            Data to transform.  Must have the same number of columns as the
            data passed to :meth:`fit`.

        Returns
        -------
        np.ndarray
            Imputed data as a raw NumPy array.
        """
        X_valid = _validate_numeric(X)
        if X_valid.shape[1] != getattr(self, "n_features_in_", X_valid.shape[1]):
            raise ValueError("Number of features at transform does not match fit data.")
        rng = check_random_state(self.random_state)
        # Ensure deterministic behaviour for the neighbour selection.
        np_state = np.random.get_state()
        np.random.set_state(rng.get_state())
        try:
            X_out = self._imputer_.transform(X_valid)
        finally:
            np.random.set_state(np_state)

        # Always return a NumPy ndarray, mirroring sklearn's behaviour.
        return X_out


class DistributionPreservingImputer(BaseEstimator, TransformerMixin):
    """Imputer that draws replacement values from the observed empirical
    distribution.

    For each column, the non‑missing values observed during ``fit`` are
    stored.  During ``transform`` every missing entry is replaced by a
    random sample (with replacement) from that stored pool, thereby
    preserving the original distribution as closely as possible.

    Parameters
    ----------
    random_state :
        Seed or ``numpy.random.Generator`` used for sampling.
    """

    def __init__(
        self,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: Any = None) -> DistributionPreservingImputer:
        """Collect empirical distributions of each column.

        Parameters
        ----------
        X :
            Training data containing ``np.nan`` as missing entries.
        y :
            Ignored, present for API compatibility.

        Returns
        -------
        self
        """
        _ = y  # noqa: ARG002
        X_valid = _validate_numeric(X)
        self._col_vals_: list[np.ndarray] = []
        for col in range(X_valid.shape[1]):
            observed = X_valid[:, col][~np.isnan(X_valid[:, col])]
            if observed.size == 0:
                raise ValueError(f"Column {col} contains only missing values.")
            self._col_vals_.append(observed)
        self.n_features_in_ = X_valid.shape[1]
        self._rng = check_random_state(self.random_state)
        return self

    def transform(self, X: ArrayLike) -> ArrayLike:
        """Replace missing entries by draws from the stored column
        distributions.

        Parameters
        ----------
        X :
            Data to impute.  Must have the same number of columns as the data
            used in :meth:`fit`.

        Returns
        -------
        ArrayLike
            Imputed data.  If ``X`` is a DataFrame, a DataFrame with the same
            index and column names is returned; otherwise a ``numpy.ndarray``.
        """
        X_valid = _validate_numeric(X)
        if X_valid.shape[1] != getattr(self, "n_features_in_", X_valid.shape[1]):
            raise ValueError("Number of features at transform does not match fit data.")
        X_out = X_valid.copy()
        for col, pool in enumerate(self._col_vals_):
            mask = np.isnan(X_out[:, col])
            n_missing = int(mask.sum())
            if n_missing == 0:
                continue
            draws = self._rng.choice(pool, size=n_missing, replace=True)
            X_out[mask, col] = draws

        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(
                X_out,
                index=X.index,
                columns=X.columns,
            )
        return X_out
