"""Unit tests for the feature‑engineering imputers.

The tests cover two aspects:

1. **KNNImputer mechanics** – the custom wrapper should produce the same results
   as ``sklearn.impute.KNNImputer`` on numeric data and must remove all
   missing values.

2. **DistributionPreservingImputer** – missing entries are filled by random
   draws from the observed empirical distribution of each column.  The test
   checks that the imputed values follow the original column frequencies within
   a reasonable tolerance and that a ``TypeError`` is raised for non‑numeric
   input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import KNNImputer as SKLearnKNNImputer

from src.data_science.ds_01_feature_eng.ds_01_02 import (
    DistributionPreservingImputer,
    KNNImputer,
)


def _create_random_data(
    n_rows: int = 50,
    n_features: int = 4,
    missing_rate: float = 0.2,
    random_state: int = 0,
) -> pd.DataFrame:
    """Generate a DataFrame with random numeric values and missing entries."""
    rng = np.random.default_rng(random_state)
    data = rng.normal(size=(n_rows, n_features))
    mask = rng.random(size=data.shape) < missing_rate
    data[mask] = np.nan
    cols = [f"c{i}" for i in range(n_features)]
    return pd.DataFrame(data, columns=cols)


def test_knn_imputer_mechanics() -> None:
    """The custom KNNImputer must match sklearn's KNNImputer output."""
    X = _create_random_data(random_state=42)

    # Reference implementation from scikit‑learn
    ref = SKLearnKNNImputer(n_neighbors=3, weights="uniform")
    X_ref = ref.fit_transform(X)

    # Custom wrapper
    custom = KNNImputer(n_neighbors=3, weights="uniform")
    X_custom = custom.fit_transform(X)

    # Both results should be NumPy arrays with identical shape
    assert isinstance(X_custom, np.ndarray)
    assert X_custom.shape == X_ref.shape

    # No NaNs should remain
    assert not np.isnan(X_custom).any()

    # Values should be close to the reference implementation
    np.testing.assert_allclose(X_custom, X_ref, rtol=1e-6, atol=1e-8)


def test_distribution_preservation() -> None:
    """Imputed values should follow the empirical distribution of each column."""
    rng = np.random.default_rng(123)

    # Column with a known discrete distribution
    probs = np.array([0.1, 0.3, 0.6])
    values = np.array([0, 1, 2])

    # Cast to float so NaN can be inserted without error
    col = rng.choice(values, size=200, p=probs).astype(float)

    # Introduce missing values uniformly at random
    mask = rng.random(size=col.shape) < 0.25
    col[mask] = np.nan
    df = pd.DataFrame({"cat": col})

    imputer = DistributionPreservingImputer(random_state=123)
    df_imputed = imputer.fit_transform(df)

    # After imputation there should be no NaNs
    assert not df_imputed.isna().any().bool()

    # Compute frequencies of the imputed column
    counts = df_imputed["cat"].value_counts(normalize=True).sort_index()

    # Expected frequencies (original non‑missing part)
    observed = pd.Series(col).dropna()
    exp_counts = observed.value_counts(normalize=True).sort_index()

    # Allow a tolerance of 5 % absolute deviation
    tolerance = 0.05
    for val in values:
        assert abs(counts[val] - exp_counts[val]) <= tolerance

    # Verify that non‑numeric data raise TypeError
    bad_df = pd.DataFrame({"num": [1, 2, np.nan], "cat": ["a", "b", "c"]})
    with pytest.raises(TypeError):
        DistributionPreservingImputer().fit_transform(bad_df)
