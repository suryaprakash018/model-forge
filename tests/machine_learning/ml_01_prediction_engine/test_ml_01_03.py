"""Unit tests for ``ml_01_03`` – permutation importance and SHAP‑compatible output.

The tests cover:

* Correct shape and basic statistical properties of
  :func:`compute_permutation_importance`.
* Reasonable importance ordering on a synthetic linear problem.
* Correct SHAP‑style output shape, values, and handling of background
  reference vectors.
* Validation of error conditions (negative ``n_repeats`` and malformed
  ``background`` arrays).
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from src.machine_learning.ml_01_prediction_engine.ml_01_03 import (
    PermutationImportanceResult,
    SHAPExplanationResult,
    compute_permutation_importance,
    generate_shap_explanations,
)


def _make_linear_data(
    n_samples: int = 200,
    noise: float = 0.1,
    random_state: int | np.random.Generator = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a simple linear regression problem with three features.

    * ``x0`` is strongly predictive (coefficient 5.0).
    * ``x1`` is weakly predictive (coefficient 0.2).
    * ``x2`` is a constant column (coefficient 0.0).

    Returns
    -------
    X, y
        Feature matrix and target vector.
    """
    rng = (
        np.random.default_rng(random_state)
        if not isinstance(random_state, np.random.Generator)
        else random_state
    )
    x0 = rng.uniform(-1, 1, size=n_samples)
    x1 = rng.uniform(-1, 1, size=n_samples)
    x2 = np.ones(n_samples)  # constant column
    X = np.column_stack([x0, x1, x2])
    y = 5.0 * x0 + 0.2 * x1 + rng.normal(scale=noise, size=n_samples)
    return X, y


def test_permutation_importance() -> None:
    """Permutation importance should rank the strong predictor highest."""
    X, y = _make_linear_data()
    model = LinearRegression().fit(X, y)

    result: PermutationImportanceResult = compute_permutation_importance(
        model=model,
        X=X,
        y=y,
        scoring=r2_score,
        n_repeats=7,
        random_state=42,
    )

    # Basic shape checks
    assert isinstance(result, PermutationImportanceResult)
    assert len(result.feature_names) == X.shape[1]
    assert result.importances_mean.shape == (X.shape[1],)
    assert result.importances_std.shape == (X.shape[1],)

    # Baseline score must equal the R² on the original data
    baseline = r2_score(y, model.predict(X))
    assert np.isclose(result.baseline_score, baseline)

    # Importance ordering: col_0 > col_1 > col_2 (constant column)
    mean_imp = result.importances_mean
    assert mean_imp[0] > mean_imp[1] > mean_imp[2]

    # Standard deviations are non‑negative
    assert np.all(result.importances_std >= 0.0)


def test_permutation_importance_invalid_n_repeats() -> None:
    """Negative ``n_repeats`` must raise a ``ValueError``."""
    X, y = _make_linear_data()
    model = LinearRegression().fit(X, y)

    with pytest.raises(ValueError, match="n_repeats must be a positive integer"):
        compute_permutation_importance(
            model=model,
            X=X,
            y=y,
            scoring=r2_score,
            n_repeats=0,
        )


def test_shap_explanations_basic() -> None:
    """SHAP explanations should match linear model coefficients."""
    X, y = _make_linear_data()
    model = LinearRegression().fit(X, y)

    # Generate explanations using the default (column‑means) background
    result: SHAPExplanationResult = generate_shap_explanations(
        model=model,
        X=X,
    )

    assert isinstance(result, SHAPExplanationResult)
    assert result.shap_values.shape == X.shape

    # Expected background = column means
    bg = X.mean(axis=0)
    expected_val = model.predict(bg.reshape(1, -1))[0]
    assert np.isclose(result.expected_value, expected_val)

    # For a linear model, shap value = coeff * (x_ij - mean_j)
    coeffs = model.coef_
    manual = coeffs * (X - bg)
    np.testing.assert_allclose(result.shap_values, manual, rtol=1e-5, atol=1e-8)


def test_shap_explanations_custom_background() -> None:
    """User‑provided background must be respected and validated."""
    X, y = _make_linear_data()
    model = LinearRegression().fit(X, y)

    # Custom background: zero vector
    custom_bg = np.zeros(X.shape[1])
    result = generate_shap_explanations(model=model, X=X, background=custom_bg)

    # Expected value = prediction at zero vector
    exp_val = model.predict(custom_bg.reshape(1, -1))[0]
    assert np.isclose(result.expected_value, exp_val)

    # Manual computation using the same formula as in the implementation
    manual = model.coef_ * (X - custom_bg)
    np.testing.assert_allclose(result.shap_values, manual, rtol=1e-5, atol=1e-8)


def test_shap_explanations_invalid_background_shape() -> None:
    """Background with wrong shape should raise ``ValueError``."""
    X, y = _make_linear_data()
    model = LinearRegression().fit(X, y)

    bad_bg = np.array([0.0, 1.0])  # only two entries, need three
    with pytest.raises(ValueError, match="background must have shape"):
        generate_shap_explanations(model=model, X=X, background=bad_bg)
