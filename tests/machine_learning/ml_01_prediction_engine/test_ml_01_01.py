"""Tests for the custom estimator and pipeline helper.

The tests cover:

* Basic fit‑predict workflow of ``CustomEstimator``.
* Validation of hyper‑parameter bounds after optimisation.
* Compatibility of the estimator when assembled inside an ``sklearn`` pipeline
  via ``build_prediction_pipeline``.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.machine_learning.ml_01_prediction_engine.ml_01_01 import (
    CustomEstimator,
    build_prediction_pipeline,
)


@pytest.fixture(scope="module")
def regression_data() -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic regression dataset."""
    X, y = make_regression(
        n_samples=200,
        n_features=5,
        n_informative=5,
        noise=0.1,
        random_state=42,
    )
    return X, y


def test_estimator_fit_predict(regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Fit ``CustomEstimator`` and verify prediction output."""
    X, y = regression_data
    param_space = {"alpha": (0.01, 5.0)}  # Ridge regularisation strength

    est = CustomEstimator(
        base_estimator=Ridge(),
        param_space=param_space,
        n_iter=5,
        random_state=0,
    )
    # Fit should succeed and create ``best_estimator_``.
    fitted = est.fit(X, y)
    assert isinstance(fitted, CustomEstimator)
    assert hasattr(fitted, "best_estimator_")
    # Parameters must lie inside the search space.
    for name, (low, high) in param_space.items():
        value = getattr(fitted.best_estimator_, name)
        assert low <= value <= high, f"{name} out of bounds: {value}"
    # Predict returns a 1‑d array of correct length and finite values.
    preds = est.predict(X)
    assert preds.shape == (X.shape[0],)
    assert np.all(np.isfinite(preds))


def test_estimator_invalid_configuration() -> None:
    """Validate error handling for missing ``param_space`` and small ``n_iter``."""
    X = np.ones((2, 1))
    y = np.zeros(2)

    # Missing param_space should raise.
    est_missing = CustomEstimator(base_estimator=Ridge(), n_iter=5, random_state=1)
    with pytest.raises(ValueError, match="param_space must be supplied"):
        est_missing.fit(X, y)

    # n_iter < 2 should raise.
    est_small = CustomEstimator(
        base_estimator=Ridge(),
        param_space={"alpha": (0.1, 1.0)},
        n_iter=1,
        random_state=1,
    )
    with pytest.raises(ValueError, match="n_iter must be at least 2"):
        est_small.fit(X, y)


def test_pipeline_compatibility(regression_data: tuple[np.ndarray, np.ndarray]) -> None:
    """Check that ``build_prediction_pipeline`` creates a functional pipeline."""
    X, y = regression_data
    param_space = {"alpha": (0.1, 2.0)}

    pipeline: Pipeline = build_prediction_pipeline(
        base_estimator=Ridge(),
        param_space=param_space,
        n_iter=4,
        random_state=123,
        use_scaler=True,
    )
    # The pipeline must have the expected steps.
    expected_steps = ["scaler", "estimator"]
    assert list(pipeline.named_steps) == expected_steps

    # Fit the pipeline and predict.
    pipeline.fit(X, y)
    preds = pipeline.predict(X)
    assert preds.shape == (X.shape[0],)
    assert np.all(np.isfinite(preds))

    # Ensure the inner estimator respects the hyper‑parameter bounds.
    inner_est = pipeline.named_steps["estimator"]
    for name, (low, high) in param_space.items():
        value = getattr(inner_est.best_estimator_, name)
        assert low <= value <= high, f"{name} out of bounds in pipeline: {value}"
