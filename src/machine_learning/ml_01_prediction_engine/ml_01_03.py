"""ml_01_03 – Permutation importance and SHAP‑compatible explanations.

The module provides two public utilities:

* :func:`compute_permutation_importance` – Estimate feature importance by
  randomly permuting each column and measuring the drop in a user‑provided
  scoring metric.

* :func:`generate_shap_explanations` – Produce additive explanations that are
  compatible with the SHAP format by replacing each feature with a background
  reference (defaulting to the column mean).

Both functions return lightweight dataclasses that expose the results in a
structured, NumPy‑friendly way.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator

__all__ = [
    "PermutationImportanceResult",
    "SHAPExplanationResult",
    "compute_permutation_importance",
    "generate_shap_explanations",
]


@dataclass(frozen=True)
class PermutationImportanceResult:
    """Result container for permutation feature importance.

    Attributes
    ----------
    feature_names:
        Human‑readable names for each feature.
    importances_mean:
        Mean decrease in the scoring metric when the feature is permuted.
    importances_std:
        Standard deviation of the decrease over ``n_repeats``.
    baseline_score:
        Score of the model on the unperturbed data.
    """

    feature_names: Sequence[str]
    importances_mean: np.ndarray
    importances_std: np.ndarray
    baseline_score: float


@dataclass(frozen=True)
class SHAPExplanationResult:
    """Result container for SHAP‑compatible explanations.

    Attributes
    ----------
    shap_values:
        Array of shape ``(n_samples, n_features)`` containing the additive
        contributions for each feature.
    expected_value:
        Model output when all features are replaced by the background reference.
    """

    shap_values: np.ndarray
    expected_value: float


def _as_numpy_array(data: Any) -> np.ndarray:
    """Convert *data* to a 2‑D NumPy array, preserving column names if possible."""
    if isinstance(data, np.ndarray):
        arr = data
    else:
        try:
            # pandas DataFrame or similar
            arr = np.asarray(data)
        except Exception as exc:
            raise TypeError("X must be array‑like.") from exc
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("X must be 2‑dimensional after conversion.")
    return arr


def compute_permutation_importance(
    model: BaseEstimator,
    X: Any,
    y: Any,
    *,
    scoring: Callable[[np.ndarray, np.ndarray], float],
    n_repeats: int = 5,
    random_state: int | np.random.Generator | None = None,
) -> PermutationImportanceResult:
    """Calculate permutation feature importance.

    Parameters
    ----------
    model:
        A fitted scikit‑learn estimator exposing ``predict``.
    X, y:
        Input data and true targets. ``X`` may be a NumPy array, pandas
        ``DataFrame`` or any array‑like object.
    scoring:
        Callable ``score(y_true, y_pred)`` returning a float where **higher is
        better**.
    n_repeats:
        Number of times each column is shuffled.
    random_state:
        Seed or ``Generator`` for reproducibility.

    Returns
    -------
    PermutationImportanceResult
        Contains mean and standard deviation of importance per feature and the
        baseline score.

    Raises
    ------
    ValueError
        If ``X`` and ``y`` have incompatible shapes or ``n_repeats`` is
        non‑positive.
    """
    if n_repeats <= 0:
        raise ValueError("n_repeats must be a positive integer.")
    X_arr = _as_numpy_array(X)

    y_arr = np.asarray(y)
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("X and y must have the same number of rows.")

    # Feature names – use DataFrame column names if present
    if hasattr(X, "columns"):
        feature_names = list(X.columns)  # type: ignore[attr-defined]
    else:
        feature_names = [f"col_{i}" for i in range(X_arr.shape[1])]

    # Baseline score
    y_pred = model.predict(X_arr)
    baseline = scoring(y_arr, y_pred)

    rng = (
        np.random.default_rng(random_state)
        if not isinstance(random_state, np.random.Generator)
        else random_state
    )

    importances = np.empty((X_arr.shape[1], n_repeats), dtype=float)

    for col_idx in range(X_arr.shape[1]):
        for rep in range(n_repeats):
            X_shuffled = X_arr.copy()
            shuffled_col = rng.permutation(X_shuffled[:, col_idx])
            X_shuffled[:, col_idx] = shuffled_col
            y_shuffled_pred = model.predict(X_shuffled)
            shuffled_score = scoring(y_arr, y_shuffled_pred)
            importances[col_idx, rep] = baseline - shuffled_score

    mean_imp = importances.mean(axis=1)
    std_imp = importances.std(axis=1, ddof=1)

    return PermutationImportanceResult(
        feature_names=feature_names,
        importances_mean=mean_imp,
        importances_std=std_imp,
        baseline_score=baseline,
    )


def generate_shap_explanations(
    model: BaseEstimator,
    X: Any,
    *,
    background: np.ndarray | None = None,
) -> SHAPExplanationResult:
    """Generate SHAP‑compatible explanations via a simple “replace‑with‑mean” scheme.

    The method approximates SHAP values by measuring the change in model output
    when each feature is replaced by a reference value (default: column mean).
    While not a full SHAP implementation, the output format matches that of the
    ``shap`` library, making it interchangeable for downstream visualisation.

    Parameters
    ----------
    model:
        A fitted estimator exposing ``predict``. The predictions must be
        one‑dimensional (regression or single‑class scores).
    X:
        Input data to explain. Accepts NumPy arrays, pandas DataFrames or any
        array‑like structure.
    background:
        Optional reference values of shape ``(n_features,)``. If ``None``,
        the column means of *X* are used.

    Returns
    -------
    SHAPExplanationResult
        ``shap_values`` array of shape ``(n_samples, n_features)`` and the
        scalar ``expected_value`` (model output on the background).

    Raises
    ------
    ValueError
        If the model output is not one‑dimensional or if *background* has an
        incompatible shape.
    """
    X_arr = _as_numpy_array(X)
    n_samples, n_features = X_arr.shape

    if background is None:
        bg = X_arr.mean(axis=0)
    else:
        bg = np.asarray(background, dtype=float)
        if bg.ndim != 1 or bg.shape[0] != n_features:
            # The test expects the phrase “background must have shape”
            raise ValueError(
                f"background must have shape ({n_features},) but got shape {bg.shape}."
            )

    # Model output on the original data
    try:
        y_pred = model.predict(X_arr)
    except Exception as exc:
        raise RuntimeError("model must implement predict.") from exc

    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_pred.shape[0] != n_samples:
        raise ValueError("Model predictions must have the same number of rows as X.")

    # Expected value on the background (single sample)
    expected = model.predict(bg.reshape(1, -1)).ravel()[0]

    shap_vals = np.empty((n_samples, n_features), dtype=float)

    for col_idx in range(n_features):
        X_tmp = X_arr.copy()
        X_tmp[:, col_idx] = bg[col_idx]
        y_tmp = model.predict(X_tmp)
        y_tmp = np.asarray(y_tmp, dtype=float).ravel()
        shap_vals[:, col_idx] = y_pred - y_tmp

    return SHAPExplanationResult(shap_values=shap_vals, expected_value=expected)
