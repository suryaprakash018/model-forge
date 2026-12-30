"""Cross‑validation and evaluation utilities for binary classifiers.

The module provides a thin wrapper around :class:`sklearn.model_selection.StratifiedKFold`,
functions to compute ROC‑AUC and precision‑recall metrics, a simple calibration routine
supporting isotonic regression and Platt scaling, and a convenience ``evaluate_model``
function that runs stratified k‑fold CV and aggregates the results.

All functions raise clear ``ValueError`` exceptions for unsupported input shapes or
non‑binary targets. Numerical stability is ensured by clipping probabilities to the
open interval ``(0, 1)`` before applying logarithmic transforms.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from typing import Literal, TypedDict

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


class FoldIndices(TypedDict):
    """Dictionary containing train and test index arrays for a fold."""

    train_idx: np.ndarray
    test_idx: np.ndarray


class StratifiedKFoldCV:
    """Utility class that yields stratified train‑test splits.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds. Must be at least 2.
    shuffle : bool, default False
        Whether to shuffle before splitting.
    random_state : int | np.random.Generator | None, default None
        Seed or random generator for reproducible shuffling.
    """

    def __init__(
        self,
        n_splits: int = 5,
        shuffle: bool = False,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self._cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

    def split(
        self, X: np.ndarray | Iterable, y: np.ndarray | Iterable
    ) -> Generator[FoldIndices, None, None]:
        """Yield train‑test index pairs for each fold.

        Parameters
        ----------
        X : array‑like
            Feature matrix (unused, only shape matters).
        y : array‑like of shape (n_samples,)
            Binary class labels.

        Yields
        ------
        FoldIndices
            Mapping with ``train_idx`` and ``test_idx`` arrays.
        """
        X_arr = np.asarray(X)
        y_arr = np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples")
        if len(np.unique(y_arr)) != 2:
            raise ValueError("StratifiedKFoldCV supports binary classification only")
        for train_idx, test_idx in self._cv.split(X_arr, y_arr):
            yield {"train_idx": train_idx, "test_idx": test_idx}


def _validate_binary(y: np.ndarray) -> None:
    """Ensure ``y`` contains exactly two unique classes."""
    uniq = np.unique(y)
    if uniq.size != 2:
        raise ValueError(f"Binary metrics require exactly two classes, got {uniq.size}")
    if not np.issubdtype(y.dtype, np.integer):
        # Allow boolean or numeric types that can be safely cast.
        y.astype(int, copy=False)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return ROC‑AUC for binary predictions.

    Parameters
    ----------
    y_true : array‑like of shape (n_samples,)
        Ground‑truth binary labels.
    y_score : array‑like of shape (n_samples,)
        Predicted probabilities for the positive class.

    Returns
    -------
    float
        ROC‑AUC. Returns ``np.nan`` if only one class is present in ``y_true``.
    """
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    _validate_binary(y_true_arr)
    if len(np.unique(y_true_arr)) < 2:
        return float("nan")
    # Clip to avoid exact 0/1 probabilities causing undefined logit values later.
    y_score_arr = np.clip(y_score_arr, 1e-15, 1 - 1e-15)
    return float(roc_auc_score(y_true_arr, y_score_arr))


def compute_precision_recall(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute precision‑recall curve for binary predictions.

    Parameters
    ----------
    y_true : array‑like of shape (n_samples,)
        Ground‑truth binary labels.
    y_score : array‑like of shape (n_samples,)
        Predicted probabilities for the positive class.

    Returns
    -------
    tuple
        ``precision``, ``recall`` and ``thresholds`` arrays as defined by
        :func:`sklearn.metrics.precision_recall_curve`.
    """
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    _validate_binary(y_true_arr)
    y_score_arr = np.clip(y_score_arr, 1e-15, 1 - 1e-15)
    precision, recall, thresholds = precision_recall_curve(y_true_arr, y_score_arr)
    return precision, recall, thresholds


def calibrate_predictions(
    y_score: np.ndarray,
    y_true: np.ndarray,
    method: Literal["isotonic", "sigmoid"] = "isotonic",
) -> np.ndarray:
    """Calibrate raw scores to better represent true probabilities.

    Parameters
    ----------
    y_score : array‑like of shape (n_samples,)
        Uncalibrated scores (e.g., output of ``predict_proba`` for class 1).
    y_true : array‑like of shape (n_samples,)
        Ground‑truth binary labels.
    method : {"isotonic", "sigmoid"}, default "isotonic"
        Calibration technique. ``"isotonic"`` uses isotonic regression,
        ``"sigmoid"`` fits a logistic regression (Platt scaling).

    Returns
    -------
    np.ndarray
        Calibrated probabilities, clipped to ``(0, 1)``.
    """
    y_score_arr = np.asarray(y_score, dtype=float)
    y_true_arr = np.asarray(y_true, dtype=int)
    _validate_binary(y_true_arr)
    if y_score_arr.shape[0] != y_true_arr.shape[0]:
        raise ValueError("y_score and y_true must have the same length")

    # If only one class is present, calibration is undefined – return original.
    if len(np.unique(y_true_arr)) < 2:
        return np.clip(y_score_arr, 1e-15, 1 - 1e-15)

    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        calibrated = iso.fit_transform(y_score_arr, y_true_arr)
    elif method == "sigmoid":
        # Platt scaling via logistic regression on a single feature.
        lr = LogisticRegression(solver="lbfgs")
        lr.fit(y_score_arr.reshape(-1, 1), y_true_arr)
        calibrated = lr.predict_proba(y_score_arr.reshape(-1, 1))[:, 1]
    else:
        raise ValueError(f"Unsupported calibration method: {method}")

    return np.clip(calibrated, 1e-15, 1 - 1e-15)


def evaluate_model(
    model: BaseEstimator,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    random_state: int | None = None,
    calibrate: bool = False,
    calibration_method: Literal["isotonic", "sigmoid"] = "isotonic",
) -> dict[str, float]:
    """Perform stratified k‑fold CV and aggregate ROC‑AUC and PR‑AUC metrics.

    Parameters
    ----------
    model : estimator implementing ``fit`` and ``predict_proba``
        The classifier to evaluate.
    X : array‑like of shape (n_samples, n_features)
        Feature matrix.
    y : array‑like of shape (n_samples,)
        Binary target vector.
    cv : int, default 5
        Number of folds.
    random_state : int | None, default None
        Random seed for reproducible splits.
    calibrate : bool, default False
        Whether to calibrate predicted probabilities on each fold.
    calibration_method : {"isotonic", "sigmoid"}, default "isotonic"
        Calibration technique if ``calibrate`` is True.

    Returns
    -------
    dict
        Mapping with keys ``'roc_auc_mean'``, ``'roc_auc_std'``,
        ``'pr_auc_mean'`` and ``'pr_auc_std'``.
    """
    X_arr = np.asarray(X)
    y_arr = np.asarray(y)
    _validate_binary(y_arr)

    splitter = StratifiedKFoldCV(n_splits=cv, shuffle=True, random_state=random_state)

    roc_scores: list[float] = []
    pr_scores: list[float] = []

    for fold in splitter.split(X_arr, y_arr):
        X_train, X_test = X_arr[fold["train_idx"]], X_arr[fold["test_idx"]]
        y_train, y_test = y_arr[fold["train_idx"]], y_arr[fold["test_idx"]]

        est = clone(model)
        est.fit(X_train, y_train)  # noqa: ARG002  (y is used)
        if not hasattr(est, "predict_proba"):
            raise AttributeError("Model must implement predict_proba for evaluation")
        probas = est.predict_proba(X_test)[:, 1]

        if calibrate:
            probas = calibrate_predictions(probas, y_test, method=calibration_method)

        roc = compute_roc_auc(y_test, probas)
        _, recall, _ = compute_precision_recall(y_test, probas)
        pr = float(np.trapz(_, recall))  # AUC of PR curve using trapezoidal rule

        roc_scores.append(roc)
        pr_scores.append(pr)

    results = {
        "roc_auc_mean": float(np.mean(roc_scores)),
        "roc_auc_std": float(np.std(roc_scores, ddof=1)),
        "pr_auc_mean": float(np.mean(pr_scores)),
        "pr_auc_std": float(np.std(pr_scores, ddof=1)),
    }
    return results


__all__ = [
    "StratifiedKFoldCV",
    "compute_roc_auc",
    "compute_precision_recall",
    "calibrate_predictions",
    "evaluate_model",
]
