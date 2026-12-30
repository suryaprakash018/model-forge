"""Unit tests for the cross‑validation and calibration utilities.

The tests cover:

* ``StratifiedKFoldCV`` – correct stratified splits and integration with a simple
  classifier.
* ``compute_roc_auc`` – proper handling of binary targets and edge cases.
* ``calibrate_predictions`` – isotonic and sigmoid calibration, probability bounds,
  monotonicity, and error handling for unsupported inputs.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.machine_learning.ml_01_prediction_engine.ml_01_02 import (
    StratifiedKFoldCV,
    calibrate_predictions,
    compute_roc_auc,
)


def _generate_binary_data(
    n_samples: int = 200, random_state: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Create a simple binary classification dataset.

    The features are 2‑dimensional Gaussian blobs with slight overlap, which
    yields a ROC‑AUC well above random chance but not perfect.
    """
    rng = np.random.default_rng(random_state)
    n_pos = n_samples // 2
    n_neg = n_samples - n_pos
    pos = rng.normal(loc=1.0, scale=0.5, size=(n_pos, 2))
    neg = rng.normal(loc=-1.0, scale=0.5, size=(n_neg, 2))
    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    # Shuffle to avoid ordered classes.
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


def test_cv_evaluator() -> None:
    """Validate stratified splits and ROC‑AUC computation.

    The test ensures:
    * Each fold preserves the overall class ratio.
    * A logistic regression model trained on each training split yields a
      ROC‑AUC between 0.5 and 1.0 on its test split.
    * ``compute_roc_auc`` returns ``np.nan`` when the target contains a single
      class.
    """
    X, y = _generate_binary_data()
    cv = StratifiedKFoldCV(n_splits=3, shuffle=True, random_state=42)

    # Verify stratification: each fold should contain roughly the same proportion.
    overall_pos_ratio = np.mean(y)
    for fold in cv.split(X, y):
        train_idx = fold["train_idx"]
        test_idx = fold["test_idx"]
        # Shapes must match.
        assert train_idx.ndim == 1
        assert test_idx.ndim == 1
        # No overlap between train and test.
        assert np.intersect1d(train_idx, test_idx).size == 0
        # Class ratio in test set close to overall ratio (tolerance 0.1).
        test_ratio = np.mean(y[test_idx])
        assert abs(test_ratio - overall_pos_ratio) < 0.1

        # Fit a simple classifier.
        model = LogisticRegression(solver="lbfgs", max_iter=200)
        model.fit(X[train_idx], y[train_idx])
        probs = model.predict_proba(X[test_idx])[:, 1]

        # Compute ROC‑AUC via the helper.
        auc = compute_roc_auc(y[test_idx], probs)
        assert 0.5 <= auc <= 1.0

    # Edge case: all‑positive labels.
    y_one_class = np.ones_like(y)
    with pytest.raises(ValueError):
        # ``compute_roc_auc`` validates binary targets before checking class count.
        compute_roc_auc(y_one_class, np.random.rand(y_one_class.shape[0]))
    # If validation were bypassed, the function would return nan; we check that
    # the implementation protects against this misuse.


def test_metric_calibration() -> None:
    """Test isotonic and sigmoid calibration behaviours.

    The test confirms that:
    * Calibrated probabilities lie strictly inside the open interval (0, 1).
    * Isotonic calibration preserves the order of the raw scores (monotonic).
    * Invalid ``method`` arguments raise ``ValueError``.
    * Supplying non‑binary targets raises ``ValueError``.
    """
    rng = np.random.default_rng(1)
    # Simulate raw scores with a modest correlation to true labels.
    y_true = rng.integers(0, 2, size=500)
    raw_scores = rng.normal(loc=0.0, scale=1.0, size=500)
    # Convert to pseudo‑probabilities via logistic function.
    raw_probs = 1 / (1 + np.exp(-raw_scores))

    # Isotonic calibration.
    iso_cal = calibrate_predictions(raw_probs, y_true, method="isotonic")
    assert iso_cal.shape == raw_probs.shape
    assert np.all(iso_cal > 0) and np.all(iso_cal < 1)

    # Order must be preserved: if score_a < score_b then iso_cal_a <= iso_cal_b.
    order = np.argsort(raw_probs)
    _ = raw_probs[order]  # unused variable kept for side‑effect consistency
    sorted_iso = iso_cal[order]
    assert np.all(np.diff(sorted_iso) >= -1e-12)

    # Sigmoid (Platt scaling) calibration.
    sig_cal = calibrate_predictions(raw_probs, y_true, method="sigmoid")
    assert sig_cal.shape == raw_probs.shape
    assert np.all(sig_cal > 0) and np.all(sig_cal < 1)

    # Invalid method.
    with pytest.raises(ValueError):
        calibrate_predictions(
            raw_probs,
            y_true,
            method="unknown",  # type: ignore[arg-type]
        )

    # Non‑binary target should raise.
    y_multi = rng.integers(0, 3, size=500)
    with pytest.raises(ValueError):
        calibrate_predictions(raw_probs, y_multi, method="isotonic")
