"""Tests for the data‑profiling utilities in ``ds_01_03``.

The suite checks:

* Correctness of the statistical summary produced by
  :func:`generate_summary` and :class:`DataProfiler`.
* Behaviour of the normality‑test helper
  :func:`perform_normality_tests`.
* Proper error handling for empty or undersized inputs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats

from src.data_science.ds_01_feature_eng.ds_01_03 import (
    DataProfiler,
    generate_summary,
    perform_normality_tests,
)


def _assert_dict_close(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Assert that numeric values in two dicts are close.

    Non‑numeric entries (e.g. ``int`` counts) are compared for exact equality.
    """
    for key, exp_val in expected.items():
        act_val = actual[key]
        if isinstance(exp_val, (int, bool)):
            assert act_val == exp_val, f"{key} differs: {act_val} != {exp_val}"
        else:
            assert np.isclose(act_val, exp_val, atol=1e-12), (
                f"{key} differs: {act_val:.12f} != {exp_val:.12f}"
            )


def test_profiler_summary() -> None:
    """Validate that the summary matches hand‑computed statistics."""
    data: list[int] = [1, 2, 3, 4, 5]

    # Expected values computed with NumPy / SciPy directly.
    arr = np.asarray(data, dtype=np.float64)
    expected = {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "skewness": float(stats.skew(arr, bias=False, nan_policy="omit")),
        "kurtosis": float(stats.kurtosis(arr, bias=False, fisher=True, nan_policy="omit")),
    }

    # Using the functional API.
    func_summary = generate_summary(data)
    _assert_dict_close(func_summary, expected)

    # Using the class‑based wrapper.
    profiler = DataProfiler().fit(data)
    class_summary = profiler.summary()
    _assert_dict_close(class_summary, expected)


def test_distribution_normality_tests() -> None:
    """Check that normal data passes the Shapiro‑Wilk and Anderson‑Darling tests."""
    rng = np.random.default_rng(42)
    normal_data = rng.normal(loc=0.0, scale=1.0, size=200)

    results = perform_normality_tests(normal_data)

    # Shapiro‑Wilk p‑value should be > 0.05 for a normal sample.
    assert results["shapiro"]["p_value"] > 0.05

    # Anderson‑Darling: statistic must be smaller than the critical value at 5 %.
    anderson = results["anderson"]
    levels = np.array(anderson["significance_levels"])
    crit_vals = np.array(anderson["critical_values"])
    idx_5 = np.where(np.isclose(levels, 5.0))[0]
    assert idx_5.size == 1, "5 % significance level missing from Anderson result"
    assert anderson["statistic"] < crit_vals[idx_5[0]]


def test_generate_summary_empty_raises() -> None:
    """Empty input must raise a ``ValueError``."""
    with pytest.raises(ValueError, match="empty"):
        generate_summary([])


def test_perform_normality_tests_insufficient_data() -> None:
    """Shapiro‑Wilk requires at least three observations."""
    with pytest.raises(ValueError, match="At least 3 non‑NaN observations are required"):
        perform_normality_tests([1.0, 2.0])
