"""Unit tests for descriptive statistics, covariance, and correlation."""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.statistics import (
    analyze_retail_sales,
    calculate_correlation,
    calculate_covariance,
    calculate_mean,
    calculate_variance,
)


def test_calculate_mean_known_values():
    values = [2.0, 4.0, 6.0, 8.0]
    assert calculate_mean(values) == pytest.approx(5.0)


def test_calculate_sample_variance_known_values():
    values = [2.0, 4.0, 6.0, 8.0]
    # Deviations from 5: -3, -1, 1, 3 -> sum of squares = 20; 20 / (4 - 1) = 20 / 3
    assert calculate_variance(values) == pytest.approx(20.0 / 3.0)


def test_calculate_sample_covariance_known_values():
    x = [1.0, 2.0, 3.0, 4.0]
    y = [2.0, 4.0, 6.0, 8.0]
    # Sum of products = (-1.5)*(-3) + (-0.5)*(-1) + 0.5*1 + 1.5*3 = 10; 10 / 3
    assert calculate_covariance(x, y) == pytest.approx(10.0 / 3.0)


def test_calculate_correlation_known_values():
    x = [1.0, 2.0, 3.0, 4.0]
    y_pos = [2.0, 4.0, 6.0, 8.0]
    y_neg = [8.0, 6.0, 4.0, 2.0]
    assert calculate_correlation(x, y_pos) == pytest.approx(1.0)
    assert calculate_correlation(x, y_neg) == pytest.approx(-1.0)


def test_correlation_bounds_on_general_data():
    x = [10.0, 22.0, 15.0, 30.0, 25.0]
    y = [5.0, 9.0, 7.0, 14.0, 11.0]
    corr = calculate_correlation(x, y)
    assert -1.0 <= corr <= 1.0


def test_retail_sales_statistics_are_finite_and_valid():
    results = analyze_retail_sales()

    for stats in results["univariate"].values():
        assert np.isfinite(stats["mean"])
        assert np.isfinite(stats["variance"])
        assert stats["variance"] > 0

    for stats in results["pairwise"].values():
        assert np.isfinite(stats["covariance"])
        assert np.isfinite(stats["correlation"])
        assert -1.0 <= stats["correlation"] <= 1.0
