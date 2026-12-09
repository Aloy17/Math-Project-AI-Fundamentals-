"""Unit tests for model evaluation, R-squared, and residual diagnostics."""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (
    calculate_r2,
    calculate_residual_statistics,
    calculate_residuals,
    evaluate_models,
)
from src.gradient_descent import compute_mse


def test_mse_and_r2_known_example():
    y_true = np.array([2.0, 4.0, 6.0, 8.0])
    y_pred = np.array([2.0, 5.0, 5.0, 8.0])
    # Squared errors: 0 + 1 + 1 + 0 = 2 -> MSE = 0.5
    # Mean(y_true) = 5 -> SS_tot = 9 + 1 + 1 + 9 = 20 -> R2 = 1 - 2/20 = 0.9
    assert compute_mse(y_true, y_pred) == pytest.approx(0.5)
    assert calculate_r2(y_true, y_pred) == pytest.approx(0.9)
    assert calculate_r2(y_true, y_true) == pytest.approx(1.0)


def test_r2_raises_on_zero_target_variance():
    y_true = np.array([5.0, 5.0, 5.0, 5.0])
    y_pred = np.array([4.0, 5.0, 6.0, 5.0])
    with pytest.raises(ValueError, match="zero variance"):
        calculate_r2(y_true, y_pred)


def test_calculate_residuals():
    y_true = np.array([10.0, 15.0, 20.0])
    y_pred = np.array([11.0, 13.0, 20.0])
    np.testing.assert_allclose(calculate_residuals(y_true, y_pred), np.array([-1.0, 2.0, 0.0]))


def test_residual_statistics_known_symmetric_example():
    residuals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    stats = calculate_residual_statistics(residuals)
    assert stats["mean"] == pytest.approx(0.0)
    assert stats["std"] == pytest.approx(np.sqrt(2.5))
    assert stats["skewness"] == pytest.approx(0.0)
    # Pop std = sqrt(2); standardised = [-sqrt(2), -1/sqrt(2), 0, 1/sqrt(2), sqrt(2)]
    # Fourth powers: [4, 0.25, 0, 0.25, 4] -> mean = 8.5 / 5 = 1.7
    assert stats["kurtosis"] == pytest.approx(1.7)


def test_evaluate_models_on_dataset(tmp_path):
    results = evaluate_models(plots_dir=tmp_path)
    ne = results["normal_equation"]
    gd = results["gradient_descent"]

    assert ne["epochs"] == "N/A"
    assert isinstance(gd["epochs"], int) and gd["epochs"] > 0
    assert ne["mse"] == pytest.approx(gd["mse"], rel=1e-4)
    assert ne["r2"] == pytest.approx(gd["r2"], rel=1e-4)
    assert 0.0 < ne["r2"] < 1.0
    assert results["plots"]["residuals_vs_predicted"].exists()
    assert results["plots"]["residual_distribution"].exists()
