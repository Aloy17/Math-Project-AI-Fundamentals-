"""Unit tests for manual Gradient Descent implementation."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.gradient_descent import (
    compute_gradients,
    compute_mse,
    convert_weights_to_original_scale,
    predict,
    run_gradient_descent_analysis,
    standardise_features,
    train_gradient_descent,
    update_weights,
)
from src.linear_algebra import DEFAULT_DATA_PATH, build_feature_matrix


def test_standardise_features_zero_mean_unit_std_and_bias_unchanged():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    X = build_feature_matrix(df)
    X_scaled, means, stds = standardise_features(X)

    assert X_scaled.shape == X.shape
    np.testing.assert_allclose(X_scaled[:, 0], 1.0)
    np.testing.assert_allclose(np.mean(X_scaled[:, 1:], axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(X_scaled[:, 1:], axis=0), 1.0, atol=1e-12)
    assert np.all(stds > 0.0)
    assert means.shape == (2,)


def test_standardise_features_rejects_zero_std():
    X = np.array([[1.0, 5.0, 10.0], [1.0, 5.0, 20.0]])
    with pytest.raises(ValueError, match="zero standard deviation"):
        standardise_features(X)


def test_predict_dimensions():
    X = np.array([[1.0, 2.0, 3.0], [1.0, 4.0, 5.0], [1.0, 6.0, 7.0]])
    weights = np.array([1.0, 2.0, 3.0])
    preds = predict(X, weights)

    assert preds.shape == (3,)
    np.testing.assert_allclose(preds, np.array([14.0, 24.0, 34.0]))


def test_compute_mse_known_example():
    y_true = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred = np.array([2.5, 0.0, 2.0, 8.0])
    # Squared errors: 0.25 + 0.25 + 0.0 + 1.0 = 1.5; MSE = 1.5 / 4 = 0.375
    assert compute_mse(y_true, y_pred) == pytest.approx(0.375)


def test_compute_gradients_known_example():
    X = np.array([[1.0, 2.0, 0.0], [1.0, 4.0, 1.0]])
    y = np.array([3.0, 7.0])
    weights = np.zeros(3)
    # errors = [0 - 3, 0 - 7] = [-3, -7]
    # grad = (2/2) * X^T @ [-3, -7] = [-10, -34, -7]
    grads = compute_gradients(X, y, weights)
    np.testing.assert_allclose(grads, np.array([-10.0, -34.0, -7.0]))


def test_single_weight_update_step():
    weights = np.array([1.0, 2.0, 3.0])
    gradients = np.array([0.5, -1.0, 2.0])
    updated = update_weights(weights, gradients, learning_rate=0.1)
    np.testing.assert_allclose(updated, np.array([0.95, 2.1, 2.8]))


def test_training_loss_decreases_and_weights_converge_to_normal_equation(tmp_path):
    plot_path = tmp_path / "loss.png"
    results = run_gradient_descent_analysis(loss_plot_path=plot_path)

    assert results["final_mse"] < results["initial_mse"] * 0.05
    assert np.all(np.isfinite(results["gd_weights"]))
    assert plot_path.exists()
    np.testing.assert_allclose(
        results["gd_weights"],
        results["normal_eq_weights"],
        rtol=1e-4,
        atol=1e-4,
    )
