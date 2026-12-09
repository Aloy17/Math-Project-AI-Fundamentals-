"""Unit tests for Step 6 mathematical visualizations."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.gradient_descent import (
    compute_mse,
    predict,
    standardise_features,
    train_gradient_descent_with_history,
)
from src.linear_algebra import (
    DEFAULT_DATA_PATH,
    build_feature_matrix,
    build_target_vector,
    solve_normal_equation,
)
from src.visualization import (
    compute_fitted_slice,
    compute_loss_surface_grid,
    generate_mathematical_visualizations,
)


def test_standardisation_preserves_observations_and_bias():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    X_raw = build_feature_matrix(df)
    X_scaled, _, _ = standardise_features(X_raw)

    assert X_scaled.shape == X_raw.shape == (365, 3)
    np.testing.assert_allclose(X_scaled[:, 0], 1.0)
    np.testing.assert_allclose(np.mean(X_scaled[:, 1:], axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(X_scaled[:, 1:], axis=0, ddof=0), 1.0, atol=1e-12)


def test_loss_surface_grid_matches_manual_mse():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    X_raw = build_feature_matrix(df)
    y = build_target_vector(df)
    X_scaled, _, _ = standardise_features(X_raw)

    fixed_w0 = 97.5
    w1_vals = np.array([0.0, 10.0])
    w2_vals = np.array([0.0, 12.0])
    W1, W2, grid = compute_loss_surface_grid(X_scaled, y, fixed_w0, w1_vals, w2_vals)

    assert W1.shape == (2, 2)
    assert W2.shape == (2, 2)
    expected_11 = compute_mse(y, predict(X_scaled, np.array([fixed_w0, 10.0, 12.0])))
    assert grid[1, 1] == pytest.approx(expected_11)


def test_gradient_descent_trajectory_matches_start_and_end():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    X_raw = build_feature_matrix(df)
    y = build_target_vector(df)
    X_scaled, _, _ = standardise_features(X_raw)

    final_weights, loss_history, weight_history = train_gradient_descent_with_history(X_scaled, y)
    assert weight_history.shape == (len(loss_history), 3)
    np.testing.assert_allclose(weight_history[0], np.zeros(3))
    np.testing.assert_allclose(weight_history[-1], final_weights, atol=1e-4)


def test_fitted_slice_uses_normal_equation_and_mean_other_predictor():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    X_raw = build_feature_matrix(df)
    y = build_target_vector(df)
    ne_weights = solve_normal_equation(X_raw, y)

    mean_discount = float(np.mean(df["discount_percent"].to_numpy(dtype=float)))
    mean_footfall = float(np.mean(df["footfall"].to_numpy(dtype=float)))

    x_test = np.array([300.0, 500.0])
    y_footfall = compute_fitted_slice(x_test, mean_discount, ne_weights, "footfall")
    expected_footfall = ne_weights[0] + ne_weights[1] * x_test + ne_weights[2] * mean_discount
    np.testing.assert_allclose(y_footfall, expected_footfall)

    d_test = np.array([5.0, 20.0])
    y_discount = compute_fitted_slice(d_test, mean_footfall, ne_weights, "discount")
    expected_discount = ne_weights[0] + ne_weights[1] * mean_footfall + ne_weights[2] * d_test
    np.testing.assert_allclose(y_discount, expected_discount)


def test_all_step6_plots_generated_and_non_empty(tmp_path):
    paths = generate_mathematical_visualizations(plots_dir=tmp_path)
    expected_keys = {
        "feature_standardisation_effect",
        "loss_surface",
        "loss_contour_gradient_path",
        "footfall_vs_sales_fitted",
        "discount_vs_sales_fitted",
    }
    assert set(paths.keys()) == expected_keys
    for path in paths.values():
        assert path.exists()
        assert path.stat().st_size > 0
