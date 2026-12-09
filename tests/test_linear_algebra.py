"""Tests for linear algebra operations and Normal Equation solver."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.linear_algebra import (
    DEFAULT_DATA_PATH,
    build_feature_matrix,
    build_target_vector,
    compute_determinant,
    compute_rank,
    compute_xtx,
    run_normal_equation_analysis,
    solve_normal_equation,
)


def test_feature_matrix_shape_and_columns():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    X = build_feature_matrix(df)
    y = build_target_vector(df)

    assert X.shape == (365, 3)
    assert y.shape == (365,)
    assert np.all(X[:, 0] == 1.0)
    np.testing.assert_allclose(X[:, 1], df["footfall"].to_numpy(dtype=float))
    np.testing.assert_allclose(X[:, 2], df["discount_percent"].to_numpy(dtype=float))


def test_xtx_properties_on_retail_dataset():
    results = run_normal_equation_analysis()
    xtx = results["xtx"]

    assert xtx.shape == (3, 3)
    np.testing.assert_allclose(xtx, xtx.T)
    assert results["rank"] == 3
    assert results["determinant"] > 0.0
    assert np.all(np.isfinite(results["weights"]))


def test_normal_equation_matches_known_least_squares_solution():
    # Exact plane y = 2 + 3*x1 + 5*x2 on 4 non-collinear points
    X = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    y = np.array([2.0, 5.0, 7.0, 10.0])

    weights = solve_normal_equation(X, y)
    np.testing.assert_allclose(weights, np.array([2.0, 3.0, 5.0]), atol=1e-10)


def test_normal_equation_rejects_singular_matrix():
    # Third column is 2 * second column -> linearly dependent -> singular X^T X
    X = np.array(
        [
            [1.0, 1.0, 2.0],
            [1.0, 2.0, 4.0],
            [1.0, 3.0, 6.0],
        ]
    )
    y = np.array([1.0, 2.0, 3.0])

    assert compute_rank(compute_xtx(X)) < 3
    assert np.isclose(compute_determinant(compute_xtx(X)), 0.0)
    with pytest.raises(ValueError, match="singular"):
        solve_normal_equation(X, y)
