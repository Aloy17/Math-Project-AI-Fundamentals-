"""Linear algebra operations and Normal Equation solver for Multiple Linear Regression."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_sales.csv"


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Construct the feature matrix X with a leading bias column of ones."""
    num_rows = len(df)
    bias = np.ones((num_rows, 1), dtype=float)
    features = df[["footfall", "discount_percent"]].to_numpy(dtype=float)
    return np.hstack([bias, features])


def build_target_vector(df: pd.DataFrame) -> np.ndarray:
    """Construct the 1D target vector y from sales_thousand."""
    return df["sales_thousand"].to_numpy(dtype=float)


def compute_transpose(matrix: np.ndarray) -> np.ndarray:
    """Return the transpose of a matrix."""
    return matrix.T


def compute_xtx(X: np.ndarray) -> np.ndarray:
    """Calculate X transpose multiplied by X."""
    X_T = compute_transpose(X)
    return X_T @ X


def compute_xty(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Calculate X transpose multiplied by y."""
    X_T = compute_transpose(X)
    return X_T @ y


def compute_determinant(matrix: np.ndarray) -> float:
    """Calculate the determinant of a square matrix."""
    return float(np.linalg.det(matrix))


def compute_rank(matrix: np.ndarray) -> int:
    """Calculate the rank of a matrix."""
    return int(np.linalg.matrix_rank(matrix))


def solve_normal_equation(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (X^T X) w = X^T y using numpy.linalg.solve without explicit inversion."""
    xtx = compute_xtx(X)
    xty = compute_xty(X, y)

    rank = compute_rank(xtx)
    det = compute_determinant(xtx)
    if rank < xtx.shape[0] or np.isclose(det, 0.0):
        raise ValueError(
            f"X^T X is singular (rank={rank}, det={det:.4e}); cannot compute unique weights."
        )

    try:
        weights = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Failed to solve Normal Equation because X^T X is singular.") from exc

    return weights


def run_normal_equation_analysis(csv_path: Path = DEFAULT_DATA_PATH) -> dict:
    """Load the dataset and compute all Normal Equation matrices and weights."""
    df = pd.read_csv(csv_path)
    X = build_feature_matrix(df)
    y = build_target_vector(df)
    xtx = compute_xtx(X)
    xty = compute_xty(X, y)
    determinant = compute_determinant(xtx)
    rank = compute_rank(xtx)
    weights = solve_normal_equation(X, y)

    return {
        "X": X,
        "y": y,
        "xtx": xtx,
        "xty": xty,
        "determinant": determinant,
        "rank": rank,
        "weights": weights,
    }


def print_normal_equation_report(results: dict) -> None:
    """Print matrix shapes, diagnostics, weights, and the regression equation."""
    X = results["X"]
    y = results["y"]
    xtx = results["xtx"]
    xty = results["xty"]
    w0, w1, w2 = results["weights"]

    print(f"Shape of X: {X.shape}")
    print(f"Shape of y: {y.shape}")
    print("\nX^T @ X:")
    print(np.array2string(xtx, precision=4, suppress_small=False))
    print(f"\nDeterminant of X^T @ X: {results['determinant']:.4e}")
    print(f"Rank of X^T @ X: {results['rank']}")
    print("\nX^T @ y:")
    print(np.array2string(xty, precision=4, suppress_small=False))
    print("\n=== Regression Weights (Normal Equation) ===")
    print(f"Intercept (w0):            {w0:.6f}")
    print(f"Footfall coeff (w1):       {w1:.6f}")
    print(f"Discount coeff (w2):       {w2:.6f}")
    print("\n=== Real-World Regression Equation ===")
    print(
        f"Predicted sales (Rs. thousand) = {w0:.4f} + ({w1:.4f} * footfall) "
        f"+ ({w2:.4f} * discount percentage)"
    )


if __name__ == "__main__":
    output = run_normal_equation_analysis()
    print_normal_equation_report(output)
