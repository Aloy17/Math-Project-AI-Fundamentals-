"""Descriptive statistics, covariance, and correlation using NumPy."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_sales.csv"


def _to_float_array(values) -> np.ndarray:
    """Convert input sequence to a 1D float NumPy array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Input must be a non-empty 1D sequence.")
    return arr


def calculate_mean(values) -> float:
    """Calculate the arithmetic mean of a 1D sequence."""
    arr = _to_float_array(values)
    return float(np.sum(arr) / arr.size)


def calculate_variance(values) -> float:
    """Calculate the sample variance using (n - 1) in the denominator."""
    arr = _to_float_array(values)
    if arr.size < 2:
        raise ValueError("At least two observations are required for sample variance.")
    mean = calculate_mean(arr)
    squared_diffs = (arr - mean) ** 2
    return float(np.sum(squared_diffs) / (arr.size - 1))


def calculate_covariance(x, y) -> float:
    """Calculate the sample covariance between two equal-length 1D sequences."""
    x_arr = _to_float_array(x)
    y_arr = _to_float_array(y)
    if x_arr.size != y_arr.size:
        raise ValueError("Both inputs must have the same number of observations.")
    if x_arr.size < 2:
        raise ValueError("At least two observations are required for sample covariance.")

    mean_x = calculate_mean(x_arr)
    mean_y = calculate_mean(y_arr)
    return float(np.sum((x_arr - mean_x) * (y_arr - mean_y)) / (x_arr.size - 1))


def calculate_correlation(x, y) -> float:
    """Calculate the Pearson correlation coefficient between two 1D sequences."""
    cov = calculate_covariance(x, y)
    std_x = float(np.sqrt(calculate_variance(x)))
    std_y = float(np.sqrt(calculate_variance(y)))
    if std_x == 0.0 or std_y == 0.0:
        raise ValueError("Correlation is undefined when standard deviation is zero.")
    return float(cov / (std_x * std_y))


def analyze_retail_sales(csv_path: Path = DEFAULT_DATA_PATH) -> dict:
    """Compute summary statistics and pairwise relationships for the dataset."""
    df = pd.read_csv(csv_path)

    variables = ["footfall", "discount_percent", "sales_thousand"]
    univariate = {
        col: {
            "mean": calculate_mean(df[col].to_numpy()),
            "variance": calculate_variance(df[col].to_numpy()),
        }
        for col in variables
    }

    pairs = [
        ("footfall", "sales_thousand"),
        ("discount_percent", "sales_thousand"),
        ("footfall", "discount_percent"),
    ]
    pairwise = {
        f"{x_col} vs {y_col}": {
            "covariance": calculate_covariance(df[x_col].to_numpy(), df[y_col].to_numpy()),
            "correlation": calculate_correlation(df[x_col].to_numpy(), df[y_col].to_numpy()),
        }
        for x_col, y_col in pairs
    }

    return {"univariate": univariate, "pairwise": pairwise}


def print_analysis_report(results: dict) -> None:
    """Print a readable summary table of descriptive and pairwise statistics."""
    print("=== Univariate Statistics (Sample Variance, ddof=1) ===")
    print(f"{'Variable':<20} {'Mean':>12} {'Variance':>14}")
    for name, stats in results["univariate"].items():
        print(f"{name:<20} {stats['mean']:>12.4f} {stats['variance']:>14.4f}")

    print("\n=== Pairwise Relationships (Sample Covariance & Correlation) ===")
    print(f"{'Variable Pair':<36} {'Covariance':>14} {'Correlation':>14}")
    for pair_name, stats in results["pairwise"].items():
        print(f"{pair_name:<36} {stats['covariance']:>14.4f} {stats['correlation']:>14.4f}")


if __name__ == "__main__":
    summary = analyze_retail_sales()
    print_analysis_report(summary)
