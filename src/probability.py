"""Empirical conditional probability and Bayes' theorem analysis."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_sales.csv"


def classify_high_values(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Classify values >= median as High (True) and return (mask, median_threshold)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Input array must not be empty.")
    threshold = float(np.median(arr))
    return arr >= threshold, threshold


def calculate_empirical_probabilities(footfall: np.ndarray, sales: np.ndarray) -> dict:
    """Compute empirical probabilities and verify Bayes' theorem using median thresholds."""
    footfall_arr = np.asarray(footfall, dtype=float)
    sales_arr = np.asarray(sales, dtype=float)
    if footfall_arr.shape != sales_arr.shape:
        raise ValueError("Footfall and sales arrays must have the same shape.")

    high_footfall, footfall_median = classify_high_values(footfall_arr)
    high_sales, sales_median = classify_high_values(sales_arr)

    p_high_footfall = float(np.mean(high_footfall))
    p_high_sales = float(np.mean(high_sales))
    p_both = float(np.mean(high_footfall & high_sales))

    if p_high_footfall == 0.0 or p_high_sales == 0.0:
        raise ValueError("Conditional probability is undefined when marginal probability is zero.")

    p_high_sales_given_high_footfall = float(p_both / p_high_footfall)
    p_high_footfall_given_high_sales = float(p_both / p_high_sales)

    bayes_rhs = float(
        (p_high_footfall_given_high_sales * p_high_sales) / p_high_footfall
    )

    return {
        "n_observations": int(footfall_arr.size),
        "footfall_median": footfall_median,
        "sales_median": sales_median,
        "p_high_footfall": p_high_footfall,
        "p_high_sales": p_high_sales,
        "p_high_footfall_and_high_sales": p_both,
        "p_high_sales_given_high_footfall": p_high_sales_given_high_footfall,
        "p_high_footfall_given_high_sales": p_high_footfall_given_high_sales,
        "bayes_lhs": p_high_sales_given_high_footfall,
        "bayes_rhs": bayes_rhs,
        "bayes_abs_diff": abs(p_high_sales_given_high_footfall - bayes_rhs),
    }


def run_probability_analysis(csv_path: Path = DEFAULT_DATA_PATH) -> dict:
    """Load the retail sales dataset and run empirical probability & Bayes analysis."""
    df = pd.read_csv(csv_path)
    return calculate_empirical_probabilities(
        df["footfall"].to_numpy(dtype=float),
        df["sales_thousand"].to_numpy(dtype=float),
    )


def print_probability_report(results: dict) -> None:
    """Print empirical probabilities and Bayes' theorem verification."""
    print("=== Empirical Probability & Bayes' Theorem (Median Thresholds) ===")
    print(f"Observations:                  {results['n_observations']}")
    print(f"High Footfall threshold (>=):  {results['footfall_median']:.2f} customers")
    print(f"High Sales threshold (>=):     {results['sales_median']:.2f} Rs. thousand")
    print(f"P(High Footfall):              {results['p_high_footfall']:.6f}")
    print(f"P(High Sales):                 {results['p_high_sales']:.6f}")
    print(f"P(High Footfall AND High Sales): {results['p_high_footfall_and_high_sales']:.6f}")
    print(f"P(High Sales | High Footfall): {results['p_high_sales_given_high_footfall']:.6f}")
    print(f"P(High Footfall | High Sales): {results['p_high_footfall_given_high_sales']:.6f}")
    print("\n=== Bayes' Theorem Verification ===")
    print(f"LHS: P(High Sales | High Footfall) = {results['bayes_lhs']:.6f}")
    print(
        "RHS: P(High Footfall | High Sales) * P(High Sales) / P(High Footfall) = "
        f"{results['bayes_rhs']:.6f}"
    )
    print(f"Absolute Difference: {results['bayes_abs_diff']:.2e}")


if __name__ == "__main__":
    prob_results = run_probability_analysis()
    print_probability_report(prob_results)
