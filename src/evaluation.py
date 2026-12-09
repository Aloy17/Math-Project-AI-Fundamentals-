"""Model evaluation, R-squared, and residual diagnostics for Case Study 60."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.gradient_descent import (
    compute_mse,
    predict,
    run_gradient_descent_analysis,
)
from src.linear_algebra import (
    DEFAULT_DATA_PATH,
    build_feature_matrix,
    build_target_vector,
    run_normal_equation_analysis,
)

DEFAULT_PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate the coefficient of determination (R^2)."""
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        raise ValueError("R^2 is undefined when target values have zero variance.")
    return float(1.0 - (ss_res / ss_tot))


def calculate_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Calculate residuals as actual - predicted."""
    return y_true - y_pred


def calculate_residual_statistics(residuals: np.ndarray) -> dict[str, float]:
    """Calculate mean, sample std, skewness, and kurtosis of residuals."""
    arr = np.asarray(residuals, dtype=float)
    if arr.size < 2:
        raise ValueError("At least two residuals are required.")

    mean = float(np.mean(arr))
    sample_std = float(np.std(arr, ddof=1))
    pop_std = float(np.std(arr, ddof=0))
    if pop_std == 0.0:
        raise ValueError("Skewness and kurtosis are undefined when residuals have zero variance.")

    standardised = (arr - mean) / pop_std
    skewness = float(np.mean(standardised**3))
    kurtosis = float(np.mean(standardised**4))
    excess_kurtosis = kurtosis - 3.0

    return {
        "mean": mean,
        "std": sample_std,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "excess_kurtosis": excess_kurtosis,
    }


def plot_residuals_vs_predicted(
    y_pred: np.ndarray,
    residuals: np.ndarray,
    output_path: Path = DEFAULT_PLOTS_DIR / "residuals_vs_predicted.png",
) -> Path:
    """Plot residuals against predicted sales to check for patterns or heteroscedasticity."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, residuals, alpha=0.65, edgecolors="white", linewidth=0.5)
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.5, label="Zero Residual")
    ax.set_title("Residuals vs Predicted Daily Sales", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted Daily Sales (Rs. thousand)", fontsize=10)
    ax.set_ylabel("Residuals (Actual - Predicted, Rs. thousand)", fontsize=10)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_residual_distribution(
    residuals: np.ndarray,
    output_path: Path = DEFAULT_PLOTS_DIR / "residual_distribution.png",
) -> Path:
    """Plot residual histogram overlaid with a fitted Normal distribution curve."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mean = float(np.mean(residuals))
    std = float(np.std(residuals, ddof=1))

    x_grid = np.linspace(float(np.min(residuals)), float(np.max(residuals)), 300)
    normal_pdf = (1.0 / (std * np.sqrt(2.0 * np.pi))) * np.exp(
        -0.5 * ((x_grid - mean) / std) ** 2
    )

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(residuals, bins=20, density=True, edgecolor="black", alpha=0.7, label="Residuals")
    ax.plot(x_grid, normal_pdf, color="red", linewidth=2, label="Fitted Normal Curve")
    ax.set_title("Residual Distribution with Fitted Normal Curve", fontsize=12, fontweight="bold")
    ax.set_xlabel("Residual (Rs. thousand)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def evaluate_models(
    csv_path: Path = DEFAULT_DATA_PATH,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
) -> dict:
    """Evaluate Normal Equation and Gradient Descent models on the same dataset."""
    df = pd.read_csv(csv_path)
    X_raw = build_feature_matrix(df)
    y = build_target_vector(df)

    ne_results = run_normal_equation_analysis(csv_path=csv_path)
    gd_results = run_gradient_descent_analysis(csv_path=csv_path)

    ne_pred = predict(X_raw, ne_results["weights"])
    gd_pred = predict(X_raw, gd_results["gd_weights"])

    ne_residuals = calculate_residuals(y, ne_pred)
    gd_residuals = calculate_residuals(y, gd_pred)

    ne_metrics = {
        "mse": compute_mse(y, ne_pred),
        "r2": calculate_r2(y, ne_pred),
        "epochs": "N/A",
        "residuals": ne_residuals,
        "residual_stats": calculate_residual_statistics(ne_residuals),
    }
    gd_metrics = {
        "mse": compute_mse(y, gd_pred),
        "r2": calculate_r2(y, gd_pred),
        "epochs": gd_results["epochs_completed"],
        "residuals": gd_residuals,
        "residual_stats": calculate_residual_statistics(gd_residuals),
    }

    plots_dir = Path(plots_dir)
    residuals_plot = plot_residuals_vs_predicted(
        ne_pred,
        ne_residuals,
        output_path=plots_dir / "residuals_vs_predicted.png",
    )
    distribution_plot = plot_residual_distribution(
        ne_residuals,
        output_path=plots_dir / "residual_distribution.png",
    )

    return {
        "normal_equation": ne_metrics,
        "gradient_descent": gd_metrics,
        "plots": {
            "residuals_vs_predicted": residuals_plot,
            "residual_distribution": distribution_plot,
        },
    }


def print_evaluation_report(results: dict) -> None:
    """Print model comparison table and residual diagnostic statistics."""
    ne = results["normal_equation"]
    gd = results["gradient_descent"]

    print("=== Model Evaluation Comparison ===")
    print(f"{'Model':<20} {'MSE':>12} {'R^2':>12} {'Epochs':>12}")
    print(f"{'Normal Equation':<20} {ne['mse']:>12.6f} {ne['r2']:>12.6f} {str(ne['epochs']):>12}")
    print(f"{'Gradient Descent':<20} {gd['mse']:>12.6f} {gd['r2']:>12.6f} {str(gd['epochs']):>12}")

    print("\n=== Residual Diagnostics (Normal Equation) ===")
    stats = ne["residual_stats"]
    print(f"Mean:            {stats['mean']:.6f}")
    print(f"Std Dev (ddof=1):{stats['std']:.6f}")
    print(f"Skewness:        {stats['skewness']:.6f}")
    print(f"Kurtosis:        {stats['kurtosis']:.6f} (Excess: {stats['excess_kurtosis']:.6f})")


if __name__ == "__main__":
    eval_results = evaluate_models()
    print_evaluation_report(eval_results)
