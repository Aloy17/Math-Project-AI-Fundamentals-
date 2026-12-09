"""Exploratory visualizations for Case Study 60 using Matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.gradient_descent import (
    compute_mse,
    predict,
    standardise_features,
    train_gradient_descent_with_history,
)
from src.linear_algebra import (
    build_feature_matrix,
    build_target_vector,
    solve_normal_equation,
)

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_sales.csv"
DEFAULT_PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"


def save_scatter_plot(
    x,
    y,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> Path:
    """Create and save a formatted scatter plot."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y, alpha=0.65, edgecolors="white", linewidth=0.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_histogram(
    values,
    xlabel: str,
    title: str,
    output_path: Path,
    bins: int = 20,
) -> Path:
    """Create and save a formatted histogram."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(values, bins=bins, edgecolor="black", alpha=0.75)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Frequency (Days)", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_exploratory_plots(
    csv_path: Path = DEFAULT_DATA_PATH,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
) -> list[Path]:
    """Generate and save all Step 2 scatter plots and histograms."""
    df = pd.read_csv(csv_path)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = [
        save_scatter_plot(
            df["footfall"],
            df["sales_thousand"],
            xlabel="Daily Footfall (Customers / day)",
            ylabel="Daily Sales (Rs. thousand)",
            title="Daily Footfall vs Daily Sales",
            output_path=plots_dir / "scatter_footfall_vs_sales.png",
        ),
        save_scatter_plot(
            df["discount_percent"],
            df["sales_thousand"],
            xlabel="Daily Discount (%)",
            ylabel="Daily Sales (Rs. thousand)",
            title="Daily Discount Percentage vs Daily Sales",
            output_path=plots_dir / "scatter_discount_vs_sales.png",
        ),
        save_scatter_plot(
            df["footfall"],
            df["discount_percent"],
            xlabel="Daily Footfall (Customers / day)",
            ylabel="Daily Discount (%)",
            title="Daily Footfall vs Daily Discount Percentage",
            output_path=plots_dir / "scatter_footfall_vs_discount.png",
        ),
        save_histogram(
            df["footfall"],
            xlabel="Daily Footfall (Customers / day)",
            title="Distribution of Daily Footfall",
            output_path=plots_dir / "hist_footfall.png",
        ),
        save_histogram(
            df["discount_percent"],
            xlabel="Daily Discount (%)",
            title="Distribution of Daily Discount Percentage",
            output_path=plots_dir / "hist_discount_percent.png",
        ),
        save_histogram(
            df["sales_thousand"],
            xlabel="Daily Sales (Rs. thousand)",
            title="Distribution of Daily Sales",
            output_path=plots_dir / "hist_sales_thousand.png",
        ),
    ]
    return saved_paths


def plot_feature_standardisation_effect(
    X_raw: np.ndarray,
    X_scaled: np.ndarray,
    output_path: Path = DEFAULT_PLOTS_DIR / "feature_standardisation_effect.png",
) -> Path:
    """Plot original vs standardised footfall and discount clouds side by side."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(X_raw[:, 1], X_raw[:, 2], alpha=0.65, edgecolors="white", linewidth=0.5)
    axes[0].set_title("Original Feature Scale", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Daily Footfall (Customers / day)", fontsize=10)
    axes[0].set_ylabel("Daily Discount (%)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].scatter(X_scaled[:, 1], X_scaled[:, 2], alpha=0.65, edgecolors="white", linewidth=0.5)
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[1].axvline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_title("Standardised Feature Scale (Mean=0, Std=1)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Standardised Footfall (z-score)", fontsize=10)
    axes[1].set_ylabel("Standardised Discount (z-score)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        "Geometric Effect of Feature Standardisation (Same 365 Observations)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def compute_loss_surface_grid(
    X_scaled: np.ndarray,
    y: np.ndarray,
    fixed_w0: float,
    w1_values: np.ndarray,
    w2_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a 2D MSE loss grid over (w1, w2) with intercept fixed at fixed_w0."""
    W1, W2 = np.meshgrid(w1_values, w2_values)
    loss_grid = np.zeros_like(W1, dtype=float)

    for i in range(W1.shape[0]):
        for j in range(W1.shape[1]):
            weights = np.array([fixed_w0, W1[i, j], W2[i, j]], dtype=float)
            loss_grid[i, j] = compute_mse(y, predict(X_scaled, weights))

    return W1, W2, loss_grid


def plot_loss_surface_and_contour(
    W1: np.ndarray,
    W2: np.ndarray,
    loss_grid: np.ndarray,
    weight_history: np.ndarray,
    fixed_w0: float,
    surface_path: Path = DEFAULT_PLOTS_DIR / "loss_surface.png",
    contour_path: Path = DEFAULT_PLOTS_DIR / "loss_contour_gradient_path.png",
) -> tuple[Path, Path]:
    """Save 3D loss surface and 2D contour plot with Gradient Descent trajectory."""
    surface_path = Path(surface_path)
    contour_path = Path(contour_path)
    surface_path.parent.mkdir(parents=True, exist_ok=True)
    contour_path.parent.mkdir(parents=True, exist_ok=True)

    fig_3d = plt.figure(figsize=(9, 6))
    ax_3d = fig_3d.add_subplot(111, projection="3d")
    surf = ax_3d.plot_surface(W1, W2, loss_grid, cmap="viridis", alpha=0.85, edgecolor="none")
    ax_3d.set_title(
        f"MSE Loss Surface (2D Slice at Final w0' = {fixed_w0:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    ax_3d.set_xlabel("Standardised Footfall Weight (w1')", fontsize=10)
    ax_3d.set_ylabel("Standardised Discount Weight (w2')", fontsize=10)
    ax_3d.set_zlabel("MSE Loss", fontsize=10)
    fig_3d.colorbar(surf, shrink=0.55, aspect=12, label="MSE")
    fig_3d.tight_layout()
    fig_3d.savefig(surface_path, dpi=150)
    plt.close(fig_3d)

    fig_2d, ax_2d = plt.subplots(figsize=(8, 6))
    contour_filled = ax_2d.contourf(W1, W2, loss_grid, levels=25, cmap="viridis", alpha=0.8)
    ax_2d.contour(W1, W2, loss_grid, levels=15, colors="white", linewidths=0.6, alpha=0.7)
    fig_2d.colorbar(contour_filled, ax=ax_2d, label="MSE (at final w0')")

    w1_traj = weight_history[:, 1]
    w2_traj = weight_history[:, 2]
    ax_2d.plot(w1_traj, w2_traj, color="red", linewidth=2, label="Gradient Descent Path")
    ax_2d.scatter(
        w1_traj[0], w2_traj[0], color="yellow", edgecolor="black", s=80, zorder=5, label="Start (0, 0)"
    )
    ax_2d.scatter(
        w1_traj[-1],
        w2_traj[-1],
        color="red",
        edgecolor="white",
        s=90,
        zorder=5,
        label=f"Final ({w1_traj[-1]:.2f}, {w2_traj[-1]:.2f})",
    )
    ax_2d.set_title(
        f"MSE Contour Plot with GD Trajectory (2D Slice at Final w0' = {fixed_w0:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    ax_2d.set_xlabel("Standardised Footfall Weight (w1')", fontsize=10)
    ax_2d.set_ylabel("Standardised Discount Weight (w2')", fontsize=10)
    ax_2d.legend()
    fig_2d.tight_layout()
    fig_2d.savefig(contour_path, dpi=150)
    plt.close(fig_2d)

    return surface_path, contour_path


def compute_fitted_slice(
    x_values: np.ndarray,
    fixed_other_mean: float,
    weights: np.ndarray,
    vary_feature: str,
) -> np.ndarray:
    """Compute fitted MLR predictions varying one feature while holding the other at its mean."""
    w0, w1, w2 = weights
    if vary_feature == "footfall":
        return w0 + w1 * x_values + w2 * fixed_other_mean
    if vary_feature == "discount":
        return w0 + w1 * fixed_other_mean + w2 * x_values
    raise ValueError("vary_feature must be 'footfall' or 'discount'.")


def plot_fitted_relationships(
    df: pd.DataFrame,
    ne_weights: np.ndarray,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
) -> tuple[Path, Path]:
    """Plot scatter observations overlaid with MLR slices holding the other feature at its mean."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    mean_footfall = float(np.mean(df["footfall"].to_numpy(dtype=float)))
    mean_discount = float(np.mean(df["discount_percent"].to_numpy(dtype=float)))

    footfall_path = plots_dir / "footfall_vs_sales_fitted.png"
    x_footfall = np.linspace(df["footfall"].min(), df["footfall"].max(), 200)
    y_footfall_slice = compute_fitted_slice(x_footfall, mean_discount, ne_weights, "footfall")

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.scatter(df["footfall"], df["sales_thousand"], alpha=0.6, edgecolors="white", linewidth=0.5, label="Observed Sales")
    ax1.plot(
        x_footfall,
        y_footfall_slice,
        color="red",
        linewidth=2.2,
        label=f"MLR Slice (Discount fixed at mean = {mean_discount:.2f}%)",
    )
    ax1.set_title("Footfall vs Daily Sales (Multiple Regression Slice)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Daily Footfall (Customers / day)", fontsize=10)
    ax1.set_ylabel("Daily Sales (Rs. thousand)", fontsize=10)
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.4)
    fig1.tight_layout()
    fig1.savefig(footfall_path, dpi=150)
    plt.close(fig1)

    discount_path = plots_dir / "discount_vs_sales_fitted.png"
    x_discount = np.linspace(df["discount_percent"].min(), df["discount_percent"].max(), 200)
    y_discount_slice = compute_fitted_slice(x_discount, mean_footfall, ne_weights, "discount")

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(df["discount_percent"], df["sales_thousand"], alpha=0.6, edgecolors="white", linewidth=0.5, label="Observed Sales")
    ax2.plot(
        x_discount,
        y_discount_slice,
        color="red",
        linewidth=2.2,
        label=f"MLR Slice (Footfall fixed at mean = {mean_footfall:.2f})",
    )
    ax2.set_title("Discount Percentage vs Daily Sales (Multiple Regression Slice)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Daily Discount (%)", fontsize=10)
    ax2.set_ylabel("Daily Sales (Rs. thousand)", fontsize=10)
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.4)
    fig2.tight_layout()
    fig2.savefig(discount_path, dpi=150)
    plt.close(fig2)

    return footfall_path, discount_path


def generate_mathematical_visualizations(
    csv_path: Path = DEFAULT_DATA_PATH,
    plots_dir: Path = DEFAULT_PLOTS_DIR,
) -> dict[str, Path]:
    """Generate all Step 6 mathematical visualizations."""
    df = pd.read_csv(csv_path)
    X_raw = build_feature_matrix(df)
    y = build_target_vector(df)
    X_scaled, _, _ = standardise_features(X_raw)

    ne_weights = solve_normal_equation(X_raw, y)
    scaled_weights, _, weight_history = train_gradient_descent_with_history(X_scaled, y)
    fixed_w0 = float(scaled_weights[0])

    w1_vals = np.linspace(float(np.min(weight_history[:, 1])) - 2.0, float(np.max(weight_history[:, 1])) + 2.0, 60)
    w2_vals = np.linspace(float(np.min(weight_history[:, 2])) - 2.0, float(np.max(weight_history[:, 2])) + 2.0, 60)
    W1, W2, loss_grid = compute_loss_surface_grid(X_scaled, y, fixed_w0, w1_vals, w2_vals)

    plots_dir = Path(plots_dir)
    std_path = plot_feature_standardisation_effect(
        X_raw, X_scaled, output_path=plots_dir / "feature_standardisation_effect.png"
    )
    surface_path, contour_path = plot_loss_surface_and_contour(
        W1,
        W2,
        loss_grid,
        weight_history,
        fixed_w0,
        surface_path=plots_dir / "loss_surface.png",
        contour_path=plots_dir / "loss_contour_gradient_path.png",
    )
    footfall_fitted_path, discount_fitted_path = plot_fitted_relationships(
        df, ne_weights, plots_dir=plots_dir
    )

    return {
        "feature_standardisation_effect": std_path,
        "loss_surface": surface_path,
        "loss_contour_gradient_path": contour_path,
        "footfall_vs_sales_fitted": footfall_fitted_path,
        "discount_vs_sales_fitted": discount_fitted_path,
    }


if __name__ == "__main__":
    exploratory_paths = generate_exploratory_plots()
    for path in exploratory_paths:
        print(f"Saved plot: {path}")
    math_paths = generate_mathematical_visualizations()
    for name, path in math_paths.items():
        print(f"Saved {name}: {path}")
