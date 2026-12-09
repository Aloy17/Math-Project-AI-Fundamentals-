"""Manual Gradient Descent implementation for Multiple Linear Regression."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.linear_algebra import (
    DEFAULT_DATA_PATH,
    build_feature_matrix,
    build_target_vector,
    solve_normal_equation,
)

DEFAULT_LOSS_PLOT_PATH = (
    Path(__file__).resolve().parent.parent / "plots" / "gradient_descent_loss.png"
)


def standardise_features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardise feature columns (excluding bias column 0) to zero mean and unit std."""
    X_scaled = X.copy().astype(float)
    features = X_scaled[:, 1:]

    feature_means = np.mean(features, axis=0)
    feature_stds = np.std(features, axis=0)

    if np.any(feature_stds == 0.0):
        raise ValueError("Cannot standardise a feature with zero standard deviation.")

    X_scaled[:, 1:] = (features - feature_means) / feature_stds
    return X_scaled, feature_means, feature_stds


def predict(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute linear predictions y_hat = X @ weights."""
    return X @ weights


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Squared Error: (1 / n) * sum((y_pred - y_true)^2)."""
    n = y_true.shape[0]
    return float(np.sum((y_pred - y_true) ** 2) / n)


def compute_gradients(X: np.ndarray, y_true: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute MSE partial derivatives: (2 / n) * X^T (X w - y)."""
    n = y_true.shape[0]
    y_pred = predict(X, weights)
    errors = y_pred - y_true
    return (2.0 / n) * (X.T @ errors)


def update_weights(
    weights: np.ndarray, gradients: np.ndarray, learning_rate: float
) -> np.ndarray:
    """Perform one gradient descent step: w_new = w - learning_rate * gradients."""
    return weights - learning_rate * gradients


def train_gradient_descent_with_history(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    max_epochs: int = 10000,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Train linear regression weights via batch gradient descent and record weight history."""
    weights = np.zeros(X.shape[1], dtype=float)
    loss_history: list[float] = []
    weight_history: list[np.ndarray] = []

    for epoch in range(max_epochs):
        weight_history.append(weights.copy())
        y_pred = predict(X, weights)
        current_mse = compute_mse(y, y_pred)
        loss_history.append(current_mse)

        if epoch > 0 and abs(loss_history[-2] - current_mse) < tolerance:
            break

        gradients = compute_gradients(X, y, weights)
        weights = update_weights(weights, gradients, learning_rate)

    return weights, loss_history, np.array(weight_history)


def train_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.01,
    max_epochs: int = 10000,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, list[float]]:
    """Train linear regression weights via batch gradient descent."""
    weights, loss_history, _ = train_gradient_descent_with_history(
        X,
        y,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        tolerance=tolerance,
    )
    return weights, loss_history


def convert_weights_to_original_scale(
    scaled_weights: np.ndarray,
    feature_means: np.ndarray,
    feature_stds: np.ndarray,
) -> np.ndarray:
    """Convert weights trained on standardised features back to original feature units."""
    original_slopes = scaled_weights[1:] / feature_stds
    original_intercept = scaled_weights[0] - float(
        np.sum(scaled_weights[1:] * feature_means / feature_stds)
    )
    return np.concatenate(([original_intercept], original_slopes))


def plot_loss_curve(
    loss_history: list[float], output_path: Path = DEFAULT_LOSS_PLOT_PATH
) -> Path:
    """Plot MSE against training epochs and save the figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = np.arange(1, len(loss_history) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, loss_history, linewidth=2)
    ax.set_title("Gradient Descent Training Loss (MSE vs Epochs)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Mean Squared Error (MSE)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_gradient_descent_analysis(
    csv_path: Path = DEFAULT_DATA_PATH,
    learning_rate: float = 0.01,
    max_epochs: int = 10000,
    tolerance: float = 1e-10,
    loss_plot_path: Path = DEFAULT_LOSS_PLOT_PATH,
) -> dict:
    """Load dataset, train Gradient Descent, convert weights, save loss plot, and compare."""
    df = pd.read_csv(csv_path)
    X_raw = build_feature_matrix(df)
    y = build_target_vector(df)

    X_scaled, feature_means, feature_stds = standardise_features(X_raw)
    scaled_weights, loss_history, weight_history = train_gradient_descent_with_history(
        X_scaled,
        y,
        learning_rate=learning_rate,
        max_epochs=max_epochs,
        tolerance=tolerance,
    )
    gd_weights = convert_weights_to_original_scale(scaled_weights, feature_means, feature_stds)
    normal_eq_weights = solve_normal_equation(X_raw, y)
    saved_plot = plot_loss_curve(loss_history, output_path=loss_plot_path)

    return {
        "learning_rate": learning_rate,
        "epochs_completed": len(loss_history),
        "initial_mse": loss_history[0],
        "final_mse": loss_history[-1],
        "scaled_weights": scaled_weights,
        "weight_history": weight_history,
        "gd_weights": gd_weights,
        "normal_eq_weights": normal_eq_weights,
        "loss_history": loss_history,
        "loss_plot_path": saved_plot,
    }


def print_gradient_descent_report(results: dict) -> None:
    """Print training summary, converted weights, and comparison with Normal Equation."""
    gd_w = results["gd_weights"]
    ne_w = results["normal_eq_weights"]

    print("=== Gradient Descent Training Summary ===")
    print(f"Learning rate:    {results['learning_rate']}")
    print(f"Epochs completed: {results['epochs_completed']}")
    print(f"Initial MSE:      {results['initial_mse']:.6f}")
    print(f"Final MSE:        {results['final_mse']:.6f}")
    print(f"Loss plot saved:  {results['loss_plot_path']}")

    print("\n=== Weight Comparison (Original Units) ===")
    print(f"{'Parameter':<22} {'Gradient Descent':>18} {'Normal Equation':>18} {'Abs Diff':>14}")
    labels = ["Intercept (w0)", "Footfall (w1)", "Discount (w2)"]
    for label, g_val, n_val in zip(labels, gd_w, ne_w):
        print(f"{label:<22} {g_val:>18.6f} {n_val:>18.6f} {abs(g_val - n_val):>14.8f}")

    print("\n=== Final Gradient Descent Equation (Original Units) ===")
    print(
        f"Predicted sales (Rs. thousand) = {gd_w[0]:.4f} + ({gd_w[1]:.4f} * footfall) "
        f"+ ({gd_w[2]:.4f} * discount percentage)"
    )


if __name__ == "__main__":
    output = run_gradient_descent_analysis()
    print_gradient_descent_report(output)
