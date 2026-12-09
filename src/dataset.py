"""Synthetic dataset generation and validation for Case Study 60."""

from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ["footfall", "discount_percent", "sales_thousand"]
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "retail_sales.csv"


def generate_synthetic_sales_data(num_days: int = 365, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic daily supermarket footfall, discount, and sales data."""
    rng = np.random.default_rng(seed)

    # Daily customer counts centered around 500, bounded to realistic store capacity.
    footfall = np.clip(np.round(rng.normal(loc=500, scale=120, size=num_days)), 150, 950).astype(int)

    # Daily discount percentage uniformly distributed between 0% and 30%.
    discount_percent = np.round(rng.uniform(low=0.0, high=30.0, size=num_days), 2)

    # Linear relationship with Gaussian noise so sales are realistic, not exact.
    noise = rng.normal(loc=0.0, scale=6.0, size=num_days)
    sales_thousand = np.round(15.0 + 0.12 * footfall + 1.5 * discount_percent + noise, 2)

    return pd.DataFrame(
        {
            "footfall": footfall,
            "discount_percent": discount_percent,
            "sales_thousand": sales_thousand,
        }
    )


def validate_dataset(df: pd.DataFrame) -> None:
    """Verify schema, missing values, and value ranges without modifying records."""
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Expected columns {EXPECTED_COLUMNS}, got {list(df.columns)}.")

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if (df["footfall"] <= 0).any():
        raise ValueError("Footfall values must be positive.")

    if ((df["discount_percent"] < 0) | (df["discount_percent"] > 30)).any():
        raise ValueError("Discount percentages must be between 0 and 30.")

    if (df["sales_thousand"] <= 0).any():
        raise ValueError("Sales values must be positive.")


def save_dataset(df: pd.DataFrame, output_path: Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Save the validated dataset to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def create_and_save_dataset(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    num_days: int = 365,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate, validate, and save the synthetic retail sales dataset."""
    df = generate_synthetic_sales_data(num_days=num_days, seed=seed)
    validate_dataset(df)
    save_dataset(df, output_path=output_path)
    return df


if __name__ == "__main__":
    dataset = create_and_save_dataset()
    print(f"Saved {len(dataset)} rows to {DEFAULT_OUTPUT_PATH}")
    print(dataset.agg(["min", "max", "mean"]).round(2))
