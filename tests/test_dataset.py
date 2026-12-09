"""Tests for synthetic dataset generation and validation."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    EXPECTED_COLUMNS,
    create_and_save_dataset,
    generate_synthetic_sales_data,
    validate_dataset,
)


def test_dataset_has_365_observations():
    df = generate_synthetic_sales_data(num_days=365, seed=42)
    assert len(df) == 365


def test_expected_columns_exist():
    df = generate_synthetic_sales_data(num_days=365, seed=42)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_no_missing_values():
    df = generate_synthetic_sales_data(num_days=365, seed=42)
    assert not df.isnull().any().any()


def test_footfall_values_are_positive():
    df = generate_synthetic_sales_data(num_days=365, seed=42)
    assert (df["footfall"] > 0).all()


def test_discount_percent_between_0_and_30():
    df = generate_synthetic_sales_data(num_days=365, seed=42)
    assert (df["discount_percent"] >= 0).all()
    assert (df["discount_percent"] <= 30).all()


def test_sales_values_are_positive():
    df = generate_synthetic_sales_data(num_days=365, seed=42)
    assert (df["sales_thousand"] > 0).all()


def test_same_seed_produces_identical_data():
    df_first = generate_synthetic_sales_data(num_days=365, seed=42)
    df_second = generate_synthetic_sales_data(num_days=365, seed=42)
    pd.testing.assert_frame_equal(df_first, df_second)


def test_saved_csv_is_valid(tmp_path):
    csv_path = tmp_path / "retail_sales.csv"
    create_and_save_dataset(output_path=csv_path, num_days=365, seed=42)
    loaded_df = pd.read_csv(csv_path)
    validate_dataset(loaded_df)
    assert len(loaded_df) == 365
