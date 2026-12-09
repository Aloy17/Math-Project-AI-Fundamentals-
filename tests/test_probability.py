"""Unit tests for empirical probability and Bayes' theorem calculations."""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.probability import calculate_empirical_probabilities, run_probability_analysis


def test_empirical_probabilities_known_example():
    # 4 observations:
    # footfall: [100, 200, 300, 400] -> median = 250 -> High: [False, False, True, True] (2/4 = 0.5)
    # sales:    [10,  40,  20,  50]  -> median = 30  -> High: [False, True,  False, True] (2/4 = 0.5)
    # Both High: 1/4 = 0.25 -> P(High Sales | High Footfall) = 0.25 / 0.5 = 0.5
    footfall = np.array([100.0, 200.0, 300.0, 400.0])
    sales = np.array([10.0, 40.0, 20.0, 50.0])

    results = calculate_empirical_probabilities(footfall, sales)
    assert results["footfall_median"] == pytest.approx(250.0)
    assert results["sales_median"] == pytest.approx(30.0)
    assert results["p_high_footfall"] == pytest.approx(0.5)
    assert results["p_high_sales"] == pytest.approx(0.5)
    assert results["p_high_footfall_and_high_sales"] == pytest.approx(0.25)
    assert results["p_high_sales_given_high_footfall"] == pytest.approx(0.5)
    assert results["bayes_lhs"] == pytest.approx(results["bayes_rhs"])


def test_bayes_theorem_on_retail_dataset():
    results = run_probability_analysis()
    for key in [
        "p_high_footfall",
        "p_high_sales",
        "p_high_footfall_and_high_sales",
        "p_high_sales_given_high_footfall",
        "p_high_footfall_given_high_sales",
    ]:
        assert 0.0 <= results[key] <= 1.0

    assert results["bayes_lhs"] == pytest.approx(results["bayes_rhs"], abs=1e-12)
