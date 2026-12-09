# Retail Store Sales vs Footfall (Case Study 60)

## Problem Statement

A supermarket manager wants to plan daily staffing and stock levels by predicting daily sales (`sales_thousand`, in Rs. thousand) from two daily operational variables:

1. Daily customer footfall (`footfall`, customers/day)
2. Daily discount percentage (`discount_percent`, `%`)

This project implements Multiple Linear Regression from scratch using **NumPy**, **Pandas**, and **Matplotlib** (without Scikit-learn or other machine-learning libraries) to demonstrate concepts across Linear Algebra, Probability & Statistics, Calculus & Optimization, and Applied Mathematics for Machine Learning.

## Synthetic Dataset Disclosure

No real-world or professor-provided supermarket dataset was available for this case study. The dataset in `data/retail_sales.csv` consists of **365 synthetic daily observations** generated with a fixed random seed (`seed=42`) in `src/dataset.py`. All results demonstrate the mathematical methods rather than establish a real retail business relationship.

## Project Structure

```text
retail-sales-regression/
├── README.md
├── requirements.txt
├── data/
│   ├── data_dictionary.md
│   └── retail_sales.csv
├── docs/
│   ├── gradient_descent_explanation.md
│   ├── linear_algebra_explanation.md
│   ├── presentation_outline.md
│   ├── presentation_script.md
│   ├── probability_and_evaluation_explanation.md
│   ├── project_report.docx
│   ├── project_report.md
│   ├── visualization_explanation.md
│   └── viva_questions.md
├── notebooks/
│   └── retail_sales_regression.ipynb
├── plots/
│   ├── discount_vs_sales_fitted.png
│   ├── feature_standardisation_effect.png
│   ├── footfall_vs_sales_fitted.png
│   ├── gradient_descent_loss.png
│   ├── hist_discount_percent.png
│   ├── hist_footfall.png
│   ├── hist_sales_thousand.png
│   ├── loss_contour_gradient_path.png
│   ├── loss_surface.png
│   ├── residual_distribution.png
│   ├── residuals_vs_predicted.png
│   ├── scatter_discount_vs_sales.png
│   ├── scatter_footfall_vs_discount.png
│   └── scatter_footfall_vs_sales.png
├── src/
│   ├── dataset.py
│   ├── evaluation.py
│   ├── gradient_descent.py
│   ├── linear_algebra.py
│   ├── probability.py
│   ├── statistics.py
│   └── visualization.py
└── tests/
    ├── test_dataset.py
    ├── test_evaluation.py
    ├── test_gradient_descent.py
    ├── test_linear_algebra.py
    ├── test_probability.py
    ├── test_statistics.py
    └── test_visualizations.py
```

## Setup Instructions

```bash
cd retail-sales-regression
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Opening and Running the Jupyter Notebook

Launch Jupyter from the project root:

```bash
jupyter notebook notebooks/retail_sales_regression.ipynb
```

To execute the entire notebook cleanly from top to bottom, open the Jupyter menu and choose **Kernel → Restart & Run All** (or **Run → Run All Cells**).

## Running the Test Suite

Run all 37 unit tests from the project root:

```bash
python -m pytest -v
```

## Regenerating the Synthetic Dataset (Optional)

To regenerate `data/retail_sales.csv` with the fixed seed (`seed=42`):

```bash
python -m src.dataset
```

## Summary of Model Results

- **Normal Equation Weights:** Intercept `12.632983`, Footfall `0.124366`, Discount `1.511679` (`Epochs: N/A`)
- **Gradient Descent Weights:** Intercept `12.632963`, Footfall `0.124366`, Discount `1.511679` (`720` epochs, `lr = 0.01`)
- **Model Fit (Both Methods):** `MSE = 35.278704`, `R² = 0.916507`
- **Bayes' Theorem (Median Thresholds):** `P(High Sales | High Footfall) = 0.732240` (`73.22%`)
- **Illustrative Scenario (`footfall = 600`, `discount = 15%`):** `109.927981` Rs. thousand (approx. `₹109,927.98`)
