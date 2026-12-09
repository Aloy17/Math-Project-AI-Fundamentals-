# Retail Store Sales vs Footfall (Case Study 60)

## Problem Statement

A supermarket manager wants to plan daily staffing and stock levels by predicting daily sales (in Rs. thousand) from two daily operational factors:

1. Daily customer footfall (`footfall`)
2. Daily discount percentage (`discount_percent`)

This project implements Multiple Linear Regression from scratch using NumPy to demonstrate concepts across Linear Algebra, Probability and Statistics, Calculus and Optimization, and Applied Mathematics for Machine Learning.

## Dataset Description

The dataset in `data/retail_sales.csv` is **synthetic** (365 daily observations generated with a fixed seed in `src/dataset.py` because no real-world dataset was provided). See [data/data_dictionary.md](data/data_dictionary.md) for column definitions and generation details.

## Project Structure

```text
retail-sales-regression/
├── data/
│   ├── data_dictionary.md
│   └── retail_sales.csv
├── notebooks/
├── plots/
├── src/
│   └── dataset.py
├── tests/
│   └── test_dataset.py
├── README.md
└── requirements.txt
```

## Setup Instructions

```bash
cd retail-sales-regression
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Generate the Dataset and Run Tests

```bash
python3 src/dataset.py
pytest
```
