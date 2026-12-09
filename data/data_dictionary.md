# Data Dictionary — Retail Store Sales vs Footfall

> **Dataset Notice:** This dataset (`data/retail_sales.csv`) is **100% synthetic**. No professor-provided or real-world supermarket dataset was available, so 365 daily observations were generated with a fixed random seed (`seed=42`) in `src/dataset.py` to model plausible supermarket activity.

## Generation Formula

- `footfall`: Sampled from a normal distribution ($\mu = 500$, $\sigma = 120$), rounded to integers and clipped to `[150, 950]`.
- `discount_percent`: Sampled from a uniform distribution on `[0, 30]`, rounded to 2 decimal places.
- `sales_thousand`: Computed as `15.0 + 0.12 * footfall + 1.5 * discount_percent + noise`, where `noise` is sampled from $\mathcal{N}(0, 6^2)$, rounded to 2 decimal places.

## Columns

| Column Name | Meaning | Unit of Measurement | Data Type | Expected Range |
| --- | --- | --- | --- | --- |
| `footfall` | Number of customers visiting the supermarket in a day | Customers / day | Integer (`int64`) | `> 0` (generated within `150` to `950`) |
| `discount_percent` | Average promotional discount offered on that day | Percentage (`%`) | Float (`float64`) | `0.0` to `30.0` |
| `sales_thousand` | Total daily retail store sales | Rs. thousand | Float (`float64`) | `> 0` |
