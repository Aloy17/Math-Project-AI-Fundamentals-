# Case Study 60: Retail Store Sales vs Footfall

**Multiple Linear Regression from Scratch Using NumPy**

---

## 1. Problem Statement and Objectives

A supermarket manager needs a reliable baseline to plan daily staffing and inventory stock levels. The objective of this project is to build and analyse a Multiple Linear Regression model from scratch using NumPy—without relying on Scikit-learn or other machine-learning libraries—to predict daily store sales (`sales_thousand`, in Rs. thousand) from two daily operational variables:

1. **Daily customer footfall** (`footfall`, customers/day)
2. **Daily discount percentage** (`discount_percent`, `%`)

The linear model is:
$$y = w_0 + w_1 x_1 + w_2 x_2$$
where $w_0$ is the intercept, $w_1$ is the footfall coefficient, and $w_2$ is the discount coefficient. The project demonstrates concepts across four mathematical units: Linear Algebra, Probability & Statistics, Calculus & Optimization, and Applied Mathematics for Machine Learning.

---

## 2. Dataset Description and Synthetic Data Disclosure

> **Synthetic Data Disclosure:** No real-world or professor-provided supermarket dataset was available for this case study. Accordingly, `src/dataset.py` generates **365 daily observations** synthetically using a fixed random seed (`seed=42`) and saves them to `data/retail_sales.csv`. These results demonstrate the mathematical methods rather than establish a real retail business relationship.

| Variable | Meaning | Unit | Type | Min | Max | Mean | Sample Variance (`ddof=1`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `footfall` | Daily customer count | Customers / day | `int64` | 192.00 | 850.00 | 498.93 | 12764.8905 |
| `discount_percent` | Average daily discount | `%` | `float64` | 0.04 | 29.97 | 15.12 | 78.6101 |
| `sales_thousand` | Total daily store sales | Rs. thousand | `float64` | 49.82 | 151.39 | 97.54 | 423.6966 |

---

## 3. Mathematical Methodology

### Unit I — Linear Algebra
To express $\hat{y} = w_0 + w_1 x_1 + w_2 x_2$ in matrix form $\hat{y} = Xw$, we construct the feature matrix $X$ of shape `(365, 3)` by prepending a **bias column of ones** to the two feature columns, alongside the target vector $y$ of shape `(365,)`. Computing $X^T X$ yields a symmetric `3 × 3` matrix with:
- **Determinant:** $\det(X^T X) = 4.8485 \times 10^{13} > 0$
- **Matrix Rank:** $\text{rank}(X^T X) = 3$ (full rank)

Because $X^T X$ is full rank and invertible, the **Normal Equation** $(X^T X)w = X^T y$ has a unique least-squares solution, solved stably via `numpy.linalg.solve()` without explicit matrix inversion. Additionally, feature standardisation ($z = (x - \mu)/\sigma$, `ddof=0`) centres the data at zero mean and scales both predictors to unit standard deviation, improving numerical conditioning without altering the 365 observations or their underlying relationships.

### Unit II — Probability and Statistics
Using NumPy sample formulas (`ddof=1`), both predictors show strong positive linear correlation with sales (`footfall` vs `sales_thousand`: $r = 0.7021$, covariance `1632.7473`; `discount_percent` vs `sales_thousand`: $r = 0.6715$, covariance `122.5539`), while the predictors are nearly uncorrelated in this sample ($r = 0.0299$, covariance `29.9167`). A near-zero Pearson correlation indicates weak linear association; it does not establish statistical independence.

For residual diagnostics ($e_i = y_i - \hat{y}_i$), the Normal Equation model yields:
- **Mean:** `-0.000000` (centered at zero)
- **Sample Standard Deviation (`ddof=1`):** `5.947741` Rs. thousand
- **Skewness:** `-0.193694` (near symmetric)
- **Pearson Kurtosis:** `3.433099` (excess kurtosis `0.433099`, close to `3.0` / `0.0` for a Normal distribution)

These diagnostics and the residual plots (`residuals_vs_predicted.png`, `residual_distribution.png`) suggest the Normal-error assumption is reasonable, though diagnostics cannot prove normality.

Using sample medians as thresholds (`footfall >= 498.00`, `sales_thousand >= 98.69`), empirical probabilities are:
- $P(\text{High Footfall}) = 0.501370$, $P(\text{High Sales}) = 0.501370$
- $P(\text{High Footfall} \cap \text{High Sales}) = 0.367123$
- $P(\text{High Sales} \mid \text{High Footfall}) = 0.732240$ (**73.22%**)

Bayes' theorem $\frac{P(\text{High Footfall} \mid \text{High Sales}) \times P(\text{High Sales})}{P(\text{High Footfall})} = 0.732240$ holds with `0.00e+00` discrepancy.

### Unit III — Calculus and Optimization
We minimize the **Mean Squared Error (MSE)** on standardised features $z_1, z_2$:
$$J(w_0, w_1, w_2) = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2, \qquad \hat{y}_i = w_0 + w_1 z_{i,1} + w_2 z_{i,2}$$

The partial derivatives are:
$$\frac{\partial J}{\partial w_0} = \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i), \quad \frac{\partial J}{\partial w_1} = \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)z_{i,1}, \quad \frac{\partial J}{\partial w_2} = \frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)z_{i,2}$$

Batch **Gradient Descent** starts from zero weights with `learning_rate = 0.01`, updates $w \leftarrow w - \alpha \nabla_w J(w)$, and converges in **720 epochs** ($|\text{MSE}_{t-1} - \text{MSE}_t| < 10^{-10}$) from an initial MSE of `9936.437757` to `35.278704`. Because the Hessian $\nabla^2 J(w) = \frac{2}{n}X^T X$ is positive definite, MSE is **strictly convex** with a unique global minimum. Learned weights are converted back to original units for comparison.

### Unit IV — Applied Mathematics for Machine Learning
Writing observed sales as $y_i = \hat{y}_i + \varepsilon_i$ and assuming independent errors $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, maximizing the Gaussian log-likelihood is mathematically equivalent to minimizing MSE. Thus, Ordinary Least Squares is the **Maximum Likelihood Estimator (MLE)** under Normal errors. Both the direct Normal Equation and iterative Gradient Descent converge to the same solution.

---

## 4. Results and Algorithm Comparison

| Algorithm | Intercept ($w_0$) | Footfall ($w_1$) | Discount ($w_2$) | MSE | $R^2$ | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal Equation** | 12.632983 | 0.124366 | 1.511679 | 35.278704 | 0.916507 | N/A |
| **Gradient Descent** | 12.632963 | 0.124366 | 1.511679 | 35.278704 | 0.916507 | 720 |

*Note: Epochs are marked N/A for the Normal Equation because it is a direct algebraic solution.*

**Final Regression Equation (Original Units):**
$$\text{Predicted sales (Rs. thousand)} = 12.6330 + (0.1244 \times \text{footfall}) + (1.5117 \times \text{discount percentage})$$

---

## 5. Illustrative Prediction Scenario

For an illustrative day with **600 customers** (`footfall = 600`) and a **15% discount** (`discount_percent = 15`):
$$\hat{y} = 12.632983 + (0.124366 \times 600) + (1.511679 \times 15) = 109.927981\text{ Rs. thousand}$$

In rupees, the predicted daily sales are approximately **₹109,927.98**.

---

## 6. Coefficient Interpretation, Managerial Recommendation, and Limitations

- **Coefficient Interpretation:** Holding discount constant, each additional customer is associated with an average sales increase of `0.124366` Rs. thousand (approx. ₹124.37). Holding footfall constant, each `1%` increase in discount is associated with an average sales increase of `1.511679` Rs. thousand (approx. ₹1,511.68).
- **Managerial Recommendation:** The model explains `91.65%` of daily sales variance ($R^2 = 0.916507$) and can serve as a baseline planning aid for estimating daily revenue from expected footfall and planned promotions. However, **the model alone does not determine optimal staffing or stock levels**, because staffing also depends on shift patterns, peak-hour crowding, and profit margins after discounts.
- **Limitations:** (1) The coefficients reflect fitted **associations**, not proof of causation; (2) the dataset is **synthetic**, so results demonstrate the mathematical framework rather than real store performance; and (3) the linear model omits seasonality, day-of-week effects, and nonlinear saturation.

---

## 7. Conclusion

This case study successfully implements Multiple Linear Regression from scratch using NumPy across all four mathematical units. Both the Normal Equation (direct solver) and Gradient Descent (720 epochs on standardised features) produce virtually identical weights, `MSE = 35.278704`, and `R² = 0.916507`. Residual diagnostics support the reasonableness of the Normal-error assumption, and Bayes' theorem confirms a `73.22%` empirical conditional probability of high sales on high-footfall days in the synthetic dataset.
