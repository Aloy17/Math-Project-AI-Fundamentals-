# Presentation Outline — Retail Store Sales vs Footfall (Case Study 60)

*(6 Slides | Target Duration: ~3 Minutes)*

---

## Slide 1: Problem & Motivation
- **Title:** Predicting Daily Retail Sales Using Multiple Linear Regression
- **Business Goal:** Help a supermarket manager plan daily staffing and stock levels.
- **Model:** $y = w_0 + w_1 x_1 + w_2 x_2$
  - $x_1$: Daily footfall (customers/day)
  - $x_2$: Daily discount (%)
  - $y$: Daily sales (Rs. thousand)
- **Constraint:** Built completely from scratch using NumPy, Pandas, and Matplotlib (no Scikit-learn).

---

## Slide 2: Synthetic Dataset & Variables
- **Source Notice:** 365 daily observations generated synthetically (`seed=42`) because no real store dataset was provided.
- **Summary:**
  - `footfall`: 192 to 850 customers (mean: `498.93`)
  - `discount_percent`: 0.04% to 29.97% (mean: `15.12%`)
  - `sales_thousand`: 49.82 to 151.39 Rs. thousand (mean: `97.54`)
- **Correlations:** Footfall ($r = 0.7021$) and discount ($r = 0.6715$) both correlate positively with sales; the predictors are nearly uncorrelated in this sample ($r = 0.0299$). A near-zero Pearson correlation indicates weak linear association; it does not establish statistical independence.
- **Visual:** `plots/scatter_footfall_vs_sales.png`

---

## Slide 3: Mathematical Methods Across Four Units
- **Unit I (Linear Algebra):** Feature matrix $X$ `(365, 3)` with bias column; $\det(X^T X) = 4.85 \times 10^{13} > 0$, $\text{rank} = 3$; Normal Equation solved via `np.linalg.solve()`.
- **Unit II (Probability & Statistics):** Sample variance/covariance (`ddof=1`), residual diagnostics, and Bayes' theorem (`P(High Sales | High Footfall) = 73.22%`).
- **Unit III (Calculus & Optimization):** Convex MSE loss, partial derivatives ($\frac{2}{n}$ factor), feature standardisation (`ddof=0`), and Gradient Descent (`lr = 0.01`, `720` epochs).
- **Unit IV (Applied Math for ML):** Normal-error assumption links least squares to Maximum Likelihood Estimation (MLE).
- **Visual:** `plots/loss_contour_gradient_path.png`

---

## Slide 4: Model Results & Comparison
| Algorithm | $w_0$ (Intercept) | $w_1$ (Footfall) | $w_2$ (Discount) | MSE | $R^2$ | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal Equation** | 12.632983 | 0.124366 | 1.511679 | 35.278704 | 0.916507 | N/A |
| **Gradient Descent** | 12.632963 | 0.124366 | 1.511679 | 35.278704 | 0.916507 | 720 |

- Both methods converge to the exact same solution (`R² = 91.65%`).
- Residuals: mean `≈ 0`, std `5.95`, skewness `-0.19`, kurtosis `3.43`.
- **Visuals:** `plots/gradient_descent_loss.png`, `plots/residual_distribution.png`

---

## Slide 5: Illustrative Prediction & Interpretation
- **Scenario:** `footfall = 600` customers, `discount = 15%`
- **Calculation:** $12.632983 + 0.124366(600) + 1.511679(15) = 109.927981$ Rs. thousand
- **Predicted Daily Sales:** **₹109,927.98**
- **Coefficient Meaning:**
  - `+1` customer $\rightarrow$ `+₹124.37` associated sales (discount fixed)
  - `+1%` discount $\rightarrow$ `+₹1,511.68` associated sales (footfall fixed)
- **Visual:** `plots/footfall_vs_sales_fitted.png`

---

## Slide 6: Limitations & Conclusion
- **Key Caveats:**
  - Data is **synthetic**—demonstrates the math, not real supermarket performance.
  - Regression coefficients show **association**, not causation.
  - Model alone does **not** determine optimal staffing (ignores shift timing, peak hours, and profit margins).
- **Conclusion:** Clean, reproducible end-to-end NumPy implementation connecting Linear Algebra, Probability, Calculus, and Machine Learning.
