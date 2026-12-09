# Probability, Model Evaluation, and Maximum Likelihood — Explanation

This document explains the evaluation, residual diagnostics, and probability concepts implemented in `src/evaluation.py` and `src/probability.py` for Case Study 60.

## 1. Probabilistic Interpretation of Linear Regression & MLE

In Multiple Linear Regression, we model observed daily sales as:
$$\text{observed sales} = \text{predicted sales} + \text{error}$$
$$y_i = w_0 + w_1 x_{i,1} + w_2 x_{i,2} + \varepsilon_i$$

If we assume that the random errors $\varepsilon_i$ are:
1. **Independent** across days,
2. **Normally distributed** with mean $0$, and
3. Have **constant variance** $\sigma^2$ (homoscedasticity),

then each observed sales value $y_i$ follows a Normal distribution centered at the prediction $\hat{y}_i = X_i w$:
$$y_i \mid x_i \sim \mathcal{N}(\hat{y}_i, \sigma^2)$$

The probability density (likelihood) of observing all $n$ sales values together is:
$$L(w) = \prod_{i=1}^{n} \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(y_i - \hat{y}_i)^2}{2\sigma^2}\right)$$

Taking the natural logarithm gives the **log-likelihood**:
$$\ell(w) = -\frac{n}{2}\ln(2\pi\sigma^2) - \frac{1}{2\sigma^2} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

Because $\frac{1}{2\sigma^2} > 0$, **maximizing the log-likelihood $\ell(w)$** is mathematically identical to **minimizing the sum of squared errors $\sum (y_i - \hat{y}_i)^2$** (and therefore identical to minimizing MSE). This is the **Maximum Likelihood Estimation (MLE)** interpretation of Ordinary Least Squares.

## 2. Residual Diagnostics (Diagnostic Checks, Not Proof)

A **residual** is the difference between actual and predicted sales: $e_i = y_i - \hat{y}_i$.
- **Mean near 0:** Indicates the model has no overall bias.
- **Standard deviation:** Measures the typical prediction error in Rs. thousand.
- **Skewness:** Measures asymmetry ($0$ for a symmetric Normal distribution).
- **Kurtosis:** Measures tail heaviness ($3$ for a Normal distribution; excess kurtosis $0$).
- **Residuals vs Predicted plot:** Helps check whether errors look randomly scattered around $0$ without curves (non-linearity) or funnel shapes (changing variance).
- **Residual histogram + Normal curve:** Visually compares the empirical error distribution against a Normal bell curve.

**Important:** Even if residuals look bell-shaped and have low skewness, diagnostic plots and summary statistics **cannot prove** that errors are truly Normally distributed—they only check whether the Normal-error assumption is reasonable.

## 3. Conditional Probability and Bayes' Theorem

Using the sample medians as thresholds:
- **High Footfall:** `footfall >= median(footfall)`
- **High Sales:** `sales_thousand >= median(sales_thousand)`

We compute empirical probabilities directly from observed frequencies and verify Bayes' theorem:
$$P(\text{High Sales} \mid \text{High Footfall}) = \frac{P(\text{High Footfall} \mid \text{High Sales}) \times P(\text{High Sales})}{P(\text{High Footfall})}$$

In plain language, $P(\text{High Sales} \mid \text{High Footfall})$ tells us the proportion of high-footfall days that also had high sales. This reflects **statistical association** in the observed data, **not** a proof that high footfall alone causes high sales.
