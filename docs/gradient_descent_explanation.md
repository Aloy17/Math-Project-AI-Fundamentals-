# Calculus and Gradient Descent — Mathematical Explanation

This document explains the calculus and optimization concepts implemented in `src/gradient_descent.py` for Case Study 60 (Retail Store Sales vs Footfall).

## 1. Mean Squared Error (MSE) Loss Function

For $n$ daily observations, the model predicts daily sales as:
$$\hat{y}_i = w_0 + w_1 z_{i,1} + w_2 z_{i,2}$$
where $z_{i,1}$ and $z_{i,2}$ are the standardised footfall and discount percentage values.

The **Mean Squared Error (MSE)** measures the average squared difference between predicted sales $\hat{y}_i$ and actual sales $y_i$:
$$J(w_0, w_1, w_2) = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

Squaring the errors ensures positive and negative errors do not cancel out, penalizes larger errors more heavily, and makes $J(w)$ smooth and differentiable everywhere.

## 2. Why We Differentiate the Loss Function

The derivative (gradient) of $J(w)$ tells us the **slope** of the error surface with respect to each weight:
- If the partial derivative is **positive**, increasing that weight increases the error, so we should **decrease** the weight.
- If the partial derivative is **negative**, increasing that weight decreases the error, so we should **increase** the weight.

At the minimum of the MSE surface, all partial derivatives equal zero.

## 3. Partial Derivatives for All Three Weights

Using the chain rule on $J(w) = \frac{1}{n} \sum_{i=1}^{n} (w_0 + w_1 z_{i,1} + w_2 z_{i,2} - y_i)^2$:

- **Intercept ($w_0$):**
  $$\frac{\partial J}{\partial w_0} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)$$
- **Standardised footfall weight ($w_1$):**
  $$\frac{\partial J}{\partial w_1} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)\, z_{i,1}$$
- **Standardised discount weight ($w_2$):**
  $$\frac{\partial J}{\partial w_2} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)\, z_{i,2}$$

In vectorised NumPy form, with bias column $1$ prepended to $Z$:
$$\nabla_w J(w) = \frac{2}{n} X_{\text{scaled}}^T (X_{\text{scaled}} w - y)$$

## 4. Learning Rate and Weight Updates

The **learning rate** ($\alpha = 0.01$) controls the step size taken in the opposite direction of the gradient at each epoch:
$$w_{\text{new}} = w - \alpha \nabla_w J(w)$$

- Too small an $\alpha$ makes convergence very slow.
- Too large an $\alpha$ can overshoot the minimum and cause the loss to diverge.

## 5. Why Feature Standardisation Helps (and Why Bias Is Excluded)

- **Different scales:** Footfall is around `500`, while discount percentage is around `15`. Without scaling, the MSE surface forms a narrow, elongated valley where a single learning rate is too large for footfall and too small for discount, causing slow zigzagging or divergence.
- **Standardisation:** Transforming each feature by $z = (x - \mu) / \sigma$ puts both features on a comparable scale (mean $0$, standard deviation $1$), making the loss surface well-conditioned so gradient descent converges smoothly and quickly.
- **Why the bias column is not standardised:** The bias column contains all `1`s, so its standard deviation is `0`. Dividing by `0` is undefined, and the bias column simply represents the constant intercept term $w_0$.

## 6. Converting Weights Back to Original Units

After training weights $(w_0', w_1', w_2')$ on standardised features $z_j = (x_j - \mu_j)/\sigma_j$, we substitute $z_j$ back into the model to recover the real-world equation in original units:
$$\hat{y} = \underbrace{\left(w_0' - w_1'\frac{\mu_1}{\sigma_1} - w_2'\frac{\mu_2}{\sigma_2}\right)}_{w_0} + \underbrace{\left(\frac{w_1'}{\sigma_1}\right)}_{w_1} x_1 + \underbrace{\left(\frac{w_2'}{\sigma_2}\right)}_{w_2} x_2$$
