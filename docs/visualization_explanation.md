# Mathematical Visualizations — Explanation

This document explains the geometric, optimization, and regression concepts illustrated by the Step 6 visualizations in `plots/`.

## 1. Geometric Effect of Feature Standardisation (`feature_standardisation_effect.png`)

Standardising each input feature via $z = (x - \mu) / \sigma$ (using population standard deviation `ddof=0` as in Step 4):
- **Shifts** the data cloud so its center moves to $(0, 0)$ (zero mean).
- **Scales** each axis so both features have unit standard deviation ($\sigma = 1$).
- **Preserves** the exact number of observations ($n = 365$) and the underlying linear relationships between points.

**Why it improves numerical conditioning:** Originally, `footfall` spans hundreds (`192` to `850`) while `discount_percent` spans tens (`0.04` to `29.97`). This scale mismatch stretches the MSE contours into a narrow, elongated ellipse where gradient descent zigzags slowly. After standardisation, both axes are on a comparable scale, making the loss contours much more circular so gradient descent steps point more directly toward the minimum.

## 2. Loss Surface and Contour Trajectory (`loss_surface.png`, `loss_contour_gradient_path.png`)

- **What the loss surface represents:** For any pair of slope weights $(w_1', w_2')$, the height of the surface shows the Mean Squared Error (MSE) on the standardised training data.
- **2D slice of a 3D parameter space:** The full model has three parameters $(w_0', w_1', w_2')$. To visualize this in 2D/3D, we hold the intercept $w_0'$ fixed at its final trained value (`97.54`) while varying $(w_1', w_2')$.
- **Trajectory projection note:** During actual training, all three weights—including $w_0'$—update together at every epoch. The red path overlaid on the contour plot is the **projection** of the full $(w_0', w_1', w_2')$ trajectory onto the $(w_1', w_2')$ plane, while the background contours are evaluated at the final $w_0'$.

## 3. Convexity of the MSE Objective

For linear regression, the MSE loss function is:
$$J(w) = \frac{1}{n} \|Xw - y\|_2^2$$

Its Hessian matrix (second derivative) is:
$$\nabla^2 J(w) = \frac{2}{n} X^T X$$

Because $v^T (X^T X) v = \|Xv\|_2^2 \ge 0$ for every vector $v$, $X^T X$ is **positive semi-definite** (and strictly positive definite here because $\text{rank}(X^T X) = 3$). Therefore, $J(w)$ is a **convex bowl** with:
- **No local minima** or saddle points, and
- A **single unique global minimum**—meaning Gradient Descent from $(0, 0)$ is guaranteed to converge to the same optimal solution as the Normal Equation.

## 4. Fitted Multiple Regression Slices (`footfall_vs_sales_fitted.png`, `discount_vs_sales_fitted.png`)

Our fitted model is a 2D plane in 3D space:
$$\hat{y} = w_0 + w_1 \cdot \text{footfall} + w_2 \cdot \text{discount}$$

To draw a 2D line against one predictor, we hold the other predictor fixed at its sample mean:
- **Footfall vs Sales:** Discount is fixed at its mean (`15.12%`).
- **Discount vs Sales:** Footfall is fixed at its mean (`498.93` customers).

These are **slices of the fitted Multiple Linear Regression plane**, not separate simple linear regressions.
