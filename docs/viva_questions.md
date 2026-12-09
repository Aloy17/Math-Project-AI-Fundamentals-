# Viva Preparation — Questions and Answers (Case Study 60)

1. **What is Multiple Linear Regression, and why did you use it here?**\
   Multiple Linear Regression models a continuous target variable as a linear combination of two or more input features: $y = w_0 + w_1 x_1 + w_2 x_2$. We used it to predict daily supermarket sales (`sales_thousand`) from both `footfall` and `discount_percent` simultaneously.

2. **What are the independent variables, dependent variable, and bias column?**\
   The independent variables (predictors) are `footfall` ($x_1$) and `discount_percent` ($x_2$). The dependent variable (target) is `sales_thousand` ($y$). The bias column is a column of `1`s prepended to $X$ so the intercept $w_0$ can be computed inside the matrix product $Xw$.

3. **What are the dimensions of your feature matrix $X$ and target vector $y$?**\
   Our dataset has 365 daily observations and 2 features plus 1 bias column, so $X$ has shape `(365, 3)` and $y$ has shape `(365,)`.

4. **What do transpose, $X^T X$, determinant, and rank tell us?**\
   The transpose $X^T$ (`3 × 365`) flips rows and columns. Multiplying $X^T X$ gives a `3 × 3` symmetric matrix summarizing feature variances and cross-products. Its determinant (`4.8485e+13 > 0`) and full rank (`3`) tell us the columns are linearly independent, so $X^T X$ is invertible.

5. **How does the Normal Equation work, and why didn't you use `np.linalg.inv()`?**\
   Setting the gradient of $\|Xw - y\|_2^2$ to zero gives $(X^T X)w = X^T y$. Instead of explicitly computing $(X^T X)^{-1}$, we used `numpy.linalg.solve(X.T @ X, X.T @ y)` because direct linear solvers are faster and more numerically stable.

6. **How do variance, covariance, and correlation differ?**\
   Sample variance (`ddof=1`) measures how spread out a single variable is around its mean. Covariance measures whether two variables move together, but its size depends on units (`1632.75` for footfall vs sales). Pearson correlation divides covariance by the product of standard deviations, giving a unit-free score between `-1` and `+1` (`0.7021` for footfall vs sales, `0.6715` for discount vs sales).

7. **What do MSE and $R^2$ measure, and what values did you get?**\
   MSE (`35.278704`) measures the average squared prediction error in $(\text{Rs. thousand})^2$. $R^2$ (`0.916507`) measures the fraction of variance in daily sales explained by the model—about `91.65%`.

8. **Write out the three partial derivatives of MSE.**\
   For $J(w) = \frac{1}{n}\sum(\hat{y}_i - y_i)^2$ on standardised features $z_1, z_2$: $\frac{\partial J}{\partial w_0} = \frac{2}{n}\sum(\hat{y}_i - y_i)$, $\frac{\partial J}{\partial w_1} = \frac{2}{n}\sum(\hat{y}_i - y_i)z_{i,1}$, and $\frac{\partial J}{\partial w_2} = \frac{2}{n}\sum(\hat{y}_i - y_i)z_{i,2}$.

9. **How does Gradient Descent update weights, and what are learning rate and epochs?**\
   Each epoch updates $w_{\text{new}} = w - \alpha \nabla_w J(w)$. The learning rate ($\alpha = 0.01$) controls the step size, and one epoch is one full pass over all 365 rows. Our model converged in `720` epochs when consecutive MSE changes dropped below $10^{-10}$.

10. **Why did you standardise features for Gradient Descent, and why not the bias or target?**\
    Footfall (~500) and discount (~15) have very different scales, which elongates the MSE contours and slows convergence. Standardising ($z = (x - \mu)/\sigma$, `ddof=0`) puts both features on unit scale. We do not standardise the bias column because it is constant (`std = 0`), and we keep $y$ in Rs. thousand so MSE stays interpretable.

11. **How did you convert Gradient Descent weights back to original units?**\
    Because $\hat{y} = w_0' + w_1'\frac{x_1-\mu_1}{\sigma_1} + w_2'\frac{x_2-\mu_2}{\sigma_2}$, the original slopes are $w_j = w_j'/\sigma_j$ and the original intercept is $w_0 = w_0' - \sum w_j'\mu_j/\sigma_j$.

12. **Why is MSE convex for linear regression, and what does the loss surface show?**\
    The Hessian of MSE is $\frac{2}{n}X^T X$, which is positive definite here ($\text{rank}=3$). That means MSE is a smooth convex bowl with a single global minimum and no local minima. Our 2D contour plot slices this bowl at the final standardised intercept (`97.54`) and overlays the Gradient Descent path from `(0, 0)` to the minimum.

13. **What are residuals, and what did your residual diagnostics show?**\
    Residuals are `actual - predicted` ($y_i - \hat{y}_i$). Our model's residuals have mean `≈ 0`, sample std `5.947741`, skewness `-0.193694`, and Pearson kurtosis `3.433099`. Combined with the residual plots, the Normal-error assumption looks reasonable, though diagnostics cannot prove Normality.

14. **Explain your Bayes' theorem calculation and the 73.22% result.**\
    Using medians as thresholds (`footfall >= 498.00`, `sales >= 98.69`), we found $P(\text{High Footfall}) = 0.501370$, $P(\text{High Sales}) = 0.501370$, and $P(\text{High Sales} \mid \text{High Footfall}) = 0.732240$ (`73.22%`). Checking $\frac{P(\text{High Footfall} \mid \text{High Sales})P(\text{High Sales})}{P(\text{High Footfall})}$ gave `0.732240` as well (`0.00e+00` difference).

15. **What is the Maximum Likelihood Estimation (MLE) interpretation of OLS?**\
    If we assume errors $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ independently, then $y_i \mid x_i \sim \mathcal{N}(\hat{y}_i, \sigma^2)$. Maximizing the log-likelihood of observing all 365 sales values simplifies to minimizing $\sum(y_i - \hat{y}_i)^2$, which is identical to minimizing MSE.

16. **How do you interpret the fitted regression coefficients in rupees?**\
    Intercept `12.6330` is the mathematical baseline (Rs. 12,632.98) at zero footfall and zero discount. Holding discount constant, each extra customer is associated with `0.124366` Rs. thousand (₹124.37) more sales; holding footfall constant, each `1%` discount is associated with `1.511679` Rs. thousand (₹1,511.68) more sales.

17. **What did your model predict for 600 customers and a 15% discount?**\
    $12.632983 + 0.124366(600) + 1.511679(15) = 109.927981$ Rs. thousand, or approximately **₹109,927.98**.

18. **Why do Normal Equation and Gradient Descent give nearly identical weights?**\
    Because MSE is strictly convex with a unique global minimum, the Normal Equation jumps directly to that minimum algebraically, while Gradient Descent walks down the bowl iteratively until it reaches the same minimum (`abs diff < 2.1e-5` on intercept and `< 5e-7` on slopes).

19. **Why can't you claim high footfall or discounts *cause* higher sales?**\
    Regression and conditional probabilities measure statistical **association** in observed data, not causal mechanisms. Unmeasured factors (like weekends or holidays) could drive both footfall and sales.

20. **What are the main limitations of this project?**\
    First, the 365-day dataset is **synthetic** (`seed=42`), so it demonstrates the mathematics rather than real store behavior. Second, the model assumes linearity and omits profit margins, peak hours, and seasonal effects—so it cannot alone determine optimal staffing.
