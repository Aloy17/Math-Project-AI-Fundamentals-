# Three-Minute Presentation Speaking Script

*(Target duration: ~3 minutes at ~140 words per minute)*

---

**Slide 1 — Problem and Motivation (~25 seconds)**

Good morning. Our project is Case Study 60: *Retail Store Sales vs Footfall*. A supermarket manager wants to plan daily staffing and stock levels. To support that decision, we built a Multiple Linear Regression model from scratch using NumPy—without Scikit-learn—to predict daily sales in thousand rupees from daily customer footfall and daily discount percentage.

**Slide 2 — Dataset and Variables (~30 seconds)**

Because no real store dataset was provided, we generated a synthetic dataset of 365 daily observations using a fixed random seed for reproducibility. Footfall averages 498.93 customers per day, discounts range from 0% to 30%, and sales average 97.54 thousand rupees. Both footfall and discount correlate positively with sales—0.7021 and 0.6715. The predictors are nearly uncorrelated in this sample, with a correlation of 0.0299, though weak linear correlation does not establish statistical independence.

**Slide 3 — Mathematical Methods (~45 seconds)**

Our solution connects four mathematical units. In Linear Algebra, we built a 365-by-3 feature matrix with a bias column, verified full rank 3 and a positive determinant for $X^T X$, and solved the Normal Equation using `numpy.linalg.solve`. In Calculus and Optimization, we derived all three partial derivatives of the Mean Squared Error loss and implemented batch Gradient Descent. Because footfall and discount have different scales, we standardised both features so the convex MSE bowl is well-conditioned, converging in 720 epochs. In Probability and Statistics, we checked residual diagnostics and verified Bayes' theorem, finding that 73.22% of high-footfall days also recorded high sales. Under a Normal-error assumption, minimizing MSE equals Maximum Likelihood Estimation.

**Slide 4 — Results and Comparison (~25 seconds)**

Both the Normal Equation and Gradient Descent produce virtually identical weights: an intercept of 12.63, a footfall slope of 0.1244, and a discount slope of 1.5117. Both achieve an MSE of 35.28 and an $R^2$ of 0.9165, explaining 91.65% of synthetic sales variance. Residual skewness is -0.19 and kurtosis is 3.43.

**Slide 5 — New Prediction and Managerial Interpretation (~20 seconds)**

For 600 customers and a 15% discount, the model predicts 109.93 thousand rupees, or ₹109,927.98. Each extra customer is associated with ₹124.37 in sales, and each 1% discount with ₹1,511.68.

**Slide 6 — Limitations and Conclusion (~20 seconds)**

Two caveats apply: the data is synthetic, demonstrating the mathematics rather than real store performance; and regression shows association, not causation, so it cannot alone determine optimal staffing without shift timing and profit margins. Thank you.
