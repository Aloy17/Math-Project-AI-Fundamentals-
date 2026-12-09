# Three-Minute Presentation Speaking Script

*(Target duration: ~3 minutes at ~140 words per minute; ~420 words)*

---

**Slide 1 — Problem and Motivation (~25 seconds)**\
Good morning. Our project is Case Study 60: *Retail Store Sales vs Footfall*. Imagine a supermarket manager who wants to plan daily staffing and stock levels. To support that decision, we built a Multiple Linear Regression model completely from scratch using NumPy—no Scikit-learn—to predict daily sales in thousand rupees from two inputs: daily customer footfall and daily discount percentage.

**Slide 2 — Dataset and Variables (~30 seconds)**\
Because no real-world store dataset was provided, we generated a transparent synthetic dataset of 365 daily observations using a fixed random seed so all results are reproducible. Footfall averages about 499 customers per day, discounts range from 0% to 30%, and daily sales average 97.54 thousand rupees. Exploratory analysis shows that both footfall and discount correlate positively with sales—around 0.70 and 0.67—while having near-zero correlation with each other, meaning the predictors are independent.

**Slide 3 — Mathematical Methods (~45 seconds)**\
Our implementation connects four mathematical units. In Linear Algebra, we built a 365-by-3 feature matrix with a bias column of ones, verified that $X^T X$ has full rank 3 and a positive determinant, and solved the Normal Equation directly with `numpy.linalg.solve`. In Calculus and Optimization, we derived all three partial derivatives of the Mean Squared Error loss and implemented batch Gradient Descent. Because footfall is in the hundreds while discount is under 30, we standardised both features so the convex MSE bowl is well-conditioned, allowing Gradient Descent to converge smoothly in 720 epochs. In Probability and Statistics, we checked residual diagnostics and verified Bayes' theorem, finding that 73.22% of high-footfall days also recorded high sales. Finally, under a Normal-error assumption, minimizing MSE equals Maximum Likelihood Estimation.

**Slide 4 — Results and Comparison (~30 seconds)**\
Comparing both algorithms, the Normal Equation and Gradient Descent produce virtually identical weights: an intercept of 12.63, a footfall slope of 0.1244, and a discount slope of 1.5117. Both achieve an MSE of 35.28 and an $R^2$ of 0.9165, explaining about 91.65% of the variance in synthetic sales. Residual skewness is -0.19 and kurtosis is 3.43, showing the Normal-error assumption is reasonable.

**Slide 5 — New Prediction and Managerial Interpretation (~25 seconds)**\
For an illustrative day with 600 customers and a 15% discount, the model predicts 109.93 thousand rupees, or about ₹109,927.98. Each extra customer is associated with roughly ₹124.37 in sales, and each 1% discount with ₹1,511.68.

**Slide 6 — Limitations and Conclusion (~25 seconds)**\
Two important caveats apply: first, the data is synthetic, so this demonstrates the mathematics rather than real store behavior; second, regression shows association, not causation, and cannot alone determine optimal staffing without considering shift timing and profit margins. Thank you, and I welcome your questions.
