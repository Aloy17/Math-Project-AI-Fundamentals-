# Linear Algebra and the Normal Equation — Mathematical Explanation

This document explains the linear algebra concepts implemented in `src/linear_algebra.py` for Case Study 60 (Retail Store Sales vs Footfall).

## 1. Feature Matrix ($X$) and Bias Column

The **feature matrix** $X$ organizes all input observations into a 2D table where:
- Each **row** corresponds to one day ($n = 365$ days).
- Each **column** corresponds to one input term in the linear model.

Our model is:
$$y = w_0 + w_1 x_1 + w_2 x_2$$

To write this cleanly as a single matrix-vector product $\hat{y} = Xw$, we prepend a **bias column** of $1$s as the first column of $X$:
$$X = \begin{bmatrix} 1 & x_{1,1} & x_{1,2} \\ 1 & x_{2,1} & x_{2,2} \\ \vdots & \vdots & \vdots \\ 1 & x_{365,1} & x_{365,2} \end{bmatrix}, \quad w = \begin{bmatrix} w_0 \\ w_1 \\ w_2 \end{bmatrix}$$

Multiplying a row $[1,\; x_{i,1},\; x_{i,2}]$ by $w$ gives $1 \cdot w_0 + x_{i,1} w_1 + x_{i,2} w_2$, which allows the intercept $w_0$ to be solved alongside $w_1$ and $w_2$.

### Matrix Dimensions for Our Dataset ($n = 365$, $p = 2$ features)
- Feature matrix $X$: **$365 \times 3$**
- Target vector $y$: **$365 \times 1$** (1D array of shape `(365,)`)
- Weight vector $w$: **$3 \times 1$** (1D array of shape `(3,)`)
- Transpose $X^T$: **$3 \times 365$**
- Normal matrix $X^T X$: **$3 \times 3$**
- Right-hand side vector $X^T y$: **$3 \times 1$** (1D array of shape `(3,)`)

## 2. Transpose ($X^T$) and $X^T X$

- **Transpose ($X^T$):** Flips rows and columns so row $i$ becomes column $i$. Here, $X^T$ has 3 rows (one for the bias, one for footfall, one for discount) and 365 columns (one per day).
- **$X^T X$:** Multiplying $X^T$ ($3 \times 365$) by $X$ ($365 \times 3$) produces a compact **$3 \times 3$ symmetric square matrix**. Each entry is a dot product between two columns of $X$ (sums of squares and cross-products), summarizing the geometry and spread of the features.

## 3. Determinant and Matrix Rank

- **Determinant ($\det(X^T X)$):** A scalar measure of whether the $3 \times 3$ matrix $X^T X$ is invertible. If $\det(X^T X) = 0$, the matrix is **singular** (it squashes space into a lower dimension and has no inverse). A non-zero positive determinant confirms $X^T X$ is invertible.
- **Matrix Rank ($\text{rank}(X^T X)$):** The number of linearly independent rows or columns in $X^T X$. For 3 parameters ($w_0, w_1, w_2$), **full rank** means $\text{rank}(X^T X) = 3$.
- **Why full rank gives a unique solution:** If one feature were an exact linear combination of another (multicollinearity), the columns of $X$ would be linearly dependent, $\text{rank}(X^T X) < 3$, and infinitely many weight vectors would give the same predictions. When $\text{rank}(X^T X) = 3$, the linear system $(X^T X)w = X^T y$ has a **single unique solution**.

## 4. Derivation of the Normal Equation

We want weights $w$ that minimize the sum of squared errors (least-squares objective):
$$J(w) = \|Xw - y\|_2^2 = (Xw - y)^T (Xw - y)$$

Expanding this expression:
$$J(w) = w^T X^T X w - 2 y^T X w + y^T y$$

Taking the gradient with respect to $w$ and setting it to zero gives the minimum:
$$\nabla_w J(w) = 2 X^T X w - 2 X^T y = 0$$

Dividing by $2$ yields the **Normal Equation**:
$$(X^T X) w = X^T y$$

Mathematically, when $X^T X$ is invertible, $w = (X^T X)^{-1} X^T y$. In code, we solve $(X^T X) w = X^T y$ directly with `numpy.linalg.solve(X.T @ X, X.T @ y)` rather than computing an explicit matrix inverse, because direct linear solvers are faster and more numerically stable.
