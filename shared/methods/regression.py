"""shared.methods.regression — least squares, gradient descent, penalised regression and collinearity from scratch
(module 04). Coefficient vectors put the intercept first: beta = [b0, b1, …]."""
from __future__ import annotations

import numpy as np

__all__ = ["add_intercept", "ols_fit", "ols_gd", "predict", "r_squared", "ridge_fit", "soft_threshold", "lasso_cd", "vif"]


def _X(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def add_intercept(X) -> np.ndarray:
    """Prepend a column of ones so the first coefficient is the intercept.

    🗣️ Plain: lets the fitted line start somewhere other than zero — a patient with severity 0 still stays some days.
    💻 Developer: np.column_stack([ones(n), X]); O(n·d).
    🔬 Technical: the design matrix [1 | X]; its first column spans the constant functions.

    Hand-derived: add_intercept([[2], [3]]) = [[1, 2], [1, 3]].
    """
    X = _X(X)
    return np.column_stack([np.ones(len(X)), X])


def ols_fit(X, y) -> np.ndarray:
    """Ordinary least squares by the normal equations.

    🗣️ Plain: draw the line that makes the squared misses, added over every patient, as small as possible.
    💻 Developer: solve (AᵀA)β = Aᵀy with A = [1 | X]; O(n·d² + d³). Ill-conditioned when columns are nearly collinear.
    🔬 Technical: β̂ = (AᵀA)⁻¹Aᵀy, the orthogonal projection of y onto col(A); unbiased under E[ε | X] = 0. The
    coefficients are associations given the other columns, not effects of changing one.

    Hand-derived: ols_fit([0, 1, 2], [1, 3, 5]) = [1, 2] (y = 1 + 2x exactly).
    """
    A = add_intercept(X)
    return np.linalg.solve(A.T @ A, A.T @ np.asarray(y, float))


def ols_gd(X, y, lr: float = 0.1, n_iter: int = 5000) -> np.ndarray:
    """Least squares by gradient descent on the mean squared error.

    🗣️ Plain: start with a flat line and nudge it, many small steps, in whichever direction shrinks the misses.
    💻 Developer: β ← β − lr · (2/n) Aᵀ(Aβ − y); O(n·d) per step; diverges if lr is too large for the data's scale.
    🔬 Technical: converges to the OLS solution for 0 < lr < 1/λ_max((1/n)AᵀA); rate set by the condition number.

    Hand-derived: ols_gd([0, 1, 2], [1, 3, 5]) → [1, 2] to within 1e-6.
    """
    A, y = add_intercept(X), np.asarray(y, float)
    beta = np.zeros(A.shape[1])
    for _ in range(n_iter):
        beta -= lr * (2 / len(y)) * A.T @ (A @ beta - y)
    return beta


def predict(X, beta) -> np.ndarray:
    """Fitted values from an intercept-first coefficient vector.

    🗣️ Plain: plug a patient's values into the fitted line.
    💻 Developer: [1 | X] @ beta; O(n·d).
    🔬 Technical: ŷ = Aβ.

    Hand-derived: predict([3], [1, 2]) = [7].
    """
    return add_intercept(X) @ np.asarray(beta, float)


def r_squared(y, yhat) -> float:
    """Share of the outcome's variation the predictions account for.

    🗣️ Plain: 1 means the predictions hit every patient; 0 means no better than predicting the average for everyone;
    below 0 means worse.
    💻 Developer: 1 − SS_res/SS_tot; O(n).
    🔬 Technical: R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²; for OLS with an intercept on the training data it equals corr(y, ŷ)².

    Hand-derived: r_squared([1, 2, 3], [1, 2, 3]) = 1; r_squared([1, 2, 3], [2, 2, 2]) = 0.
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def ridge_fit(X, y, alpha: float) -> np.ndarray:
    """Ridge regression: least squares plus a penalty on the size of the slopes (not the intercept).

    🗣️ Plain: when many tests each say a little, shrink every weight towards zero so no single noisy test dominates.
    💻 Developer: centre X and y, solve (XcᵀXc + αI)β = Xcᵀyc, intercept = ȳ − x̄ᵀβ; O(n·d² + d³). Scale X first:
    the penalty treats every column's units as comparable.
    🔬 Technical: argmin ‖y − b0 − Xβ‖² + α‖β‖²₂; always invertible for α > 0; trades bias for variance.

    Hand-derived: ridge_fit([−1, 1], [−1, 1], alpha=2) = [0, 2/(2 + 2)] = [0, 0.5].
    """
    X, y = _X(X), np.asarray(y, float)
    xm, ym = X.mean(0), y.mean()
    Xc = X - xm
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return np.concatenate([[ym - xm @ beta], beta])


def soft_threshold(z: float, gamma: float) -> float:
    """Shrink towards zero by gamma, and to exactly zero inside ±gamma.

    🗣️ Plain: a weak signal is set to nothing at all; a strong one is kept but trimmed.
    💻 Developer: sign(z) · max(|z| − gamma, 0); O(1).
    🔬 Technical: the proximal operator of gamma·|·|, the step that gives the lasso exact zeros.

    Hand-derived: soft_threshold(3, 1) = 2; soft_threshold(−3, 1) = −2; soft_threshold(0.5, 1) = 0.
    """
    return float(np.sign(z) * max(abs(z) - gamma, 0.0))


def lasso_cd(X, y, alpha: float, n_iter: int = 1000, tol: float = 1e-10) -> np.ndarray:
    """Lasso by coordinate descent: least squares plus a penalty on the absolute slopes, which sets some to zero.

    🗣️ Plain: keep only the tests that earn their place; the rest get a weight of exactly zero and drop out of the panel.
    💻 Developer: centre X and y; cycle over columns, βⱼ ← S(xⱼᵀrⱼ/n, α) / (xⱼᵀxⱼ/n) with rⱼ the residual without j;
    O(n·d) per sweep. Scale X first.
    🔬 Technical: argmin (1/2n)‖y − b0 − Xβ‖² + α‖β‖₁; convex; among correlated columns it tends to keep one
    arbitrarily (elastic net groups them).

    Hand-derived: lasso_cd([−1, 1], [−2, 2], alpha=0.5) = [0, S(2, 0.5)/1] = [0, 1.5]; with alpha=3 the slope is 0.
    """
    X, y = _X(X), np.asarray(y, float)
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    n, d = Xc.shape
    beta = np.zeros(d)
    col_ss = (Xc ** 2).sum(0) / n
    for _ in range(n_iter):
        old = beta.copy()
        for j in range(d):
            r = yc - Xc @ beta + Xc[:, j] * beta[j]
            beta[j] = soft_threshold(Xc[:, j] @ r / n, alpha) / col_ss[j]
        if np.abs(beta - old).max() < tol:
            break
    return np.concatenate([[ym - xm @ beta], beta])


def vif(X) -> np.ndarray:
    """Variance inflation factor of each column: how much collinearity widens its coefficient's uncertainty.

    🗣️ Plain: 1 means a test tells you something the others do not; 10 means it is mostly predictable from the others,
    so its own weight is poorly pinned down.
    💻 Developer: for each column j, regress it on the rest (ols_fit), VIFⱼ = 1/(1 − R²ⱼ); O(d · OLS).
    🔬 Technical: Var(β̂ⱼ) = σ²/(nσ²ₓⱼ) · VIFⱼ; VIFⱼ = [R⁻¹]ⱼⱼ for the correlation matrix R.

    Hand-derived: columns [1, 2, 3, 4] and [1, −1, −1, 1] are orthogonal after centring, so vif = [1, 1].
    """
    X = _X(X)
    out = []
    for j in range(X.shape[1]):
        rest = np.delete(X, j, axis=1)
        fit = predict(rest, ols_fit(rest, X[:, j]))
        out.append(1 / (1 - r_squared(X[:, j], fit)))
    return np.array(out)
