"""shared.methods.regression — least squares, gradient descent, penalised regression and collinearity from scratch
(module 04). Coefficient vectors put the intercept first: beta = [b0, b1, …]."""
from __future__ import annotations

import numpy as np

__all__ = ["add_intercept", "ols_fit", "ols_gd", "predict", "r_squared", "leverage", "ols_intervals", "cooks_distance",
           "ridge_fit", "soft_threshold", "lasso_cd", "vif", "ols_coef", "ols_bootstrap"]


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


def leverage(X) -> np.ndarray:
    """Each patient's leverage: how much of their own fitted value comes from their own outcome.

    🗣️ Plain: a patient near the middle of the severity range barely steers the line; one at the edge has a long lever
    and can tilt it. Leverage depends only on where the patient sits on the input, never on how long they stayed.
    💻 Developer: diagonal of H = A(AᵀA)⁻¹Aᵀ with A = [1 | X], computed row-wise as Σⱼ (A(AᵀA)⁻¹)ᵢⱼ Aᵢⱼ without forming
    the n × n matrix; O(n·d² + d³) time, O(n·d) memory.
    🔬 Technical: hᵢ = Hᵢᵢ = ∂ŷᵢ/∂yᵢ; 0 ≤ hᵢ ≤ 1 and Σhᵢ = d + 1 (the coefficient count). With one input,
    hᵢ = 1/n + (xᵢ − x̄)²/Σⱼ(xⱼ − x̄)².

    Hand-derived: leverage([0, 1, 2, 3]): x̄ = 1.5, Σ(x − x̄)² = 5, so h = 1/4 + [2.25, 0.25, 0.25, 2.25]/5
    = [0.7, 0.3, 0.3, 0.7], summing to 2.
    """
    A = add_intercept(X)
    return np.einsum("ij,ij->i", A @ np.linalg.inv(A.T @ A), A)


def ols_intervals(X, y, X_new, level: float = 0.95) -> dict:
    """Least-squares fit with its confidence interval for the average outcome and its prediction interval for one new
    patient, at each row of X_new.

    🗣️ Plain: the line gives a best guess of the stay for a patient with this severity. The confidence interval says
    where the average stay of all such patients probably lies; it shrinks as more patients are fitted. The prediction
    interval says where one new patient's stay will probably fall; it never shrinks below the scatter of stays around
    the line, and it assumes that same scatter at every severity.
    💻 Developer: β̂ = ols_fit(X, y); σ̂² = Σeᵢ²/(n − d − 1); for each new row a, se_mean = σ̂·√(aᵀ(AᵀA)⁻¹a),
    se_pred = σ̂·√(1 + aᵀ(AᵀA)⁻¹a); limits fit ± t·se with t = T⁻¹_{n−d−1}((1 + level)/2) (scipy.special.stdtrit).
    Returns {"fit", "se_mean", "se_pred", "ci_lo", "ci_hi", "pi_lo", "pi_hi", "sigma", "df", "t"};
    O(n·d² + d³ + m·d²) time, O(n·d + m·d) memory.
    🔬 Technical: under yᵢ = aᵢᵀβ + εᵢ, εᵢ iid N(0, σ²): (ŷ(a) − aᵀβ)/se_mean ~ t_{n−d−1} and
    (Y_new − ŷ(a))/se_pred ~ t_{n−d−1}. With one input aᵀ(AᵀA)⁻¹a = 1/n + (x − x̄)²/Σ(xⱼ − x̄)², so both intervals widen
    away from x̄; only the confidence interval's width → 0 as n → ∞. Constant σ is assumed, not estimated per x.

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4]: β̂ = [1.3, 0.8], residuals [−0.3, 0.9, −0.9, 0.3], σ̂² = 1.8/2
    = 0.9, df 2, t = 4.30265273. At x = 1.5: fit 2.5, se_mean = √(0.9/4) = 0.47434165, CI (0.45907, 4.54093);
    se_pred = √(0.9 · 1.25) = 1.06066017, PI (−2.06365, 7.06365).
    """
    from scipy.special import stdtrit
    A, y = add_intercept(X), np.asarray(y, float)
    beta = np.linalg.solve(A.T @ A, A.T @ y)
    df = len(y) - A.shape[1]
    sigma = float(np.sqrt(((y - A @ beta) ** 2).sum() / df))
    An = add_intercept(X_new)
    q = np.einsum("ij,ij->i", An @ np.linalg.inv(A.T @ A), An)
    fit, t = An @ beta, float(stdtrit(df, (1 + level) / 2))
    se_mean, se_pred = sigma * np.sqrt(q), sigma * np.sqrt(1 + q)
    return {"fit": fit, "se_mean": se_mean, "se_pred": se_pred, "ci_lo": fit - t * se_mean, "ci_hi": fit + t * se_mean,
            "pi_lo": fit - t * se_pred, "pi_hi": fit + t * se_pred, "sigma": sigma, "df": df, "t": t}


def cooks_distance(X, y) -> np.ndarray:
    """Cook's distance: how far every fitted value moves when one patient is left out, scaled by the noise.

    🗣️ Plain: take one patient out, refit, and see how much the whole line jumps. A patient with a long lever (high
    leverage) and a big miss (large residual) moves it most; a big miss in the middle of the range moves it little.
    💻 Developer: e = y − ŷ, h = leverage(X), σ̂² = Σe²/(n − p), Dᵢ = eᵢ² hᵢ / (p σ̂² (1 − hᵢ)²) with p = d + 1
    coefficients; no refitting; O(n·d² + d³) time, O(n·d) memory.
    🔬 Technical: Dᵢ = ‖ŷ − ŷ₍₋ᵢ₎‖² / (p σ̂²), the closed form following from β̂₍₋ᵢ₎ = β̂ − (AᵀA)⁻¹aᵢeᵢ/(1 − hᵢ)
    (Cook 1977). Grows with both hᵢ/(1 − hᵢ)² and eᵢ²; no distributional cut-off is exact.

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4]: e = [−0.3, 0.9, −0.9, 0.3], h = [0.7, 0.3, 0.3, 0.7],
    σ̂² = 0.9, p = 2: D₀ = 0.09·0.7/(2·0.9·0.09) = 0.38888889, D₁ = 0.81·0.3/(2·0.9·0.49) = 0.27551020, symmetric.
    """
    A, y = add_intercept(X), np.asarray(y, float)
    e = y - A @ np.linalg.solve(A.T @ A, A.T @ y)
    h, p = leverage(X), A.shape[1]
    s2 = (e ** 2).sum() / (len(y) - p)
    return e ** 2 * h / (p * s2 * (1 - h) ** 2)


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


def ols_coef(X, y, level: float = 0.95) -> dict:
    """Least-squares coefficients with their standard errors and confidence intervals.

    🗣️ Plain: each coefficient is how much the outcome differs between two patients who differ by one unit on that
    column and agree on every other column in the model. Its interval is a range built so that, over many sets of
    records, 95 in 100 such ranges would hold the true value, if the model's assumptions hold. When a column is mostly
    predictable from the others, few patients differ on it alone, and its interval is wide.
    💻 Developer: A = [1 | X]; β̂ = solve(AᵀA, Aᵀy); σ̂² = Σe²/(n − p), p = d + 1; cov = σ̂²(AᵀA)⁻¹; se = √diag(cov);
    limits β̂ ± t·se, t = T⁻¹_{n−p}((1 + level)/2) (scipy.special.stdtrit). Returns {"beta", "se", "ci_lo", "ci_hi",
    "cov", "sigma", "df", "t"}; O(n·p² + p³) time, O(n·p + p²) memory.
    🔬 Technical: under y = Aβ + ε, ε ~ N(0, σ²I) given A, (β̂ⱼ − βⱼ)/seⱼ ~ t_{n−p}. For every slope j,
    [(AᵀA)⁻¹]ⱼⱼ = VIFⱼ / Σᵢ(xᵢⱼ − x̄ⱼ)², so seⱼ = σ̂·√VIFⱼ / √Σᵢ(xᵢⱼ − x̄ⱼ)².

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4]: β̂ = [1.3, 0.8], σ̂² = 0.9, AᵀA = [[4, 6], [6, 14]],
    (AᵀA)⁻¹ = [[0.7, −0.3], [−0.3, 0.2]], se = [√0.63, √0.18] = [0.79372539, 0.42426407], t(2) = 4.30265273, slope
    interval 0.8 ± 1.82546 = (−1.02546, 2.62546).
    """
    from scipy.special import stdtrit
    A, y = add_intercept(X), np.asarray(y, float)
    inv = np.linalg.inv(A.T @ A)
    beta = inv @ A.T @ y
    df = len(y) - A.shape[1]
    sigma = float(np.sqrt(((y - A @ beta) ** 2).sum() / df))
    cov = sigma ** 2 * inv
    se, t = np.sqrt(np.diag(cov)), float(stdtrit(df, (1 + level) / 2))
    return {"beta": beta, "se": se, "ci_lo": beta - t * se, "ci_hi": beta + t * se, "cov": cov, "sigma": sigma,
            "df": df, "t": t}


def ols_bootstrap(X, y, n_boot: int = 1000, seed: int = 42) -> np.ndarray:
    """Least-squares coefficients refitted on patients resampled with replacement (the pairs bootstrap).

    🗣️ Plain: make up a new set of records the same size from the patients you have, picking at random and putting
    each back, so some patients appear twice and some not at all; refit; repeat. How far a coefficient moves from one
    refit to the next stands in for how far it would move from one set of records to the next.
    💻 Developer: rng = default_rng(seed); for b in range(n_boot): i = rng.integers(0, n, n); B[b] = ols_fit(X[i], y[i]).
    Returns an (n_boot, d + 1) array, intercept first. O(n_boot·(n·d² + d³)) time, O(n_boot·d + n·d) memory. Raises
    LinAlgError if a resample's columns are exactly collinear.
    🔬 Technical: rows (xᵢ, yᵢ) are drawn i.i.d. from their empirical distribution (Freedman 1981), so the method does
    not assume constant error variance; the SD of column j of B estimates the sampling SD of β̂ⱼ, and B's covariance
    estimates Cov(β̂).

    Hand-derived: X = [0, 1, …, 9], y = 1 + 2x exactly: every resample with two or more distinct x fits [1, 2], so with
    seed 42 every row is [1, 2] to within 1e-9.
    """
    X, y = _X(X), np.asarray(y, float)
    rng, n = np.random.default_rng(seed), len(y)
    out = np.empty((n_boot, X.shape[1] + 1))
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        out[b] = ols_fit(X[i], y[i])
    return out
