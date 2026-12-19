"""shared.methods.regression — least squares, gradient descent, penalised regression and collinearity from scratch
(module 04). Coefficient vectors put the intercept first: beta = [b0, b1, …]."""
from __future__ import annotations

import numpy as np

__all__ = ["add_intercept", "ols_fit", "ols_gd", "predict", "r_squared", "leverage", "ols_intervals", "cooks_distance",
           "ridge_fit", "soft_threshold", "lasso_cd", "vif", "ols_coef", "ols_bootstrap", "poly_design", "poly_fit",
           "poly_predict", "poly_weights", "poly_cv_mse", "bias_variance", "elastic_net_cd", "elastic_net_path",
           "elastic_net_cv", "relative_risk", "bayes_linear_fit", "bayes_linear_predict", "bayes_linear_sample",
           "prior_coverage", "pinball_loss", "quantile_fit", "huber_fit", "ransac_trials", "ransac_fit",
           "isotonic_fit", "isotonic_predict", "gp_kernel", "gp_condition", "gp_fit", "gp_sparse", "gp_predict",
           "gp_fit_shared", "gp_rolling"]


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


def poly_design(x, degree: int, domain=(0.0, 10.0)) -> np.ndarray:
    """Polynomial columns of one input, up to a degree, in a well-conditioned (Legendre) basis.

    🗣️ Plain: turn each patient's dose into a row of numbers (a constant, the dose, its square, its cube, …, each
    rescaled) so that a curve of that degree can be fitted by ordinary least squares.
    💻 Developer: z = (2x − lo − hi)/(hi − lo) maps the domain to [−1, 1]; numpy.polynomial.legendre.legvander(z, degree)
    gives columns P₀(z) … P_degree(z), P₀ = 1. Returns an (n, degree + 1) array; O(n·degree) time and memory. Inputs
    outside the domain are allowed (z beyond ±1: extrapolation).
    🔬 Technical: the columns span the same space as 1, x, …, x^degree, so every least-squares fit, fitted value and
    hat matrix is identical to the raw-power one; only the conditioning differs (Legendre polynomials are orthogonal
    on [−1, 1], so a design spread evenly over the domain is far better conditioned than a raw-power Vandermonde).

    Hand-derived: poly_design([0, 5, 10], 2) has z = [−1, 0, 1], P₁ = z, P₂ = (3z² − 1)/2, so
    [[1, −1, 1], [1, 0, −0.5], [1, 1, 1]].
    """
    from numpy.polynomial import legendre
    lo, hi = domain
    z = (2 * np.asarray(x, float) - lo - hi) / (hi - lo)
    return legendre.legvander(z, int(degree))


def poly_fit(x, y, degree: int, domain=(0.0, 10.0)) -> np.ndarray:
    """Least-squares polynomial of one input: the curve of a given degree closest to the outcomes.

    🗣️ Plain: degree 1 is a straight line, degree 2 a single bend (a hump or a dip), degree 15 a curve that can bend
    fourteen times; each is drawn to make the squared misses, added over every patient, as small as possible.
    💻 Developer: A = poly_design(x, degree, domain); β̂ = numpy.linalg.lstsq(A, y) (SVD, no normal equations).
    Returns degree + 1 Legendre coefficients for poly_predict. Raises ValueError if fewer than degree + 1 patients.
    O(n·degree²) time, O(n·degree) memory.
    🔬 Technical: β̂ = argmin ‖y − Aβ‖² with A of full column rank when the n ≥ degree + 1 inputs are distinct; with
    n = degree + 1 the curve passes through every point (interpolation) and the training error is 0. Nested in the
    degree, so the training error never rises as the degree does.

    Hand-derived: poly_fit([0, 5, 10], [0, 25, 100], 2) is x² exactly: x = 5(z + 1), x² = 25(z² + 2z + 1) and
    z² = (2P₂ + 1)/3, so β̂ = [100/3, 50, 50/3], and poly_predict(β̂, [2]) = [4].
    """
    A, y = poly_design(x, degree, domain), np.asarray(y, float)
    if len(y) < degree + 1:
        raise ValueError(f"degree {degree} needs at least {degree + 1} patients, not {len(y)}")
    return np.linalg.lstsq(A, y, rcond=None)[0]


def poly_predict(coef, x, domain=(0.0, 10.0)) -> np.ndarray:
    """Fitted values of a polynomial from poly_fit at new inputs.

    🗣️ Plain: read the fitted curve's height at each new patient's dose.
    💻 Developer: poly_design(x, len(coef) − 1, domain) @ coef; O(m·degree).
    🔬 Technical: f̂(x) = Σₖ β̂ₖ Pₖ(z(x)); the same domain as the fit must be used.

    Hand-derived: poly_predict([100/3, 50, 50/3], [2]) = [4] (the curve x²).
    """
    coef = np.asarray(coef, float)
    return poly_design(x, len(coef) - 1, domain) @ coef


def poly_weights(x, degree: int, x0, domain=(0.0, 10.0)) -> np.ndarray:
    """The weight each patient's outcome carries in the fitted curve's height at new inputs x0.

    🗣️ Plain: the fitted height at one dose is a weighted vote of every patient's response. A straight line gives
    each patient a modest say; a very bendy curve gives some large positive votes and others large negative ones, so
    each patient's random part is multiplied up.
    💻 Developer: A = poly_design(x), A₀ = poly_design(x0); W = A₀ (AᵀA)⁻¹ Aᵀ, via pinv(A). Returns an (m, n) array:
    row j holds the weights for x0[j], and W @ y = poly_predict(poly_fit(x, y), x0). O(n·degree² + m·n·degree).
    🔬 Technical: f̂(x₀) = w(x₀)ᵀy is linear in y. With yᵢ = f(xᵢ) + εᵢ, εᵢ iid (0, σ²), the inputs held fixed:
    E f̂(x₀) = wᵀf(x), so bias(x₀) = wᵀf(x) − f(x₀), and Var f̂(x₀) = σ²‖w‖². Σᵢwᵢ = 1 (the constant is in the basis),
    and bias(x₀) = 0 whenever f is a polynomial of at most this degree.

    Hand-derived: x = [0, 1, 2], degree 1, x0 = [1, 2]: at the mean input each weight is 1/3; at x0 = 2 the weights
    are 1/3 + (xᵢ − 1)(2 − 1)/2 = [−1/6, 1/3, 5/6].
    """
    return poly_design(x0, degree, domain) @ np.linalg.pinv(poly_design(x, degree, domain))


def poly_cv_mse(x, y, degrees, k: int = 5, seed: int | None = None, domain=(0.0, 10.0)) -> np.ndarray:
    """k-fold cross-validated mean squared error of a polynomial fit, for each degree.

    🗣️ Plain: hide a fifth of the patients, fit the curve to the rest, and see how badly it misses the hidden ones;
    do it five times so every patient is hidden once; the degree with the smallest average miss wins.
    💻 Developer: folds = evaluation.kfold_indices(n, k, seed) (the same folds for every degree); for each degree d,
    mean over folds of mean((y_test − poly_predict(poly_fit(x_train, y_train, d), x_test))²). Returns one value per
    degree. O(len(degrees)·k·n·d²) time.
    🔬 Technical: estimates the expected squared error on a new patient of the procedure fitted to (k − 1)n/k
    patients (Stone 1974); the fold scores share patients, so their spread understates its uncertainty; degrees need
    (k − 1)n/k ≥ d + 1.

    Hand-derived: x = [0, 1, 2, 3], y = [1, 1, 1, 5], degree 0 (a constant), k = 4 in order (leave one out): the
    hidden 1s are predicted 7/3, each missing by 4/3; the hidden 5 is predicted 1, missing by 4; mean
    (3·16/9 + 16)/4 = 16/3. A straight line through y = 1 + 2x is never missed: 0.
    """
    from .evaluation import kfold_indices
    x, y = np.asarray(x, float), np.asarray(y, float)
    folds = kfold_indices(len(y), k, seed)
    return np.array([np.mean([np.mean((y[te] - poly_predict(poly_fit(x[tr], y[tr], d, domain), x[te], domain)) ** 2)
                              for tr, te in folds]) for d in degrees])


def bias_variance(preds, truth, noise_var: float = 0.0) -> dict:
    """Split the expected squared error of a fitting procedure into squared bias, variance and noise, from refits on
    many independent studies.

    🗣️ Plain: fit the same kind of curve to many separate studies. *Bias* is how far the average of all those curves
    sits from the truth: a miss every study shares. *Variance* is how much the curves scatter around their own
    average: a miss that changes from study to study. *Noise* is the patients' own variation, which no curve can
    predict. For a new patient the expected squared miss is the three added together.
    💻 Developer: preds is (R studies, m points), truth (m,). mean = preds.mean(0); var = preds.var(0, ddof=1);
    bias2 = mean((mean − truth)²) − mean(var)/R (the plug-in squared bias minus its own Monte Carlo inflation);
    variance = mean(var); total = bias2 + variance + noise_var. Returns {"bias2", "variance", "noise", "total",
    "bias2_plugin", "mse"}, mse = mean((preds − truth)²) + noise_var, equal to total up to rounding. O(R·m).
    🔬 Technical: at a fixed x, E(Y − f̂(x))² = (E f̂(x) − f(x))² + Var f̂(x) + σ² when the new patient's noise is
    independent of the study (Geman, Bienenstock and Doursat 1992); averaged here over the m points. With R
    independent refits and Var f̂(x) finite, E[(f̄ − f)²] = bias² + Var/R, so subtracting var/R makes bias2 unbiased
    (it can fall slightly below 0 when the true bias is 0); bias2 + variance = mean((preds − truth)²) exactly. If
    Var f̂(x) is infinite (e.g. a high-degree polynomial whose random design can bunch), the returned means are set
    by the most extreme refits and estimate nothing finite.

    Hand-derived: preds = [[1, 3], [3, 5]], truth = [1, 3], noise 0.5: means [2, 4], plug-in bias² 1, var (ddof 1)
    [2, 2] → 2, bias2 = 1 − 2/2 = 0, total = 0 + 2 + 0.5 = 2.5 = mse ((0 + 0 + 4 + 4)/4 + 0.5).
    """
    P, t = np.asarray(preds, float), np.asarray(truth, float)
    R = P.shape[0]
    var = P.var(0, ddof=1)
    plug = float(((P.mean(0) - t) ** 2).mean())
    b2, v = plug - float(var.mean()) / R, float(var.mean())
    return {"bias2": b2, "variance": v, "noise": float(noise_var), "total": b2 + v + noise_var, "bias2_plugin": plug,
            "mse": float(((P - t) ** 2).mean()) + noise_var}


def elastic_net_cd(X, y, alpha: float, l1_ratio: float = 0.5, n_iter: int = 100000, tol: float = 1e-12) -> np.ndarray:
    """Elastic net by coordinate descent: least squares plus a blend of the lasso's and ridge's penalties.

    🗣️ Plain: a blend of two ways to stop a model trusting noise. The lasso part sets weak weights to exactly zero;
    the ridge part shrinks every weight a little and shares weight between tests that measure the same thing, so
    near-twins are kept together rather than one dropped at random.
    💻 Developer: centre X and y; G = XcᵀXc/n, c = Xcᵀyc/n; cycle over columns,
    βⱼ ← S(cⱼ − Σ_{k≠j} Gⱼₖβₖ, α·l1_ratio) / (Gⱼⱼ + α(1 − l1_ratio)), until no βⱼ moves more than tol; O(n·d²) once
    for G, then O(d²) per sweep. Scale X first. Nearly collinear columns make the sweeps crawl (hundreds per α).
    🔬 Technical: argmin (1/2n)‖y − b0 − Xβ‖² + α(ρ‖β‖₁ + ½(1 − ρ)‖β‖²₂) with ρ = l1_ratio (Zou and Hastie 2005, in
    glmnet's scaling); strictly convex for ρ < 1, so the minimiser is unique. ρ = 1 is the lasso (lasso_cd); ρ = 0 is
    ridge, equal to ridge_fit with its alpha = nα. Coordinate descent converges for a smooth loss plus a separable
    convex penalty (Tseng 2001).

    Hand-derived: X = [−1, 1], y = [−2, 2]: G = 1, c = 2; β = S(2, 1·0.5)/(1 + 1·0.5) = 1.5/1.5 = 1, so
    elastic_net_cd([−1, 1], [−2, 2], alpha=1, l1_ratio=0.5) = [0, 1].
    """
    X, y = _X(X), np.asarray(y, float)
    xm, ym = X.mean(0), y.mean()
    Xc = X - xm
    G, c = Xc.T @ Xc / len(y), Xc.T @ (y - ym) / len(y)
    H = G + alpha * (1 - l1_ratio) * np.eye(X.shape[1])
    beta = _cd_gram(H, c, alpha * l1_ratio, np.zeros(X.shape[1]), n_iter, tol)
    return np.concatenate([[ym - xm @ beta], beta])


def _cd_gram(H, c, l1: float, b, n_iter: int = 100000, tol: float = 1e-12) -> np.ndarray:
    """argmin ½bᵀHb − cᵀb + l1‖b‖₁ by cyclic coordinate descent from b: bⱼ ← S(cⱼ − Σ_{k≠j} Hⱼₖbₖ, l1) / Hⱼⱼ."""
    b = np.array(b, float)
    g = c - H @ b                                                  # c − Hb, kept up to date as each weight moves
    for _ in range(n_iter):
        move = 0.0
        for j in range(len(b)):
            new = soft_threshold(g[j] + H[j, j] * b[j], l1) / H[j, j] if H[j, j] > 0 else 0.0
            if new != b[j]:
                g -= H[:, j] * (new - b[j])
                move, b[j] = max(move, abs(new - b[j])), new
        if move < tol:
            break
    return b


def _feature_sign(H, c, l1: float, b) -> np.ndarray:
    """argmin ½bᵀHb − cᵀb + l1‖b‖₁ by feature-sign search (Lee, Battle, Raina and Ng 2007), warm-started at b.
    Its step needs the active block of H invertible; where it is not (a lasso with as many active weights as the
    patients allow), or the steps run out, coordinate descent finishes from where the search stopped."""
    d, b = len(c), np.array(b, float)
    if l1 == 0:                                                    # ridge: no kinks, one linear solve
        return np.linalg.solve(H, c)
    f = lambda v: 0.5 * v @ H @ v - c @ v + l1 * np.abs(v).sum()
    tol = 1e-12 + 1e-9 * max(np.abs(c).max(), l1)
    for _ in range(4 * d + 50):
        g, nz = c - H @ b, b != 0
        gap = np.where(nz, -np.inf, np.abs(g) - l1)                # how far each zero weight breaks optimality
        j = int(np.argmax(gap))
        if gap[j] <= tol and np.all(np.abs(g[nz] - l1 * np.sign(b[nz])) <= tol):
            return b
        th = np.sign(b)
        if gap[j] > tol:
            th[j] = np.sign(g[j])                                  # activate the worst violator
        for _ in range(4 * d + 50):                                # feature-sign steps with the signs th fixed
            A = np.flatnonzero(th)
            new = np.zeros(d)
            new[A], _, rank, _ = np.linalg.lstsq(H[np.ix_(A, A)], c[A] - l1 * th[A], rcond=None)
            if rank < len(A):                                      # singular active block: no unique step
                return _cd_gram(H, c, l1, b, 2000, 1e-9)
            cand = [new]
            for k in A[(b[A] != 0) & (np.sign(new[A]) != np.sign(b[A]))]:   # where a weight crosses zero on b → new
                q = b + b[k] / (b[k] - new[k]) * (new - b)
                q[k] = 0.0
                cand.append(q)
            b = min(cand, key=f)
            b[np.abs(b) < 1e-15] = 0.0
            th, g, nz = np.sign(b), c - H @ b, b != 0
            if np.all(np.abs(g[nz] - l1 * th[nz]) <= tol):
                break
    return _cd_gram(H, c, l1, b, 2000, 1e-9)                       # out of steps: finish by coordinate descent


def elastic_net_path(X, y, l1_ratio: float = 0.5, alphas=None, n_alphas: int = 50, eps: float | None = None,
                     standardise: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The elastic net (the lasso at l1_ratio = 1, ridge at 0) at every penalty strength on a grid, strongest first.

    🗣️ Plain: start with a penalty so strong that every test's weight is zero, then relax it step by step and watch
    which tests come in, in what order, and how far each weight grows.
    💻 Developer: standardise X (column mean, SD with divisor n) and centre y; G, c as in elastic_net_cd. Grid:
    α_max = max|c|/max(l1_ratio, 0.001) (for l1_ratio > 0 the smallest α at which every weight is 0) down to
    eps·α_max, log-spaced (eps 0.001 if n ≥ d, else 0.01, as glmnet). At each α, warm-started from the last, solve
    exactly by feature-sign search (Lee et al. 2007): bring in the zero weight whose gradient most exceeds the l1
    penalty, solve the active weights' linear system with their signs fixed, stop at the first sign change if that
    lowers the objective, repeat. Returns (alphas, coefs), coefs on X's own scale, intercept first, shape
    (n_alphas, d + 1). O(n·d²) once for G, then O(|A|³) per step for |A| active weights, a few steps per α. Where
    the active block is singular (a lasso with fewer patients than inputs, near the weak end of its path) coordinate
    descent takes over (until no weight moves 1e-9 in a sweep, at most 2,000 sweeps), so those weights are close, not
    exact.
    🔬 Technical: the objective of elastic_net_cd on standardised columns z = (x − x̄)/s, so the penalty counts every
    column's SD as one unit, mapped back by β = β_z/s, b0 = ȳ − x̄ᵀβ. Feature-sign search reaches the exact minimiser
    in finitely many steps, the objective falling strictly at each (Lee et al. 2007); it needs the active block of
    G + α(1 − ρ)I invertible, which holds for ρ < 1 and, for the lasso, for columns in general position.

    Hand-derived: X = [−1, 1], y = [−2, 2] is already standardised and c = 2. For l1_ratio = 1 the slope is S(2, α):
    alphas [2, 1, 0.5] → slopes [0, 1, 1.5]. For l1_ratio = 0.5 the default α_max is 2/0.5 = 4, and at α = 1 the
    slope is S(2, 0.5)/1.5 = 1.
    """
    X, y = _X(X), np.asarray(y, float)
    n, d = X.shape
    xm, s = X.mean(0), X.std(0)
    s = np.where((s > 0) & standardise, s, 1.0)
    Z, ym = (X - xm) / s, y.mean()
    G, c = Z.T @ Z / n, Z.T @ (y - ym) / n
    if alphas is None:
        amax = np.abs(c).max() / max(l1_ratio, 1e-3)
        alphas = amax * np.logspace(0, np.log10(eps or (1e-3 if n >= d else 1e-2)), n_alphas)
    alphas = np.asarray(alphas, float)
    b, out = np.zeros(d), np.empty((len(alphas), d + 1))
    for i, a in enumerate(alphas):
        b = _feature_sign(G + a * (1 - l1_ratio) * np.eye(d), c, a * l1_ratio, b)
        beta = b / s
        out[i] = np.concatenate([[ym - xm @ beta], beta])
    return alphas, out


def elastic_net_cv(X, y, l1_ratio: float = 0.5, alphas=None, k: int = 5, seed: int | None = None,
                   n_alphas: int = 50, eps: float | None = None) -> dict:
    """k-fold cross-validated mean squared error along an elastic net path, and the fit at the α it picks.

    🗣️ Plain: to choose how hard to penalise, hide a fifth of the patients, fit at every penalty strength on the
    rest, score each fit on the hidden fifth, and repeat until every patient has been hidden once; keep the strength
    with the smallest average miss, and refit on all the patients at that strength.
    💻 Developer: alphas from elastic_net_path on all patients unless given; folds = evaluation.kfold_indices(n, k,
    seed); per fold, elastic_net_path(X_train, y_train, l1_ratio, alphas) and mean((y_test − ŷ)²) at each α.
    Returns {"alphas", "cv" (k × m fold scores), "mean", "se" (fold SD/√k), "best" (index of the least mean),
    "alpha", "coef" (all patients at that α, intercept first), "path" (all patients, every α)}. O((k + 1)·path).
    🔬 Technical: mean(α) estimates the expected squared error on a new patient of the procedure fitted to
    (k − 1)n/k patients at α (Stone 1974); the least of m such estimates is optimistic as an estimate of its own
    error, and the fold scores share patients, so "se" understates the uncertainty. Each fold is standardised on
    its own training patients.

    Hand-derived: x = [0, 1, 2, 3], y = [0, 0, 0, 4], k = 4 in order (leave one out), one α so large that every
    slope is 0: each fit predicts its training mean, missing the hidden 0s by 4/3 and the hidden 4 by 4; mean
    (3·16/9 + 16)/4 = 16/3.
    """
    from .evaluation import kfold_indices
    X, y = _X(X), np.asarray(y, float)
    alphas, path = elastic_net_path(X, y, l1_ratio, alphas, n_alphas, eps)
    cv = np.array([((y[te, None] - add_intercept(X[te]) @ elastic_net_path(X[tr], y[tr], l1_ratio, alphas)[1].T) ** 2)
                   .mean(0) for tr, te in kfold_indices(len(y), k, seed)])
    m = cv.mean(0)
    best = int(np.argmin(m))
    return {"alphas": alphas, "cv": cv, "mean": m, "se": cv.std(0, ddof=1) / np.sqrt(k), "best": best,
            "alpha": float(alphas[best]), "coef": path[best], "path": path}


def relative_risk(pred, truth) -> float:
    """Relative risk in the sense of Hastie, Tibshirani and Tibshirani (2018): a fit's mean squared distance from the
    true mean, as a share of the true mean's own variance. Not the epidemiologists' risk ratio.

    🗣️ Plain: how far a fitted score sits from the true score, over new patients, on a scale where 0 is the truth
    itself and 1 is giving every patient the same average score.
    💻 Developer: mean((pred − truth)²) / var(truth), both over the same new patients (var with divisor n); O(n).
    🔬 Technical: RR(f̂) = E(f̂(x₀) − f(x₀))² / Var f(x₀). For linear f = b₀ + xᵀβ₀ and f̂ = b̂₀ + xᵀβ̂ with
    x₀ ~ (μ, Σ): [(β̂ − β₀)ᵀΣ(β̂ − β₀) + (b̂₀ − b₀ + μᵀ(β̂ − β₀))²] / β₀ᵀΣβ₀, Hastie et al.'s §3.1 definition plus
    the intercept they omit. The constant f̂ = E f(x₀) scores 1.

    Hand-derived: truth [−1, 1]: pred [0, 0] → 1/1 = 1; pred [−0.5, 0.5] → 0.25/1 = 0.25.
    """
    p, t = np.asarray(pred, float), np.asarray(truth, float)
    return float(((p - t) ** 2).mean() / t.var())


# ── Bayesian linear regression (04.05.01) ───────────────────────────────────────────────────────────────────────────
def _design(X) -> np.ndarray:
    """[1 | X] with any leading batch dimensions: X is (n,), (n, d) or (…, n, d)."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.concatenate([np.ones(X.shape[:-1] + (1,)), X], axis=-1)


def bayes_linear_fit(X, y, prior_mean=None, prior_prec=None, nu0: float = 0.0, s0: float = 0.0,
                     level: float = 0.95) -> dict:
    """Bayesian linear regression with the noise level unknown: the Normal–inverse-gamma conjugate update.

    🗣️ Plain: before any patient, write down a belief about each coefficient, a best guess and how many patients'
    worth of evidence it carries, or no belief at all (a flat prior). The patients' outcomes then pull each guess towards
    what they show, more so the more patients there are. The answer (the posterior) gives each coefficient a best guess
    and a range that holds it with 95% probability, if the model and the prior are right. With a flat prior the answer
    is the least-squares line and its usual 95% interval, number for number.
    💻 Developer: A = [1 | X] (n × p); Λ = Λ₀ + AᵀA; m = solve(Λ, Λ₀m₀ + Aᵀy); ν = ν₀ + n + rank(Λ₀) − p;
    s² = (ν₀s₀² + ‖y − Am‖² + (m − m₀)ᵀΛ₀(m − m₀))/ν; scale = s·√diag(Λ⁻¹), the scale of each coefficient's t;
    sd = scale·√(ν/(ν − 2)), its standard deviation (returned as inf for ν ≤ 2: infinite for
    1 < ν ≤ 2, undefined for ν ≤ 1); limits m ∓ t·scale with t = T⁻¹_ν((1 + level)/2);
    p_below = P(βⱼ < 0) = T_ν(−m/scale). prior_prec None (or zeros) is the flat prior; a zero row and column leaves that
    coefficient flat. Leading batch dimensions on X (…, n, d) and y (…, n) fit many data sets in one call. Returns
    {"mean", "prec", "cov" (Λ⁻¹, in units of σ²), "df", "s2", "scale", "sd", "lo", "hi", "p_below", "t"};
    O(n·p² + p³) time and O(n·p + p²) memory per data set.
    🔬 Technical: y | β, σ² ~ N(Aβ, σ²I); σ² ~ Scaled-Inv-χ²(ν₀, s₀²) (ν₀ = 0: the reference prior p(σ²) ∝ 1/σ²);
    β | σ² ~ N(m₀, σ²Λ₀⁻¹) on the range of Λ₀ and flat on its null space (k = rank Λ₀). Then β | σ², y ~ N(m, σ²Λ⁻¹),
    σ² | y ~ Scaled-Inv-χ²(ν, s²) and β | y ~ t_ν(m, s²Λ⁻¹), multivariate t, whose covariance is ν/(ν − 2)·s²Λ⁻¹ for
    ν > 2 (so a t's scale is not its standard deviation); Λ must be invertible and ν > 0. With
    Λ₀ = 0 and ν₀ = 0, m = β̂_OLS, ν = n − p and s² = RSS/(n − p): the credible intervals are the OLS t intervals.
    A prior that disagrees with the data raises s² through (m − m₀)ᵀΛ₀(m − m₀). Feeding a posterior back in as the
    prior (m₀, Λ₀, ν₀, s₀) = (m, Λ, ν, s) and updating on new patients gives the posterior from all patients at once.

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4]. Flat: m = [1.3, 0.8], ν = 2, s² = 0.9, slope scale √0.18 =
    0.42426407 (ols_coef's se; sd inf at ν = 2), P(slope < 0) = T₂(−1.8856) = ½(1 − 0.8) = 0.1. Slope prior m₀ = 0, Λ₀ = diag(0, 5): Sxx = 5, Sxy = 4,
    slope (4 + 0)/(5 + 5) = 0.4, intercept 2.5 − 0.4·1.5 = 1.9; residuals [−0.9, 0.7, −0.7, 0.9] give 2.6, plus
    5·0.4² = 0.8, so s² = 3.4/3; Λ⁻¹ = [[0.475, −0.15], [−0.15, 0.1]], slope scale √(3.4/30) = 0.33665016, slope sd
    0.33665016·√3 = 0.58309519, t₃ = 3.18244631, interval (−0.67137107, 1.47137107), P(slope < 0) = 0.16012768.
    """
    from scipy.special import stdtr, stdtrit
    A, y = _design(X), np.asarray(y, float)
    n, p = A.shape[-2], A.shape[-1]
    m0 = np.zeros(p) if prior_mean is None else np.asarray(prior_mean, float)
    L0 = np.zeros((p, p)) if prior_prec is None else np.asarray(prior_prec, float)
    k = np.linalg.matrix_rank(L0) if np.any(L0) else 0
    At = np.swapaxes(A, -1, -2)
    L = L0 + At @ A
    m = np.linalg.solve(L, L0 @ m0[..., None] + At @ y[..., None])[..., 0]
    nu = nu0 + n + k - p
    d = m - m0
    rss = ((y - (A @ m[..., None])[..., 0]) ** 2).sum(-1)
    s2 = (nu0 * s0 ** 2 + rss + np.einsum("...i,...ij,...j->...", d, L0, d)) / nu
    cov = np.linalg.inv(L)
    sc = np.sqrt(np.asarray(s2)[..., None] * np.diagonal(cov, axis1=-2, axis2=-1))
    nu_a = np.asarray(nu, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sd = sc * np.where(nu_a > 2, np.sqrt(nu_a / (nu_a - 2)), np.inf)[..., None]
    t = stdtrit(nu, (1 + level) / 2) * np.ones(np.shape(s2))
    out = {"mean": m, "prec": L, "cov": cov, "df": nu, "s2": s2, "scale": sc, "sd": sd, "lo": m - t[..., None] * sc,
           "hi": m + t[..., None] * sc, "p_below": stdtr(nu, -m / sc), "t": t}
    return {k_: (float(v) if np.ndim(v) == 0 else v) for k_, v in out.items()}


def bayes_linear_predict(post: dict, X_new, level: float = 0.95) -> dict:
    """The posterior's band for the average outcome, and for one new patient, at each row of X_new.

    🗣️ Plain: every line the posterior still allows gives a predicted outcome at each dose; the band holds the true
    average outcome there with 95% probability, if the model is right. It is narrowest near the middle of the patients'
    values and widens with distance from it, because a small change in slope moves the line most far from that middle.
    The band for one new patient adds the patients' own scatter, so it never narrows below that.
    💻 Developer: a = [1 | x]; fit = aᵀm; q = aᵀΛ⁻¹a; scale_mean = s√q; scale_pred = s√(1 + q) (the t's scales, not
    standard deviations); band fit ∓ t·scale with
    t = T⁻¹_ν((1 + level)/2). Batched posteriors from bayes_linear_fit give batched bands; X_new is (m, d) for the same
    rows under every posterior, or (…, m, d) for rows of its own per posterior. Returns {"fit", "scale_mean",
    "scale_pred", "lo", "hi", "pred_lo", "pred_hi", "t"}; O(m·p²) per posterior.
    🔬 Technical: aᵀβ | y ~ t_ν(aᵀm, s²·aᵀΛ⁻¹a) and y_new | y ~ t_ν(aᵀm, s²(1 + aᵀΛ⁻¹a)). Under a flat prior with one
    input, aᵀΛ⁻¹a = 1/n + (x − x̄)²/Sxx: the band's half-width grows like |x − x̄| far from x̄, whether or not any patient
    sits near x. It measures distance from the centre of the data in the model's metric, not distance from the nearest
    patient, and it is conditional on the model's form.

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4], flat, x = 1.5: fit 2.5, scale_mean √(0.9·0.25) = 0.47434165,
    scale_pred √(0.9·1.25) = 1.06066017 (ols_intervals' se_mean and se_pred). Slope prior Λ₀ = diag(0, 5): fit 1.9 + 0.4·1.5 = 2.5,
    q = 0.475 − 2·0.15·1.5 + 0.1·2.25 = 0.25, scale_mean √(3.4/3·0.25) = 0.53229065; at x = 3, q = 0.475, scale_mean
    0.73371202.
    """
    from scipy.special import stdtrit
    a = _design(X_new)
    fit = np.einsum("...mp,...p->...m", a, post["mean"])
    q = np.einsum("...mi,...ij,...mj->...m", a, post["cov"], a)
    s2 = np.asarray(post["s2"])[..., None]
    sc_mean, sc_pred = np.sqrt(s2 * q), np.sqrt(s2 * (1 + q))
    t = (stdtrit(post["df"], (1 + level) / 2) * np.ones(np.shape(post["s2"])))[..., None]
    return {"fit": fit, "scale_mean": sc_mean, "scale_pred": sc_pred, "lo": fit - t * sc_mean, "hi": fit + t * sc_mean,
            "pred_lo": fit - t * sc_pred, "pred_hi": fit + t * sc_pred, "t": t[..., 0]}


def bayes_linear_sample(post: dict, n_draws: int, seed: int = 42) -> np.ndarray:
    """Coefficient vectors drawn from one posterior: each draw is a line the patients still allow.

    🗣️ Plain: instead of one best line, draw many lines, each as likely as the posterior says; where they fan out,
    the patients have not pinned the answer down.
    💻 Developer: σ² = ν s²/χ²_ν, then β = m + σ·Lz with LLᵀ = Λ⁻¹ and z ~ N(0, I); returns an (n_draws, p) array;
    O(n_draws·p²) time and memory.
    🔬 Technical: the two-stage draw is exact for β | y ~ t_ν(m, s²Λ⁻¹): σ² | y ~ Scaled-Inv-χ²(ν, s²) and
    β | σ², y ~ N(m, σ²Λ⁻¹). For ν > 2 the draws have mean m and covariance ν/(ν − 2)·s²Λ⁻¹.

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4], slope prior Λ₀ = diag(0, 5), ν = 3: 200,000 draws average
    [1.9, 0.4]; their slope variance approaches 3 · (3.4/3) · 0.1 = 0.34.
    """
    rng = np.random.default_rng(seed)
    m, cov, nu, s2 = np.asarray(post["mean"], float), np.asarray(post["cov"], float), post["df"], post["s2"]
    sig = np.sqrt(nu * s2 / rng.chisquare(nu, n_draws))
    z = rng.standard_normal((n_draws, len(m))) @ np.linalg.cholesky(cov).T
    return m + sig[:, None] * z


def prior_coverage(w, shift, se, level: float = 0.95, df=None):
    """How often a Normal-prior credible interval holds one fixed true coefficient, over repeated studies.

    🗣️ Plain: a prior pulls every study's answer part of the way towards the prior's guess. If that guess is right, the
    range is narrower and still holds the truth more often than promised; if it is wrong, every study is pulled the
    same wrong way, and the range, now narrower, misses the truth more often than promised. This gives the share of
    studies whose 95% range holds the truth, from the data's share of the answer and how far off the guess is.
    💻 Developer: δ = (1 − w)·shift/(w·se); σ known (df None): z = Φ⁻¹((1 + level)/2) and coverage =
    Φ(z/√w − δ) − Φ(−z/√w − δ). σ estimated on df degrees of freedom: z = T⁻¹_df((1 + level)/2) and the same expression
    with z·√u in place of z, averaged over u = s²/σ² ~ χ²_df/df at 400 quantile midpoints. shift is prior centre minus
    truth, se the data's own standard error at the true σ, w the data's share. Vectorised over w, shift, se and df;
    O(400) per value.
    🔬 Technical: with β̂ ~ N(β, se²) and m = wβ̂ + (1 − w)m₀, half-width z·√w·se (σ known):
    m − β ~ N((1 − w)(m₀ − β), w²se²), so P(|m − β| ≤ z√w·se) is the expression above; w = 1 gives level, and shift = 0
    gives 2Φ(z/√w) − 1 > level for w < 1. With σ² estimated by s², independent of β̂ with νs²/σ² ~ χ²_ν, the half-width
    is t_ν·√w·se·s/σ and conditioning on s gives the average; at w = 1 it is exactly level. In the Normal–inverse-gamma
    update s² also carries the prior–data clash term, which this ignores.

    Hand-derived: prior_coverage(1, 0, 1) = 0.95; prior_coverage(0.5, 0, 1) = 2Φ(1.95996·√2) − 1 = 2Φ(2.77181) − 1
    = 0.99442540; prior_coverage(0.5, 1, 1): δ = 1, Φ(1.77181) − Φ(−3.77181) = 0.96178675 − 0.00008103 = 0.96170572;
    prior_coverage(1, 0, 1, df=5) = P(|t₅| ≤ t₅,₀.₉₇₅) = 0.95 (to the quadrature's 1e-4).
    """
    from scipy.special import chdtri, ndtr, ndtri, stdtrit
    w, shift, se = (np.asarray(v, float) for v in (w, shift, se))
    delta = (1 - w) * shift / (w * se)
    if df is None:
        z = ndtri((1 + level) / 2)
        out = ndtr(z / np.sqrt(w) - delta) - ndtr(-z / np.sqrt(w) - delta)
    else:
        df = np.asarray(df, float)[..., None]
        u = chdtri(df, 1 - (np.arange(400) + 0.5) / 400) / df             # quantile midpoints of χ²_df / df
        z = stdtrit(df, (1 + level) / 2) * np.sqrt(u / np.asarray(w)[..., None])
        out = (ndtr(z - delta[..., None]) - ndtr(-z - delta[..., None])).mean(-1)
    return float(out) if np.ndim(out) == 0 else out


# ── quantile regression (04.06.01) ──────────────────────────────────────────────────────────────────────────────────
def pinball_loss(y, q, tau: float) -> float:
    """Mean pinball (check) loss of a plan q for outcomes y at quantile level tau: the score a tau-quantile minimises.

    🗣️ Plain: a bed is booked for q days and the patient stays y. If the patient stays longer, every day past the
    booking costs tau; if they leave early, every booked day left empty costs 1 − tau. At tau = 0.9 a day past the
    booking costs nine times a day left empty, so the cheapest booking is the stay only one patient in ten exceeds.
    💻 Developer: u = y − q; mean(max(tau·u, (tau − 1)·u)); vectorised, O(n). q may be one number or one per patient.
    🔬 Technical: ρ_τ(u) = u(τ − 1{u < 0}) (Koenker and Bassett 1978). E ρ_τ(Y − c) is convex in c with subgradient
    P(Y < c) − τ ≤ ∂ ≤ P(Y ≤ c) − τ, so it is minimised exactly at the τ-quantiles of Y; for a sample, at the sample
    τ-quantiles (any value between two order statistics when nτ is a whole number). τ = 0.5 gives half the mean absolute
    error. The loss is not invariant to a monotone transform of y, though its minimiser is.

    Hand-derived: y = [1, 2, 3, 4], q = 2.5, tau = 0.9: u = [−1.5, −0.5, 0.5, 1.5]; losses 0.1·1.5 = 0.15, 0.05,
    0.9·0.5 = 0.45, 1.35; mean 2.0/4 = 0.5. tau = 0.5, q = 2.5: mean |u|/2 = 0.5.
    """
    u = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * u, (tau - 1) * u)))


def quantile_fit(X, y, tau: float) -> np.ndarray:
    """Linear quantile regression: the line (or plane) whose pinball loss over the patients is smallest.

    🗣️ Plain: least squares draws the line through the middle of the patients by making squared misses small, so it
    tracks the average. Quantile regression instead tilts the misses: at tau = 0.9 a patient above the line costs nine
    times a patient below it, so the best line ends with about nine patients in ten below it, at every combination of
    the inputs if the line's form is right. tau = 0.5 gives the median line.
    💻 Developer: a linear programme solved by HiGHS (scipy.optimize.linprog): variables β (free), u⁺, u⁻ ≥ 0;
    minimise tau·Σu⁺ + (1 − tau)·Σu⁻ subject to Aβ + u⁺ − u⁻ = y, with A = [1 | X] built sparse. Returns the
    intercept-first β (use predict for fitted quantiles). n + p equality-constrained variables ×2; memory O(n·p);
    a few hundred milliseconds for n = 5,000, p = 14. Fits each tau separately, so lines for different tau can cross.
    🔬 Technical: β̂(τ) = argmin_β Σρ_τ(yᵢ − aᵢᵀβ) (Koenker and Bassett 1978). An optimal basic solution interpolates
    at least p patients (p = columns of A, if A has full rank); with N⁻, N⁰ and N⁺ the patients below, on and above the
    plane, N⁻ ≤ nτ ≤ N⁻ + N⁰ (with an intercept). If Q_τ(Y | x) = aᵀβ(τ), β̂(τ) is consistent and √n-asymptotically
    Normal with sandwich covariance τ(1 − τ)·D₁⁻¹D₀D₁⁻¹, D₁ = E[f(aᵀβ | x)aaᵀ], D₀ = E[aaᵀ]. Quantiles are equivariant:
    for increasing h, Q_τ(h(Y) | x) = h(Q_τ(Y | x)), so a line fitted to log stay gives the day-scale quantile by exp.

    Hand-derived: X = [0, 1, 2, 3], y = [1, 3, 2, 4]. tau = 0.5: of the six lines through two patients, y = 1 + x (through
    the first and last) leaves misses 1 and 1, total 2, the least; its directional derivative is positive in every
    direction, so β̂ = [1, 1]. tau = 0.9: y = 2.5 + 0.5x (through x = 1 and x = 3) has the other two 1.5 below, loss
    0.1·3 = 0.3, the least of the six and again a strict minimum, so β̂ = [2.5, 0.5].
    """
    from scipy import sparse
    from scipy.optimize import linprog
    A, y = add_intercept(X), np.asarray(y, float)
    n, p = A.shape
    eye = sparse.identity(n, format="csr")
    A_eq = sparse.hstack([sparse.csr_matrix(A), eye, -eye], format="csr")
    c = np.concatenate([np.zeros(p), np.full(n, tau), np.full(n, 1 - tau)])
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"quantile_fit: linprog status {res.status}: {res.message}")
    return res.x[:p]


# ── robust regression (04.07.01) ────────────────────────────────────────────────────────────────────────────────────
def huber_fit(X, y, epsilon: float = 1.345, scale: float | None = None, n_iter: int = 500, tol: float = 1e-10) -> dict:
    """Huber regression by iteratively reweighted least squares: squared misses while small, absolute once large.

    🗣️ Plain: least squares lets every patient pull on the line with a force that grows with their distance from it,
    so one wildly mistyped stay can pull harder than many honest records together. Huber caps the pull: a patient
    within ε typical misses of the line pulls as in least squares; one farther out pulls no harder than a patient at
    ε. The far patient is kept but turned down (given a smaller weight), never dropped. A large ε is least squares; a
    small ε moves towards the median line.
    💻 Developer: start at least squares; repeat: r = y − Aβ; s = median|r| / 0.6745 (unless scale is given);
    w = min(1, ε·s/|r|); β = solve(AᵀWA, AᵀWy); stop when max|Δβ| < tol. O(n·p² + p³) per iteration, tens of
    iterations; memory O(n·p). Returns beta (intercept first), scale, weights (from the final β), n_iter.
    epsilon=np.inf gives least squares.
    🔬 Technical: β̂ = argmin_β Σ ρ_ε((yᵢ − aᵢᵀβ)/s), ρ_ε(u) = u²/2 for |u| ≤ ε and ε|u| − ε²/2 beyond (Huber 1964);
    estimating equation Σ ψ_ε(rᵢ/s)·aᵢ = 0 with ψ_ε(u) = clip(u, −ε, ε). For fixed s the objective is convex and,
    because ψ(u)/u falls as |u| grows, each IRLS step does not increase it. With s re-estimated each step as
    median|r|/Φ⁻¹(¾) (the MAD scale of Venables and Ripley's rlm) the answer is a fixed point of the pair (β, s), not a
    minimiser of one objective. ε = 1.345 gives 95% asymptotic efficiency at the Normal with s known. ψ is bounded in
    the residual but the estimating equation is not bounded in aᵢ: a record with a wild input (a bad leverage point)
    can carry β̂ arbitrarily far on its own.

    Hand-derived: X = [0, 0, 0, 1, 1, 1], y = [0, 1, 10, 2, 3, 4], epsilon = 1, scale = 1. The design splits the
    records into two groups, so the intercept is group 0's Huber centre and the slope is group 1's centre minus it.
    Group 0 at m = 1: misses −1, 0, 9; ψ sums to −1 + 0 + 1 = 0, so m = 1 (its mean is 3.6667). Group 1 is symmetric
    about 3. β̂ = [1, 2]; weights [1, 1, 1/9, 1, 1, 1].
    """
    A, y = add_intercept(X), np.asarray(y, float)
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    for k in range(1, n_iter + 1):
        r = y - A @ beta
        s = float(scale) if scale is not None else float(np.median(np.abs(r)) / 0.6744897501960817)
        a = np.abs(r)
        w = np.where(a > epsilon * s, epsilon * s / np.where(a > 0, a, 1.0), 1.0)
        new = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))
        done = np.max(np.abs(new - beta)) < tol
        beta = new
        if done:
            break
    r = y - A @ beta
    s = float(scale) if scale is not None else float(np.median(np.abs(r)) / 0.6744897501960817)
    a = np.abs(r)
    w = np.where(a > epsilon * s, epsilon * s / np.where(a > 0, a, 1.0), 1.0)
    return {"beta": beta, "scale": s, "weights": w, "n_iter": k}


def ransac_trials(inlier_share, p: int, confidence: float = 0.99):
    """Random picks RANSAC needs so that, with the given confidence, at least one pick holds no corrupted record.

    🗣️ Plain: if 9 records in 10 are honest and one pick takes 6 records, a pick is all honest a little over half the
    time (0.9⁶ = 0.53), and 7 picks make it 99% sure that at least one is. With half the records corrupted a pick of 6
    is all honest 1 time in 64, and it takes 293 picks.
    💻 Developer: ceil(log(1 − confidence) / log(1 − w^p)); vectorised over w; O(1). w = 1 needs 1 pick.
    🔬 Technical: with N independent p-subsets, each all-clean with probability w^p, P(no clean subset) =
    (1 − w^p)^N ≤ 1 − c ⇔ N ≥ log(1 − c)/log(1 − w^p) (Fischler and Bolles 1981). Drawing a subset without replacement
    from a finite n gives C(wn, p)/C(n, p) < w^p, so the count is slightly optimistic; it also ignores degenerate
    subsets (skipped) and noise (an all-clean subset can still give a poor hypothesis).

    Hand-derived: w = 0.9, p = 6: 0.9⁶ = 0.531441, log 0.01 / log 0.468559 = 6.07 → 7. w = 0.5, p = 6: 1/64,
    log 0.01 / log(63/64) = 292.4 → 293. w = 0.5, p = 2: log 0.01 / log 0.75 = 16.01 → 17.
    """
    w = np.asarray(inlier_share, float)
    with np.errstate(divide="ignore"):
        n = np.where(w >= 1, 1.0, np.ceil(np.log(1 - confidence) / np.log1p(-(w ** p))))
    return int(n) if n.ndim == 0 else n.astype(int)


def ransac_fit(X, y, threshold: float, n_trials: int = 1000, seed: int = 42, chunk: int = 500) -> dict:
    """RANSAC (random sample consensus): the line the most records agree with, refitted on those records only.

    🗣️ Plain: pick the fewest records that fix a line (two for a straight line on one input), draw that line, and
    count the records within an agreed distance of it (the threshold). Repeat with many random picks. Keep the line the
    most records agree with: those records are the inliers, the rest are set aside as outliers. Then refit by least
    squares on the inliers alone. A pick that includes a mistyped record rarely wins, because few honest records sit
    near the line it draws.
    💻 Developer: A = [1 | X], p columns. For each of n_trials: draw p rows without replacement; skip the pick if
    A[rows] is singular (degenerate); β_t = solve(A[rows], y[rows]); inliers_t = |y − Aβ_t| ≤ threshold. Best = most
    inliers, ties to the smaller inlier sum of squares. Returns beta (least squares on the best inliers, intercept
    first), inliers (bool mask), beta_sample (the winning pick's line), n_inliers, n_degenerate. Vectorised in chunks:
    O(n_trials·(p³ + n·p)) time, O(chunk·n) memory. Random: another seed can give another answer.
    🔬 Technical: Fischler and Bolles (1981). Maximises the consensus |{i : |yᵢ − aᵢᵀβ| ≤ t}| over the finite set of
    minimal-sample hypotheses drawn, then refits by least squares on the winner's consensus set. With clean share w,
    some draw is all-clean with probability 1 − (1 − w^p)^N (ransac_trials). t is a tuning input in the units of y:
    clean records with |εᵢ| > t are trimmed too, and a corrupted record within t of the winner is kept. No 50% bound:
    it fails when some wrong hypothesis gathers more records within t than the right one, which can happen below half
    corrupted (a tight cluster of errors) or not until above it (scattered errors).

    Hand-derived: X = [0, 1, 2, 3, 4, 5], y = [1, 3, 5, 7, 9, 30], threshold 0.5. Any pair from the first five gives
    y = 1 + 2x with 5 inliers and inlier sum of squares 0; a pair with the sixth gives a line no third record lies within
    0.5 of (2 inliers). So inliers = [1, 1, 1, 1, 1, 0] and β̂ = [1, 2]. Least squares on all six: [−2.6190, 4.7143].
    """
    A, y = add_intercept(X), np.asarray(y, float)
    n, p = A.shape
    rng = np.random.default_rng(seed)
    best, n_deg = (-1, np.inf, None), 0
    for start in range(0, n_trials, chunk):
        m = min(chunk, n_trials - start)
        idx = np.argpartition(rng.random((m, n)), p - 1, axis=1)[:, :p]       # m picks of p distinct rows
        S = A[idx]                                                            # m × p × p
        ok = np.linalg.matrix_rank(S) == p
        n_deg += int(m - ok.sum())
        if not ok.any():
            continue
        B = np.linalg.solve(S[ok], y[idx[ok]][..., None])[..., 0]             # k × p
        R = np.abs(y[None, :] - B @ A.T)                                      # k × n
        inl = R <= threshold
        cnt, sse = inl.sum(1), np.where(inl, R ** 2, 0).sum(1)
        j = np.lexsort((sse, -cnt))[0]
        if (cnt[j], -sse[j]) > (best[0], -best[1]):
            best = (int(cnt[j]), float(sse[j]), (B[j], inl[j]))
    if best[2] is None:
        raise RuntimeError("ransac_fit: every pick was degenerate")
    b_s, mask = best[2]
    return {"beta": np.linalg.lstsq(A[mask], y[mask], rcond=None)[0], "inliers": mask, "beta_sample": b_s,
            "n_inliers": best[0], "n_degenerate": n_deg}


def isotonic_fit(x, y, weights=None) -> dict:
    """Isotonic regression by the pool-adjacent-violators algorithm (PAVA): the least-squares fit that never falls as
    x rises.

    🗣️ Plain: line the patients up by their score, lowest first. Give each score its share of patients with the
    disease. Walk up the line; wherever a group has a higher share than the group just above it, merge the two and give
    both their combined share; keep merging until the shares only rise. What is left is a staircase: each step is a
    run of neighbouring scores, and its height is the share of its patients who had the disease.
    💻 Developer: pool tied x first (weighted mean of y, summed weight); then one pass left to right with a stack of
    blocks (value, weight, first knot): push each knot; while the block below has value ≥ the top one, merge them
    (weighted mean). Returns {"knots": sorted distinct x, "values": the fit at each knot, "fitted": the fit at each
    input, in input order, "levels": each block's value, "weights": each block's summed weight, "first": index of each
    block's first knot}; O(n log n) for the sort and O(n) for the pass, each merge done once; memory O(n).
    🔬 Technical: f̂ = argmin Σᵢ wᵢ(yᵢ − f(xᵢ))² over non-decreasing f (Ayer et al. 1955; Barlow et al. 1972). The
    minimiser at the knots is unique; it is the left slope of the greatest convex minorant of the cumulative-sum diagram
    (Σw, Σwy), so each block's value is its weighted mean of y. The same f̂ minimises every Bregman loss under the order
    constraint, so for 0/1 y it is also the order-restricted maximum-likelihood estimate of P(Y = 1 | x), and a block
    at either end can be exactly 0 or 1. Adjacent blocks with equal values are merged, so levels rise strictly.

    Hand-derived: x = [1, 2, 3, 4, 5], y = [1, 3, 2, 4, 3.5]: 3 > 2 pools to 2.5; 4 > 3.5 pools to 3.75 →
    [1, 2.5, 2.5, 3.75, 3.75], three blocks. Outcomes y = [0, 1, 0, 0, 1, 1] at x = 1..6: 1 > 0 pools to ½, then
    ½ > 0 pools to ⅓; the last two are equal and pool to 1 → [0, ⅓, ⅓, ⅓, 1, 1], levels [0, ⅓, 1]. Tied x = [1, 1, 2],
    y = [0, 1, 0]: the tie gives ½ with weight 2, which pools with 0 to ⅓.
    """
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    w = np.ones_like(y) if weights is None else np.asarray(weights, float).ravel()
    knots, inv = np.unique(x, return_inverse=True)
    W, S = np.bincount(inv, weights=w), np.bincount(inv, weights=w * y)
    val, wt, first = [], [], []
    for k in range(len(knots)):
        v, ww, f0 = S[k] / W[k], W[k], k
        while val and val[-1] >= v:                       # the block below is not lower: merge it in
            v, ww, f0 = (val[-1] * wt[-1] + v * ww) / (wt[-1] + ww), wt[-1] + ww, first[-1]
            val.pop(); wt.pop(); first.pop()
        val.append(v); wt.append(ww); first.append(f0)
    first = np.array(first)
    values = np.repeat(val, np.diff(np.r_[first, len(knots)]))
    return {"knots": knots, "values": values, "fitted": values[inv], "levels": np.array(val), "weights": np.array(wt),
            "first": first}


def isotonic_predict(model: dict, x_new) -> np.ndarray:
    """Read a fitted isotonic staircase at new scores.

    🗣️ Plain: find the new patient's score on the staircase and read off the step's height. Between the last score of
    one step and the first score of the next, the height rises along a straight ramp. Below the lowest score or above
    the highest one seen when fitting, the end step's height is used: the staircase does not guess beyond its data.
    💻 Developer: np.interp(x_new, model["knots"], model["values"]); O(m log n) for m new scores; the same values as
    sklearn's IsotonicRegression(out_of_bounds="clip").predict.
    🔬 Technical: the piecewise-linear interpolant of (knotₖ, f̂ₖ), constant beyond the end knots; non-decreasing,
    because f̂ is. On a knot it returns f̂ exactly; inside a block it is flat.

    Hand-derived: the staircase fitted to x = [1, 2, 3, 4, 5], y = [1, 3, 2, 4, 3.5] (values [1, 2.5, 2.5, 3.75,
    3.75]): at 0 → 1 (flat below), 1.5 → 1.75 (half-way up the ramp from 1 to 2.5), 2.5 → 2.5 (inside a block),
    3.5 → 3.125, 9 → 3.75 (flat above).
    """
    return np.interp(np.asarray(x_new, float), model["knots"], model["values"])


# ── Gaussian process regression (04.09.01) ──────────────────────────────────────────────────────────────────────────
GP_PARAMS = {"rbf": ("sd", "ell"), "per": ("sd", "ell_p", "period"), "rbf+per": ("sd", "ell", "sd_p", "ell_p", "period"),
             "rbf*per": ("sd", "ell", "ell_p", "period")}   # each kernel's hyperparameters, in the order gp_fit fits them


def _gp_cov(x1, x2, kind: str, th: dict, grad: bool = False):
    """K(x1, x2) and, if grad, [∂K/∂log θⱼ] in GP_PARAMS order (the noise not included)."""
    d = np.asarray(x1, float)[:, None] - np.asarray(x2, float)[None, :]
    def se(ell): return np.exp(-d ** 2 / (2 * ell ** 2))
    def pe(ell, p): return np.exp(-2 * np.sin(np.pi * d / p) ** 2 / ell ** 2)
    def d_ell_se(ell): return d ** 2 / ell ** 2
    def d_ell_pe(ell, p): return 4 * np.sin(np.pi * d / p) ** 2 / ell ** 2
    def d_p_pe(ell, p): return 2 * np.pi * d * np.sin(2 * np.pi * d / p) / (ell ** 2 * p)
    if kind == "rbf":
        K = th["sd"] ** 2 * se(th["ell"]); G = [2 * K, K * d_ell_se(th["ell"])]
    elif kind == "per":
        K = th["sd"] ** 2 * pe(th["ell_p"], th["period"])
        G = [2 * K, K * d_ell_pe(th["ell_p"], th["period"]), K * d_p_pe(th["ell_p"], th["period"])]
    elif kind == "rbf+per":
        K1, K2 = th["sd"] ** 2 * se(th["ell"]), th["sd_p"] ** 2 * pe(th["ell_p"], th["period"])
        K = K1 + K2
        G = [2 * K1, K1 * d_ell_se(th["ell"]), 2 * K2, K2 * d_ell_pe(th["ell_p"], th["period"]),
             K2 * d_p_pe(th["ell_p"], th["period"])]
    elif kind == "rbf*per":
        K = th["sd"] ** 2 * se(th["ell"]) * pe(th["ell_p"], th["period"])
        G = [2 * K, K * d_ell_se(th["ell"]), K * d_ell_pe(th["ell_p"], th["period"]), K * d_p_pe(th["ell_p"], th["period"])]
    else:
        raise ValueError(f"kind must be one of {list(GP_PARAMS)}, not {kind!r}")
    return (K, G) if grad else K


def _gp_diag(kind: str, th: dict) -> float:
    """k(x, x): the prior variance of the curve at any one hour."""
    return th["sd"] ** 2 + (th["sd_p"] ** 2 if kind == "rbf+per" else 0.0)


def gp_kernel(x1, x2, kind: str, theta: dict) -> np.ndarray:
    """The covariance a Gaussian process prior puts between the curve's values at two sets of times.

    🗣️ Plain: a kernel says how much knowing a patient's heart rate at one hour tells you about another hour. The
    *smooth* kernel (rbf) says: hours close together are alike, and the likeness fades over a span ell. The *daily*
    kernel (per) says: hours a whole period apart are alike, whatever the gap, so a pattern repeats; ell_p sets how
    much detail the repeating pattern has. Adding two
    kernels (rbf+per) says the curve is a smooth drift plus a daily cycle; multiplying them (rbf*per) says it is a
    daily cycle whose shape itself drifts slowly. sd sets how far the curve wanders, in the reading's own units.
    💻 Developer: d = x1[:, None] − x2[None, :]; rbf sd²·exp(−d²/(2ell²)); per sd²·exp(−2 sin²(πd/period)/ell_p²);
    rbf+per the sum of an rbf (sd, ell) and a per (sd_p, ell_p, period); rbf*per sd²·rbf(ell)·per(ell_p, period) with
    unit amplitudes. theta is a dict with the keys GP_PARAMS[kind] names. Returns an (n1, n2) array; O(n1·n2) time and
    memory.
    🔬 Technical: squared exponential k_SE(τ) = σ²exp(−τ²/2ℓ²) and MacKay's periodic k_Per(τ) = σ²exp(−2sin²(πτ/p)/ℓ²),
    τ = t − t′. Both are stationary and positive definite; sums and products of positive-definite kernels are positive
    definite (Rasmussen and Williams 2006, §4.2.4), so the sum is the prior of f = f_SE + f_Per with independent parts
    and the product is a periodic pattern modulated by a smooth envelope. A periodic draw is exactly p-periodic; the
    periodic ℓ (ell_p) is unitless (it scales sin(πτ/p), not τ).

    Hand-derived: rbf, sd 2, ell 1, at a gap of 1: 4·e^(−1/2) = 2.42612264. per, sd 1, ell_p 1, period 4: gap 1 gives
    e^(−2 sin²(π/4)) = e^(−1) = 0.36787944, gap 2 gives e^(−2) = 0.13533528, gap 4 gives 1. rbf+per with both of
    those at a gap of 1: 2.42612264 + 0.36787944 = 2.79400208. rbf*per, sd 2, ell 1, ell_p 1, period 4, gap 1:
    4·e^(−1/2)·e^(−1) = 4·e^(−3/2) = 0.89252064.
    """
    return _gp_cov(np.atleast_1d(x1), np.atleast_1d(x2), kind, theta)


def gp_condition(x, y, kind: str, theta: dict, noise_sd: float, mean: float = 0.0) -> dict:
    """The Gaussian process posterior given readings, for fixed kernel settings: what gp_predict reads from.

    🗣️ Plain: before any reading, the kernel describes every curve it thinks a patient's heart rate could follow.
    Each reading rules out curves that pass far from it, allowing for the monitor's own scatter (noise_sd). What
    survives is the posterior: a best curve and, at every hour, how far the true curve could still be from it. The
    evidence (lml) scores how well the kernel's settings explain the readings.
    💻 Developer: K = gp_kernel(x, x) + noise_sd²·I; L = cholesky(K); α = L⁻ᵀL⁻¹(y − mean);
    lml = −½(y − mean)ᵀα − Σlog Lᵢᵢ − (n/2)log 2π. Returns {"kind", "theta", "noise_sd", "mean", "x", "y", "L",
    "alpha", "lml"}; O(n³) time for the Cholesky and O(n²) memory. Predict with gp_predict.
    🔬 Technical: f ~ GP(m, k), yᵢ = f(xᵢ) + εᵢ, εᵢ ~ N(0, σₙ²) independent. Then y ~ N(m1, K + σₙ²I), and
    log p(y | θ) = −½(y − m)ᵀ(K + σₙ²I)⁻¹(y − m) − ½log|K + σₙ²I| − (n/2)log 2π (Rasmussen and Williams 2006,
    Algorithm 2.1): a fit term, a complexity penalty and a constant. m is a fixed constant, not learned.

    Hand-derived: one reading y = 2 at x = 0, rbf sd 1, ell 1, noise_sd 1, mean 0: K + σ² = 2, α = 1;
    lml = −½·2·1 − ½log 2 − ½log 2π = −1 − 0.34657359 − 0.91893853 = −2.26551212.
    """
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    K = _gp_cov(x, x, kind, theta) + noise_sd ** 2 * np.eye(len(x))
    L = np.linalg.cholesky(K)
    from scipy.linalg import cho_solve
    alpha = cho_solve((L, True), y - mean)
    lml = -0.5 * (y - mean) @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(x) * np.log(2 * np.pi)
    return {"kind": kind, "theta": dict(theta), "noise_sd": float(noise_sd), "mean": float(mean), "x": x, "y": y,
            "L": L, "alpha": alpha, "lml": float(lml)}


def _gp_nlml(logp, x, yc, kind):
    """−log marginal likelihood and its gradient in the log-hyperparameters (kernel's, then the noise sd)."""
    names = GP_PARAMS[kind]
    th = dict(zip(names, np.exp(logp[:-1])))
    sn2 = np.exp(2 * logp[-1])
    K, G = _gp_cov(x, x, kind, th, grad=True)
    K = K + sn2 * np.eye(len(x))
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e25, np.zeros_like(logp)
    from scipy.linalg import cho_solve
    alpha = cho_solve((L, True), yc)
    nlml = 0.5 * yc @ alpha + np.log(np.diag(L)).sum() + 0.5 * len(x) * np.log(2 * np.pi)
    W = np.outer(alpha, alpha) - cho_solve((L, True), np.eye(len(x)))
    g = [-0.5 * np.sum(W * Gj) for Gj in G] + [-0.5 * np.trace(W) * 2 * sn2]
    return float(nlml), np.array(g)


def gp_fit(x, y, kind: str, init: dict | None = None, noise_init: float | None = None, n_starts: int = 8,
           seed: int = 42, bounds: dict | None = None, mean: float | None = None) -> dict:
    """A Gaussian process fitted to readings: kernel settings and noise chosen to maximise the evidence.

    🗣️ Plain: the kernel's settings (how far the curve wanders, how fast it changes, how long its cycle is) and the
    monitor's scatter are not known in advance. Try many settings and keep the ones under which the readings are most
    probable. That score rewards fitting the readings and penalises settings so flexible they could fit anything, so it
    picks a curve neither too wiggly nor too stiff without holding readings back.
    💻 Developer: mean = mean(y) unless given (a fixed constant prior mean). Minimise −lml over log(θ, noise_sd) by
    L-BFGS-B with the analytic gradient ½tr((ααᵀ − K⁻¹)∂K/∂log θⱼ), from init (if given) and n_starts starts spread over
    the log-bounds by a seeded Latin hypercube (each parameter's range cut into n_starts strata, one start in each);
    keep the best. Default bounds, with s = sd(y), Δ = span of x and δ = smallest
    gap: sd, sd_p in (s/100, 10s); ell in (δ/2, 10Δ); ell_p in (0.05, 20); period in (2δ, Δ); noise_sd in (s/1000, 2s).
    Returns gp_condition's dict plus "starts" (each start's best lml). O(n³) per step, tens of steps per start.
    🔬 Technical: type-II maximum likelihood (empirical Bayes): θ̂ = argmax log p(y | θ). The surface is non-convex
    (the period especially has many local optima), so the answer is the best of the starts tried, not a guaranteed
    global maximum. Plugging in θ̂ ignores its own uncertainty, so the bands are conditional on θ̂.

    Hand-derived: four readings y = [1, −1, 1, −1] 100 h apart, rbf with ell capped at 1 h: no two readings covary, so
    lml depends only on v = sd² + noise_sd², and with mean 0 it peaks at v = mean(y²) = 1, where
    lml = −2(log 2π + 1) = −5.67575413.
    """
    from scipy.optimize import minimize
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    mean = float(np.mean(y)) if mean is None else float(mean)
    yc, names = y - mean, GP_PARAMS[kind]
    s = float(np.std(y)) or 1.0
    span = float(np.ptp(x)) or 1.0
    gaps = np.diff(np.unique(x))
    dmin = float(gaps.min()) if len(gaps) else 1.0
    B = {"sd": (s / 100, 10 * s), "sd_p": (s / 100, 10 * s), "ell": (dmin / 2, 10 * span), "ell_p": (0.05, 20.0),
         "period": (2 * dmin, span), "noise_sd": (s / 1000, 2 * s)}
    B.update(bounds or {})
    lb = np.log([B[k][0] for k in names] + [B["noise_sd"][0]])
    ub = np.log([B[k][1] for k in names] + [B["noise_sd"][1]])
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((len(lb), n_starts)), axis=1) + rng.random((len(lb), n_starts))) / max(n_starts, 1)
    starts = [lb + (ub - lb) * u[:, k] for k in range(n_starts)]           # Latin hypercube: each log-range covered
    if init is not None:
        starts.insert(0, np.clip(np.log([init[k] for k in names] + [noise_init if noise_init else s / 2]), lb, ub))
    best, record = None, []
    for x0 in starts:
        r = minimize(_gp_nlml, x0, args=(x, yc, kind), jac=True, method="L-BFGS-B", bounds=list(zip(lb, ub)))
        record.append(-float(r.fun))
        if best is None or r.fun < best.fun:
            best = r
    th = dict(zip(names, np.exp(best.x[:-1])))
    out = gp_condition(x, y, kind, th, float(np.exp(best.x[-1])), mean)
    out["starts"] = np.array(record)
    return out


def gp_sparse(x, y, z, kind: str, theta: dict, noise_sd: float, mean: float = 0.0, jitter: float = 1e-8) -> dict:
    """A sparse Gaussian process: the posterior summarised through m inducing times instead of all n readings.

    🗣️ Plain: an exact Gaussian process compares every reading with every other, so its work grows with the cube of
    the number of readings: ten times the readings, a thousand times the work. A sparse one picks m anchor times
    (inducing points) and lets the readings speak only through the curve's values there. With anchors close enough
    together to follow the curve, the answer barely changes and the work grows only in step with the readings. With
    too few, the curve between anchors is smoothed away and its wiggles are treated as scatter.
    💻 Developer: Kuu = k(z, z) + jitter·k(0)·I = LLᵀ; A = L⁻¹k(z, x)/σ; B = I + AAᵀ = L_B L_Bᵀ;
    c = L_B⁻¹A(y − mean)/σ; bound = −(n/2)log 2π − Σlog L_B,ᵢᵢ − n·log σ − ½‖y − mean‖²/σ² + ½‖c‖² − ½tr K_ff/σ²
    + ½tr AAᵀ. Returns {"kind", "theta", "noise_sd", "mean", "z", "L", "LB", "c", "bound", "trace"} for gp_predict;
    O(n·m²) time and O(n·m) memory.
    🔬 Technical: Titsias (2009) variational free energy. With Q_ff = K_fu K_uu⁻¹ K_uf, the collapsed bound is
    F = log N(y | m1, Q_ff + σ²I) − tr(K_ff − Q_ff)/(2σ²) ≤ log p(y | θ); the gap is the KL divergence from the
    approximate to the exact posterior over f, and it is 0 when z = x. The predictive mean and variance are those of
    DTC (Quiñonero-Candela and Rasmussen 2005): μ* = m + σ⁻²K*u Σ K_uf(y − m), var* = k** − Q** + K*u Σ Ku*,
    Σ = (K_uu + σ⁻²K_uf K_fu)⁻¹. The trace term is the prior variance the inducing points leave unexplained.

    Hand-derived: one reading y = 2 at x = 0, inducing point z = 0, rbf sd 1, ell 1, noise_sd 1: Q_ff = K_ff, so the
    bound equals gp_condition's lml, −2.26551212, and trace = 0. Readings at x = [0, 1], y = [2, 0], z = [0]:
    Q_ff = [[1, a], [a, a²]] with a = e^(−1/2), trace = 1 − e^(−1) = 0.63212056; Q_ff + I has determinant
    (2)(1 + a²) − a² = 2 + a² = 2.36787944 and yᵀ(Q_ff + I)⁻¹y = 4(1 + a²)/2.36787944 = 2.31072481, so the bound is
    −log 2π − ½log 2.36787944 − ½·2.31072481 − ½·0.63212056 = −3.74029715.
    """
    from scipy.linalg import solve_triangular
    x, y, z = np.asarray(x, float).ravel(), np.asarray(y, float).ravel(), np.asarray(z, float).ravel()
    n, m, s2 = len(x), len(z), noise_sd ** 2
    L = np.linalg.cholesky(_gp_cov(z, z, kind, theta) + jitter * _gp_diag(kind, theta) * np.eye(m))
    A = solve_triangular(L, _gp_cov(z, x, kind, theta), lower=True) / noise_sd
    LB = np.linalg.cholesky(np.eye(m) + A @ A.T)
    r = y - mean
    c = solve_triangular(LB, A @ r, lower=True) / noise_sd
    trace = n * _gp_diag(kind, theta) - s2 * np.sum(A ** 2)
    bound = (-0.5 * n * np.log(2 * np.pi) - np.log(np.diag(LB)).sum() - n * np.log(noise_sd) - 0.5 * r @ r / s2
             + 0.5 * c @ c - 0.5 * trace / s2)
    return {"kind": kind, "theta": dict(theta), "noise_sd": float(noise_sd), "mean": float(mean), "z": z, "L": L,
            "LB": LB, "c": c, "bound": float(bound), "trace": float(trace)}


def gp_predict(model: dict, x_new) -> dict:
    """The posterior's best curve at new times, with its spread for the true curve and for a new reading.

    🗣️ Plain: at each new hour the posterior gives a best guess and a standard deviation. sd_f is how unsure it is of
    the true heart rate there; sd_y adds the monitor's own scatter, so it is how far a new reading could land. Near
    readings sd_f is small; in a gap or past the last reading it grows back towards the prior's sd, unless the kernel
    carries a pattern (a daily cycle) across the gap. A ±2 sd band should hold the truth about 95 times in 100, if the
    kernel and its settings are right.
    💻 Developer: exact (from gp_condition or gp_fit): k* = k(x, x*); mean + k*ᵀα; v = L⁻¹k*; var_f = k(0) − Σv².
    Sparse (from gp_sparse): t1 = L⁻¹k(z, x*), t2 = L_B⁻¹t1; mean + t2ᵀc; var_f = k(0) + Σt2² − Σt1².
    sd_y = √(var_f + noise_sd²). Returns {"mean", "sd_f", "sd_y"}; O(n·s) memory and O(n²·s) time exact, O(m²·s)
    sparse, for s new times.
    🔬 Technical: f* | y ~ N(m + k*ᵀ(K + σ²I)⁻¹(y − m), k** − k*ᵀ(K + σ²I)⁻¹k*) and y* | y adds σ². The variance does
    not depend on y: a GP's band width is set by where the readings are and by θ, not by what they read. For a
    stationary kernel it returns to k(0) far from every reading.

    Hand-derived: gp_condition's single reading (y = 2 at 0, rbf sd 1, ell 1, noise_sd 1), at x* = 1:
    k* = e^(−1/2) = 0.60653066, mean 0.60653066·1 = 0.60653066, var_f = 1 − e^(−1)/2 = 0.81606028, sd_f = 0.90336055,
    sd_y = √1.81606028 = 1.34761281. At x* = 0: mean 1, sd_f √0.5 = 0.70710678.
    """
    from scipy.linalg import solve_triangular
    xs = np.atleast_1d(np.asarray(x_new, float)).ravel()
    kind, th = model["kind"], model["theta"]
    if "z" in model:
        t1 = solve_triangular(model["L"], _gp_cov(model["z"], xs, kind, th), lower=True)
        t2 = solve_triangular(model["LB"], t1, lower=True)
        mu = model["mean"] + t2.T @ model["c"]
        var = _gp_diag(kind, th) + np.sum(t2 ** 2, 0) - np.sum(t1 ** 2, 0)
    else:
        ks = _gp_cov(model["x"], xs, kind, th)
        mu = model["mean"] + ks.T @ model["alpha"]
        v = solve_triangular(model["L"], ks, lower=True)
        var = _gp_diag(kind, th) - np.sum(v ** 2, 0)
    var = np.maximum(var, 0.0)
    return {"mean": mu, "sd_f": np.sqrt(var), "sd_y": np.sqrt(var + model["noise_sd"] ** 2)}


# ── one prior learnt from many patients, and every forecast from one factorisation (23.02.02) ───────────────────────
def gp_fit_shared(Y, kind: str, x=None, mean: float | None = None, bounds: dict | None = None, n_starts: int = 6,
                  seed: int = 42) -> dict:
    """One set of kernel settings learnt from many patients read at the same times: a prior for the next patient.

    🗣️ Plain: gp_fit learns a patient's settings from that patient alone, so it has nothing to say until there are
    readings. Here the past patients vote together: which single set of settings makes all their charts, taken one
    patient at a time, most probable? A new patient can then start from that set before the first reading. How far
    patients' usual levels differ is part of what is learnt, because every chart is measured from one common mean.
    💻 Developer: Y is (patients, times), no gaps; x the shared times (default 0, 1, …); mean defaults to Y.mean() and
    is then fixed. All patients share K, so with S = RᵀR, R = Y − mean, one evaluation costs one O(n³) Cholesky
    whatever the number of patients: −Σ lml = ½tr(K⁻¹S) + P·Σlog Lᵢᵢ + (Pn/2)log 2π, gradient
    −½tr((K⁻¹SK⁻¹ − P·K⁻¹)∂K/∂log θⱼ). L-BFGS-B over the log-settings from n_starts seeded Latin-hypercube starts; the
    default bounds are gp_fit's, with s the SD of every reading. Returns {"kind", "theta", "noise_sd", "mean", "lml",
    "starts"}; lml is the total over patients.
    🔬 Technical: type-II maximum likelihood for exchangeable patients: y_p | θ ~ N(m1, K_θ + σₙ²I) independently, and
    θ̂ = argmax Σ_p log p(y_p | θ) (empirical Bayes; the settings' own uncertainty is ignored, and shrinks as patients
    are added). With one patient it is gp_fit. If patients are of several kinds the result is a compromise between them.

    Hand-derived: patients [1, −1] and [3, −3], readings 100 h apart, mean 0, rbf with ell capped at 1 h: no two readings
    covary, so the total depends only on v = sd² + noise_sd² and peaks at v = (1 + 1 + 9 + 9)/4 = 5, where
    lml = −2(log 2π + log 5 + 1) = −8.89462996.
    """
    from scipy.linalg import cho_solve
    from scipy.optimize import minimize
    Y = np.atleast_2d(np.asarray(Y, float))
    P, n = Y.shape
    x = np.arange(n, dtype=float) if x is None else np.asarray(x, float).ravel()
    mean = float(Y.mean()) if mean is None else float(mean)
    S, names = (Y - mean).T @ (Y - mean), GP_PARAMS[kind]
    s, span, dmin = float(np.std(Y)) or 1.0, float(np.ptp(x)) or 1.0, float(np.diff(np.unique(x)).min()) if n > 1 else 1.0
    B = {"sd": (s / 100, 10 * s), "sd_p": (s / 100, 10 * s), "ell": (dmin / 2, 10 * span), "ell_p": (0.05, 20.0),
         "period": (2 * dmin, span), "noise_sd": (s / 1000, 2 * s)}
    B.update(bounds or {})
    lb, ub = (np.log([B[k][j] for k in (*names, "noise_sd")]) for j in (0, 1))

    def nlml(lp):
        K, G = _gp_cov(x, x, kind, dict(zip(names, np.exp(lp[:-1]))), grad=True)
        sn2 = np.exp(2 * lp[-1])
        try:
            L = np.linalg.cholesky(K + sn2 * np.eye(n))
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(lp)
        Ki = cho_solve((L, True), np.eye(n))
        W = Ki @ S @ Ki - P * Ki
        v = 0.5 * np.sum(Ki * S) + P * np.log(np.diag(L)).sum() + 0.5 * P * n * np.log(2 * np.pi)
        return float(v), np.array([-0.5 * np.sum(W * Gj) for Gj in G] + [-np.trace(W) * sn2])

    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((len(lb), n_starts)), axis=1) + rng.random((len(lb), n_starts))) / n_starts
    runs = [minimize(nlml, lb + (ub - lb) * u[:, k], jac=True, method="L-BFGS-B", bounds=list(zip(lb, ub)))
            for k in range(n_starts)]
    best = min(runs, key=lambda r: r.fun)
    e = np.exp(best.x)
    return {"kind": kind, "theta": {k: float(v) for k, v in zip(names, e)}, "noise_sd": float(e[-1]), "mean": mean,
            "lml": -float(best.fun), "starts": np.array([-float(r.fun) for r in runs])}


def gp_rolling(Y, priors, shares=None, leads=(1,), x=None) -> dict:
    """Every forecast a Gaussian process would have made after each new reading, under one prior or several.

    🗣️ Plain: after each reading the forecast is redrawn, using only the readings so far. Given several priors, each is
    a different belief about what kind of patient this is. Every reading is first predicted by each prior, then shown to
    them; a prior that gave the reading a high chance gains belief, one that was surprised loses it. The answer mixes the
    priors' forecasts by the belief each has earned, so the band can widen when a patient stops looking steady.
    💻 Developer: Y is (patients, n), no gaps, at shared times x; priors a list of dicts with "kind", "theta", "noise_sd"
    and "mean" (gp_fit_shared returns one); shares their prior weights (default equal); leads counted in readings.
    L = cholesky(K + σ²I) once per prior, e = L⁻¹(y − m). The leading t × t block of L is the Cholesky of the first t
    readings, so after t readings the forecast of reading u has mean m + Σ_{i<t} L[u, i]e[i] and variance
    Σ_{t≤i≤u} L[u, i]²; log evidence is the running sum of log N(y_t | one-ahead forecast). Returns "mean"
    (patients, t, lead, prior), "sd" (t, lead, prior) for a new reading, "log_evidence" and "share" (patients, t, prior),
    t = 0 … n readings seen; a target past the end is NaN. O(n³) once per prior, then O(n) per patient, reading and lead.
    🔬 Technical: f | k ~ GP(m_k, K_k) for the whole record, with prior probability π_k. p(y_{1:t} | k) =
    Π_{i≤t} p(y_i | y_{1:i−1}, k) (the chain rule), w_k(t) ∝ π_k p(y_{1:t} | k), and p(y_u | y_{1:t}) =
    Σ_k w_k(t) N(μ_{k,u|t}, s²_{k,u|t}): Bayesian model averaging. Each component's variance is free of y; the mixture's
    is not. k is fixed for the record, so a patient who changes kind part-way is outside the model.

    Hand-derived: readings [2, 0] at 0 and 1; prior A rbf sd 1, ell 1, noise_sd 1, mean 0; prior B the same with mean 2.
    Under A, after one reading the next is forecast at e^(−1/2)·2/2 = 0.60653066 with sd √(2 − e^(−1)/2) = 1.34761281
    (gp_predict's own example), and the evidence is −2.26551212. B expected 2, so its evidence is larger by
    2²/(2·2) = 1 and equal shares become A 1/(1 + e) = 0.26894142, B 0.73105858.
    """
    from scipy.linalg import solve_triangular
    Y = np.atleast_2d(np.asarray(Y, float))
    P, n = Y.shape
    x = np.arange(n, dtype=float) if x is None else np.asarray(x, float).ravel()
    leads, k = [int(h) for h in leads], len(priors)
    M, S = np.full((P, n + 1, len(leads), k), np.nan), np.full((n + 1, len(leads), k), np.nan)
    E = np.zeros((P, n + 1, k))
    for c, p in enumerate(priors):
        L = np.linalg.cholesky(_gp_cov(x, x, p["kind"], p["theta"]) + p["noise_sd"] ** 2 * np.eye(n))
        e = solve_triangular(L, (Y - p["mean"]).T, lower=True).T
        E[:, 1:, c] = np.cumsum(-0.5 * e ** 2 - np.log(np.diag(L)) - 0.5 * np.log(2 * np.pi), axis=1)
        for j, h in enumerate(leads):
            for t in range(n - h + 1):
                u = t + h - 1
                M[:, t, j, c] = p["mean"] + e[:, :t] @ L[u, :t]
                S[t, j, c] = np.sqrt(np.sum(L[u, t:u + 1] ** 2))
    w = E + np.log(np.full(k, 1 / k) if shares is None else np.asarray(shares, float))
    w = np.exp(w - w.max(-1, keepdims=True))
    return {"mean": M, "sd": S, "log_evidence": E, "share": w / w.sum(-1, keepdims=True)}
