"""shared.methods.search — choosing the next thing to try when every try is expensive (23.02.03, Bayesian optimisation).

A *surrogate* (a Gaussian process over one or more settings) is fitted to the tries so far; a *next-try rule* reads its
best guess and its doubt and picks the next option; the option is tried, and the surrogate is fitted again.

Higher scores are better throughout (flip the sign of a loss). X holds one row per try and one column per setting, each
scaled to 0–1 over its search range, so that a length scale of 0.5 means half the range. For one setting and one set of
readings these functions agree with regression.gp_condition and regression.gp_predict, whose kernel they reuse.
"""
from __future__ import annotations

import numpy as np

from . import regression as rg

__all__ = ["expected_improvement", "surrogate_condition", "surrogate_fit", "surrogate_predict", "bayes_search"]


def _grid(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def _cov(A, B, sd, ell) -> np.ndarray:
    """sd² times the product, over the settings, of regression.gp_kernel's smooth kernel with unit sd."""
    K = np.full((len(A), len(B)), float(sd) ** 2)
    for j, l in enumerate(ell):
        K *= rg.gp_kernel(A[:, j], B[:, j], "rbf", {"sd": 1.0, "ell": float(l)})
    return K


def expected_improvement(mean, sd, best) -> np.ndarray:
    """How much better than the best so far an option is expected to be, counting a worse result as no gain.

    🗣️ Plain: picture every result an untried dose could give. Results below the best so far gain nothing, because we
    would keep the best; results above it gain the difference. Expected improvement is the average gain. A dose scores
    well if it is likely to be good, or if so little is known about it that it might be.
    💻 Developer: u = (mean − best)/sd; sd·(u·Φ(u) + φ(u)), with Φ and φ the standard Normal distribution and density;
    max(mean − best, 0) where sd is 0. Elementwise; O(options).
    🔬 Technical: E[max(f − f⁺, 0)] for f ~ N(μ, s²) (Mockus 1978; Jones, Schonlau and Welch 1998). Increasing in μ
    (∂/∂μ = Φ(u)) and in s (∂/∂s = φ(u)). It looks one try ahead only, and f⁺ is taken as known: with noisy readings
    the best reading overstates the best true value, so the gains are understated.

    Hand-derived: mean 0, sd 1, best 0: φ(0) = 0.39894228. Mean 1, sd 2, best 0: u = 0.5,
    2(0.5·0.69146246 + 0.35206533) = 1.39559312. Mean 3, sd 0, best 1: 2.
    """
    from scipy.stats import norm
    m, s = np.broadcast_arrays(np.asarray(mean, float), np.asarray(sd, float))
    gain = m - best
    u = gain / np.where(s > 0, s, 1.0)
    return np.where(s > 0, s * (u * norm.cdf(u) + norm.pdf(u)), np.maximum(gain, 0.0))


def surrogate_condition(X, y, sd: float, ell, noise_sd: float, mean: float | None = None) -> dict:
    """The surrogate after the tries so far, for kernel settings given in advance.

    🗣️ Plain: a stand-in for the thing we cannot afford to measure everywhere. Options close to one we tried are
    assumed to score much the same; how close counts as close is set separately for each setting. Far from every try it
    falls back to the average score and admits it does not know.
    💻 Developer: K = sd²·Π_j exp(−(x_j − x′_j)²/(2ell_j²)) + noise_sd²·I (regression.gp_kernel, one factor per column);
    L = cholesky(K); α = K⁻¹(y − mean). mean defaults to mean(y). ell may be one number or one per column. Returns {"X",
    "sd", "ell", "noise_sd", "mean", "L", "alpha", "lml"}; O(n³) time and O(n²) memory in the number of tries n.
    🔬 Technical: y_i = f(x_i) + ε_i, f ~ GP(m, k), ε_i ~ N(0, σₙ²), k the squared exponential with one length scale per
    input (automatic relevance determination, Rasmussen and Williams 2006, §5.1). The product of one-dimensional
    squared exponentials is the squared exponential of the scaled distance.

    Hand-derived: one try y = 2 at 0, sd 1, ell 1, noise_sd 1, mean 0: α = 1 and lml = −2.26551212, as
    regression.gp_condition. Two settings, tries (0, 0) and (1, 2), sd 2, ell (1, 2): the covariance between them is
    4·e^(−1/2)·e^(−1/2) = 4/e = 1.47151776.
    """
    from scipy.linalg import cho_solve
    X, y = _grid(X), np.asarray(y, float).ravel()
    ell = np.broadcast_to(np.asarray(ell, float), (X.shape[1],))
    mean = float(y.mean()) if mean is None else float(mean)
    L = np.linalg.cholesky(_cov(X, X, sd, ell) + noise_sd ** 2 * np.eye(len(y)))
    alpha = cho_solve((L, True), y - mean)
    lml = -0.5 * (y - mean) @ alpha - np.log(np.diag(L)).sum() - 0.5 * len(y) * np.log(2 * np.pi)
    return {"X": X, "sd": float(sd), "ell": np.array(ell), "noise_sd": float(noise_sd), "mean": mean, "L": L,
            "alpha": alpha, "lml": float(lml)}


def surrogate_fit(X, y, ell=(0.05, 2.0), noise=(1e-3, 1.0), sd=(0.1, 10.0), mean: float | None = None,
                  n_starts: int = 4, seed: int = 42) -> dict:
    """A surrogate whose kernel settings are learnt from the tries themselves.

    🗣️ Plain: how bumpy is the thing we are searching, and how much do repeat tries disagree? Keep the answer under
    which the tries so far are most probable. After a handful of tries that answer is itself a guess, and the surrogate
    does not own up to it: its doubt is worked out as if the guess were right.
    💻 Developer: minimise −lml over log(sd, ell_1..ell_d, noise_sd) by L-BFGS-B with the analytic gradient, from
    n_starts seeded Latin-hypercube starts; keep the best. The bounds for sd and noise are multiples of sd(y); those for
    ell are in the units of X. mean(y) is the prior mean unless given. Returns surrogate_condition's dict. O(n³) a step.
    🔬 Technical: type-II maximum likelihood (empirical Bayes), as regression.gp_fit, with one length scale per input.
    The surface is not convex and the settings' own uncertainty is ignored, so bands are conditional on the plug-in.

    Hand-derived: four tries y = [1, −1, 1, −1] at 0, 100, 200 and 300 with ell capped at 1: no two covary, so lml peaks
    at sd² + noise_sd² = mean(y²) = 1, where it is −2(log 2π + 1) = −5.67575413.
    """
    from scipy.linalg import cho_solve
    from scipy.optimize import minimize
    X, y = _grid(X), np.asarray(y, float).ravel()
    n, d = X.shape
    m = float(y.mean()) if mean is None else float(mean)
    r, s = y - m, float(np.std(y)) or 1.0
    D = (X[:, None] - X[None]) ** 2
    lb, ub = (np.log([sd[j] * s, *[ell[j]] * d, noise[j] * s]) for j in (0, 1))

    def nlml(p):
        e = np.exp(p)
        K = e[0] ** 2 * np.exp(-0.5 * (D / e[1:-1] ** 2).sum(-1))
        try:
            L = np.linalg.cholesky(K + e[-1] ** 2 * np.eye(n))
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(p)
        a = cho_solve((L, True), r)
        W = np.outer(a, a) - cho_solve((L, True), np.eye(n))
        WK = W * K
        g = [-WK.sum(), *(-0.5 * np.sum(WK * D[..., j]) / e[1 + j] ** 2 for j in range(d)), -np.trace(W) * e[-1] ** 2]
        return float(0.5 * r @ a + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)), np.array(g)

    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((d + 2, n_starts)), axis=1) + rng.random((d + 2, n_starts))) / n_starts
    runs = [minimize(nlml, lb + (ub - lb) * u[:, k], jac=True, method="L-BFGS-B", bounds=list(zip(lb, ub)))
            for k in range(n_starts)]
    e = np.exp(min(runs, key=lambda q: q.fun).x)
    return surrogate_condition(X, y, e[0], e[1:-1], e[-1], m)


def surrogate_predict(model: dict, X_new) -> dict:
    """The surrogate's best guess for untried options, and how unsure it is of each.

    🗣️ Plain: for an option nobody has tried it gives a best guess and a standard deviation. sd_f is doubt about the
    option's true score; sd_y adds the scatter of a single try. Doubt is small beside a try and grows with distance.
    💻 Developer: k* = cov(X, X_new); mean + k*ᵀα; v = L⁻¹k*; sd_f = √(sd² − Σv²); sd_y = √(sd_f² + noise_sd²). Returns
    {"mean", "sd_f", "sd_y"}; O(n²·s) for s options.
    🔬 Technical: f* | y ~ N(m + k*ᵀ(K + σₙ²I)⁻¹(y − m), k** − k*ᵀ(K + σₙ²I)⁻¹k*); the variance does not depend on y
    once the settings are fixed.

    Hand-derived: one try y = 2 at 0, sd 1, ell 1, noise_sd 1, mean 0, read at 1: mean 0.60653066, sd_f 0.90336055,
    sd_y 1.34761281, as regression.gp_predict.
    """
    from scipy.linalg import solve_triangular
    k = _cov(model["X"], _grid(X_new), model["sd"], model["ell"])
    v = solve_triangular(model["L"], k, lower=True)
    var = np.maximum(model["sd"] ** 2 - np.sum(v ** 2, 0), 0.0)
    return {"mean": model["mean"] + k.T @ model["alpha"], "sd_f": np.sqrt(var),
            "sd_y": np.sqrt(var + model["noise_sd"] ** 2)}


def bayes_search(score, options, start, budget: int, rule: str = "ei", repeat: bool = False, aim: str = "seen",
                 settings: dict | None = None, seed: int = 42, **fit) -> dict:
    """Bayesian optimisation over a list of options: fit the surrogate, let the rule pick, try it, and repeat.

    🗣️ Plain: after every try, redraw the stand-in and ask which option is worth trying next. "ei" weighs a good guess
    against not knowing; "mean" always takes the option that looks best; "sd" always takes the one least is known about.
    💻 Developer: score(i) tries option i and returns one reading, higher is better; options is (N, d), scaled to 0–1;
    start the options tried first. Each further try: model = surrogate_fit(tries, seed=seed, **fit), or
    surrogate_condition(tries, **settings) when settings = {"sd", "ell", "noise_sd"} are given; take the argmax of the
    rule over untried options (over all of them if repeat=True). aim is the mark to beat: "seen", the best reading, or
    "mean", the surrogate's best guess among tried options. Returns {"tried", "scores", "model"}, the model fitted
    to every try. O(budget·(n³ + n²N)).
    🔬 Technical: x_{n+1} = argmax_x a(x; D_n) with a = EI, μ or s. Each step is optimal one try ahead under the
    surrogate (EI), and no bound holds for the plug-in version used here: the surrogate's settings are re-estimated.

    Hand-derived: options 0, 0.5 and 1, start at 0 and 1 with scores 0 and 0, settings sd 1, ell 0.5, noise_sd 0.1:
    only 0.5 is untried, so every rule takes it. Options 0, 0.1 and 1, start at 0 with score 1, the same settings and
    mean 0: "sd" takes 1, the further option; "mean" takes 0.1, the nearer one.
    """
    Z, tried = _grid(options), [int(i) for i in start]
    y = [float(score(i)) for i in tried]

    def model():
        return surrogate_fit(Z[tried], y, seed=seed, **fit) if settings is None else surrogate_condition(Z[tried], y, **settings)

    while len(tried) < budget:
        p = surrogate_predict(model(), Z)
        mark = max(y) if aim == "seen" else p["mean"][tried].max()
        a = {"ei": lambda: expected_improvement(p["mean"], p["sd_f"], mark), "mean": lambda: p["mean"],
             "sd": lambda: p["sd_f"]}[rule]()
        if not repeat:
            a = a.copy()
            a[tried] = -np.inf
        tried.append(int(np.argmax(a)))
        y.append(float(score(tried[-1])))
    return {"tried": np.array(tried), "scores": np.array(y), "model": model()}
