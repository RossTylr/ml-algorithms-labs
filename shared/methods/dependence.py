"""shared.methods.dependence — how a fitted model's answer moves when one item moves (module 27): individual conditional
expectation (ICE, one curve per patient), partial dependence (their average), centred curves and accumulated local
effects (ALE); refits on outcomes drawn from a model that rules a finding out, the yardstick for the spread of a set of
curves or the rise of one; and likelihood-ratio tests of product terms, the usual way to ask a logistic regression
whether one item's effect differs between patients. A model here is any function from rows of items to answers."""
from __future__ import annotations

import numpy as np

__all__ = ["log_odds", "ice_curves", "partial_dependence", "centre_curves", "ale_curve", "null_refits",
           "product_term_tests"]


def log_odds(p, eps: float = 1e-6):
    """A chance as log-odds, ln(p/(1 − p)): the scale on which a logistic recipe adds its items up.

    🗣️ Plain: a risk of 0.5 becomes 0, smaller risks become negative numbers and larger ones positive. On this scale
    "one more point of severity" can add the same amount for a patient at low risk and a patient at high risk.
    💻 Developer: p clipped to [eps, 1 − eps]; np.log(p) − np.log1p(−p); vectorised, O(n).
    🔬 Technical: λ(p) = ln(p/(1 − p)), the inverse of σ(z) = 1/(1 + e^−z). dp = p(1 − p) dλ, so equal steps on this
    scale are unequal steps in risk, largest at p = ½.

    Hand-derived: log_odds(0.5) = 0; log_odds(0.75) = ln 3 = 1.09861229; log_odds(0.25) = −1.09861229.
    """
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    out = np.log(p) - np.log1p(-p)
    return out if out.ndim else float(out)


def ice_curves(predict, X, j: int, grid) -> np.ndarray:
    """Individual conditional expectation: for every patient, the model's answer at each value of one item, with the rest
    of that patient's record left as it is.

    🗣️ Plain: take one patient's record, change only the severity box to 1, then 2, up to 10, and ask the model for the
    risk each time. The answers joined up are that patient's curve. Do it for every patient: one curve each.
    💻 Developer: Z = X repeated once per grid value, column j overwritten; one call predict(Z) on (len(grid)·n, d) rows,
    reshaped to (n, len(grid)). O(len(grid)·n) predictions; memory O(len(grid)·n·d). X is not changed.
    🔬 Technical: f̂⁽ⁱ⁾(v) = f̂(v, x₋ⱼ⁽ⁱ⁾) (Goldstein et al. 2015). A property of f̂, not of the process; at pairs
    (v, x₋ⱼ⁽ⁱ⁾) that no patient resembles it is extrapolation.

    Hand-derived: predict = x₀·x₁, X = [[1, 1], [2, 3]], j = 0, grid [0, 2]: patient 1 gives 0, 2; patient 2 gives 0, 6.
    """
    X, grid = np.asarray(X, float), np.asarray(grid, float)
    Z = np.repeat(X[None], len(grid), axis=0)
    Z[:, :, j] = grid[:, None]
    return np.asarray(predict(Z.reshape(-1, X.shape[1])), float).reshape(len(grid), len(X)).T


def partial_dependence(curves) -> np.ndarray:
    """Partial dependence: the average of the patients' curves at each value of the item.

    🗣️ Plain: at each severity, average the risks the model gave all the patients. One curve for the whole ward; it can
    be true of nobody in it.
    💻 Developer: curves (n, G) from ice_curves → curves.mean(0), shape (G,). O(n·G).
    🔬 Technical: f̂ⱼ(v) = (1/n) Σᵢ f̂(v, x₋ⱼ⁽ⁱ⁾), an estimate of E[f̂(v, X₋ⱼ)] over the marginal law of X₋ⱼ, not over
    X₋ⱼ given Xⱼ = v (Friedman 2001). Averaging does not commute with a curved change of scale: the average on the
    risk scale is not σ of the average on the log-odds scale.

    Hand-derived: the curves [[0, 2], [0, 6]] average to [0, 4].
    """
    return np.asarray(curves, float).mean(0)


def centre_curves(curves, at: int = 0) -> np.ndarray:
    """Centred curves: each patient's curve less its own value at one chosen grid value, the anchor.

    🗣️ Plain: patients start at different risks, so their curves lie apart even when they climb alike. Slide every curve
    to start at zero and what is left is how much each one climbs.
    💻 Developer: curves − curves[:, [at]]; `at` is a grid position (default the first). Returns (n, G); O(n·G).
    🔬 Technical: c⁽ⁱ⁾(v) = f̂⁽ⁱ⁾(v) − f̂⁽ⁱ⁾(v₀) (c-ICE; Goldstein et al. 2015). f̂ is additive in xⱼ, f̂ = g(xⱼ) + h(x₋ⱼ),
    iff every patient's c⁽ⁱ⁾ is the same curve, whatever the rest of the record; so the verdict depends on the scale
    shown, and the spread at v depends on the anchor v₀.

    Hand-derived: [[0, 2], [0, 6]] centred at position 1 is [[−2, 0], [−6, 0]]; at position 0 it is unchanged.
    """
    curves = np.asarray(curves, float)
    return curves - curves[:, [at]]


def ale_curve(predict, X, j: int, edges) -> np.ndarray:
    """Accumulated local effects: the item's curve built from small steps, each taken only by the patients already there.

    🗣️ Plain: to see what a longer stay does to the model's risk, do not ask what a mildly ill patient would score after
    a month in hospital. Move the patients who stayed 5 to 6 days from 5 to 6, the ones who stayed 6 to 7 from 6 to 7,
    average the step in each group, and add the steps up.
    💻 Developer: for each slice (edges[k], edges[k + 1]], the patients whose item lies in it (the first slice includes
    its lower edge); step k = mean of predict(item = edges[k + 1]) − predict(item = edges[k]) over them, 0 if the slice
    is empty. Returns the running sum, 0 first, shape (len(edges),). Two predictions a patient; O(n·d) memory.
    🔬 Technical: ALEⱼ(v) = ∫ E[∂f̂/∂xⱼ | Xⱼ = z] dz from edges[0] to v (Apley and Zhu 2020), here anchored at 0 on the
    first edge, not centred. The conditional law of X₋ⱼ given Xⱼ = z replaces partial dependence's marginal law, so f̂ is
    asked only near real patients. It repairs extrapolation; it does not repair an f̂ that has learnt a false link.

    Hand-derived: predict = x₀·x₁, X = [[0.5, 1], [1.5, 3]], edges [0, 1, 2]: patient 1 steps 0 → 1 (+1), patient 2
    steps 3 → 6 (+3): [0, 1, 4]. Partial dependence at 0, 1, 2 is [0, 2, 4].
    """
    X, edges = np.asarray(X, float), np.asarray(edges, float)
    x, step = X[:, j], np.zeros(len(edges) - 1)
    for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        here = X[(x > a) & (x <= b) | ((k == 0) & (x == a))]
        if len(here):
            step[k] = np.diff(ice_curves(predict, here, j, [a, b])).mean()
    return np.r_[0.0, np.cumsum(step)]


def null_refits(fit, stat, X, risk, n_draws: int = 19, seed: int = 42, stop_at: float | None = None) -> np.ndarray:
    """What a finding looks like when it is not there: the same model refitted to outcomes drawn from a model that rules
    it out, and the finding measured again each time.

    🗣️ Plain: a forest's curves always fan out a little. To learn how much, keep the patients, replace their outcomes by
    coin tosses weighted so that no patient differs in the way we are asking about, grow the forest again and measure
    the fan. Do it 19 times. If the real fan is wider than all 19, luck and the forest's own habits rarely do that.
    💻 Developer: rng = default_rng(seed); for each draw y* = (rng.random(n) < risk).astype(int); m = fit(X, y*);
    out.append(stat(m)). risk: the ruling-out model's chance for each row of X. With stop_at (the observed value) it
    stops at the first refit whose stat is at least stop_at, since "observed > every refit" is then settled; the alarm,
    observed > out.max(), is the same either way. Returns the stats computed. Cost: up to n_draws fits.
    🔬 Technical: a parametric bootstrap (Monte Carlo) test. If risk were the true null risk, the observed and drawn
    statistics would be exchangeable and P(T > max T*) ≤ 1/(n_draws + 1); with an estimated risk that holds
    approximately. The null is the whole ruling-out model, main effects included, so an alarm says "not this model",
    not which part of it fails. Stopping early is Besag and Clifford's (1991) sequential version.

    Hand-derived: fit = the mean of y*, stat = that mean. risk 0 everywhere gives 0 in all 19 refits, so an observed 0.5
    is above every one; risk 1 gives 1, so with stop_at 0.5 it stops after one refit.
    """
    X, risk = np.asarray(X), np.asarray(risk, float)
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_draws):
        out.append(stat(fit(X, (rng.random(len(risk)) < risk).astype(int))))
        if stop_at is not None and out[-1] >= stop_at:
            break
    return np.array(out)


def product_term_tests(X, y, j: int, groups, squares=()) -> dict:
    """Does one item's effect differ between patients? Logistic regression's answer: add its product with each other item
    and test whether the fit improves.

    🗣️ Plain: let the severity line be steeper or shallower according to another item, one item at a time, and ask
    whether the outcomes become clearly easier to explain. It sees only differences that grow or shrink steadily along
    that item, and it takes for granted that the lines it starts from have the right shape.
    💻 Developer: columns standardised; main = all columns plus the squares of the columns listed in `squares`;
    products = column j × each column of each group (a one-hot block is one group). full = main + all products; for each
    group, the fit without its products; stat = 2·(loglik full − loglik without), p = χ² upper tail on len(group)
    degrees of freedom. Compare min(p) with level/len(groups) (Bonferroni) for one verdict. Returns {"stat", "df", "p",
    "converged"}. len(groups) + 1 Newton fits, O(n·d²) a step.
    🔬 Technical: H₀: the product coefficients of group g are 0 in logit P(y = 1 | x) = β₀ + xᵀβ + Σ γₖ xₖ² + Σ δₖ xⱼxₖ;
    2Δℓ → χ²_{|g|} (Wilks 1938) if that model holds. With xⱼ's curve misspecified and x_g correlated with xⱼ, xⱼx_g
    stands in for the missing xⱼ² term and the test rejects though the effect of xⱼ is the same for every patient.

    Hand-derived: x and g each 0/1, four patients a cell, y = 1 in 1, 3, 3 and 1 of them at (0,0), (1,0), (0,1), (1,1).
    Without the product, symmetry gives risk ½ everywhere, loglik −16 ln 2 = −11.09035; with it the cells are fitted
    exactly, 4(ln ¼ + 3 ln ¾) = −8.99736; stat 4.18599 on 1 degree of freedom, p = erfc(√(4.18599/2)) = 0.04076.
    """
    from scipy.special import gammaincc

    from .statistics import logistic_newton
    X = np.asarray(X, float)
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
    main = np.column_stack([Z] + [Z[:, [k]] ** 2 for k in squares])
    products = [Z[:, [j]] * Z[:, list(g)] for g in groups]
    full = logistic_newton(np.column_stack([main] + products), y)
    without = [logistic_newton(np.column_stack([main] + products[:k] + products[k + 1:]), y) for k in range(len(groups))]
    stat = np.array([2 * (full["loglik"] - w["loglik"]) for w in without])
    df = np.array([len(g) for g in groups])
    return {"stat": stat, "df": df, "p": gammaincc(df / 2, np.maximum(stat, 0) / 2),
            "converged": bool(full["converged"] and all(w["converged"] for w in without))}
