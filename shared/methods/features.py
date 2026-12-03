"""shared.methods.features — feature engineering from scratch (module 03, Feature Engineering, 01): Box-Cox transforms
of a positive outcome and the profile likelihood that chooses one, least squares on the transformed scale and the
exceedance risk it implies, interaction and polynomial columns, the cost-based referral threshold and its expected cost
against known risks, and the smearing factor that turns a log-scale prediction back into a mean.

Coefficient vectors put the intercept first (shared.methods.regression). A fitted model is a dict:
{'beta', 'sigma', 'resid', 'lam'}; its outcome z = box_cox(y, lam) is modelled as z = [1 | X] beta + e, e ~ N(0, sigma²).
"""
from __future__ import annotations

import numpy as np

from . import probability as pr
from . import regression as rg

__all__ = ["box_cox", "box_cox_inverse", "box_cox_profile", "fit_scale", "exceedance", "interaction", "polynomial",
           "refer_threshold", "expected_cost", "smearing_factor"]


def box_cox(y, lam: float):
    """The Box-Cox transform of a positive outcome: λ = 1 leaves it (shifted by 1), 0.5 is a square root, 0 the log.

    🗣️ Plain: a family of rulers for a measurement such as length of stay. λ = 1 is the ordinary ruler; as λ falls
    towards 0 the long end of the ruler is squeezed, so a 40-day stay no longer sits far out on its own.
    💻 Developer: np.log(y) if λ == 0 else (y**λ − 1)/λ; O(n); y must be > 0.
    🔬 Technical: y^(λ) = (y^λ − 1)/λ for λ ≠ 0 and log y for λ = 0, continuous in λ (the limit as λ → 0 is log y) and
    increasing in y for every λ, so it preserves order and P(Y ≥ t) = P(Y^(λ) ≥ t^(λ)).

    Hand-derived: box_cox(4, 0.5) = (2 − 1)/0.5 = 2; box_cox(3, 1) = 2; box_cox(e, 0) = 1.
    """
    y = np.asarray(y, float)
    if np.any(y <= 0):
        raise ValueError("box_cox needs a positive outcome")
    return np.log(y) if abs(lam) < 1e-12 else (y ** lam - 1) / lam


def box_cox_inverse(z, lam: float):
    """Undo box_cox: from the transformed scale back to the outcome's own units.

    🗣️ Plain: read a number off the squeezed ruler and convert it back to days.
    💻 Developer: np.exp(z) if λ == 0 else (1 + λz)**(1/λ); O(n). Defined where 1 + λz > 0.
    🔬 Technical: the inverse of y ↦ y^(λ) on its range. It maps the transformed scale's mean to the outcome's median
    when errors are symmetric, not to its mean (see smearing_factor).

    Hand-derived: box_cox_inverse(2, 0.5) = (1 + 0.5·2)² = 4; box_cox_inverse(1, 0) = e.
    """
    z = np.asarray(z, float)
    return np.exp(z) if abs(lam) < 1e-12 else (1 + lam * z) ** (1 / lam)


def box_cox_profile(y, X=None, lams=None, level: float = 0.95) -> dict:
    """Choose λ by the profile log-likelihood of a linear model for the transformed outcome, with a likelihood interval.

    🗣️ Plain: try each ruler in turn, fit the same straight-line model on each, and score how well the misses look like
    a symmetric bell of one width for every patient, after allowing for how much the ruler stretched the numbers.
    💻 Developer: for each λ: z = box_cox(y, λ); β = ols_fit(X, z); RSS = Σ(z − ŷ)²;
    ℓ(λ) = −(n/2)·log(RSS/n) + (λ − 1)·Σ log y. λ̂ = argmax; interval = {λ : ℓ(λ) ≥ ℓ(λ̂) − χ²₁(level)/2}.
    O(L·(n·d² + d³)) for L values of λ. X = None fits an intercept only.
    🔬 Technical: if y^(λ) = Aβ + ε with ε ~ N(0, σ²I), the log-likelihood of y, maximised over β and σ², is ℓ(λ) up to a
    constant; (λ − 1)Σ log y is the log Jacobian of y ↦ y^(λ), which makes likelihoods on different scales comparable
    (Box and Cox 1964). By Wilks' theorem 2[ℓ(λ̂) − ℓ(λ)] is approximately χ²₁ at the true λ. The model can hold only
    approximately for λ ≠ 0, because y^(λ) > −1/λ is bounded on one side.

    Hand-derived: y = [1, e, e²], intercept only: λ = 0 gives z = [0, 1, 2], RSS 2, Σ log y = 3,
    ℓ(0) = −1.5·log(2/3) − 3 = −2.39180; λ = 1 gives RSS 21.86290, ℓ(1) = −1.5·log(21.86290/3) = −2.97927; λ̂ = 0.
    """
    y = np.asarray(y, float)
    lams = np.linspace(-1, 2, 301) if lams is None else np.asarray(lams, float)
    X = np.zeros((len(y), 0)) if X is None else np.asarray(X, float)
    n, sl = len(y), np.log(y).sum()
    ll = []
    for lam in lams:
        z = box_cox(y, lam)
        A = rg.add_intercept(X)
        beta = np.linalg.lstsq(A, z, rcond=None)[0]
        rss = float(((z - A @ beta) ** 2).sum())
        ll.append(-n / 2 * np.log(rss / n) + (lam - 1) * sl)
    ll = np.asarray(ll)
    k = int(np.argmax(ll))
    inside = lams[ll >= ll[k] - pr.normal_ppf((1 + level) / 2) ** 2 / 2]
    return {"lams": lams, "loglik": ll, "lam": float(lams[k]), "lo": float(inside.min()), "hi": float(inside.max())}


def fit_scale(y, X, lam: float) -> dict:
    """Least squares for the Box-Cox-transformed outcome: the model every transform in this notebook shares.

    🗣️ Plain: pick a ruler, then draw the best straight-line model of the patients' stays read on that ruler.
    💻 Developer: z = box_cox(y, λ); β = ols_fit(X, z); resid = z − predict(X, β); σ = sqrt(Σ resid²/(n − p)), p the
    number of coefficients; se = σ·sqrt(diag((AᵀA)⁻¹)), A = [1 | X]. Returns {'beta', 'se', 'sigma', 'resid', 'lam'};
    O(n·d² + d³).
    🔬 Technical: β̂ = (AᵀA)⁻¹Aᵀy^(λ), σ̂² the unbiased residual variance; under y^(λ) = Aβ + ε, ε ~ N(0, σ²I), β̂ is
    unbiased for β with covariance σ²(AᵀA)⁻¹, and the plug-in law of Y given x is the inverse transform of
    N(aᵀβ̂, σ̂²). λ is treated as known: choosing it from the same data is not reflected in se.

    Hand-derived: fit_scale([1, 3, 5], [0, 1, 2], 1) gives z = [0, 2, 4], beta [0, 2], resid 0, sigma 0;
    fit_scale([1, e, e²], [0, 1, 2], 0) gives beta [0, 1]; fit_scale([1, 2, 2, 5], [0, 0, 1, 1], 1) gives z = [0, 1, 1, 4],
    beta [0.5, 2], RSS 5, sigma √(5/2), (AᵀA)⁻¹ = [[0.5, −0.5], [−0.5, 1]], se [√1.25, √2.5].
    """
    z = box_cox(y, lam)
    X = np.asarray(X, float)
    beta = rg.ols_fit(X, z)
    resid = z - rg.predict(X, beta)
    A = rg.add_intercept(X)
    sigma = float(np.sqrt((resid ** 2).sum() / max(len(z) - len(beta), 1)))
    se = sigma * np.sqrt(np.diag(np.linalg.inv(A.T @ A)))
    return {"beta": beta, "se": se, "sigma": sigma, "resid": resid, "lam": lam}


def exceedance(model: dict, X, cut: float):
    """Each patient's risk that the outcome reaches `cut`, under a fitted model's own assumptions.

    🗣️ Plain: from the model's best guess for this patient and how widely it says patients scatter around such
    guesses, the chance this patient's stay is at least, say, 21 days.
    💻 Developer: μ = predict(X, β); 1 − Φ((box_cox(cut, λ) − μ)/σ); O(n·d).
    🔬 Technical: P(Y ≥ t | x) = 1 − Φ((t^(λ) − aᵀβ)/σ) when Y^(λ) | x ~ N(aᵀβ, σ²), because y ↦ y^(λ) is increasing.
    Under a wrong λ the implied tail has the wrong shape, so the risk can be far off even where the fitted mean is
    close.

    Hand-derived: beta [0, 1], sigma 1, λ = 0, cut 21: x = log 21 gives 0.5; x = log 21 − 1.2815516 gives 0.1.
    """
    mu = rg.predict(X, model["beta"])
    return 1 - pr.normal_cdf((box_cox(cut, model["lam"]) - mu) / model["sigma"])


def interaction(a, b, centre=True):
    """The product of two columns: the feature that lets one's effect depend on the other's level.

    🗣️ Plain: a new column, age times severity, so the model can say "severity adds more days in older patients".
    💻 Developer: (a − c_a)·(b − c_b); centre=True uses each column's mean, a pair (c_a, c_b) fixes them (pass the
    training means when scoring new patients), centre=False uses the raw product. O(n).
    🔬 Technical: in y = β₀ + β_a a + β_b b + γ(a − c_a)(b − c_b), ∂y/∂a = β_a + γ(b − c_b). Centring changes β_a and
    β_b (to the slopes at the other column's centre) but not γ, the fit or the predictions, once both main effects are
    in the model; it does change the product's correlation with a, b and y on its own.

    Hand-derived: interaction([1, 3], [2, 6], centre=False) = [2, 18]; centre=True: means 2 and 4, so
    [(−1)(−2), (1)(2)] = [2, 2]; centre=(0, 0) = [2, 18].
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if centre is False:
        return a * b
    ca, cb = (a.mean(), b.mean()) if centre is True else centre
    return (a - ca) * (b - cb)


def polynomial(x, degree: int, centre=None, scale=None) -> np.ndarray:
    """Columns u, u², …, u^degree of a standardised column u = (x − centre)/scale: a curve in one variable.

    🗣️ Plain: let the model bend the effect of age instead of forcing a straight line; degree 10 lets it bend nine
    times.
    💻 Developer: u = (x − c)/s with c, s the column's mean and SD unless given (pass the training values for new
    patients); np.column_stack([u**k for k in 1..degree]); O(n·degree). Standardising keeps the powers of a 98-year-old
    from swamping the arithmetic (98¹⁰ ≈ 8 × 10¹⁹).
    🔬 Technical: spans the polynomials of degree ≤ degree in x (with the intercept); least squares on these columns
    is the same fit for any c and s, which change only the conditioning of AᵀA.

    Hand-derived: polynomial([0, 2], 2): mean 1, SD 1, u = [−1, 1] → [[−1, 1], [1, 1]].
    """
    x = np.asarray(x, float)
    c = x.mean() if centre is None else centre
    s = x.std() if scale is None else scale
    u = (x - c) / s
    return np.column_stack([u ** k for k in range(1, degree + 1)])


def refer_threshold(cost_miss: float, cost_false: float) -> float:
    """The risk at which referring a patient starts to cost less, on average, than not referring.

    🗣️ Plain: if missing a patient who will stay three weeks costs nine times a needless referral, refer anyone whose
    risk is at least 1 in 10.
    💻 Developer: cost_false / (cost_false + cost_miss); O(1).
    🔬 Technical: refer iff p·C_miss ≥ (1 − p)·C_false, i.e. p ≥ C_false/(C_false + C_miss); this minimises expected
    cost when p is the patient's true risk (the Bayes rule for a 0/1 decision with these two costs).

    Hand-derived: refer_threshold(9, 1) = 1/10 = 0.1; refer_threshold(1, 1) = 0.5.
    """
    return cost_false / (cost_false + cost_miss)


def expected_cost(p_true, refer, cost_miss: float, cost_false: float) -> float:
    """Average cost per patient of a set of referral decisions, scored against each patient's known true risk.

    🗣️ Plain: for each patient, a referral costs 1 if they turn out not to need it; no referral costs 9 if they do.
    Averaging over the chances, not over who happened to stay long, removes luck from the score.
    💻 Developer: mean(refer·(1 − p)·C_false + (1 − refer)·p·C_miss); O(n). Needs the true risks: a generator gives them.
    🔬 Technical: E[cost | x, decision] averaged over patients; the rule refer = [p ≥ refer_threshold] minimises it, so
    any rule's excess over that rule is ≥ 0 and is its regret.

    Hand-derived: p = [0.05, 0.5], refer = [0, 1], costs 9 and 1: [0.05·9, 0.5·1] = [0.45, 0.5], mean 0.475.
    """
    p, r = np.asarray(p_true, float), np.asarray(refer, float)
    return float(np.mean(r * (1 - p) * cost_false + (1 - r) * p * cost_miss))


def smearing_factor(resid) -> float:
    """Duan's smearing factor: what to multiply exp(log-scale prediction) by to get a mean, not a median.

    🗣️ Plain: a model of log stay, turned back into days, gives the middle patient's stay; long stays pull the average
    above the middle, and this factor puts that pull back.
    💻 Developer: mean(exp(resid)) of the log-scale model's training residuals; O(n).
    🔬 Technical: if log Y = aᵀβ + ε with ε independent of x, E[Y | x] = exp(aᵀβ)·E[e^ε]; the smearing estimate
    replaces E[e^ε] by the residuals' mean of e^ε (Duan 1983), without assuming ε Normal; for ε ~ N(0, σ²) it
    estimates exp(σ²/2).

    Hand-derived: smearing_factor([0, log 3]) = (1 + 3)/2 = 2.
    """
    return float(np.mean(np.exp(np.asarray(resid, float))))
