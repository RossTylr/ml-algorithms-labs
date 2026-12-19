"""shared.methods.causal — did a treatment work when nobody randomised it? Propensity scores (weights, balance, effective
numbers) for when what drove the choice was recorded, and instrumental variables for when it was not (module 28, Causal
Inference, 28.02.01).

Conventions: `y` is the outcome, `t` is 1 if treated and 0 if not, `e` is a propensity score (the chance of treatment given
the recorded facts), `z` is an instrument. Covariates X are (patients, features) with no intercept column; it is added here.
Effects are treated minus untreated, in the units of y. Intervals are normal, from influence functions or sandwich variances,
and treat rows as independent patients."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

__all__ = ["propensity_scores", "propensity_weights", "weighted_effect", "standardised_difference", "effective_n", "iv_estimate",
           "instrument_check"]


def _cols(X, n):
    """[1 | X], or the intercept alone when there are no covariates."""
    if X is None:
        return np.ones((n, 1))
    X = np.asarray(X, float)
    return np.column_stack([np.ones(n), X])


def _flag(t, name="t"):
    t = np.asarray(t, float)
    if t.ndim != 1 or not np.isin(t, (0, 1)).all() or t.min() == t.max():
        raise ValueError(f"{name} must be a list of 0s and 1s holding both")
    return t


def propensity_scores(X, t) -> np.ndarray:
    """Each patient's chance of being treated, given the recorded facts, from a logistic regression.

    🗣️ Plain: look back over the record and ask, for a patient with these facts, how often did the team choose the treatment?
    That share is the patient's propensity score. It says nothing about whether the treatment worked.
    💻 Developer: statistics.logistic_newton(X, t), then sigmoid([1 | X] @ beta). Raises ValueError if the fit does not
    settle, which happens when some combination of the facts decides treatment outright. O(n·d²) a step.
    🔬 Technical: e(x) = P(T = 1 | X = x) is the coarsest balancing score: X ⊥ T | e(X) (Rosenbaum and Rubin 1983). Here
    logit e(x) is assumed linear in x. At the maximum-likelihood fit Σ (t_i − e_i)x_i = 0.

    Hand-derived: one yes/no fact; 1 of 4 treated without it and 3 of 4 with it: the scores are those shares, 0.25 and 0.75.
    """
    from .classification import sigmoid
    from .statistics import logistic_newton
    t = _flag(t)
    X = np.asarray(X, float)
    fit = logistic_newton(X, t)
    if not fit["converged"]:
        raise ValueError("the propensity model did not settle: some facts decide treatment outright, so there is no overlap")
    return sigmoid(_cols(X, len(t)) @ fit["beta"])


def propensity_weights(t, e, target: str = "all") -> np.ndarray:
    """How many patients each patient stands for, so that treated and untreated become alike in the recorded facts.

    🗣️ Plain: a treated patient of a kind that was treated one time in four stands for four patients like them: themselves and
    the three who went without. The rarer the choice made for that kind of patient, the more each one must stand for. The
    target says whom the answer is about: everybody, the treated, or the patients who could have gone either way.
    💻 Developer: 'all' 1/e or 1/(1 − e); 'treated' 1 or e/(1 − e); 'overlap' 1 − e or e, for treated and untreated. O(n).
    🔬 Technical: w = h(e)/e for T = 1 and h(e)/(1 − e) for T = 0, with tilting function h = 1 (average effect, ATE), e
    (effect on the treated, ATT) or e(1 − e) (overlap population, ATO; Li, Morgan and Zaslavsky 2018). Only 'overlap'
    weights are bounded as e → 0 or 1.

    Hand-derived: two patients with e = 0.25, the first treated: 'all' gives 4 and 4/3, 'treated' 1 and 1/3, 'overlap' 0.75
    and 0.25.
    """
    t, e = np.asarray(t, float), np.asarray(e, float)
    if target not in ("all", "treated", "overlap"):
        raise ValueError("target is 'all', 'treated' or 'overlap'")
    if ((e <= 0) | (e >= 1)).any():
        raise ValueError("a score of 0 or 1 leaves nobody to compare that patient with")
    h = {"all": np.ones_like(e), "treated": e, "overlap": e * (1 - e)}[target]
    return np.where(t == 1, h / e, h / (1 - e))


def weighted_effect(y, t, e, target: str = "all", X=None, level: float = 0.95) -> dict:
    """The treatment's effect from propensity weights: the weighted average of the treated minus that of the untreated.

    🗣️ Plain: once each patient counts for as many as they stand for, the two groups hold the same mix of patients on the facts
    recorded, and their averages can be compared. If something unrecorded drove the choice, they cannot, and nothing in the
    result says so.
    💻 Developer: w = propensity_weights(t, e, target); effect = Σ t w y / Σ t w − Σ (1 − t) w y / Σ (1 − t) w. Pass the X the
    scores were fitted on and the standard error allows for their having been estimated; without it the scores are taken as
    known. Returns {'effect', 'se', 'lo', 'hi', 'treated', 'untreated'}. O(n·d²).
    🔬 Technical: the Hájek estimator of E[h(X){Y(1) − Y(0)}]/E[h(X)]. Needs Y(0), Y(1) ⊥ T | X and 0 < e(X) < 1. Variance from the
    influence function φ = T w₁(Y − μ₁)/E[Tw₁] − (1 − T)w₀(Y − μ₀)/E[(1 − T)w₀] + (D₁ − D₀)ᵀJ⁻¹(T − e)x, with D the
    derivative of each mean in the score's coefficients and J their information (Lunceford and Davidian 2004).

    Hand-derived: stays of 4 (mild) and 10 (severe) days, 2 fewer if treated; 1 of 4 mild and 3 of 4 severe treated. Raw gap
    6.5 − 5.5 = +1. Weighted: (4·2 + 3·(4/3)·8)/8 = 5 and (3·(4/3)·4 + 4·10)/8 = 7, effect −2, the truth; se 0 with X.
    """
    y, t, e = np.asarray(y, float), _flag(t), np.asarray(e, float)
    w, n = propensity_weights(t, e, target), len(t)
    a, b = t * w, (1 - t) * w
    m1, m0 = a @ y / a.sum(), b @ y / b.sum()
    phi = n * (a * (y - m1) / a.sum() - b * (y - m0) / b.sum())
    if X is not None:
        A = _cols(X, n)
        slope = {"all": (-(1 - e) / e, e / (1 - e)), "treated": (np.zeros(n), e / (1 - e)),
                 "overlap": (-e * (1 - e), e * (1 - e))}[target]                                # each weight's slope in the logit
        D = (t * slope[0] * (y - m1)) @ A / a.sum() - ((1 - t) * slope[1] * (y - m0)) @ A / b.sum()
        J = A.T @ (A * (e * (1 - e))[:, None]) / n
        phi = phi + (A * (t - e)[:, None]) @ np.linalg.solve(J, D)
    se = float(np.sqrt(phi @ phi) / n)
    half = float(norm.ppf(0.5 + level / 2)) * se
    est = float(m1 - m0)
    return {"effect": est, "se": se, "lo": est - half, "hi": est + half, "treated": float(m1), "untreated": float(m0)}


def standardised_difference(X, t, w=None) -> np.ndarray:
    """How unlike the treated and untreated are on each recorded fact, in standard deviations, with or without weights.

    🗣️ Plain: the gap between the two groups' averages, measured against how much patients vary anyway. 0 means alike; a common
    rule of thumb calls anything under 0.1 small. It can only be worked out for facts somebody wrote down.
    💻 Developer: (weighted mean of treated − weighted mean of untreated)/√((var₁ + var₀)/2), one value per column; the
    variances are unweighted, so weighting moves only the gap. O(n·d).
    🔬 Technical: the standardised mean difference; balance on the observed X is implied by a correct e(X) and says nothing about
    an unobserved U.

    Hand-derived: treated 1 and 3, untreated 0 and 2: gap 1, both variances 2, so 1/√2 = 0.7071. With weights 3, 1, 1, 1 the
    treated average is 1.5 and the value 0.5/√2 = 0.3536.
    """
    X, t = np.asarray(X, float), _flag(t)
    X = X[:, None] if X.ndim == 1 else X
    w = np.ones(len(t)) if w is None else np.asarray(w, float)
    a, b = t == 1, t == 0
    gap = w[a] @ X[a] / w[a].sum() - w[b] @ X[b] / w[b].sum()
    return gap / np.sqrt((X[a].var(0, ddof=1) + X[b].var(0, ddof=1)) / 2)


def effective_n(w) -> float:
    """How many equally weighted patients a weighted group is worth.

    🗣️ Plain: if one patient stands for fifty, the average leans on that one patient, and the group tells you about as much as a
    much smaller one would.
    💻 Developer: (Σw)²/Σw²; O(n).
    🔬 Technical: Kish's effective sample size, n/(1 + cv²(w)): the n at which an unweighted mean of equal-variance outcomes has
    the weighted mean's variance.

    Hand-derived: weights 1, 1, 2: 16/6 = 2.6667. Equal weights give n.
    """
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w @ w))


def iv_estimate(y, t, z, X=None, level: float = 0.95) -> dict:
    """The treatment's effect from an instrument: something that nudges treatment but is otherwise unrelated to the outcome.

    🗣️ Plain: if patients who arrive on some days are treated more often for no reason to do with how ill they are, compare the
    days, not the patients. Take the difference in outcome between the days and divide it by the difference in the share treated.
    The answer is about the patients whose treatment the day changed.
    💻 Developer: two-stage least squares with one instrument. A = [1 | X | t], B = [1 | X | z]: β = (BᵀA)⁻¹Bᵀy; effect is the last
    entry. Robust variance (BᵀA)⁻¹ Bᵀdiag(u²)B (AᵀB)⁻¹. Returns {'effect', 'se', 'lo', 'hi', 'first_stage' (share treated, z = 1
    minus z = 0), 'reduced_form' (the same gap in y), 'F'}. With z = t it is ordinary regression on t and X. O(n·d²).
    🔬 Technical: without X this is Wald's ratio (E[Y | Z = 1] − E[Y | Z = 0])/(E[T | Z = 1] − E[T | Z = 0]). Under independence,
    exclusion (Z acts on Y only through T), relevance and monotonicity it is the mean effect in compliers, the LATE (Imbens
    and Angrist 1994). F is the robust first-stage statistic; the normal interval is unreliable when F is small. These
    assumptions can be refuted from (Y, T, Z), by instrument_check, but never confirmed.

    Hand-derived: z = 0: 1 of 4 treated, stays 8, 8, 8, 6, mean 7.5; z = 1: 3 of 4 treated, stays 8, 6, 6, 6, mean 6.5:
    (6.5 − 7.5)/(0.75 − 0.25) = −2, with se 0 because every stay is 8 − 2t.
    """
    y, t, z = np.asarray(y, float), _flag(t), np.asarray(z, float)
    C = _cols(X, len(y))
    A, B = np.column_stack([C, t]), np.column_stack([C, z])

    def solve(lhs, out):
        inv = np.linalg.inv(B.T @ lhs)
        beta = inv @ (B.T @ out)
        half = B * (out - lhs @ beta)[:, None] @ inv.T
        return float(beta[-1]), float(np.sqrt(half[:, -1] @ half[:, -1]))

    est, se = solve(A, y)
    first, first_se = solve(B, t)
    reach = float(norm.ppf(0.5 + level / 2)) * se
    return {"effect": est, "se": se, "lo": est - reach, "hi": est + reach, "first_stage": first,
            "reduced_form": solve(B, y)[0], "F": (first / first_se) ** 2 if first_se > 1e-12 else np.inf}


SIGNS = ("untreated short", "untreated long", "treated short", "treated long")


def instrument_check(y, t, z, cuts, signs=SIGNS, level: float = 0.95) -> dict:
    """Does the record contradict the instrument? Looks for outcomes that a fair instrument could not produce.

    🗣️ Plain: suppose the day only changes who gets treated, and weekdays only ever add treatment. Then anybody left untreated on a
    weekday would have been left untreated at a weekend too, and fared the same. So "untreated and home within two days" cannot
    be commoner on weekdays, beyond chance. If it is, the day is not a fair instrument. If it is not, the day may still be unfair.
    💻 Developer: z = 1 is the side with more treatment. For each cut c, share with (t = 0, y ≤ c) and with (t = 0, y > c): z = 1 minus
    z = 0; share with (t = 1, y ≤ c) and (t = 1, y > c): z = 0 minus z = 1. Each should be ≤ 0. Returns {'gap', 'se' (rows =
    signs, columns = cuts), 'stat' (largest gap/se), 'critical', 'flag', 'worst' (its sign and cut)}. O(n · cuts · signs).
    🔬 Technical: independence, exclusion and monotonicity (T₁ ≥ T₀) imply P(Y ∈ B, T = 0 | Z = 1) ≤ P(Y ∈ B, T = 0 | Z = 0) and
    P(Y ∈ B, T = 1 | Z = 0) ≤ P(Y ∈ B, T = 1 | Z = 1) for every set B (Balke and Pearl 1997; Kitagawa 2015). This tests them on
    half-lines, one-sided, with Bonferroni's allowance for the number of comparisons, so the false-alarm rate is at most
    1 − level in large samples. A violation refutes the three jointly; none is no proof of any. Choose cuts and signs
    beforehand.

    Hand-derived: 10 patients a side, cut 2; untreated and ≤ 2 are 4 of 10 with z = 1 and 1 of 10 with z = 0: gap 0.3, se
    √(0.4·0.6/10 + 0.1·0.9/10) = 0.18166, ratio 1.6514, over the 1.6449 allowed for that sign alone, under 2.2414 for all four.
    """
    y, t, z, cuts = np.asarray(y, float), _flag(t), _flag(z, "z"), np.atleast_1d(np.asarray(cuts, float))
    if not set(signs) <= set(SIGNS):
        raise ValueError(f"signs are among {SIGNS}")
    gap, se = np.zeros((len(signs), len(cuts))), np.zeros((len(signs), len(cuts)))
    for i, sign in enumerate(signs):
        arm, side = sign.split()
        more, less = (z == 1, z == 0) if arm == "untreated" else (z == 0, z == 1)
        for j, c in enumerate(cuts):
            hit = (t == (arm == "treated")) & ((y <= c) if side == "short" else (y > c))
            a, b = hit[more].mean(), hit[less].mean()
            gap[i, j], se[i, j] = a - b, np.sqrt(a * (1 - a) / more.sum() + b * (1 - b) / less.sum())
    ratio = np.divide(gap, se, out=np.full_like(gap, -np.inf), where=se > 0)
    i, j = np.unravel_index(ratio.argmax(), ratio.shape)
    critical = float(norm.ppf(1 - (1 - level) / ratio.size))
    return {"gap": gap, "se": se, "stat": float(ratio[i, j]), "critical": critical, "flag": bool(ratio[i, j] > critical),
            "worst": (signs[i], float(cuts[j]))}
