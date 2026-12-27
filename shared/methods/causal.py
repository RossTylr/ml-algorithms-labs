"""shared.methods.causal — did a treatment work when nobody randomised it? Propensity scores (weights, balance, effective
numbers) for when what drove the choice was recorded, and instrumental variables for when it was not (module 28, Causal
Inference, 28.02.01). Difference-in-differences with its trend checks, causal graphs and what they say to adjust for,
refutation by re-running, and double machine learning with cross-fitting (28.02.02).

Conventions: `y` is the outcome, `t` is 1 if treated and 0 if not, `e` is a propensity score (the chance of treatment given
the recorded facts), `z` is an instrument. Covariates X are (patients, features) with no intercept column; it is added here.
Effects are treated minus untreated, in the units of y. Intervals are normal, from influence functions or sandwich variances,
and treat rows as independent patients, except those of `diff_in_diff`, `event_study` and `trend_gap`, which count units
(hospitals), not patients.

The graph and refutation functions follow the four steps of the DoWhy library (model, identify, estimate, refute; Sharma and
Kiciman 2020), written by hand from memory: DoWhy has no build for this Python, so the library itself was not run."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student

__all__ = ["propensity_scores", "propensity_weights", "weighted_effect", "standardised_difference", "effective_n", "iv_estimate",
           "instrument_check", "diff_in_diff", "event_study", "trend_gap", "d_separated", "backdoor_sets", "refute", "cross_fit",
           "effect_on_treated"]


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


# ── a policy change across units (28.02.02) ─────────────────────────────────────────────────────────────────────────────
def _units(unit, treated):
    """codes 0..U−1 per row, and one treated flag per unit; a unit is wholly treated or wholly not."""
    names, code = np.unique(np.asarray(unit), return_inverse=True)
    treated = _flag(treated, "treated")
    flag = np.zeros(len(names))
    flag[code] = treated
    if (flag[code] != treated).any():
        raise ValueError("each unit must be wholly treated or wholly untreated")
    if min(flag.sum(), len(flag) - flag.sum()) < 1 or len(flag) < 3:
        raise ValueError("needs treated and untreated units, three or more in all")
    return names, code, flag


def _without(y, X, cell):
    """y with the part explained by X taken off, the slopes learned inside the cells only."""
    if X is None:
        return y
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    size = np.maximum(np.bincount(cell), 1)
    inside = lambda v: v - (np.bincount(cell, v) / size)[cell]                                   # noqa: E731
    D = np.column_stack([inside(x) for x in X.T])
    return y - (X - X.mean(0)) @ np.linalg.lstsq(D, inside(y), rcond=None)[0]


def _two_groups(value, flag, level) -> dict:
    """Mean of the flagged units' values minus the rest's, with the pooled two-sample t interval."""
    a, b = value[flag == 1], value[flag == 0]
    est, df = float(a.mean() - b.mean()), len(value) - 2
    se = float(np.sqrt((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / df * (1 / len(a) + 1 / len(b))))
    half = float(student.ppf(0.5 + level / 2, df)) * se
    return {"effect": est, "se": se, "lo": est - half, "hi": est + half, "df": df}


def diff_in_diff(y, unit, treated, post, X=None, level: float = 0.95) -> dict:
    """What a policy did, from units that took it up and units that did not, before and after: the difference in differences.

    🗣️ Plain: the hospitals that changed were different to start with, and everything drifts with time. So take each hospital's
    own change, after minus before, which removes what is fixed about it. Then take the changes of the hospitals that did not
    adopt away from the changes of those that did, which removes the drift they share. What is left is the policy's, if the two
    groups would otherwise have changed alike.
    💻 Developer: mean of y in each (unit, post) cell, changes = after − before, one per unit; effect = mean change of treated
    units − mean change of the rest, with a two-sample t interval on U − 2 degrees of freedom. With X, its pooled
    within-cell straight-line part is taken off y first. Returns {'effect', 'se', 'lo', 'hi', 'df', 'units', 'treated',
    'changes'}. O(n·d²) time, O(n·d) memory.
    🔬 Technical: estimates E[Y(1) − Y(0) | treated unit, after], units weighted equally, under no anticipation and parallel
    trends: E[Y(0)_after − Y(0)_before] equal in both groups, an assumption about the scale y is measured on. Equal to the
    two-way fixed-effects coefficient for one adoption date. Reducing each unit to one change makes the interval valid under
    any correlation within a unit (Bertrand, Duflo and Mullainathan 2004; Donald and Lang 2007); it needs independent
    units, changes of equal variance, and near-normal changes when units are few.

    Hand-derived: adopters 10 → 9 and 8 → 6, others 6 → 8 and 7 → 8: changes −1, −2, +2, +1; effect −1.5 − 1.5 = −3; pooled
    variance 0.5, se √(0.5·(1/2 + 1/2)) = 0.7071.
    """
    y, post = np.asarray(y, float), _flag(post, "post").astype(int)
    names, code, flag = _units(unit, treated)
    cell = 2 * code + post
    size = np.bincount(cell, minlength=2 * len(names))
    if (size == 0).any():
        raise ValueError("every unit needs patients before and after")
    mean = (np.bincount(cell, _without(y, X, cell), 2 * len(names)) / size).reshape(-1, 2)
    changes = mean[:, 1] - mean[:, 0]
    return {**_two_groups(changes, flag, level), "units": names, "treated": flag, "changes": changes}


def event_study(y, unit, treated, period, base, X=None, level: float = 0.95) -> dict:
    """The gap between the two groups of units, period by period, measured from its size in one base period.

    🗣️ Plain: if the two groups of hospitals were moving together before the change, the gap between them in each earlier quarter
    should be the same as in the last one, apart from chance. Points that march away from zero before the change are a warning.
    💻 Developer: for each period p ≠ base, diff_in_diff on the rows of p (post = 1) and base (post = 0). Returns {'period',
    'effect', 'se', 'lo', 'hi'}, one entry per period in order, base entry 0. O(periods · n·d²) at worst.
    🔬 Technical: the leads and lags β_p of the two-way fixed-effects event study with one adoption date. β_p for p < base are 0
    if trends are parallel in every period; the pointwise intervals share the base period's noise, so they are correlated, and looking at many
    of them is many looks.

    Hand-derived: adopters 5, 5, 4 and 7, 7, 6 over periods 0, 1, 2, others 4, 5, 5 and 5, 6, 6; base 1: the gap (adopters minus
    others) is 1.5, 0.5, −0.5, so the study reads +1, 0, −1.
    """
    y, unit, treated, period = np.asarray(y, float), np.asarray(unit), np.asarray(treated), np.asarray(period)
    X = None if X is None else np.asarray(X, float)
    out = {k: [] for k in ("period", "effect", "se", "lo", "hi")}
    for p in np.unique(period):
        keep = (period == p) | (period == base)
        r = {"effect": 0.0, "se": 0.0, "lo": 0.0, "hi": 0.0} if p == base else diff_in_diff(
            y[keep], unit[keep], treated[keep], (period[keep] == p) * 1, None if X is None else X[keep], level)
        for k in out:
            out[k].append(p if k == "period" else r[k])
    return {k: np.array(v) for k, v in out.items()}


def trend_gap(y, unit, treated, time, X=None, level: float = 0.95) -> dict:
    """How much faster the treated units' outcome was already rising, per unit of time, in records from before the change.

    🗣️ Plain: draw a straight line through each hospital's own stays before anything changed, and compare the slopes. If the
    adopters' stays were already falling faster, part of any later "effect" was coming anyway. The interval says how big a
    difference in slope the old records still allow, which matters more than whether it includes zero.
    💻 Developer: pass rows from before the change only. Slope of y on time within each unit by least squares; then the two-sample t
    of diff_in_diff on the slopes. Returns {'effect', 'se', 'lo', 'hi', 'df', 'units', 'treated', 'slopes'}. O(n·d²).
    🔬 Technical: tests one departure from trends parallel in every period, a linear one. If it ran on unchanged, diff_in_diff would be off by the
    gap times (mean time after − mean time before). Its power is limited by the number of units, and analysing only records
    that pass it distorts what follows (Roth 2022).

    Hand-derived: adopters 6, 5, 4 and 9, 8, 7 at times 0, 1, 2 (slopes −1, −1), others 4, 4, 4 and 5, 6, 7 (0, 1): gap −1 − 0.5 =
    −1.5; pooled variance 0.25, se 0.5.
    """
    y, time = np.asarray(y, float), np.asarray(time, float)
    names, code, flag = _units(unit, treated)
    if X is not None:
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        own = np.eye(len(names))[code]                                                           # each unit's own level and slope
        D = np.column_stack([own, time[:, None] * own, X - X.mean(0)])
        y = y - (X - X.mean(0)) @ np.linalg.lstsq(D, y, rcond=None)[0][2 * len(names):]
    size = np.bincount(code)
    mid = lambda v: np.bincount(code, v) / size                                                  # noqa: E731
    dt = time - mid(time)[code]
    slopes = np.bincount(code, dt * y) / np.bincount(code, dt * dt)
    return {**_two_groups(slopes, flag, level), "units": names, "treated": flag, "slopes": slopes}


# ── causal graphs: what to adjust for (28.02.02) ────────────────────────────────────────────────────────────────────────
def d_separated(edges, a, b, given=()) -> bool:
    """Does a causal graph say that a and b carry no information about each other once `given` is known?

    🗣️ Plain: follow the arrows like pipes. Two things are connected if one leads to the other or a third thing leads to both;
    knowing the thing in the middle shuts that pipe. Where two arrows meet head on the pipe is shut already, and knowing
    what they meet at opens it.
    💻 Developer: edges is a list of (cause, effect). Keep only a, b, given and their ancestors; join every pair of nodes with a
    common child; drop the arrowheads; delete `given`; a and b are separated if no path is left. O(nodes² + edges).
    🔬 Technical: d-separation (Pearl) by the moralised ancestral graph (Lauritzen et al. 1990). Under the Markov condition
    it implies conditional independence a ⊥ b | given in every distribution the graph allows.

    Hand-derived: illness → treatment, illness → stay: connected, and separated given illness. treatment → bed ← stay:
    separated, and connected given bed.
    """
    given, parents = set(given), {}
    for cause, effect in edges:
        parents.setdefault(effect, set()).add(cause)
    keep, todo = set(), [a, b, *given]
    while todo:
        node = todo.pop()
        if node not in keep:
            keep.add(node)
            todo += parents.get(node, ())
    near = {k: set() for k in keep}
    for child in keep:
        family = [child, *parents.get(child, ())]
        for u, v in combinations(family, 2):
            near[u].add(v)
            near[v].add(u)
    seen, todo = set(), [a]
    while todo:
        node = todo.pop()
        if node == b:
            return False
        if node not in seen and node not in given:
            seen.add(node)
            todo += near[node]
    return True


def backdoor_sets(edges, t, y, recorded) -> list[tuple]:
    """Which recorded facts, held fixed, leave only the treatment's own effect between treatment and outcome?

    🗣️ Plain: draw what causes what, then ask which facts you would have to compare like with like on. The answer comes from
    the drawing, so it is only as good as the drawing. An empty list means no set of recorded facts will do.
    💻 Developer: tries every subset of `recorded` that holds no effect of t, smallest first, and keeps those that separate t from y
    once t's outgoing arrows are cut, skipping any that contains one already kept. Returns sorted tuples. O(2^recorded).
    🔬 Technical: Pearl's backdoor criterion; minimal sets only. It identifies E[Y | do(T)] = Σ_x E[Y | T, x]P(x) only where
    0 < P(T | x) < 1. A graph says nothing of overlap, nor of whether effects add or multiply.

    Hand-derived: illness → treatment, illness → stay, treatment → stay: [('illness',)]; with illness unrecorded: [].
    """
    children = {}
    for cause, effect in edges:
        children.setdefault(cause, set()).add(effect)
    below, todo = set(), [t]
    while todo:
        for c in children.get(todo.pop(), ()):
            if c not in below:
                below.add(c)
                todo.append(c)
    cut = [e for e in edges if e[0] != t]
    usable, found = sorted(set(recorded) - below - {t, y}), []
    for size in range(len(usable) + 1):
        for s in combinations(usable, size):
            if not any(set(f) <= set(s) for f in found) and d_separated(cut, t, y, s):
                found.append(s)
    return found


REFUTERS = ("placebo treatment", "random outcome", "random common cause", "data subset")


def refute(fit, data: dict, how: str, draws: int = 100, share: float = 0.8, seed: int = 0, level: float = 0.95) -> dict:
    """Re-run an analysis many times with something spoilt, and see whether the answer does what a sound one should.

    🗣️ Plain: shuffle who got the treatment, or swap the outcome for random numbers, and the effect should vanish. Add a made-up
    fact, or drop a fifth of the patients, and it should hardly move. An analysis that fails is broken. One that passes has
    shown that its sums work, not that its assumptions hold.
    💻 Developer: fit(**data) returns {'effect': …}. data holds y and treated, and may hold unit, post and X. 'placebo treatment'
    shuffles treated, whole units at a time if unit is given; 'random outcome' draws y from a normal with y's mean and sd; both
    expect 0. 'random common cause' adds a column of normal noise to X; 'data subset' keeps `share` of the rows; both expect
    the original effect. Returns {'effect', 'expected', 'mean', 'lo', 'hi' (middle `level` of the re-runs), 'p', 'flag', 'runs'}.
    Costs `draws` fits.
    🔬 Technical: p = 2·min(share of re-runs ≤ expected, share ≥ expected), capped at 1, and flag is p < 1 − level: the rule of
    DoWhy's refuters as we recall it, not a run of that library. Every re-run keeps the identifying assumption of the
    original, so none of the four has power against its failure.

    Hand-derived: four units with changes −1, −2, +2, +1, the first two treated: the six ways to choose two give −3, 0, −1, +1,
    0, +3, which average 0. With re-runs −1, 1, 2 and 0 expected, p = 2·min(1/3, 2/3) = 2/3.
    """
    if how not in REFUTERS:
        raise ValueError(f"how is one of {REFUTERS}")
    rng, y, n = np.random.default_rng(seed), np.asarray(data["y"], float), len(data["y"])
    effect = float(fit(**data)["effect"])
    runs = np.empty(draws)
    for k in range(draws):
        new = dict(data)
        if how == "placebo treatment":
            if data.get("unit") is None:
                new["treated"] = rng.permutation(np.asarray(data["treated"]))
            else:
                _, code, flag = _units(data["unit"], data["treated"])
                new["treated"] = rng.permutation(flag)[code]
        elif how == "random outcome":
            new["y"] = rng.normal(y.mean(), y.std(), n)
        elif how == "random common cause":
            noise = rng.normal(size=n)
            new["X"] = noise[:, None] if data.get("X") is None else np.column_stack([data["X"], noise])
        else:
            keep = rng.permutation(n) < round(share * n)
            new = {k2: v if v is None else np.asarray(v)[keep] for k2, v in data.items()}
        runs[k] = fit(**new)["effect"]
    expected = 0.0 if how in REFUTERS[:2] else effect
    p = min(1.0, 2 * min(np.mean(runs <= expected), np.mean(runs >= expected)))
    lo, hi = np.percentile(runs, [50 - 50 * level, 50 + 50 * level])
    return {"effect": effect, "expected": expected, "mean": float(runs.mean()), "lo": float(lo), "hi": float(hi), "p": float(p),
            "flag": bool(p < 1 - level), "runs": runs}


# ── double machine learning (28.02.02) ──────────────────────────────────────────────────────────────────────────────────
def cross_fit(X, y, t, outcome_model, choice_model, folds: int | None = 5, seed: int = 0, clip: float = 0.01):
    """Two guesses for each patient, from models that never saw them: the untreated outcome, and the chance of treatment.

    🗣️ Plain: nobody marks their own homework. Split the patients into five groups. For each group, train on the other four and
    guess for this one. A model that guesses for a patient it was trained on half remembers the answer, so it looks better
    than it is.
    💻 Developer: models follow scikit-learn (fit, predict, predict_proba) and are cloned for each fold. outcome_model learns y from
    X on untreated patients, choice_model learns t from X on everybody. folds=None trains and guesses on the same patients, to
    show what goes wrong. Scores are kept inside [clip, 1 − clip]. Returns (guess, score). Costs 2 · folds fits.
    🔬 Technical: cross-fitting (Chernozhukov et al. 2018). Guess i depends on the other folds only, so given them the score
    function's terms are independent and the empirical-process remainder vanishes without limiting the model's complexity.
    It does not shrink the models' own bias.

    Hand-derived: one fact, stays 2, 4, 6, 8 untreated at x = 1, 2, 3, 4, a model that copies the nearest patient: trained on itself
    it guesses 2, 4, 6, 8, missing by 0; each patient left out, the nearest is 2 days away, so every miss is 2.
    """
    from sklearn.base import clone
    X, y, t = np.asarray(X, float), np.asarray(y, float), _flag(t).astype(int)
    X = X[:, None] if X.ndim == 1 else X
    n, guess, score = len(y), np.empty(len(y)), np.empty(len(y))
    fold = np.zeros(n, int) if folds is None else np.random.default_rng(seed).permutation(np.arange(n) % folds)
    for k in np.unique(fold):
        here = fold == k
        learn = here if folds is None else ~here
        if np.unique(t[learn]).size < 2:
            raise ValueError("a training group holds only treated or only untreated patients")
        guess[here] = clone(outcome_model).fit(X[learn & (t == 0)], y[learn & (t == 0)]).predict(X[here])
        score[here] = clone(choice_model).fit(X[learn], t[learn]).predict_proba(X[here])[:, 1]
    return guess, np.clip(score, clip, 1 - clip)


def effect_on_treated(y, t, guess, score, level: float = 0.95) -> dict:
    """What the treatment did for the patients who got it: their outcome minus the guess, corrected for how far off guesses run.

    🗣️ Plain: guess how each treated patient would have done without the treatment, and take the guess from what happened. The
    guesses may lean one way, so check them on untreated patients, whose real outcomes are known, counting most those who
    look like treated ones. Whatever they miss by there is taken off.
    💻 Developer: miss = y − guess; effect = mean miss of the treated − weighted mean miss of the untreated, weights
    score/(1 − score). 'plug_in' is the first mean alone. Returns {'effect', 'se', 'lo', 'hi', 'plug_in', 'correction'}. Pass a
    subgroup's rows for the effect in that subgroup. O(n).
    🔬 Technical: the doubly robust (augmented inverse-probability weighted) estimator of the effect on the treated, E[Y(1) − Y(0) |
    T = 1], weights normalised. Needs Y(0) ⊥ T | X and score < 1. Its score is Neyman orthogonal: the bias is of the order of the
    product of the two models' errors, so each may converge as slowly as n^(−1/4) if guesses are cross-fitted (Chernozhukov
    et al. 2018). Variance from the influence function.

    Hand-derived: treated 4 and 6, guesses 7 and 7: misses −3, −1, mean −2. Untreated 8 and 5, guesses 7 and 7, scores 0.5 and
    0.75: misses +1, −2, weights 1 and 3, mean −5/4. Effect −2 + 1.25 = −0.75.
    """
    y, t, score = np.asarray(y, float), _flag(t), np.asarray(score, float)
    miss, n = y - np.asarray(guess, float), len(y)
    w = (1 - t) * score / (1 - score)
    plug, off = float(t @ miss / t.sum()), float(w @ miss / w.sum())
    phi = n * (t * (miss - plug) / t.sum() - w * (miss - off) / w.sum())
    se, est = float(np.sqrt(phi @ phi) / n), plug - off
    half = float(norm.ppf(0.5 + level / 2)) * se
    return {"effect": est, "se": se, "lo": est - half, "hi": est + half, "plug_in": plug, "correction": off}
