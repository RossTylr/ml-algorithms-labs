"""shared.methods.conformal — split conformal prediction for a two-class screening model (module 31).

A fitted model gives each patient a chance of disease p. lac_scores turns each calibration patient's chance into a
non-conformity score (how badly the model fitted the status the patient really had); conformal_quantile picks the cut
that the scores of 1 − α of such patients fall at or below; prediction_sets keeps every status whose score clears the cut.
split_conformal does the three steps, overall or within each status (by_class, the "Mondrian" version). plugin_quantile
is the yardstick that sets the cut from the model's own chances instead of known statuses; set_summary and set_shares count
what a screening clinic would see; coverage_distribution gives the theory for how far one calibration set's error rate
strays; exceed_rate measures it.

Labels are 0 (no disease) and 1 (disease); p is always the model's chance of label 1.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta as _beta

__all__ = ["lac_scores", "conformal_quantile", "prediction_sets", "split_conformal", "plugin_quantile", "set_shares", "set_summary",
           "coverage_distribution", "exceed_rate"]


def lac_scores(p, y) -> np.ndarray:
    """Non-conformity score of each patient's true status: one minus the chance the model gave that status.

    🗣️ Plain: a mark for how surprised the model was by what actually happened. A healthy patient given a 0.1 chance of
    disease scores 0.1 (little surprise); a diseased patient given the same 0.1 scores 0.9 (a big surprise).
    💻 Developer: p is (n,) chances of label 1 and y is (n,) in {0, 1}: score = 1 − p where y = 1, p where y = 0. A 2-D p
    of shape (n, K) holds one column per label: score = 1 − p[i, y[i]]. O(n).
    🔬 Technical: s(x, y) = 1 − p̂_y(x), the score of the least ambiguous set-valued classifier (LAC). Any function of
    (x, y) fixed before the calibration patients are seen gives valid sets; this one gives the smallest expected set
    when p̂ is the true conditional probability.

    Hand-derived: p = [0.9, 0.2, 0.6], y = [1, 0, 0] → [0.1, 0.2, 0.6].
    """
    p, y = np.asarray(p, float), np.asarray(y)
    if p.ndim == 2:
        if len(p) != len(y):
            raise ValueError("p and y must have one row per patient")
        return 1.0 - p[np.arange(len(y)), y.astype(int)]
    if p.shape != y.shape or not np.isin(y, (0, 1)).all():
        raise ValueError("p and y must be the same length and y must be 0 or 1")
    return np.where(y == 1, 1.0 - p, p)


def conformal_quantile(scores, alpha):
    """The cut q̂: the k-th smallest calibration score, k = ⌈(n + 1)(1 − α)⌉; infinite when k > n.

    🗣️ Plain: line the calibration patients up from least to most surprising and walk along until 1 − α of the line,
    counting one extra place for the new patient, is behind you. The score where you stop is the cut. If the promise is
    stricter than the line is long (fewer than 1/α − 1 patients), no cut works and every answer must be "unsure".
    💻 Developer: scores is (n,) or (m, n): m calibration sets of n patients, one per row. alpha is a number or an array.
    sort each row; k = ⌈(n + 1)(1 − α)⌉ (a 1e-9 guard keeps exact products such as 10 × 0.8 at 8); q̂ = sorted[k − 1],
    or inf when k > n. Returns shape scores.shape[:-1] + alpha.shape (a float for one set and one α). O(m·n log n).
    🔬 Technical: if the n calibration scores and the new patient's score are exchangeable, the new score's rank is
    uniform on {1, …, n + 1} (ties broken at random), so P(s_new ≤ q̂) = k/(n + 1) ≥ 1 − α, and < 1 − α + 1/(n + 1)
    when there are no ties. This is the finite-sample correction to the plain (1 − α) empirical quantile.

    Hand-derived: scores 0.1, 0.2, …, 0.9 (n = 9), α = 0.2: k = ⌈10 × 0.8⌉ = 8 → 0.8; α = 0.05: k = ⌈9.5⌉ = 10 > 9 → inf.
    """
    s = np.sort(np.asarray(scores, float), axis=-1)
    a = np.asarray(alpha, float)
    if s.ndim not in (1, 2) or s.shape[-1] < 1 or ((a <= 0) | (a >= 1)).any():
        raise ValueError("scores must be (n,) or (m, n) with n ≥ 1, and every alpha strictly between 0 and 1")
    n = s.shape[-1]
    k = np.ceil((n + 1) * (1 - a) - 1e-9).astype(int)
    padded = np.concatenate([s, np.full(s.shape[:-1] + (1,), np.inf)], axis=-1)   # place n holds inf for k > n
    q = np.take(padded, np.clip(k, 1, n + 1) - 1, axis=-1)
    return float(q) if np.ndim(q) == 0 else q


def prediction_sets(p, qhat) -> np.ndarray:
    """Which statuses each new patient's set keeps: label 0 when p ≤ q̂₀, label 1 when 1 − p ≤ q̂₁.

    🗣️ Plain: a status stays in the answer unless the model would have to be more surprised than the cut allows for it
    to be true. Both statuses kept means "unsure"; neither kept (possible when the cut is low) means the model cannot
    back either answer at that error rate.
    💻 Developer: p is (n,) chances of disease; qhat is one cut or a pair (q̂₀, q̂₁), one per label (by-class
    calibration). Returns an (n, 2) boolean array, column 0 for "no disease", column 1 for "disease". O(n).
    🔬 Technical: C(x) = {y : s(x, y) ≤ q̂_y} with s the LAC score. For one cut q̂ ≥ ½ this is a band: C = {0, 1} exactly
    when 1 − q̂ ≤ p ≤ q̂; for q̂ < ½ the band (q̂, 1 − q̂) gives the empty set.

    Hand-derived: p = [0.05, 0.5, 0.95], q̂ = 0.6 → {0}, {0, 1}, {1}; q̂ = 0.3 → {0}, {}, {1}; (q̂₀, q̂₁) = (0.4, 0.6)
    at p = 0.5 → {1}.
    """
    p = np.asarray(p, float)
    q0, q1 = (qhat, qhat) if np.ndim(qhat) == 0 else qhat
    return np.column_stack([p <= q0, 1.0 - p <= q1])


def split_conformal(p_cal, y_cal, p_new, alpha: float, by_class: bool = False) -> dict:
    """Split conformal prediction: scores on calibration patients, the cut, and the sets for new patients.

    🗣️ Plain: set aside patients the model never trained on, whose true status is known. See how surprised the model is
    by each of them, choose the cut that 1 − α of them clear, and give each new patient every status that clears it. On
    average over new patients the answer misses the truth at most α of the time. by_class makes the cut separately among
    the diseased and the healthy, so the promise holds within each group, at the price of more "unsure" answers.
    💻 Developer: s = lac_scores(p_cal, y_cal); q̂ = conformal_quantile(s, α), or per label q̂_k from the patients with
    y = k; sets = prediction_sets(p_new, q̂). Returns {"qhat" (float, or (q̂₀, q̂₁)), "scores", "sets"}. O(n log n).
    🔬 Technical: marginal: P(Y ∈ C(X)) ≥ 1 − α over the calibration draw and the new patient, if all are exchangeable
    and the model was fitted on other patients. by_class (Mondrian, label-conditional): P(Y ∈ C(X) | Y = k) ≥ 1 − α for
    each k, if patients are exchangeable within each label; it needs ⌈(n_k + 1)(1 − α)⌉ ≤ n_k, else q̂_k = ∞.

    Hand-derived: p_cal = [0.1, 0.2, 0.3, 0.8, 0.6], y_cal = [0, 0, 0, 1, 1], α = 0.4: scores [0.1, 0.2, 0.3, 0.2, 0.4];
    k = ⌈6 × 0.6⌉ = 4 → q̂ = 0.3; p_new = [0.25, 0.75] → {0} (0.25 ≤ 0.3, 0.75 > 0.3) and {1}.
    by_class: q̂₀ from [0.1, 0.2, 0.3] with k = ⌈4 × 0.6⌉ = 3 → 0.3; q̂₁ from [0.2, 0.4] with k = ⌈3 × 0.6⌉ = 2 → 0.4.
    """
    y_cal = np.asarray(y_cal)
    s = lac_scores(p_cal, y_cal)
    if by_class:
        if not (np.isin(0, y_cal) and np.isin(1, y_cal)):
            raise ValueError("by_class needs calibration patients of both labels")
        q = (conformal_quantile(s[y_cal == 0], alpha), conformal_quantile(s[y_cal == 1], alpha))
    else:
        q = conformal_quantile(s, alpha)
    return {"qhat": q, "scores": s, "sets": prediction_sets(p_new, q)}


def plugin_quantile(p, alpha: float):
    """The yardstick: the cut at which the model's own chances say a share α of patients would be missed, no labels used.

    🗣️ Plain: instead of checking the model against patients whose true status is known, take the model at its word. A
    patient it gives a 0.3 chance of disease counts as 0.3 of a diseased patient and 0.7 of a healthy one, and the cut is
    set where those make-believe patients would be missed α of the time. If the model's chances are honest this keeps the
    promise; if they are too sure of themselves, nothing notices.
    💻 Developer: p is (n,) or (m, n) chances of disease (m sets of n patients, unlabelled). Each patient gives two
    weighted scores: 1 − p with weight p (as if diseased) and p with weight 1 − p (as if healthy). q̂ is the smallest
    score whose cumulative weight reaches (1 − α)·n. Returns a float, or (m,). O(m·n log n).
    🔬 Technical: the plug-in LAC threshold: the (1 − α)-quantile of s(X, Y) under the joint law P̂(X, Y) = P_n(X)·p̂(Y | X).
    Its error rate is α when p̂ = P(Y = 1 | X) (up to sampling of X); the conformal cut replaces p̂ with the observed
    labels, and so needs no assumption on p̂.

    Hand-derived: p = [0.1, 0.5, 0.8]: scores (weights) 0.1 (0.9), 0.2 (0.8), 0.5 (0.5), 0.5 (0.5), 0.8 (0.2), 0.9 (0.1);
    cumulative share 0.3, 0.567, 0.733, 0.9, 0.967, 1. α = 0.2 → first share ≥ 0.8 is the fourth → 0.5; α = 0.05 → 0.8.
    """
    P = np.atleast_2d(np.asarray(p, float))
    if P.ndim != 2 or not 0 < alpha < 1 or ((P < 0) | (P > 1)).any():
        raise ValueError("p must be (n,) or (m, n) chances in [0, 1], and alpha strictly between 0 and 1")
    s, w = np.concatenate([1.0 - P, P], axis=1), np.concatenate([P, 1.0 - P], axis=1)
    o = np.argsort(s, axis=1, kind="stable")
    s, c = np.take_along_axis(s, o, 1), np.cumsum(np.take_along_axis(w, o, 1), axis=1)
    i = (c < (1 - alpha) * P.shape[1] - 1e-12).sum(1)
    q = s[np.arange(len(s)), np.minimum(i, s.shape[1] - 1)]
    return float(q[0]) if np.ndim(p) == 1 else q


def set_shares(p, qhat) -> dict:
    """The four kinds of answer, as shares of new patients, for one cut or many: clear, refer, unsure, empty.

    🗣️ Plain: for a large group of new patients and a given cut, the share told "no disease" (clear), "disease" (refer),
    "could be either" (unsure) and "neither answer meets the promise" (empty). The four shares add to 1.
    💻 Developer: p is (N,) chances of disease; qhat is a cut or an array of cuts (one per calibration set), or a pair
    (q̂₀, q̂₁) of such for by-class cuts. With A = #(p ≤ q̂₀) and B = #(p < 1 − q̂₁): clear = min(A, B), refer = N − max(A, B),
    unsure = max(A − B, 0), empty = max(B − A, 0), each over N. Sorts once, two binary searches per cut. O(N log N + m log N).
    🔬 Technical: with C(x) = {y : s(x, y) ≤ q̂_y}, label 0 is kept when p ≤ q̂₀ and label 1 when p ≥ 1 − q̂₁, so each kind
    of answer is an interval of p and its share is a difference of the empirical CDF of p.

    Hand-derived: p = [0.05, 0.5, 0.95, 0.6], q̂ = 0.6 → A = 3, B = 1: clear 0.25, refer 0.25, unsure 0.5, empty 0;
    q̂ = 0.3 → A = 1, B = 3: clear 0.25, refer 0.25, unsure 0, empty 0.5.
    """
    p = np.sort(np.asarray(p, float))
    q0, q1 = (qhat, qhat) if not isinstance(qhat, tuple) else qhat
    A = np.searchsorted(p, np.asarray(q0, float), side="right")
    B = np.searchsorted(p, 1.0 - np.asarray(q1, float), side="left")
    N = len(p)
    out = {"clear": np.minimum(A, B) / N, "refer": (N - np.maximum(A, B)) / N,
           "unsure": np.maximum(A - B, 0) / N, "empty": np.maximum(B - A, 0) / N}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}


def set_summary(sets, y) -> dict:
    """What a screening clinic sees from the sets: coverage overall and within each status, and the four kinds of answer.

    🗣️ Plain: coverage is the share of patients whose answer contains their true status. Each answer is one of four kinds:
    clear (healthy only), refer (disease only), unsure (both) or empty (neither). If everyone not cleared is referred,
    sensitivity is the share of diseased patients referred and specificity the share of healthy patients cleared.
    💻 Developer: sets is (n, 2) boolean, y is (n,) in {0, 1}. Returns {"coverage", "coverage_0", "coverage_1", "clear",
    "refer", "unsure", "empty", "sensitivity", "specificity", "n", "n_1"}; the four kinds add to 1. O(n).
    🔬 Technical: coverage = mean 1{yᵢ ∈ Cᵢ}; coverage_k is the same among patients with y = k; sensitivity =
    P(C ≠ {0} | Y = 1) = coverage_1 + P(C = ∅ | Y = 1); specificity = P(C = {0} | Y = 0) = coverage_0 − P(C = {0, 1} | Y = 0).

    Hand-derived: sets {0}, {0, 1}, {1}, {}, y = [0, 1, 0, 1]: coverage 2/4 = 0.5 (the first two); coverage_0 = 1/2,
    coverage_1 = 1/2; clear, refer, unsure, empty 0.25 each; sensitivity 2/2 = 1 (unsure and empty both referred);
    specificity 1/2 = 0.5.
    """
    S, y = np.asarray(sets, bool), np.asarray(y)
    if S.ndim != 2 or S.shape[1] != 2 or len(S) != len(y) or not np.isin(y, (0, 1)).all():
        raise ValueError("sets must be (n, 2) boolean and y (n,) of 0s and 1s")
    hit = S[np.arange(len(y)), y.astype(int)]
    clear, refer = S[:, 0] & ~S[:, 1], ~S[:, 0] & S[:, 1]
    unsure, empty = S[:, 0] & S[:, 1], ~S[:, 0] & ~S[:, 1]
    d, h = y == 1, y == 0
    return {"coverage": hit.mean(), "coverage_0": hit[h].mean() if h.any() else math.nan,
            "coverage_1": hit[d].mean() if d.any() else math.nan, "clear": clear.mean(), "refer": refer.mean(),
            "unsure": unsure.mean(), "empty": empty.mean(),
            "sensitivity": (~clear[d]).mean() if d.any() else math.nan,
            "specificity": clear[h].mean() if h.any() else math.nan, "n": len(y), "n_1": int(d.sum())}


def coverage_distribution(n: int, alpha: float) -> dict:
    """How far one calibration set's coverage strays: Beta(k, n + 1 − k), k = ⌈(n + 1)(1 − α)⌉.

    🗣️ Plain: the promise "wrong at most α of the time" is an average over many possible calibration sets. Any one set
    gives a cut that is a little too strict or too loose, and that set's real error rate is fixed by it for every patient
    who follows. This gives the spread of that real rate, before any data are seen; it narrows as the set grows.
    💻 Developer: returns {"k", "a", "b", "mean", "sd", "dist"} with a = k, b = n + 1 − k and dist a frozen
    scipy.stats.beta (dist.ppf, dist.cdf); for k > n coverage is 1 and dist is None. O(1).
    🔬 Technical: with continuous, exchangeable scores, the coverage conditional on the calibration set,
    P(s_new ≤ q̂ | calibration) = F(s_(k)), is the k-th order statistic of n uniforms: Beta(k, n + 1 − k), mean
    k/(n + 1) ∈ [1 − α, 1 − α + 1/(n + 1)), sd ≈ √(α(1 − α)/n).

    Hand-derived: n = 9, α = 0.2: k = 8, Beta(8, 2), mean 0.8, sd √(16/(100 × 11)) = 0.12060454.
    """
    k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    if k > n:
        return {"k": k, "a": math.nan, "b": math.nan, "mean": 1.0, "sd": 0.0, "dist": None}
    a, b = k, n + 1 - k
    return {"k": k, "a": a, "b": b, "mean": a / (a + b), "sd": math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))),
            "dist": _beta(a, b)}


def exceed_rate(test_scores, qhat):
    """Share of new patients whose true status scores above the cut: the error rate a cut actually delivers.

    🗣️ Plain: with a very large group of new patients whose true status is known, count how often the answer leaves the
    true status out. Done for many calibration sets, it shows each set's own error rate, not just the average.
    💻 Developer: test_scores is (N,) LAC scores of the true status; qhat is a number or an array of cuts. Sorts once,
    then one binary search per cut: mean(test_scores > q̂). O(N log N + m log N); inf → 0.
    🔬 Technical: the empirical estimate of 1 − F(q̂) = P(s(X, Y) > q̂ | q̂) = P(Y ∉ C(X) | calibration), with standard
    error √(r(1 − r)/N).

    Hand-derived: scores [0.1, 0.2, 0.3, 0.4], q̂ = 0.25 → 0.5; q̂ = [0.1, 0.4, inf] → [0.75, 0, 0].
    """
    s = np.sort(np.asarray(test_scores, float))
    q = np.asarray(qhat, float)
    out = 1.0 - np.searchsorted(s, q, side="right") / len(s)
    return float(out) if out.ndim == 0 else out
