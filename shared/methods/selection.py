"""shared.methods.selection — choosing which tests a risk score uses (module 08, Feature Selection, 01): filters that
score one test at a time (correlation or mutual information with the outcome), a wrapper that adds tests one by one
while a score of the whole subset is watched, the order in which an L1-penalised logistic regression lets tests in
(embedded), and shadow features, which ask whether a test beats shuffled copies that cannot know the outcome.

X holds one row per patient and one column per test; y is 0/1. Column numbers are 0-based.
"""
from __future__ import annotations

import numpy as np

from . import classification as cl
from . import evaluation as ev
from . import probability as pr
from . import statistics as st

__all__ = ["filter_scores", "shift_correlation", "cv_logistic_auc", "forward_selection", "l1_entry_order",
           "shadow_columns", "binomial_tail", "shadow_select"]


def filter_scores(X, y, kind: str = "correlation", n_bins: int = 10) -> np.ndarray:
    """A filter: score every test against the outcome on its own, without fitting any risk score.

    🗣️ Plain: look at each test separately and ask how strongly its readings go with the disease. No test is ever
    looked at beside another.
    💻 Developer: kind='correlation': |statistics.pearson_r(X[:, j], y)|, O(n·d); kind='mi':
    probability.binned_mutual_information(X[:, j], y, n_bins) in bits, O(d·n log n). Returns d scores, larger = more
    associated; a constant column scores 0.
    🔬 Technical: |r_j| is zero iff the sample covariance is, so it sees only a difference in class means; Î(X_j; Y)
    from equal-count bins sees any dependence the bins can resolve, but is biased upward by about
    (B − 1)/(2n ln 2) bits under independence (probability.plugin_mi_bias). Both are functions of the marginal law of
    (X_j, Y), so neither can see redundancy or a test that informs only beside another (Guyon and Elisseeff 2003).

    Hand-derived: x = [0, 1, 2, 3, 2, 3, 4, 5], y = [0, 0, 0, 0, 1, 1, 1, 1]: |r| = 2·½/1.5 = 0.66666667; four bins of two patients
    hold 0, 1, 1 and 2 ill → MI = 1 − ½ = 0.5 bit. x = [2, 2, 3, 3, 0, 1, 4, 5]: equal class means, |r| = 0, but each
    bin is pure → 1 bit.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    if kind not in ("correlation", "mi"):
        raise ValueError("kind must be 'correlation' or 'mi'")
    f = (lambda x: abs(st.pearson_r(x, y))) if kind == "correlation" else (lambda x: pr.binned_mutual_information(x, y, n_bins))
    return np.array([f(x) if np.ptp(x) > 0 else 0.0 for x in X.T])


def shift_correlation(shift, prevalence: float, sd=1.0):
    """The correlation a test has with disease in the whole population, when disease only moves its average.

    🗣️ Plain: if ill patients read 1.6 higher on average and everyone scatters by 1 around their group's average, this
    is the correlation an endless supply of patients would give, against which a sample's value can be judged.
    💻 Developer: q = √(π(1 − π)); shift·q / √(sd² + (shift·q)²); vectorised; O(1) per test.
    🔬 Technical: X | D = d has mean μ + δd and variance σ²; Cov(X, D) = δπ(1 − π), Var D = π(1 − π) and
    Var X = σ² + δ²π(1 − π), so Corr = δ√(π(1 − π))/√(σ² + δ²π(1 − π)). No Normality is needed. For δ ≥ 0 it rises with δ/σ.

    Hand-derived: shift 2, prevalence 0.5, sd 1: 2·½/√(1 + 1) = 0.70710678; shift 0 → 0.
    """
    d = np.asarray(shift, float) * np.sqrt(prevalence * (1 - prevalence))
    r = d / np.sqrt(np.asarray(sd, float) ** 2 + d ** 2)
    return r if np.ndim(r) else float(r)


def cv_logistic_auc(X, y, cols, folds) -> float:
    """Average held-out AUC of a logistic risk score that uses only the tests in `cols`.

    🗣️ Plain: hide a fifth of the patients, fit the risk score on the rest with only these tests, and see how often it
    ranks a hidden ill patient above a hidden well one; repeat until every patient has been hidden once, and average.
    💻 Developer: folds = [(train, test), …]; per fold statistics.logistic_newton(X[train][:, cols], y[train]), then
    evaluation.auc_midrank on X[test][:, cols] @ slopes (the intercept does not change a ranking). O(k·n·|cols|²) per
    Newton step. No tests → 0.5.
    🔬 Technical: (1/K) Σ_k AUC_k, an estimate of the AUC of the *procedure* at size n(1 − 1/K), for a subset fixed in
    advance. The largest value over many subsets is an optimistic estimate of the chosen subset's AUC.

    Hand-derived: x = [0, 1, 2, 3, 2, 3, 4, 5], y = [0, 0, 0, 0, 1, 1, 1, 1], both folds testing and training on
    everyone: 14 of 16 ill–well pairs in order (ties half) → 0.875.
    """
    cols = list(cols)
    if not cols:
        return 0.5
    X, y = np.asarray(X, float), np.asarray(y)
    X = X[:, cols]
    return float(np.mean([ev.auc_midrank(y[te], X[te] @ st.logistic_newton(X[tr], y[tr], tol=1e-6, max_iter=30)["beta"][1:])
                          for tr, te in folds]))


def forward_selection(score, d: int, k_max: int | None = None) -> dict:
    """A wrapper: build the panel one test at a time, each time adding the test that helps the whole panel most.

    🗣️ Plain: start with no tests. Try each one, keep the best. Then try every remaining test beside the ones already
    kept, keep whichever helps most, and go on. A copy of a test already in the panel adds nothing, so it waits.
    💻 Developer: score(list of columns) → number, larger = better (e.g. cv_logistic_auc on fixed folds). Step k scores
    d − k + 1 subsets; ties go to the lowest column. Returns {"order", "scores"} of length k_max (default d).
    d(d + 1)/2 calls of score for a full run, against 2^d − 1 for every subset.
    🔬 Technical: greedy maximisation of a set function: S_k = S_{k−1} ∪ {argmax_{j ∉ S_{k−1}} V(S_{k−1} ∪ {j})}. Each
    S_k is nested in the next and need not be the best subset of size k; a pair useful only together can be missed,
    since neither member is the best single addition.

    Hand-derived: values V({0}) = 3, V({1}) = 3, V({2}) = 0, V({0, 1}) = 3, V({0, 2}) = 5, V({1, 2}) = 4,
    V({0, 1, 2}) = 5 → order [0, 2, 1], scores [3, 5, 5].
    """
    left, order, scores = list(range(d)), [], []
    for _ in range(d if k_max is None else min(k_max, d)):
        s = [score(order + [j]) for j in left]
        b = int(np.argmax(s))
        order.append(left.pop(b))
        scores.append(float(s[b]))
    return {"order": order, "scores": scores}


def l1_entry_order(X, y, n_lams: int = 60, ratio: float = 1e-3, tol: float = 1e-7) -> dict:
    """An embedded selector: the order in which tests come into a logistic risk score as the L1 charge on weights falls.

    🗣️ Plain: charge the risk score a fee for every unit of weight. At a high fee it uses no test at all; as the fee
    falls, the test that pays its way best comes in first, and a test that repeats one already in has little left to
    pay with.
    💻 Developer: standardise X; λ_max = classification.logistic_lambda_max; path over n_lams log-spaced penalties from
    λ_max to ratio·λ_max (classification.logistic_path); a test's entry is the first λ with a non-zero slope; order by
    entry, ties (same grid step) by the larger slope there, tests that never enter last by column. Returns {"order",
    "entry" (λ per test, 0 = never), "lams", "path" (standardised slopes, n_lams × d)}. O(n_lams·steps·n·d).
    🔬 Technical: β̂(λ) = argmin (1/n)Σℓᵢ + λ‖β‖₁; at λ_max the first test in is argmax_j |x_jᵀ(y − ȳ)|/n, which for
    standardised columns is argmax |r_j|: the filter's first choice. Later entries depend on the residual y − p̂, so on
    the tests already in. A slope can return to zero lower down the path; entry records the first time only.

    Hand-derived: one standardised column gives λ_max = |r|·√(ȳ(1 − ȳ)): for y = [0, 0, 0, 0, 1, 1, 1, 1] and
    x = [0, 1, 2, 3, 2, 3, 4, 5], 0.66666667·0.5 = 0.33333333.
    """
    Z = st.standardise(np.asarray(X, float))
    lam = cl.logistic_lambda_max(Z, y)
    lams = lam * np.logspace(0, np.log10(ratio), n_lams)
    B = cl.logistic_path(Z, y, lams, tol=tol)[:, 1:]
    on = np.abs(B) > 1e-8
    first = np.where(on.any(0), on.argmax(0), n_lams)
    size = np.array([abs(B[k, j]) if k < n_lams else 0.0 for j, k in enumerate(first)])
    order = np.lexsort((np.arange(len(first)), -size, first))
    return {"order": [int(j) for j in order], "entry": np.where(first < n_lams, lams[np.minimum(first, n_lams - 1)], 0.0),
            "lams": lams, "path": B, "lam_max": lam}


def shadow_columns(X, seed: int = 42) -> np.ndarray:
    """Shadow features: every test's own readings, dealt out again to the patients at random.

    🗣️ Plain: take the column of results for one blood test and shuffle it, so each patient gets someone else's result.
    The numbers look the same, but they can no longer say anything about who is ill. Do that for every test.
    💻 Developer: an independent permutation of the rows per column (Generator.permuted, axis 0); O(n·d).
    🔬 Technical: each shadow keeps its column's empirical marginal exactly and is independent of y given the sample's
    values; shuffling columns separately also breaks the dependence between shadows.

    Hand-derived: each column of shadow_columns(X) sorted equals the same column of X sorted; a constant column is
    unchanged.
    """
    return np.random.default_rng(seed).permuted(np.asarray(X, float), axis=0)


def binomial_tail(k, n: int, p: float = 0.5):
    """The chance of k or more successes in n independent tries that each succeed with probability p.

    🗣️ Plain: toss a fair coin 20 times; this is the chance of at least 15 heads.
    💻 Developer: Σ_{i ≥ k} C(n, i) pⁱ(1 − p)ⁿ⁻ⁱ, summed directly; vectorised over k; O(n) per k.
    🔬 Technical: the upper tail P(B ≥ k), B ~ Binomial(n, p): the one-sided exact binomial test's p-value.

    Hand-derived: binomial_tail(2, 2) = 0.25; binomial_tail(1, 2) = 0.75; binomial_tail(0, 2) = 1.
    """
    from math import comb
    pmf = np.array([comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)])
    tail = np.append(np.cumsum(pmf[::-1])[::-1], 0.0)
    out = np.minimum(tail[np.asarray(k, int)], 1.0)
    return out if np.ndim(out) else float(out)


def shadow_select(X, y, importance, n_rounds: int = 20, level: float = 0.05, seed: int = 42) -> dict:
    """Keep the tests that beat the best shuffled copy too often to be luck (the idea of Boruta, Kursa and Rudnicki 2010).

    🗣️ Plain: put every test and its shuffled copy through the same scoring. A shuffled copy cannot know who is ill, so
    the best score any of them gets is what luck alone can reach. A real test scores a hit when it beats that mark.
    Shuffle again and repeat; keep the tests with far more hits than a fair coin would give.
    💻 Developer: round t: S = shadow_columns(X, seed + t); v = importance(np.hstack([X, S]), y); hit_j = v_j >
    max(v[d:]). Over n_rounds: keep j if binomial_tail(hits_j, n_rounds) < level/d, drop it if
    binomial_tail(n_rounds − hits_j, n_rounds) < level/d, otherwise undecided. Returns {"hits", "keep", "drop",
    "real" (n_rounds × d importances), "bar" (best shadow per round)}. n_rounds calls of importance on 2d columns.
    🔬 Technical: the reference Binomial(n_rounds, ½) with a Bonferroni divisor d. ½ is not the hit rate of an
    uninformative test (under exchangeability with the d shadows that is at most 1/(d + 1) over samples), so keeping is
    conservative per round; but the rounds reuse one sample, so hits are dependent given the data and more rounds
    settle that sample's verdict, not the population's. The set sought is every test associated with y, given the
    importance's view (all-relevant), not the smallest set that predicts as well: a copy of an informative test stays.
    Boruta also removes dropped tests and their shadows as it goes; this version keeps all d throughout.

    Hand-derived: importance = |column mean difference|-like score that returns [3, 0, 1, 1] every round (d = 2 tests,
    then 2 shadows): test 0 hits 8 of 8 → tail 1/256 < 0.025, kept; test 1 hits 0 → dropped.
    """
    X = np.asarray(X, float)
    d = X.shape[1]
    V = np.array([importance(np.hstack([X, shadow_columns(X, seed + t)]), y) for t in range(n_rounds)], float)
    bar = V[:, d:].max(1)
    hits = (V[:, :d] > bar[:, None]).sum(0)
    return {"hits": hits, "keep": binomial_tail(hits, n_rounds) < level / d,
            "drop": binomial_tail(n_rounds - hits, n_rounds) < level / d, "real": V[:, :d], "bar": bar}
