"""shared.methods.splitting — holding patients back to test a model (module 03, Train/Test Splitting, 01): a random
split of admissions, a split stratified by outcome, a temporal split at a cut date, a split that keeps each patient's
admissions together, the share of held-back admissions whose patient is also in training, a per-level outcome screen
for leaked columns, and an adversarial check of whether the held-back rows differ from the training rows.

Every splitter returns (train, test): two sorted integer index arrays that are disjoint and together cover every row.
A share is rounded half up to a whole number of rows, so 0.05 of 5,000 is 250 and 0.3 of 10 is 3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom

from . import evaluation as ev

__all__ = ["random_split", "stratified_split", "temporal_split", "group_split", "shared_groups", "level_screen",
           "adversarial_auc"]


def _k(share: float, n: int) -> int:
    return int(np.floor(share * n + 0.5))


def _pair(n: int, test) -> tuple[np.ndarray, np.ndarray]:
    test = np.sort(np.asarray(test, int))
    return np.setdiff1d(np.arange(n), test), test


def random_split(n: int, test_share: float = 0.2, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hold back a random test_share of the n rows (admissions), whoever and whenever they are.

    🗣️ Plain: shuffle the admission cards and put the top fifth in a drawer to test the model on later. Every card has
    the same chance of the drawer, so the drawer looks like the pile: same years, same mix, and some of the same
    patients, if a patient was admitted more than once.
    💻 Developer: perm = default_rng(seed).permutation(n); test = perm[:round(test_share·n)]; returns sorted (train,
    test). O(n) time and memory.
    🔬 Technical: a simple random sample without replacement of size m = ⌊test_share·n + ½⌋; test rows are exchangeable
    with training rows, so the test metric is unbiased for the fitted model's performance on the population the n
    rows were drawn from, and for no other.

    Hand-derived: random_split(10, 0.3, seed=0) gives 7 training and 3 test rows, disjoint, together 0–9;
    random_split(5, 0.5) holds back ⌊2.5 + ½⌋ = 3.
    """
    return _pair(n, np.random.default_rng(seed).permutation(n)[:_k(test_share, n)])


def stratified_split(y, test_share: float = 0.2, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hold back test_share of each outcome group separately, so the test set has the outcome's own rate.

    🗣️ Plain: deal the readmitted patients' cards and the others' cards into two piles and take a fifth of each, so
    the drawer holds the same share of readmissions as the whole hospital, not more or fewer by luck.
    💻 Developer: for each class c: perm of its rows, take round(test_share·n_c); concatenate; returns sorted (train,
    test). O(n) time and memory.
    🔬 Technical: stratified sampling with proportional allocation m_c = ⌊test_share·n_c + ½⌋; the test count of class
    c is fixed rather than hypergeometric (variance m(n_c/n)(1 − n_c/n)(n − m)/(n − 1) for an unstratified split), so
    any metric that mixes the classes in proportion to their counts loses that variance.

    Hand-derived: y = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], test_share 0.3: ⌊0.9 + ½⌋ = 1 readmitted and ⌊2.1 + ½⌋ = 2
    others held back, 3 in all; the test rate 1/3 against 3/10 overall.
    """
    y, rng = np.asarray(y), np.random.default_rng(seed)
    test = [rng.permutation(np.flatnonzero(y == c))[:_k(test_share, int((y == c).sum()))] for c in np.unique(y)]
    return _pair(len(y), np.concatenate(test))


def temporal_split(times, test_share: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Train on everything up to a cut date, test on everything after it; admissions on the cut date stay in training.

    🗣️ Plain: put the most recent fifth of admissions in the drawer, so the model is tested, as it will be used, on
    patients who arrived after every patient it learned from.
    💻 Developer: cut = sorted(times)[n − round(test_share·n) − 1]; train = times ≤ cut, test = times > cut. Ties at the
    cut go to training, so the test share can fall below test_share. O(n log n).
    🔬 Technical: with t₍ⱼ₎ the order statistics and m = ⌊test_share·n + ½⌋, train = {i: tᵢ ≤ t₍ₙ₋ₘ₎}; every test row
    is later than every training row, so the split estimates performance one step ahead, on one window: if the
    joint law of (x, y) changes with t, the test rows show the change; it does not average over windows.

    Hand-derived: times [1, 2, 2, 3, 4, 5, 6, 7, 8, 9], 0.3: cut = 6, test rows 7–9 (times 7, 8, 9);
    times [1, 2, 3, 4, 5, 6, 7, 7, 8, 9]: cut 7, test only times 8 and 9.
    """
    t = np.asarray(times)
    m = _k(test_share, len(t))
    cut = np.sort(t)[len(t) - m - 1] if m else np.max(t)
    return np.flatnonzero(t <= cut), np.flatnonzero(t > cut)


def group_split(groups, test_share: float = 0.2, seed: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Hold back whole patients at random until at least test_share of the admissions are held back.

    🗣️ Plain: put all of a patient's admission cards in the drawer together, or none of them, so the model is never
    tested on a patient it has already met.
    💻 Developer: shuffle the distinct groups; take groups in that order until their rows reach round(test_share·n);
    test = every row of those groups. O(n log n) for the unique groups.
    🔬 Technical: cluster sampling of the groups; test and training rows share no group, so a group effect u_g
    learned in training cannot help on test rows. The test share overshoots by less than one group's size.

    Hand-derived: groups [0, 0, 1, 1, 2, 2, 3, 3, 4, 4], test_share 0.4: every group has 2 rows, so exactly 2 groups and
    4 rows are held back, and no group is on both sides.
    """
    g = np.asarray(groups)
    u, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    perm = np.random.default_rng(seed).permutation(len(u))
    k = int(np.searchsorted(np.cumsum(cnt[perm]), _k(test_share, len(g)))) + 1
    return _pair(len(g), np.flatnonzero(np.isin(inv, perm[:k])))


def shared_groups(groups, train, test) -> float:
    """Share of the test rows whose group (patient) also has a row in training.

    🗣️ Plain: of the admissions in the drawer, how many belong to a patient the model has already met in training.
    💻 Developer: mean(isin(groups[test], groups[train])); O(n log n).
    🔬 Technical: (1/|T|) Σ_{i ∈ T} 1[g_i ∈ g(R)] for test set T and training set R; 0 for a group split. For a random
    split with test share s, a test row from a group of n_g rows is in a shared group unless all n_g − 1 others are
    also held back, so its expectation is about 1 − E[s^(n_g − 1)] over the test rows' group sizes.

    Hand-derived: groups [a, a, b, c], train [0, 2], test [1, 3]: row 1 (a) is also in training, row 3 (c) is not → 0.5.
    """
    g = np.asarray(groups)
    return float(np.isin(g[np.asarray(test, int)], g[np.asarray(train, int)]).mean())


def level_screen(x, y) -> pd.DataFrame:
    """For each level of a column: patients, outcomes, outcome rate, and the chance of a rate this far from the overall
    rate in a level of that size if the column carried no information about the outcome.

    🗣️ Plain: for each answer a column can take (home, care home, mortuary), how many patients gave it, how many were
    readmitted, and how surprising that would be if the answer had nothing to do with readmission. A level where no
    one, or everyone, has the outcome, in a big group, is the mark of a column that records the answer.
    💻 Developer: p̄ = mean(y); per level, n and k = Σy; chance = P(Binom(n, p̄) ≤ k) if k/n < p̄, P(≥ k) if above,
    1 if equal. Returns a DataFrame indexed by level, sorted by chance. O(n).
    🔬 Technical: the one-sided binomial tail of the level's count under H₀: y ⊥ x with P(y = 1) = p̄; for k = 0 it is
    (1 − p̄)ⁿ. It screens one column at a time, so a leak spread across several columns, or one that only shifts a
    rate, can pass it, and across many levels small chances arise by chance alone.

    Hand-derived: x = [m, m, m, h, h, h, h, h, h], y = [0, 0, 0, 1, 1, 1, 1, 1, 1]: p̄ = 2/3; m: 0 of 3,
    chance (1/3)³ = 0.037037; h: 6 of 6, chance (2/3)⁶ = 0.087791.
    """
    x, y = np.asarray(x).astype(str), np.asarray(y, float)
    p = y.mean()
    t = pd.DataFrame({"x": x, "y": y}).groupby("x").y.agg(n="size", events="sum")
    t["rate"] = t.events / t.n
    lo, hi = binom.cdf(t.events, t.n, p), binom.sf(t.events - 1, t.n, p)
    t["chance"] = np.where(t.rate < p, lo, np.where(t.rate > p, hi, 1.0))
    t.index.name = None
    return t.astype({"n": int, "events": int}).sort_values("chance")


def adversarial_auc(make_model, X, is_test, k: int = 5, seed: int = 0) -> float:
    """How well a model can tell the held-back rows from the training rows by their columns alone (cross-validated AUC).

    🗣️ Plain: mix the drawer's cards back into the pile, label each "drawer" or "pile", and ask a model to guess which
    is which from the patients' details. If it can do no better than a coin toss (0.5), the drawer's patients look
    like the pile's; well above 0.5, the patients changed between the two.
    💻 Developer: for each of k folds: make_model().fit(X[fit], is_test[fit]); score X[held] by predict_proba[:, 1];
    AUC of all out-of-fold scores against is_test. O(k × model cost).
    🔬 Technical: estimates the AUC of the best classifier in the model class for P(test | x); it is about 0.5 when
    the test and training rows share one distribution of x (out-of-fold scoring can pull it slightly below). It tests
    the mix of x only: a change in P(y | x) with the same mix leaves it near 0.5.

    Hand-derived: with a stand-in model that scores a row by its first column, X = [[0], [1], [0], [1]] and
    is_test = [0, 1, 0, 1] give AUC 1.0; X = [[0], [0], [0], [0]] gives 0.5 (every pair tied).
    """
    X, t = np.asarray(X, float), np.asarray(is_test).astype(int)
    s = np.empty(len(t))
    for fit, held in ev.kfold_indices(len(t), k, seed=seed):
        s[held] = make_model().fit(X[fit], t[fit]).predict_proba(X[held])[:, 1]
    return ev.auc_rank(t, s)
