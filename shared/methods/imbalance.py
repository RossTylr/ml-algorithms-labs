"""shared.methods.imbalance — a rare outcome in the training data (module 03, Imbalanced Data, 01): weights that give
each class the same total, undersampling the common class, SMOTE's synthetic rare patients, and the prior shift that
turns a risk learned on a rebalanced set back into a risk at the real share of rare patients.

Labels are 0/1 with 1 = the rare class (here, a casualty who needs immediate treatment). The decision rule for given
costs is features.refer_threshold; the realised cost of a set of decisions is features.expected_cost with the labels in
place of the true risks.
"""
from __future__ import annotations

import numpy as np

__all__ = ["class_weights", "undersample", "smote", "prior_shift"]


def class_weights(y) -> np.ndarray:
    """One weight per patient, so that each class carries the same total weight ("balanced" weights).

    🗣️ Plain: if 2 casualties in 100 are immediate, count each of them as if it were 25 casualties and each of the
    other 98 as about half of one: the two groups then weigh the same, 50 each, and the model can no longer do well by
    ignoring the rare one.
    💻 Developer: w_i = n / (2·n_{y_i}); pass as sample_weight to any fitter that takes it (sklearn's
    class_weight='balanced' is the same rule); O(n) time and memory. Every class must be present.
    🔬 Technical: the weighted empirical law gives each class total mass n/2, so the weighted share of class 1 is ½
    whatever its raw share π̂; for a fitted risk this multiplies the class-1 odds by (1 − π̂)/π̂ (see prior_shift).

    Hand-derived: y = [1, 0, 0, 0] → n = 4, n₁ = 1, n₀ = 3 → [4/2, 4/6, 4/6, 4/6] = [2, 0.6667, 0.6667, 0.6667];
    each class totals 2.
    """
    y = np.asarray(y).astype(int)
    counts = np.bincount(y, minlength=2)
    if (counts == 0).any():
        raise ValueError("both classes must be present")
    return len(y) / (2 * counts[y])


def undersample(y, seed: int = 42) -> np.ndarray:
    """Row indices of a balanced subset: every rare patient, and as many common ones drawn at random.

    🗣️ Plain: keep all 2 immediate casualties and pick 2 of the other 98 by lottery; the model learns from 4 patients
    instead of 100, half of them immediate. The 96 left out are thrown away.
    💻 Developer: pos = flatnonzero(y == 1); neg = rng.choice(flatnonzero(y == 0), len(pos), replace=False); returns
    the sorted union; O(n) time and memory. Needs at least as many common as rare patients.
    🔬 Technical: case–control sampling with every case kept and controls sampled with probability n₁/n₀; given x,
    the class-1 odds in the subset are the population odds times n₀/n₁, so a correctly specified logistic model keeps
    its slopes and moves only its intercept, by log(n₀/n₁) (Prentice and Pyke 1979). The variance of the fit is set by
    the 2n₁ rows kept, not by n.

    Hand-derived: y = [1, 0, 0, 1, 0] → rows 0 and 3 and two of rows 1, 2, 4: four sorted indices, two of them rare.
    """
    y = np.asarray(y).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if len(neg) < len(pos):
        raise ValueError("fewer common than rare patients")
    keep = np.random.default_rng(seed).choice(neg, len(pos), replace=False)
    return np.sort(np.r_[pos, keep])


def smote(X, y, k: int = 5, n_new: int | None = None, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SMOTE: new rare patients placed on straight lines between a rare patient and one of its k nearest rare neighbours.

    🗣️ Plain: pick an immediate casualty, find the few immediate casualties most like them, pick one, and invent a
    patient part of the way between the two: if one had a pulse of 120 and the other 140, the new one has a pulse
    between 120 and 140, and the same for every other measurement, at the same fraction of the way. Repeat until there
    are as many immediate casualties as others. Nothing new is measured: every invented patient sits between two real
    ones.
    💻 Developer: P = X[y == 1]; brute-force squared distances among P, self excluded; for each of n_new draws pick i
    uniformly from P, j uniformly from i's k nearest, u ~ U[0, 1); new = P[i] + u·(P[j] − P[i]). n_new defaults to
    max(n₀ − n₁, 0) (balance). Returns (X_new, pairs, u), pairs as row indices into X, for np.vstack([X, X_new]) and labels
    1. O(n₁²·d) time and O(n₁²) memory for the distances, O(n_new·d) for the new rows. Scale the columns first: the
    neighbours are Euclidean.
    🔬 Technical: X̃ = X_i + U(X_J − X_i), U ~ U[0, 1), J uniform on the k nearest class-1 neighbours of X_i (Chawla et
    al. 2002). The synthetic law is supported on segments between nearby class-1 points, not drawn from the class-1
    density; a class-1 point that sits among class-0 points (a mislabel, or an outlier) seeds segments that run through
    class-0 territory.

    Hand-derived: rare patients at (0, 0), (2, 0), (10, 0) with k = 1: nearest neighbours 0 → 1, 1 → 0, 2 → 1, so
    every pair is (0, 1), (1, 0) or (2, 1), and every new row is (2u, 0), (2 − 2u, 0) or (10 − 8u, 0) with 0 ≤ u < 1.
    """
    X, y = np.asarray(X, float), np.asarray(y).astype(int)
    pos = np.flatnonzero(y == 1)
    if len(pos) < 2:
        raise ValueError("SMOTE needs at least two rare patients")
    k = min(k, len(pos) - 1)
    n_new = max(int((y == 0).sum() - len(pos)), 0) if n_new is None else int(n_new)
    P = X[pos]
    d = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1, kind="stable")[:, :k]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(pos), n_new)
    j = nn[i, rng.integers(0, k, n_new)]
    u = rng.random(n_new)
    return P[i] + u[:, None] * (P[j] - P[i]), np.column_stack([pos[i], pos[j]]), u


def prior_shift(p, from_prev, to_prev):
    """A risk learned where the rare class had one share, re-expressed at another share.

    🗣️ Plain: a model trained on a set that was half immediate casualties thinks half of everyone is immediate; its
    risks come out far too high. If immediate casualties are really 2 in 100, every risk's odds are scaled down by the
    same factor, about 49: a risk of 0.5 becomes 0.02.
    💻 Developer: odds = p/(1 − p) · [to/(1 − to)] / [from/(1 − from)]; return odds/(1 + odds); vectorised, O(n).
    Use it to turn a rebalanced model's risks back into risks, or a threshold on one scale into the other.
    🔬 Technical: if the training law differs from the target law only in the class prior (P(x | y) the same), Bayes'
    rule gives logit η_to(x) = logit η_from(x) + logit π_to − logit π_from (Saerens et al. 2002; Elkan 2001). Exact for
    reweighting and undersampling when the fitted risk is calibrated on the rebalanced set; SMOTE changes P(x | y = 1)
    as well, so for it the shift is approximate.

    Hand-derived: prior_shift(0.5, 0.5, 0.02) = 0.02; prior_shift(0.8, 0.5, 0.1): odds 4 · (1/9) / 1 = 0.4444, risk
    0.4444/1.4444 = 0.30769.
    """
    p = np.asarray(p, float)
    lo = lambda q: q / (1 - q)
    o = lo(p) * lo(to_prev) / lo(from_prev)
    out = o / (1 + o)
    return float(out) if out.ndim == 0 else out
