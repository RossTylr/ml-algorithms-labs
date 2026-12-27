"""shared.methods.active — pool-based active learning for a binary classifier, from scratch in NumPy (module 31, 31.06.01).

A pool of unlabelled records waits; an expert can label a few at a time. Active learning fits a model to the records labelled
so far, scores every unlabelled record, and asks the expert next about the records the model is least sure of
(`uncertainty`, `pick_uncertain`; or those nearest a decision line other than ½), or about a spread-out batch of the unsure
ones so that one batch does not ask the same question ten times (`pick_diverse`). `active_loop` runs the whole cycle — fit,
pick a batch, label it, refit — from a few random starting labels up to a budget, with random picks as the yardstick.

Conventions. X is (n, d) without an intercept column; weights w are (d + 1,), intercept first, as in
`classification.logistic_predict_proba`. The model is a ridge logistic regression fitted exactly (`federated.ridge_logistic`)
with a fixed total penalty: (λ/2)·‖slopes‖² added to the summed log loss, so the pull towards 0 fades as labels accumulate
(a Gaussian prior of variance 1/λ on every slope). `oracle` is the label the expert gives each pool record if asked; a
fallible expert is an oracle with some labels flipped. Ties in uncertainty go to the lower index."""
from __future__ import annotations

import numpy as np

from .classification import logistic_predict_proba
from .federated import ridge_logistic

__all__ = ["uncertainty", "pick_uncertain", "pick_diverse", "active_loop"]

STRATEGIES = ("random", "uncertainty", "diverse")


def uncertainty(p) -> np.ndarray:
    """How unsure a binary model is about each record: the chance it gives the less likely answer, min(p, 1 − p).

    🗣️ Plain: a note the model calls urgent with chance 0.9 is a fairly safe call: it would be wrong one time in ten. A note at
    0.5 is a coin toss. The uncertainty is the chance of the answer the model thinks less likely, so it runs from 0 (certain)
    to 0.5 (no idea either way).
    💻 Developer: np.minimum(p, 1 − p). O(n). For two classes, least confidence (1 − max class chance), the margin between
    the two chances and the entropy all rank records in the same order, closest to 0.5 first.
    🔬 Technical: u(x) = 1 − max_y P̂(y | x) = min(p̂, 1 − p̂), a decreasing function of |p̂ − ½|, as are the margin
    1 − |2p̂ − 1| and the entropy H(p̂) (Settles 2012, §3.1). It measures the model's uncertainty about the label, which mixes
    noise no label can remove (a true chance of ½ stays ½) with ignorance that more labels would remove.

    Hand-derived: p = [0.1, 0.5, 0.8] → [0.1, 0.5, 0.2].
    """
    p = np.asarray(p, float)
    return np.minimum(p, 1.0 - p)


def _available(n: int, available) -> np.ndarray:
    if available is None:
        return np.arange(n)
    a = np.asarray(available)
    return np.flatnonzero(a) if a.dtype == bool else a


def pick_uncertain(p, k: int, available=None, line: float = 0.5) -> np.ndarray:
    """The k records whose chance lies nearest the line, nearest first: with line ½, the k the model is least sure of.

    🗣️ Plain: line up the unlabelled notes from coin toss to safe call and take the first k. The catch is that notes alike
    in wording get alike chances, so the first k are often near-copies: one question asked k times. With another line, say
    the chance 0.2 at which a note is flagged, the queue runs instead from "right on the flagging line" outwards: the notes
    whose flag the model is least sure of, rather than whose label.
    💻 Developer: idx = available records; order = stable argsort of |p[idx] − line|; return idx[order[:k]]. available is
    None (all), a boolean mask or an index array. O(n log n). At line ½, |p − ½| = ½ − uncertainty(p), so the order is
    uncertainty's, largest first.
    🔬 Technical: the top-k batch of uncertainty sampling (Lewis and Gale 1994), argmax over |B| = k of Σ_{x∈B} u(x): it
    scores each record alone, so it ignores what the other records in the batch will teach. A line t ≠ ½ ranks by
    closeness of p̂ to the decision threshold t, the records whose action (p̂ ≥ t) the model is nearest to changing.

    Hand-derived: p = [0.1, 0.5, 0.8, 0.45], k = 2 → [1, 3]; with available = [0, 2] → [2] for k = 1; with line 0.2,
    k = 2 → [0, 3] (distances 0.1, 0.3, 0.6, 0.25).
    """
    idx = _available(len(np.asarray(p)), available)
    order = np.argsort(np.abs(np.asarray(p, float)[idx] - line), kind="stable")
    return idx[order[:k]]


def pick_diverse(X, p, k: int, available=None, shortlist: int = 3, line: float = 0.5) -> np.ndarray:
    """k unsure records spread out: from the shortlist·k most uncertain, the most uncertain first, then each time the one
    farthest from those already picked.

    🗣️ Plain: take a longer list of the notes the model is least sure of, three times the batch, so every note on it is still
    worth asking about. Start the batch with the most unsure. Then keep adding whichever note on the list is least like every
    note already in the batch, so that the batch covers different kinds of note rather than ten copies of one.
    💻 Developer: C = pick_uncertain(p, shortlist·k, available, line); picks = [C[0]]; d = ‖X[C] − X[C[0]]‖; repeat k − 1 times:
    j = argmax d (ties to the more uncertain), picks += C[j], d = min(d, ‖X[C] − X[C[j]]‖). O(shortlist·k²·d) after the
    O(n log n) sort; memory O(shortlist·k).
    🔬 Technical: greedy farthest-first traversal (Gonzalez 1985) of the uncertainty shortlist S, seeded at its argmax u:
    x_{t+1} = argmax_{x∈S} min_{b∈B_t} ‖x − b‖₂, a 2-approximation to the k-centre problem on S. A heuristic in the family of
    uncertainty-plus-diversity batch rules (Brinker 2003; Sener and Savarese 2018 use k-centre on the whole pool); shortlist
    = 1 is top-k uncertainty.

    Hand-derived: X = [[0], [0.1], [5], [0.2]], p = [0.5, 0.49, 0.3, 0.48], k = 2, shortlist = 2 → shortlist [0, 1, 3, 2];
    first pick 0; distances 0.1, 0.2, 5 → second pick 2 (the far record, though third in uncertainty) → [0, 2].
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    C = pick_uncertain(p, shortlist * k, available, line)
    if len(C) <= 1 or k <= 1:
        return C[:k]
    picks = [0]
    d = np.linalg.norm(X[C] - X[C[0]], axis=1)
    for _ in range(min(k, len(C)) - 1):
        d[picks] = -np.inf
        j = int(np.argmax(d))
        picks.append(j)
        d = np.minimum(d, np.linalg.norm(X[C] - X[C[j]], axis=1))
    return C[picks]


def active_loop(X, oracle, start, budget: int, batch: int, strategy: str = "uncertainty", lam: float = 1.0, rng=None,
                shortlist: int = 3, line: float = 0.5) -> dict:
    """Fit, pick a batch, ask the expert, refit — from the starting labels until `budget` records are labelled.

    🗣️ Plain: a clinician labels a handful of notes chosen at random so the model has something to start from. The model is
    fitted to them, then picks the next batch of notes for the clinician (at random, the most unsure, or the most unsure
    spread out), the clinician labels them, the model is fitted again, and so on until the time is up. Every fitted model
    is kept, so one can see how good the model was after each batch.
    💻 Developer: L = list(start); loop: w = ridge_logistic(X[L], oracle[L], λ/|L|); keep w; stop at |L| ≥ budget; else
    B = rng.choice(unlabelled, b) | pick_uncertain(p̂, b, unlabelled, line) | pick_diverse(X, p̂, b, unlabelled, shortlist,
    line) with
    b = min(batch, budget − |L|); L += B. Returns {'order': labelled indices in the order asked, 'n': labels at each fit,
    'weights': one row per fit}. Per round O(|L|·d² + d³) for Newton plus O(n·d) to score the pool.
    🔬 Technical: pool-based batch-mode active learning (Settles 2012) with the MAP logistic model under a N(0, λ⁻¹ I) prior
    on the slopes (flat on the intercept): ŵ_t = argmin Σ_{i∈L_t} ℓ_i(w) + (λ/2)‖w̃‖². The labelled set L_t is chosen by
    the model, so it is not a random sample of the pool: estimates from it (the urgent share, a calibration curve) are
    biased unless reweighted, and the fitted model is the MAP model for L_t, not for the pool.

    Hand-derived: X = [0, 1, 2, 3], oracle = [0, 1, 0, 1], start = [0, 1], budget 3, batch 1, uncertainty: the fit to
    x = [0, 1], y = [0, 1] with λ = 1 gives p̂ = 0.5 at x = 0.5 and rising in x, so p̂(2) < p̂(3) are both above 0.5 and
    record 2 (nearer 0.5) is asked next → order [0, 1, 2], n [2, 3].
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    X, oracle = np.asarray(X, float), np.asarray(oracle, float)
    X = X[:, None] if X.ndim == 1 else X
    rng = rng if rng is not None else np.random.default_rng()
    L = list(np.asarray(start, int))
    weights, ns = [], []
    while True:
        w = ridge_logistic(X[L], oracle[L], lam / len(L))
        weights.append(w)
        ns.append(len(L))
        if len(L) >= budget:
            break
        free = np.ones(len(X), bool)
        free[L] = False
        b = min(batch, budget - len(L))
        if strategy == "random":
            B = rng.choice(np.flatnonzero(free), b, replace=False)
        elif strategy == "uncertainty":
            B = pick_uncertain(logistic_predict_proba(X, w), b, free, line)
        else:
            B = pick_diverse(X, logistic_predict_proba(X, w), b, free, shortlist, line)
        L += [int(i) for i in B]
    return {"order": np.array(L), "n": np.array(ns), "weights": np.array(weights)}
