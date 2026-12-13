"""shared.methods.exemplars — affinity propagation from scratch (module 07, Clustering, 05; Frey and Dueck 2007): the
similarity table, the preference that sets how many exemplars appear, the two messages (responsibility and
availability) and their damped exchange until the exemplar set stops changing, placing new patients at their most
similar exemplar, and the net similarity a set of exemplars scores.

An *exemplar* is a real row of the data chosen to stand for a group: every row is assigned to exactly one exemplar,
and each exemplar is assigned to itself. Similarity is s(i, k) = −‖xᵢ − x_k‖² (Euclidean, on whatever columns are
passed: nothing here rescales). The diagonal s(k, k) is the *preference*: how much a row is willing to be an exemplar.
Every function holds n × n tables: O(n²) memory (8·n² bytes a table, 8 MB at 1,000 rows; the exchange keeps three),
O(n²) time per iteration."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

__all__ = ["similarity", "preference_value", "responsibility", "availability", "affinity_propagation", "assign",
           "net_similarity", "exemplar_gain"]

SEED = 42


def _2d(X):
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def similarity(X, Y=None) -> np.ndarray:
    """Negative squared Euclidean distance between every pair of rows of X (diagonal 0), or, with Y, from each row of Y
    (new patients) to each row of X → (len(Y), len(X)).

    🗣️ Plain: how alike two patients are, scored so that bigger is more alike: minus the squared straight-line
    distance between them across all the items. Identical patients score 0; the further apart, the more negative.
    💻 Developer: S = −cdist(X, X, 'sqeuclidean'); with Y: −cdist(Y, X, 'sqeuclidean'). O(n²·p) time, O(n²) memory.
    🔬 Technical: s(i, k) = −‖xᵢ − x_k‖², the choice of Frey and Dueck (2007), under which the net similarity of a
    set of exemplars is minus the k-medians-style within-group squared error plus the preferences. Affinity
    propagation itself accepts any real s, symmetric or not; the diagonal here is 0 and is overwritten by the
    preference before the messages run.

    Hand-derived: X = [[0], [1], [3]]: s(0, 1) = −1, s(0, 2) = −9, s(1, 2) = −4, diagonal 0; with Y = [[2]]: −4, −1, −1.
    """
    X = _2d(X)
    return -cdist(X if Y is None else _2d(Y), X, "sqeuclidean") + 0.0   # + 0.0 turns −0 into 0


def preference_value(S, rule="median") -> float:
    """A single preference from the off-diagonal similarities: 'median' (the usual default), 'min', or a number q in
    [0, 1], the q-quantile.

    🗣️ Plain: the *preference* is how strongly each patient puts themself forward as an exemplar. A high preference
    (near 0) lets many patients be exemplars, so there are many small groups; a low one (very negative) lets few, so
    there are a few large groups. The usual starting points are the middle value of all the pairwise similarities
    (the median), which gives a moderate number, and the lowest one (the minimum), which gives a small number.
    💻 Developer: v = S[~eye(n)]; median → np.median(v); min → v.min(); q → np.quantile(v, q). O(n²) time.
    🔬 Technical: with a common preference p, the objective is Σᵢ s(i, e(i)) + p·K for K exemplars: p is a price per
    exemplar, and lowering it never raises the optimal K (Frey and Dueck 2007, supporting material). Median and
    minimum are heuristics with no optimality claim; neither is set by the number of groups in the data.

    Hand-derived: X = [[0], [1], [3]]: off-diagonal similarities −1, −9, −4 (each twice): median −4, min −9,
    q = 0.5 → −4.
    """
    S = np.asarray(S, float)
    v = S[~np.eye(len(S), dtype=bool)]
    if rule == "median":
        return float(np.median(v))
    if rule == "min":
        return float(v.min())
    return float(np.quantile(v, float(rule)))


def responsibility(S, A) -> np.ndarray:
    """One undamped responsibility update: r(i, k) = s(i, k) − max over k' ≠ k of [a(i, k') + s(i, k')]. S carries
    the preference on its diagonal.

    🗣️ Plain: the *responsibility* is a message from a patient to a candidate exemplar: "this is how much better you
    suit me than my best other option". It is the patient's similarity to the candidate, minus the best they could do
    with anyone else (each other candidate's similarity plus how available that candidate has said it is). Positive
    means the candidate is the patient's first choice.
    💻 Developer: T = A + S; first = T.max(1), its column j; second = the max with column j set to −inf;
    R = S − first[:, None]; R[i, j] = S[i, j] − second[i]. O(n²) time.
    🔬 Technical: the max-sum (log-domain belief propagation) message from data point i to the constraint "k is an
    exemplar or no one may pick k", for the factor graph of Frey and Dueck (2007); r(k, k) = p_k − max over k' ≠ k of
    [a(k, k') + s(k, k')] is k's self-responsibility. Ties in the maximum are broken by the first column.

    Hand-derived: X = [[0], [1], [3]], preference −4, A = 0: S = [[−4, −1, −9], [−1, −4, −4], [−9, −4, −4]];
    R = [[−3, 3, −8], [3, −3, −3], [−5, 0, 0]].
    """
    S, A = np.asarray(S, float), np.asarray(A, float)
    n, ind = len(S), np.arange(len(S))
    T = A + S
    j = T.argmax(1)
    first = T[ind, j]
    T[ind, j] = -np.inf
    second = T.max(1)
    R = S - first[:, None]
    R[ind, j] = S[ind, j] - second
    return R


def availability(R) -> np.ndarray:
    """One undamped availability update: a(i, k) = min(0, r(k, k) + Σ over i' ∉ {i, k} of max(0, r(i', k))) for
    i ≠ k, and a(k, k) = Σ over i' ≠ k of max(0, r(i', k)).

    🗣️ Plain: the *availability* is the reply from a candidate exemplar to a patient: "this is how fit I am to be
    an exemplar", built from the candidate's own self-responsibility plus the support it has from every other patient
    who rated it positively. It is never more than 0 for a patient other than the candidate, so a well-supported
    candidate is available at 0 and a poorly supported one at less than 0. A candidate's availability to itself is
    the total support it has.
    💻 Developer: Rp = max(R, 0) with Rp's diagonal set to R's diagonal; col = Rp.sum(0); A = col[None, :] − Rp;
    keep A's diagonal (= Σ over others of the positive parts), and clip the rest at 0 from above. O(n²) time.
    🔬 Technical: the max-sum message from the "k is an exemplar" constraint back to i. The min(0, ·) bounds how much
    a strong candidate can pull i: support beyond zero is not passed on.

    Hand-derived: R = [[−3, 3, −8], [3, −3, −3], [−5, 0, 0]]: A = [[3, −3, 0], [−3, 3, 0], [0, 0, 0]].
    """
    R = np.asarray(R, float)
    Rp = np.maximum(R, 0.0)
    np.fill_diagonal(Rp, np.diag(R))
    A = Rp.sum(0)[None, :] - Rp
    d = np.diag(A).copy()
    A = np.minimum(A, 0.0)
    np.fill_diagonal(A, d)
    return A


def affinity_propagation(S, preference, damping: float = 0.5, max_iter: int = 200, convergence_iter: int = 15,
                         refine: bool = True, jitter: bool = True, seed: int = SEED) -> dict:
    """Affinity propagation on a similarity table S (its diagonal is replaced by the preference) → dict(exemplars,
    labels, n_iter, converged, history, net, preference, R, A). exemplars: row indices, sorted; labels: each row's
    group 0..K−1 (the position of its exemplar in exemplars); history: the number of exemplars after each iteration;
    net: the net similarity of the result. K = 0 gives labels −1.

    🗣️ Plain: every patient starts as a possible exemplar. Patients and candidates swap two kinds of message over and
    over: each patient tells each candidate how much better it suits them than their next best option (the
    *responsibility*), and each candidate tells each patient how much support it has from everyone else (the
    *availability*). A patient whose self-responsibility plus self-availability is above 0 is, for now, an exemplar.
    The swapping stops when the set of exemplars has stayed the same for convergence_iter rounds in a row, or after
    max_iter rounds (then it has *not converged*). *Damping* blends each new message with the last one, keeping a
    share λ of the old: more damping, slower but steadier. Each patient then joins the exemplar most like them.
    💻 Developer: S ← copy with diagonal = preference (+ tiny noise if jitter); R = A = 0; repeat: R ← λR + (1 − λ)·
    responsibility(S, A); A ← λA + (1 − λ)·availability(R); E = diag(A) + diag(R) > 0; stop when no row's E has
    changed for convergence_iter rounds and E has at least one True. labels = argmax over exemplar columns of S.
    refine: inside each group, the exemplar becomes the member with the largest summed similarity to the group, then
    every row is reassigned (as scikit-learn and Frey and Dueck's own code do). O(n²) time per iteration, O(n²)
    memory (four n × n tables). With jitter, the noise is scikit-learn's own, so labels match
    sklearn.cluster.AffinityPropagation(affinity='precomputed', random_state=seed).
    🔬 Technical: max-sum message passing on a loopy factor graph whose MAP state maximises Σᵢ s(i, e(i)) + Σ_k p_k
    subject to every chosen exemplar choosing itself (Frey and Dueck 2007; Givoni and Frey 2009). On a loopy graph the
    messages need not converge and a fixed point need not be the global optimum (for max-product on pairwise graphs,
    fixed points are optimal only against changes confined to single loops and trees: Weiss and Freeman 2001). Damping λ ∈ [0.5, 1) is a heuristic against oscillation; a fixed
    point of the damped updates is a fixed point of the undamped ones, but which fixed point is reached can depend on
    λ. The jitter (ε·s + 100·tiny times standard Normal noise) breaks exact ties, which otherwise cause oscillation.

    Hand-derived: X = [[0], [1], [10], [11]], preference the median off-diagonal similarity (−90.5): two groups,
    {0, 1} and {10, 11}; net similarity 2 × (−90.5) − 1 − 1 = −183.
    """
    S = np.array(S, float, copy=True)
    S0, n = S.copy(), len(S)
    pref = np.broadcast_to(np.asarray(preference, float), (n,))
    np.fill_diagonal(S, pref)
    if jitter:
        rs = np.random.RandomState(seed)
        S += (np.finfo(float).eps * S + np.finfo(float).tiny * 100) * rs.standard_normal((n, n))
    R, A = np.zeros((n, n)), np.zeros((n, n))
    e = np.zeros((n, convergence_iter), dtype=bool)
    history, converged, it = [], False, 0
    E = np.zeros(n, dtype=bool)
    for it in range(1, max_iter + 1):
        R = damping * R + (1 - damping) * responsibility(S, A)
        A = damping * A + (1 - damping) * availability(R)
        E = (np.diag(A) + np.diag(R)) > 0
        e[:, (it - 1) % convergence_iter] = E
        history.append(int(E.sum()))
        if it > convergence_iter:
            se = e.sum(1)
            if ((se == convergence_iter) | (se == 0)).all() and E.any():
                converged = True
                break
    I = np.flatnonzero(E)
    if I.size == 0:
        return {"exemplars": I, "labels": np.full(n, -1), "n_iter": it, "converged": converged, "history": history,
                "net": float("nan"), "preference": pref.copy(), "R": R, "A": A}
    c = S[:, I].argmax(1)
    c[I] = np.arange(I.size)
    if refine:
        for k in range(I.size):
            ii = np.flatnonzero(c == k)
            I[k] = ii[S[np.ix_(ii, ii)].sum(0).argmax()]
        c = S[:, I].argmax(1)
        c[I] = np.arange(I.size)
    ex = I[c]
    uniq = np.unique(ex)
    labels = np.searchsorted(uniq, ex)
    return {"exemplars": uniq, "labels": labels, "n_iter": it, "converged": converged, "history": history,
            "net": net_similarity(S0, uniq, labels, pref), "preference": pref.copy(), "R": R, "A": A}


def assign(S_new, exemplars) -> np.ndarray:
    """Place new rows: each joins the exemplar it is most similar to → its group 0..K−1 (position in exemplars).
    S_new is (new rows × fitted rows), from similarity(X_fitted, Y=X_new).

    🗣️ Plain: a new patient is matched to the exemplar patient they most resemble, and joins that exemplar's group.
    Nothing is refitted and no past patient changes group.
    💻 Developer: S_new[:, exemplars].argmax(1). O(m·K) time.
    🔬 Technical: the assignment step of the objective with the exemplars held fixed: e(x) = argmax_k s(x, k) over
    exemplars, a Voronoi cell around each exemplar under squared Euclidean distance. A new row is never an exemplar
    and is given no measure of fit or of doubt.

    Hand-derived: past [[0], [1], [10], [11]], exemplars rows 0 and 2; new [[4], [6]]: similarities −16 and −36,
    then −36 and −16, so groups 0 and 1.
    """
    return np.asarray(S_new, float)[:, np.asarray(exemplars, int)].argmax(1)


def net_similarity(S, exemplars, labels, preference) -> float:
    """The objective a set of exemplars scores: Σ over non-exemplar rows of s(i, its exemplar) + Σ over exemplars of
    their preference. Higher is better.

    🗣️ Plain: add up how alike each patient is to their exemplar (all negative, so this is minus the total squared
    distance), then charge the preference once for each exemplar. A grouping with more exemplars fits the patients
    more closely but pays the preference more times.
    💻 Developer: ex = exemplars[labels]; off = ex != arange(n); S[off, ex[off]].sum() + preference[exemplars].sum().
    O(n) time.
    🔬 Technical: Frey and Dueck's (2007) net similarity, the quantity affinity propagation's max-sum messages aim to
    maximise (here with the diagonal of S ignored and the preference passed separately). With a common preference p it
    is −Σᵢ ‖xᵢ − x_{e(i)}‖² + p·K.

    Hand-derived: X = [[0], [1], [10], [11]], exemplars rows 0 and 2, labels 0, 0, 1, 1, preference −90.5:
    −1 − 1 + 2 × (−90.5) = −183.
    """
    S = np.asarray(S, float)
    exemplars, labels = np.asarray(exemplars, int), np.asarray(labels, int)
    n = len(S)
    pref = np.broadcast_to(np.asarray(preference, float), (n,))
    ex = exemplars[labels]
    off = ex != np.arange(n)
    return float(S[np.flatnonzero(off), ex[off]].sum() + pref[exemplars].sum())


def exemplar_gain(S, exemplars, preference, candidates=None) -> np.ndarray:
    """How much the net similarity would change if each candidate row were made one more exemplar, every row then
    joining its most similar exemplar → one change per candidate, in the order given (default: every row), NaN for a
    row that is already an exemplar. Positive: the objective prefers the extra exemplar.

    🗣️ Plain: a what-if for a patient who is not an exemplar: make them one, let every patient who now resembles them
    more than their old exemplar switch to them, and charge the preference once more. The result is how much the score
    affinity propagation aims to raise would go up (positive) or down (negative).
    💻 Developer: cur = S[:, E].max(1), cur[E] = 0; for c: Σ over rows i ∉ E ∪ {c} of max(0, S[i, c] − cur[i]) +
    (preference − cur[c]). Equal to net_similarity after adding c minus net_similarity before. O(n·m) time for m
    candidates.
    🔬 Technical: the change in Σᵢ s(i, e(i)) + p·K when the exemplar set grows by c and every non-exemplar row is
    reassigned to its most similar exemplar. A negative value for every candidate from a group means that, at this
    preference and with these other exemplars, the objective itself prefers that group to have no exemplar of its
    own: message passing finding a worse optimum is not needed to explain it. Exemplars keep choosing themselves.

    Hand-derived: X = [[0], [1], [10], [11]], exemplar row 0, preference −50: net before −1 − 100 − 121 − 50 = −272;
    adding row 2 gives groups {0, 1}, {10, 11} and net −1 − 1 − 100 = −102, a change of +170; adding row 1 moves rows
    2 and 3 to it (−81, −100) and costs 50 + 1: net −281, a change of −9.
    """
    S = np.asarray(S, float)
    E = np.asarray(exemplars, int)
    n = len(S)
    pref = np.broadcast_to(np.asarray(preference, float), (n,))
    every = np.arange(n) if candidates is None else np.asarray(candidates, int)
    keep = ~np.isin(every, E)                       # an existing exemplar is no candidate: NaN, in the order given
    cand = every[keep]
    cur = S[:, E].max(1)
    cur[E] = 0.0
    G = np.maximum(S[:, cand] - cur[:, None], 0.0)
    G[E] = 0.0
    G[cand, np.arange(len(cand))] = 0.0
    out = np.full(len(every), np.nan)
    out[keep] = G.sum(0) + pref[cand] - cur[cand]
    return out
