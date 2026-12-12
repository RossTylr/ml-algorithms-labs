"""shared.methods.clustering — k-means from scratch (module 07, Clustering, 01): Lloyd's two alternating steps,
random and k-means++ (D²) seeding, best-of-several restarts, four ways of choosing the number of groups (elbow,
silhouette, gap statistic, Calinski–Harabasz), the adjusted Rand index for checking groups against a known truth, and
the drop in within-group spread one split buys.

Distances are Euclidean on whatever columns are passed: nothing here rescales, so the caller decides what one unit of
each column is worth. Ties in an assignment go to the lower-numbered centre."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["dsquared_probs", "random_init", "kmeans_pp_init", "lloyd", "kmeans", "silhouette_samples",
           "calinski_harabasz", "elbow_k", "gap_choose", "gap_statistic", "adjusted_rand_index", "split_gain",
           "within_ss"]

SEED = 42


def _sq(X, C) -> np.ndarray:
    """(n, k) squared Euclidean distances, clipped at 0 against rounding."""
    X, C = np.asarray(X, float), np.asarray(C, float)
    D = (X * X).sum(1)[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]
    return np.maximum(D, 0.0)


def dsquared_probs(X, centres) -> np.ndarray:
    """Each row's chance of being picked as the next k-means++ seed: its squared distance to the nearest centre so
    far, divided by the total.

    🗣️ Plain: to place the next starting point, give every patient a raffle ticket weighted by how far they sit from
    the nearest point already placed, squared; a patient twice as far gets four times the chance. Patients already
    chosen sit at distance 0 and cannot be picked again.
    💻 Developer: d2 = min over centres of ‖x − c‖²; return d2 / d2.sum(). O(n·k·p) time, O(n·k) memory.
    🔬 Technical: the D² sampling distribution of Arthur and Vassilvitskii (2007), P(x) = D(x)²/Σ_y D(y)², with D(x)
    the distance to the nearest chosen centre. Undefined when every row coincides with a centre (Σ D² = 0).

    Hand-derived: X = [[0], [1], [10]], centres [[0]]: D² = 0, 1, 100, so the chances are 0, 1/101 = 0.009901 and
    100/101 = 0.990099.
    """
    d2 = _sq(X, np.atleast_2d(np.asarray(centres, float))).min(1)
    if d2.sum() == 0:
        raise ValueError("every row sits on a centre: no D² distribution")
    return d2 / d2.sum()


def random_init(X, k: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """k distinct rows chosen uniformly at random as the starting centres (Forgy's start) → (centres, row indices).

    🗣️ Plain: pull k patients' cards out of the box blindfolded and use them as the first guesses of the group
    centres.
    💻 Developer: idx = default_rng(seed).choice(n, k, replace=False); return X[idx], idx. O(n) time.
    🔬 Technical: a uniform draw of a k-subset of the rows; with unequal group sizes, small groups often get no
    seed, and Lloyd's iteration must then move a centre across the space to find them, if it does at all.

    Hand-derived: X = [[0], [1], [10]], k = 3: the three rows in some order, so the centres sorted are 0, 1, 10;
    the same seed gives the same rows.
    """
    X = np.asarray(X, float)
    idx = np.random.default_rng(seed).choice(len(X), k, replace=False)
    return X[idx].copy(), idx


def kmeans_pp_init(X, k: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """k-means++ seeding → (centres, row indices): the first row uniformly at random, each next row with chance
    proportional to its squared distance from the nearest centre already chosen.

    🗣️ Plain: pick the first starting point blindfolded; then hold a raffle for each next one in which patients far
    from every point placed so far hold more tickets (see dsquared_probs). The starting points spread out, so a small
    group far from the rest is likely to get one of its own.
    💻 Developer: i₀ ~ U{0..n−1}; repeat k − 1 times: p = dsquared_probs(X, chosen); i ~ p. O(n·k·p) time with the
    running minimum, O(n) extra memory. Plain (not greedy) D² seeding: one candidate per step, unlike scikit-learn's
    default of 2 + ⌊ln k⌋ candidates.
    🔬 Technical: Arthur and Vassilvitskii (2007): for the seeds alone, E[J] ≤ 8(ln k + 2)·J_OPT, where J is the
    within-group sum of squares and J_OPT its minimum over all partitions into k groups; Lloyd's steps afterwards can
    only lower J. The bound is on the expectation over the seeding's randomness, not on any one run.

    Hand-derived: X = [[0], [10]], k = 2: whichever row comes first, the other has D² chance 1, so the centres are
    {0, 10} for every seed.
    """
    X = np.asarray(X, float)
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(X)))]
    d2 = _sq(X, X[idx]).ravel()
    for _ in range(k - 1):
        i = int(rng.choice(len(X), p=d2 / d2.sum()))
        idx.append(i)
        d2 = np.minimum(d2, _sq(X, X[[i]]).ravel())
    idx = np.array(idx)
    return X[idx].copy(), idx


def lloyd(X, centres, max_iter: int = 300) -> dict:
    """Lloyd's algorithm from given starting centres → dict(centres, labels, inertia, n_iter, converged, history).

    🗣️ Plain: two steps, repeated. First, every patient joins the group whose centre is nearest. Second, every centre
    moves to the average of the patients who joined it. Repeat until no patient changes group. The *inertia* is the
    sum, over patients, of the squared distance to their own group's centre: a measure of how tight the groups are,
    and it can only go down, or stay put, at each step.
    💻 Developer: labels = argmin_j ‖x − c_j‖²; loop: c_j = mean of rows labelled j (an emptied group's centre jumps
    to the row farthest from its own centre); relabel; stop when no label changes or after max_iter updates.
    history[0] is the inertia of the starting centres, history[t] the inertia after update t and relabelling. O(n·k·p)
    per iteration, O(n·k) memory.
    🔬 Technical: block coordinate descent on J(c, μ) = Σᵢ ‖xᵢ − μ_{c(i)}‖²: the assignment step minimises J over c
    with μ fixed (Voronoi cells), the update step over μ with c fixed (cell means). J never rises, and there are
    finitely many partitions, so it stops in finitely many steps at a fixed point: a partition whose own means
    re-create it. That is a local, not a global, minimum (finding the global one is NP-hard for k ≥ 2 in general
    dimension); the number of steps can be exponential in the worst case (Vattani 2011) but is small in practice.

    Hand-derived: X = [[0], [1], [10], [11]], centres [[0], [1]]: labels 0,1,1,1 (J = 0 + 0 + 81 + 100 = 181);
    centres 0 and 22/3; labels 0,0,1,1 (J = 1 + (8/3)² + (11/3)² = 21.5556); centres 0.5 and 10.5, labels unchanged:
    J = 1.0 after 2 updates, history [181, 21.5556, 1.0].
    """
    X = np.asarray(X, float)
    C = np.array(centres, float, copy=True)
    D = _sq(X, C)
    labels = D.argmin(1)
    history = [float(D[np.arange(len(X)), labels].sum())]
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        for j in range(len(C)):
            m = labels == j
            if m.any():
                C[j] = X[m].mean(0)
            else:  # empty group: restart it at the row farthest from its own centre
                C[j] = X[D[np.arange(len(X)), labels].argmax()]
        D = _sq(X, C)
        new = D.argmin(1)
        history.append(float(D[np.arange(len(X)), new].sum()))
        if np.array_equal(new, labels):
            converged = True
            break
        labels = new
    return {"centres": C, "labels": labels, "inertia": history[-1], "n_iter": it, "converged": converged,
            "history": history}


def kmeans(X, k: int, init: str = "k-means++", n_init: int = 10, seed: int = SEED, max_iter: int = 300) -> dict:
    """k-means: n_init runs of Lloyd's algorithm from fresh starts, the lowest inertia kept → the lloyd() dict of the
    best run plus 'inertias' (every run's final inertia) and 'seed_inertias' (every run's starting inertia).

    🗣️ Plain: because where the groups end up depends on where the starting points fall, do the whole thing several
    times from different starts and keep the tightest set of groups (lowest inertia).
    💻 Developer: for r in range(n_init): C0 = kmeans_pp_init(X, k, seed + r) or random_init(...); fit = lloyd(X, C0);
    keep argmin fit['inertia']. O(n_init·iterations·n·k·p) time.
    🔬 Technical: each run reaches a fixed point of Lloyd's map; the minimum over runs is an upper bound on the global
    minimum of J that can only fall as n_init grows, with no certificate that it has been reached. The minimum of J
    is the k-means answer whether or not it matches any generating groups.

    Hand-derived: X = [[0], [1], [10], [11]], k = 2: every start ends at groups {0, 1} and {10, 11}, inertia 1.0, so
    'inertias' is [1.0] × n_init.
    """
    X = np.asarray(X, float)
    start = {"k-means++": kmeans_pp_init, "random": random_init}[init]
    best, inertias, seeds = None, [], []
    for r in range(n_init):
        C0, _ = start(X, k, seed + r)
        fit = lloyd(X, C0, max_iter)
        inertias.append(fit["inertia"])
        seeds.append(fit["history"][0])
        if best is None or fit["inertia"] < best["inertia"]:
            best = fit
    best = dict(best)
    best["inertias"], best["seed_inertias"] = inertias, seeds
    return best


def silhouette_samples(X, labels, chunk: int = 1000) -> np.ndarray:
    """Each row's silhouette: (b − a)/max(a, b), with a its mean distance to the rest of its own group and b its mean
    distance to the nearest other group.

    🗣️ Plain: for each patient, how much nearer they sit to the others in their own group than to the next-nearest
    group, on a scale from −1 to 1. Near 1: well inside their group. Near 0: on the border between two groups.
    Below 0: on average nearer the other group than their own.
    💻 Developer: per block of rows, D = Euclidean distances to all rows (block × n); S = D @ one-hot(labels) gives
    the per-group sums; a = own sum/(own size − 1), b = min over other groups of sum/size; s = 0 for a group of one.
    O(n²·p) time, O(chunk·n) memory: with 10,000 rows, a block of 1,000 makes arrays of about 80 MB each.
    🔬 Technical: Rousseeuw (1987), Euclidean (not squared) distance; the mean silhouette is the usual summary and
    rewards compact, well-separated groups. It is not the k-means objective, so the inertia-minimising partition
    need not maximise it.

    Hand-derived: X = [[0], [1], [10], [11]], groups {0, 1} and {10, 11}: s = 1 − 1/10.5 = 0.904762 for 0 and 11,
    1 − 1/9.5 = 0.894737 for 1 and 10; mean 0.899749.
    """
    X = np.asarray(X, float)
    _, lab = np.unique(np.asarray(labels), return_inverse=True)
    k, n = lab.max() + 1, len(X)
    size = np.bincount(lab, minlength=k).astype(float)
    H = np.zeros((n, k))
    H[np.arange(n), lab] = 1.0
    out = np.empty(n)
    for s0 in range(0, n, chunk):
        rows = np.arange(s0, min(s0 + chunk, n))
        D = _sq(X[rows], X)
        D[np.arange(len(rows)), rows] = 0.0
        S = np.sqrt(D) @ H
        own = lab[rows]
        a = S[np.arange(len(rows)), own] / np.maximum(size[own] - 1, 1)
        M = S / size
        M[np.arange(len(rows)), own] = np.inf
        b = M.min(1)
        s = (b - a) / np.maximum(np.maximum(a, b), 1e-300)
        s[size[own] == 1] = 0.0
        out[rows] = s
    return out


def calinski_harabasz(X, labels) -> float:
    """Calinski–Harabasz score: between-group spread per degree of freedom over within-group spread per degree of
    freedom, [B/(k − 1)]/[W/(n − k)].

    🗣️ Plain: how far apart the group centres sit, compared with how tightly each group holds together, each divided
    by a count that grows with the number of groups so that adding groups is not rewarded for free. Higher is
    better.
    💻 Developer: B = Σ_j n_j‖μ_j − μ‖², W = Σᵢ ‖xᵢ − μ_{c(i)}‖²; return (B/(k − 1))/(W/(n − k)). O(n·p).
    🔬 Technical: Caliński and Harabasz (1974), the variance-ratio criterion; B + W is the total sum of squares,
    fixed by the data, so for fixed k maximising it is minimising W, the k-means objective; across k the degrees of
    freedom decide. Pick the k with the largest value.

    Hand-derived: X = [[0], [1], [10], [11]], groups {0, 1} and {10, 11}: mean 5.5, B = 2·5² + 2·5² = 100, W = 1.0,
    CH = (100/1)/(1/2) = 200.
    """
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    g = np.unique(labels)
    mu = X.mean(0)
    B = sum((labels == j).sum() * ((X[labels == j].mean(0) - mu) ** 2).sum() for j in g)
    W = sum(((X[labels == j] - X[labels == j].mean(0)) ** 2).sum() for j in g)
    n, k = len(X), len(g)
    return float((B / (k - 1)) / (W / (n - k)))


def elbow_k(ks, inertia) -> int:
    """The elbow of an inertia-against-k curve, read as the k farthest below the straight line joining the first and
    last points, both axes scaled to 0–1.

    🗣️ Plain: inertia always falls as groups are added. The *elbow* is the bend where it stops falling steeply and
    starts falling slowly; to read it the same way every time, draw a straight line from the first point to the last
    and pick the k whose point sags furthest below it.
    💻 Developer: x = (k − k₁)/(k_m − k₁); y = (J − J_m)/(J₁ − J_m); return ks[argmax(1 − x − y)]. O(m).
    🔬 Technical: a chord (Kneedle-style, Satopää et al. 2011) reading of a visual rule that has no agreed
    definition; on a convex decreasing curve it picks the point of greatest perpendicular distance below the chord.
    The answer depends on the range of k scanned.

    Hand-derived: ks = 1, 2, 3, 4 and J = 100, 20, 10, 5: scaled y = 1, 0.1579, 0.0526, 0; 1 − x − y = 0, 0.5088,
    0.2807, 0, so k = 2.
    """
    ks, J = np.asarray(ks, float), np.asarray(inertia, float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (J - J[-1]) / (J[0] - J[-1])
    return int(ks[np.argmax(1 - x - y)])


def gap_choose(ks, gap, s) -> int:
    """Tibshirani's rule: the smallest k whose gap is at least the next k's gap minus that gap's standard error.

    🗣️ Plain: take the fewest groups beyond which adding one more does not clearly widen the gap (see gap_statistic);
    "clearly" means by more than its wobble from one made-up comparison data set to the next.
    💻 Developer: for i in range(m − 1): if gap[i] ≥ gap[i + 1] − s[i + 1]: return ks[i]; else return ks[−1]. O(m).
    🔬 Technical: k̂ = min{k : Gap(k) ≥ Gap(k + 1) − s_{k+1}} (Tibshirani, Walther and Hastie 2001); when no k in the
    scanned range qualifies, the largest scanned k is returned, which then only says "at least this many".

    Hand-derived: ks = 1, 2, 3, 4, gap = 0.1, 0.5, 0.45, 0.6, s = 0.1 each: 0.1 < 0.5 − 0.1, then 0.5 ≥ 0.45 − 0.1,
    so k = 2.
    """
    ks, gap, s = list(ks), np.asarray(gap, float), np.asarray(s, float)
    for i in range(len(ks) - 1):
        if gap[i] >= gap[i + 1] - s[i + 1]:
            return int(ks[i])
    return int(ks[-1])


def gap_statistic(X, ks, B: int = 10, n_init: int = 5, seed: int = SEED, log_w=None) -> tuple[pd.DataFrame, int]:
    """The gap statistic → (DataFrame indexed by k with log_w, ref_mean, gap, s; the k Tibshirani's rule picks).

    🗣️ Plain: inertia falls as groups are added even when there are no real groups, so compare it with what it does
    on made-up patients spread evenly over the same ranges (no groups at all). The *gap* is how much tighter the real
    patients' groups are than the made-up patients' groups, on a log scale; real groups show as a gap that stops
    growing once the right number is reached.
    💻 Developer: log_w[k] = log kmeans(X, k).inertia (or pass log_w); for b in range(B): U ~ Uniform(column minima,
    column maxima); ref[b, k] = log kmeans(U, k).inertia; gap = ref.mean(0) − log_w; s = ref.std(0)·√(1 + 1/B); k̂ =
    gap_choose. O(B·|ks|·n_init·iterations·n·k·p) time: the costliest of the four criteria.
    🔬 Technical: Tibshirani, Walther and Hastie (2001), reference (a), the uniform distribution over the bounding box
    of the columns; W_k = Σ_r D_r/(2n_r) equals the within-group sum of squares. Gap(k) = E*[log W_k] − log W_k,
    estimated from B reference sets, s_k = sd_k·√(1 + 1/B). The box reference ignores correlation between columns and
    the shape of each column's spread, and a yes/no column's box is its two values.

    Hand-derived: two tight, far-apart pairs, X = [[0, 0], [0, 1], [10, 10], [10, 11]] with ks = 1, 2, 3: log W₁ =
    ln 201 = 5.3033, log W₂ = ln 1 = 0, and the rule picks k = 2 (checked with B = 20).
    """
    X = np.asarray(X, float)
    ks = list(ks)
    if log_w is None:
        log_w = [math.log(kmeans(X, k, n_init=n_init, seed=seed)["inertia"]) for k in ks]
    rng = np.random.default_rng(seed)
    lo, hi = X.min(0), X.max(0)
    ref = np.empty((B, len(ks)))
    for b in range(B):
        U = rng.uniform(lo, hi, size=X.shape)
        for j, k in enumerate(ks):
            ref[b, j] = math.log(kmeans(U, k, n_init=n_init, seed=seed + 1000 * (b + 1))["inertia"])
    out = pd.DataFrame({"log_w": np.asarray(log_w, float), "ref_mean": ref.mean(0)}, index=pd.Index(ks, name="k"))
    out["gap"] = out.ref_mean - out.log_w
    out["s"] = ref.std(0) * math.sqrt(1 + 1 / B)
    return out, gap_choose(ks, out.gap.to_numpy(), out.s.to_numpy())


def adjusted_rand_index(a, b) -> float:
    """Adjusted Rand index between two groupings of the same rows: 1 when they agree exactly (whatever the group
    names), about 0 when they agree no more than chance, below 0 when they agree less.

    🗣️ Plain: take every pair of patients and ask: do both groupings put these two together, or both keep them
    apart? The share of pairs where the groupings agree is then corrected so that labelling patients at random
    scores about 0 and an exact match scores 1. Group names do not matter: only who is with whom.
    💻 Developer: N = crosstab(a, b); index = Σ C(N_ij, 2); expected = Σ C(row sums, 2)·Σ C(column sums, 2)/C(n, 2);
    maximum = ½(Σ C(row sums, 2) + Σ C(column sums, 2)); return (index − expected)/(maximum − expected). O(n).
    🔬 Technical: Hubert and Arabie (1985); the expectation is under the permutation (hypergeometric) model that
    fixes both sets of group sizes. Undefined (0/0) when both groupings are a single group or all singletons.

    Hand-derived: a = 0, 0, 1, 1 and b = 0, 1, 0, 1: every cell of the crosstab is 1, index 0, row and column sums
    give 2 and 2, expected 2·2/6 = 0.6667, maximum 2; ARI = −0.6667/1.3333 = −0.5. Identical groupings give 1.
    """
    N = pd.crosstab(np.asarray(a), np.asarray(b)).to_numpy().astype(float)
    c2 = lambda v: (v * (v - 1) / 2).sum()  # noqa: E731
    n = N.sum()
    idx, ra, cb = c2(N), c2(N.sum(1)), c2(N.sum(0))
    exp = ra * cb / (n * (n - 1) / 2)
    return float((idx - exp) / (0.5 * (ra + cb) - exp))


def split_gain(X, mask) -> float:
    """How much the within-group sum of squares falls when one group of rows is split into mask and not-mask:
    n₁n₂/(n₁ + n₂)·‖mean₁ − mean₂‖².

    🗣️ Plain: k-means pays for every split in tightness. This is the tightness one particular split buys: the
    total squared distance to the group's centre before, minus the total squared distance to the two halves'
    centres after. The bigger it is, the more k-means wants that split.
    💻 Developer: a, b = X[mask], X[~mask]; return len(a)·len(b)/(len(a) + len(b))·‖a.mean(0) − b.mean(0)‖². O(n·p).
    🔬 Technical: the between-group sum of squares of a two-group partition, from the decomposition total = within
    + between (König–Huygens); with the other groups fixed, J falls by exactly this when a group is split along mask.

    Hand-derived: X = [[0], [1], [10], [11]], mask True, True, False, False: 2·2/4·10² = 100 (total 101 around 5.5,
    within 1.0 after).
    """
    X, mask = np.asarray(X, float), np.asarray(mask, bool)
    a, b = X[mask], X[~mask]
    return float(len(a) * len(b) / (len(a) + len(b)) * ((a.mean(0) - b.mean(0)) ** 2).sum())


def within_ss(X, labels) -> float:
    """The within-group sum of squares (inertia) of any grouping, not only one k-means found: Σᵢ ‖xᵢ − mean of i's
    group‖².

    🗣️ Plain: the k-means score for a grouping someone hands you, such as the true segments: add up, over patients,
    the squared distance to the centre of their own group. Lower means tighter groups. Comparing it with the score of
    the groups k-means found says whether k-means, judged by its own yardstick, prefers the truth or something else.
    💻 Developer: Σ over groups g of ((X[labels == g] − X[labels == g].mean(0))²).sum(). O(n·p).
    🔬 Technical: J(c, μ(c)) with μ(c) the group means, the k-means objective at a given partition c; any partition
    with lower J than the true one is preferred by k-means, whatever its relation to the generating groups.

    Hand-derived: X = [[0], [1], [10], [11]], groups {0, 1} and {10, 11}: 4 × 0.5² = 1.0; all in one group: 101.
    """
    X, labels = np.asarray(X, float), np.asarray(labels)
    return float(sum(((X[labels == g] - X[labels == g].mean(0)) ** 2).sum() for g in np.unique(labels)))
