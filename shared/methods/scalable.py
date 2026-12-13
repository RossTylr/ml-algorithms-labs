"""shared.methods.scalable — two clustering methods built for many patients (module 07, Clustering, 06): CURE (Guha,
Rastogi and Shim 1998), agglomerative clustering in which each group is held as a few well-scattered representative
points shrunk towards its mean, fitted on a random sample, after which every other patient goes to the group of their
nearest representative; and CLARANS (Ng and Han 1994, 2002), k-medoids by randomised search, beside PAM (Kaufman and
Rousseeuw 1990), the full swap search that CLARANS samples from.

Distances are Euclidean on whatever columns are passed: nothing here rescales. A *medoid* is a real row chosen to stand
for a group; the k-medoid *cost* is the sum over rows of the distance to the nearest medoid (not squared). Work is
counted in *swap evaluations*, each of which touches every row once, and in distance computations; neither depends on
the machine. Ties go to the lowest row or position throughout."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform

__all__ = ["scattered_points", "cure", "cure_assign", "medoid_cost", "swap_cost", "pam", "clarans", "medoid_assign"]

SEED = 42


def _2d(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def scattered_points(X, c: int = 10, alpha: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """CURE's representative points of one group → (reps, rows): min(c, n) well-scattered rows of X, each moved a
    share alpha of the way towards the group's mean; rows are the chosen row indices, in the order chosen.

    🗣️ Plain: to describe a group by a handful of patients rather than by its average alone, pick first the patient
    farthest from the group's average, then again and again the patient farthest from all those already picked, so the
    picks spread round the group's edge and trace its shape. Then pull each pick part of the way towards the average:
    a *shrink* of 0 leaves them on the edge, 1 moves them all onto the average.
    💻 Developer: mu = X.mean(0); first = argmax ‖x − mu‖; then repeat c − 1 times: next = argmax over rows of the
    distance to the nearest row already chosen (a running minimum); reps = P + alpha·(mu − P). O(n·c·p) time, O(n)
    memory.
    🔬 Technical: Guha, Rastogi and Shim (1998), procedure merge: farthest-point (greedy max–min) selection seeded at
    the point farthest from the mean, then shrinkage r ← r + α(μ − r). α = 1 collapses every group to its centroid
    (centroid linkage); α = 0 with c at least the group's size keeps every point (single linkage).

    Hand-derived: X = [[0], [2], [4], [10]], c = 2, alpha 0.5: mean 4; the farthest from it is 10 (6 away), the
    farthest from 10 is 0 (10 away); shrunk halfway to 4, the representatives are 7 and 2, rows 3 and 0.
    """
    X = _2d(X)
    mu = X.mean(0)
    m = min(int(c), len(X))
    rows = [int(np.argmax(np.linalg.norm(X - mu, axis=1)))]
    near = np.linalg.norm(X - X[rows[0]], axis=1)
    for _ in range(m - 1):
        j = int(np.argmax(near))
        rows.append(j)
        near = np.minimum(near, np.linalg.norm(X - X[j], axis=1))
    P = X[rows]
    return P + alpha * (mu - P), np.array(rows)


def cure(X, k: int, c: int = 10, alpha: float = 0.3, trim_at: float | None = None, trim_size: int = 2) -> dict:
    """CURE's agglomerative step on X (in practice a random sample) → dict(labels, reps, rep_labels, means, sizes,
    heights, merges, n_dist, n_outliers). labels: each row's group 0..k−1, or −1 if set aside as an outlier; reps: the
    groups' representative points, rep_labels their group; heights: the distance at each merge, in order.

    🗣️ Plain: every patient starts as their own group. Again and again the two groups whose representative points
    come closest are joined, and the joined group gets new representative points (see scattered_points), until k
    groups remain. With several points spread round its edge, a long or curved group can grow end to end; pulling the
    points towards the middle is the paper's guard against a thin trail of stray patients joining two groups, at the
    price of points that may leave a curved group altogether. With trim_at set, once the number of groups first falls to that share of the patients, every
    group of trim_size patients or fewer is set aside as *outliers*: patients still alone or in a pair at that point
    are taken to be strays.
    💻 Developer: D = pairwise distances (each row its own group); keep, per group, its nearest group and that distance;
    while groups > k: (once, when groups ≤ trim_at·n: drop groups of ≤ trim_size, if ≥ k remain); merge the closest
    pair u, v → w; w.reps = scattered_points(members of w, c, alpha); D[w, ·] = min over rep pairs (one cdist of w's
    reps against all live reps, then a minimum per owner); groups that had u or v as their nearest recompute it.
    O(n²) memory for D (8·n² bytes: 8 MB at 1,000); time O(n²) for the table plus O(n·c·p) per merge. The paper's heap
    and k-d tree give O(n² log n) worst case. The paper's partitioning step is not implemented.
    🔬 Technical: Guha, Rastogi and Shim (1998). d(u, v) = min over r ∈ reps(u), s ∈ reps(v) of ‖r − s‖. Each group
    holds at most c representatives, chosen afresh from all its members at every merge, so the total stays ≤ n. α
    trades the single-linkage end (α = 0, c ≥ group size: chaining through stray points) against the centroid end
    (α = 1: one point per group, so groups are told apart only by their means). trim_at = 1/3 with trim_size = 2 is
    the paper's example of its first outlier phase; its second phase (removing small groups near the end) is not
    implemented. No objective is optimised; the result is the greedy merge sequence.

    Hand-derived: X = [[0], [1], [3], [10], [12]], k = 2, c = 2, alpha 0.5: merge 0 and 1 at 1 (reps 0.25 and 0.75),
    then 10 and 12 at 2 (reps 10.5 and 11.5), then {0, 1} and 3 at 3 − 0.75 = 2.25; the group {0, 1, 3} has mean
    4/3, representatives 3 and 0 shrunk to 13/6 = 2.1667 and 2/3 = 0.6667. Labels 0, 0, 0, 1, 1; heights 1, 2, 2.25.
    Outliers: X = [[0], [0.5], [1], [1.5], [10], [10.5], [11], [11.5], [30]], k = 2, c = 2, alpha 0.5: untrimmed, the
    last merge joins the two groups of four (9.25 apart, against 18.875 to 30), so 30 is a group on its own; with
    trim_at 1/3, at 3 groups the lone 30 is set aside: labels 0, 0, 0, 0, 1, 1, 1, 1, −1.
    """
    X = _2d(X)
    n = len(X)
    lab, size, alive = np.arange(n), np.ones(n), np.ones(n, bool)
    R, own = X.copy(), np.arange(n)                     # representative slots: position and owning group (−1 free)
    D = squareform(pdist(X))
    np.fill_diagonal(D, np.inf)
    n_dist = n * (n - 1) // 2
    rmin, rarg = D.min(1), D.argmin(1)
    heights, merges, trimmed = [], [], trim_at is None
    while alive.sum() > k:
        if not trimmed and alive.sum() <= trim_at * n:
            trimmed = True
            drop = np.flatnonzero(alive & (size <= trim_size))
            if len(drop) and alive.sum() - len(drop) >= k:
                alive[drop], size[drop] = False, 0
                lab[np.isin(lab, drop)], own[np.isin(own, drop)] = -1, -1
                D[drop, :], D[:, drop], rmin[drop] = np.inf, np.inf, np.inf
                stale = np.flatnonzero(alive & np.isin(rarg, drop))
                rmin[stale], rarg[stale] = D[stale].min(1), D[stale].argmin(1)
            continue
        u = int(np.argmin(rmin))
        v = int(rarg[u])
        u, v = min(u, v), max(u, v)
        heights.append(float(rmin[u]))
        merges.append((u, v))
        members = np.flatnonzero((lab == u) | (lab == v))
        lab[members], size[u], size[v], alive[v] = u, size[u] + size[v], 0, False
        reps, _ = scattered_points(X[members], c, alpha)
        slots = np.flatnonzero((own == u) | (own == v))
        own[slots] = -1
        own[slots[:len(reps)]], R[slots[:len(reps)]] = u, reps
        live = np.flatnonzero((own >= 0) & (own != u))
        d = cdist(reps, R[live]).min(0)
        n_dist += len(reps) * len(live) + len(members) * len(reps)
        new = np.full(n, np.inf)
        np.minimum.at(new, own[live], d)
        D[v, :], D[:, v], rmin[v] = np.inf, np.inf, np.inf
        D[u, :], D[:, u] = new, new
        stale = np.flatnonzero(alive & ((rarg == u) | (rarg == v)))
        rmin[stale], rarg[stale] = D[stale].min(1), D[stale].argmin(1)
        better = alive & (new < rmin)
        rmin[better], rarg[better] = new[better], u
        rmin[u], rarg[u] = new.min(), new.argmin()
    ids = np.flatnonzero(alive)
    relabel = np.full(n, -1)
    relabel[ids] = np.arange(len(ids))
    keep = own >= 0
    labels = np.where(lab >= 0, relabel[np.maximum(lab, 0)], -1)
    return {"labels": labels, "reps": R[keep], "rep_labels": relabel[own[keep]],
            "means": np.array([X[lab == g].mean(0) for g in ids]), "sizes": size[ids].astype(int),
            "heights": np.array(heights), "merges": merges, "n_dist": int(n_dist), "n_outliers": int((labels < 0).sum())}


def cure_assign(model: dict, X_new, chunk: int = 20000) -> np.ndarray:
    """CURE's labelling step: each new patient → the group of their nearest representative point.

    🗣️ Plain: a new patient joins the group whose closest representative patient-point is nearest to them. It costs
    one distance per representative point, however many patients the groups were built from.
    💻 Developer: argmin over model['reps'] of ‖x − r‖, in chunks; return model['rep_labels'][nearest]. O(m·R·p) for m
    new patients and R ≤ k·c representatives; memory O(chunk·R).
    🔬 Technical: Guha, Rastogi and Shim (1998), labelling data on disk: a nearest-representative rule. Every new
    patient gets a group; far-away patients are not flagged.

    Hand-derived: the model of cure([[0], [1], [3], [10], [12]], 2, c=2, alpha=0.5), representatives 2/3, 13/6, 10.5
    and 11.5: a new patient at 2.5 → group 0 (1/3 from 13/6); at 7 → group 1 (3.5 from 10.5, against 4.83).
    """
    Xn = _2d(X_new)
    out = np.empty(len(Xn), int)
    for s0 in range(0, len(Xn), chunk):
        out[s0:s0 + chunk] = cdist(Xn[s0:s0 + chunk], model["reps"]).argmin(1)
    return np.asarray(model["rep_labels"])[out]


def _two_nearest(Dm):
    if Dm.shape[1] == 1:
        return Dm[:, 0].copy(), np.full(len(Dm), np.inf), np.zeros(len(Dm), int)
    near = Dm.argmin(1)
    part = np.partition(Dm, 1, axis=1)
    return part[:, 0].copy(), part[:, 1].copy(), near


def medoid_cost(X, medoids) -> tuple[float, np.ndarray]:
    """The k-medoid cost of a set of medoid rows → (cost, labels): each row's distance to its nearest medoid, added
    up, and the position (0..k−1) of that medoid.

    🗣️ Plain: with some real patients chosen to stand for the groups (the *medoids*), each patient joins the nearest
    one; the *cost* adds up how far every patient is from their medoid. Lower is a tighter grouping.
    💻 Developer: Dm = cdist(X, X[medoids]); labels = Dm.argmin(1); cost = Dm.min(1).sum(). O(n·k·p).
    🔬 Technical: the k-medoids objective Σᵢ min over m ∈ M of ‖xᵢ − x_m‖ (Kaufman and Rousseeuw 1990), with Euclidean,
    unsquared distance; minimising it over all M of size k is NP-hard.

    Hand-derived: X = [[0], [1], [3], [10], [12]], medoids rows 1 and 3 (values 1 and 10): distances 1, 0, 2, 0, 2,
    cost 5, labels 0, 0, 0, 1, 1.
    """
    X = _2d(X)
    Dm = cdist(X, X[np.asarray(medoids, int)])
    return float(Dm.min(1).sum()), Dm.argmin(1)


def swap_cost(X, medoids, m: int, o: int) -> float:
    """The change in k-medoid cost if the medoid at position m is replaced by row o (negative: the swap helps).

    🗣️ Plain: try handing one medoid's job to another patient: everyone then goes to whichever medoid is now nearest.
    The answer is how much the total distance would go up or down. Only the new candidate's distances need working out.
    💻 Developer: d1, d2 = each row's nearest and second-nearest medoid distance, near = its nearest's position;
    d_o = ‖x − x_o‖; delta = Σ [min(d_o, d2 if near == m else d1) − d1]. O(n·p) given d1, d2 (this function computes
    them, O(n·k·p)).
    🔬 Technical: the swap cost of PAM (Kaufman and Rousseeuw 1990): a row whose medoid is removed goes to the nearer
    of its second medoid and o; any other row moves to o only if o is nearer. Exact, not an approximation.

    Hand-derived: X = [[0], [1], [3], [10], [12]], medoids rows 0 and 3 (cost 6): swapping position 0 for row 1 gives
    medoids 1 and 10, cost 5, change −1; swapping position 1 for row 4 gives 0 and 12, cost 6, change 0.
    """
    X = _2d(X)
    d1, d2, near = _two_nearest(cdist(X, X[np.asarray(medoids, int)]))
    d_o = np.linalg.norm(X - X[int(o)], axis=1)
    return float((np.minimum(d_o, np.where(near == m, d2, d1)) - d1).sum())


def pam(X, k: int, max_iter: int = 100) -> dict:
    """PAM, BUILD then SWAP → dict(medoids, labels, cost, build_medoids, build_cost, n_iter, n_evals, n_dist).
    medoids: row indices in position order; n_evals: candidate swaps examined (each touches every row once).

    🗣️ Plain: the thorough way to choose k medoids. Start with the single best patient, then add, one at a time, the
    patient who lowers the total distance most (BUILD). Then look at every possible swap of a medoid for a non-medoid,
    make the one that lowers the total most, and repeat until no swap helps (SWAP). Each round looks at every swap,
    so the work grows with the square of the number of patients.
    💻 Developer: D = full distance table; BUILD: m₀ = argmin column sums; next = argmax over h of Σ max(d1 − D[:, h],
    0); SWAP: for each position m, all h at once: Σ min(D[:, h], d2 if near == m else d1) − d1; take the best (m, h)
    if it is below 0, else stop. O(n²) memory for the table (8·n² bytes: 32 MB at 2,000), O(k·n²) time per SWAP
    round. FastPAM (Schubert and Rousseeuw 2019) cuts the round to O(n²) and need not store the table.
    🔬 Technical: Kaufman and Rousseeuw (1990), steepest descent on the k-medoid cost over the graph whose nodes are
    the medoid sets and whose edges are single swaps; it stops at a local minimum of that graph, the same kind of
    point CLARANS stops at, but after examining all k(n − k) neighbours every round.

    Hand-derived: X = [[0], [1], [3], [10], [12]], k = 2: BUILD picks 3 (distance sum 21, the least) then 10 (gain 14,
    tied with 12; the first is kept), cost 7; SWAP replaces 3 by 1, cost 5, and no swap then helps. Medoids rows 1
    and 3, labels 0, 0, 0, 1, 1, n_evals 2 rounds × 6 swaps = 12.
    """
    X = _2d(X)
    n = len(X)
    D = squareform(pdist(X))
    med = [int(np.argmin(D.sum(0)))]
    d1 = D[:, med[0]].copy()
    for _ in range(k - 1):
        gain = np.maximum(d1[:, None] - D, 0).sum(0)
        gain[med] = -np.inf
        h = int(np.argmax(gain))
        med.append(h)
        d1 = np.minimum(d1, D[:, h])
    med = np.array(med)
    build = med.copy()
    build_cost = float(d1.sum())
    n_evals, it = 0, 0
    for it in range(1, max_iter + 1):
        d1, d2, near = _two_nearest(D[:, med])
        best, bm, bh = 0.0, -1, -1
        for m in range(k):
            e = np.where(near == m, d2, d1)
            delta = np.empty(n)
            for s0 in range(0, n, 1000):
                delta[s0:s0 + 1000] = (np.minimum(D[:, s0:s0 + 1000], e[:, None]) - d1[:, None]).sum(0)
            delta[med] = np.inf
            h = int(np.argmin(delta))
            if delta[h] < best - 1e-12:
                best, bm, bh = float(delta[h]), m, h
        n_evals += k * (n - k)
        if bm < 0:
            break
        med[bm] = bh
    cost, labels = float(D[:, med].min(1).sum()), D[:, med].argmin(1)
    return {"medoids": med, "labels": labels, "cost": cost, "build_medoids": build, "build_cost": build_cost,
            "n_iter": it, "n_evals": int(n_evals), "n_dist": n * (n - 1) // 2}


def clarans(X, k: int, numlocal: int = 2, maxneighbor: int | None = None, seed: int = SEED, start=None,
            log: bool = False) -> dict:
    """CLARANS → dict(medoids, labels, cost, local_costs, n_evals, n_moves, n_dist, maxneighbor, trace[, log]).
    n_evals: random swaps examined; n_moves: swaps taken; trace: (swaps examined so far, cost) after every swap taken;
    start: the first local search's medoid rows (random if None); log (if asked): every swap examined, as (local
    search, position, row, cost change, taken).

    🗣️ Plain: a quicker way to choose k medoids. Start from k patients picked at random. Try a swap chosen at random:
    one medoid out, one other patient in. If it lowers the total distance, take it and start counting again; if not,
    count a miss. After maxneighbor misses in a row, call this a resting point. Do the whole thing numlocal times from
    fresh random starts and keep the best. It never looks at every swap, so the work depends on how many misses it
    tolerates, not on the square of the number of patients.
    💻 Developer: for i in 1..numlocal: M = random k rows; j = 0; while j < maxneighbor: m = random position, o =
    random non-medoid; delta = swap cost via d1, d2 (O(n)); if delta < 0: M[m] = o, update d1, d2 (O(n·k)), j = 0;
    else j += 1. Keep the lowest-cost M. Default maxneighbor = max(250, 1.25% of k(n − k)), numlocal 2 (Ng and Han
    2002). O(n·k) memory: no distance table. Time O(n·p) per swap examined.
    🔬 Technical: Ng and Han (1994, 2002): randomised local search on the swap graph G(n, k), whose nodes are the
    C(n, k) medoid sets and whose neighbours differ by one medoid. A node is declared a local minimum after maxneighbor
    random neighbours fail to improve it, so it may not be one; with maxneighbor ≥ k(n − k) sampled with replacement,
    it usually is. No guarantee of the global minimum.

    Hand-derived: X = [[0], [1], [3], [10], [12]], k = 2: every medoid set that no single swap improves costs 5
    (rows 1 and 3, or rows 1 and 4), so with maxneighbor 50 (the graph has 6 neighbours per node) the result costs 5.
    """
    X = _2d(X)
    n = len(X)
    rng = np.random.default_rng(seed)
    if maxneighbor is None:
        maxneighbor = max(250, int(0.0125 * k * (n - k)))
    best, local_costs, trace, book = None, [], [], []
    n_evals = n_moves = n_dist = 0
    for loc in range(numlocal):
        med = np.array(start, int) if (loc == 0 and start is not None) else rng.choice(n, k, replace=False)
        Dm = cdist(X, X[med])
        n_dist += n * k
        d1, d2, near = _two_nearest(Dm)
        j = 0
        while j < maxneighbor:
            m, o = int(rng.integers(k)), int(rng.integers(n))
            while o in med:
                o = int(rng.integers(n))
            d_o = np.linalg.norm(X - X[o], axis=1)
            n_evals, n_dist = n_evals + 1, n_dist + n
            delta = float((np.minimum(d_o, np.where(near == m, d2, d1)) - d1).sum())
            if log:
                book.append((loc, m, o, delta, delta < -1e-12))
            if delta < -1e-12:
                med[m], Dm[:, m] = o, d_o
                d1, d2, near = _two_nearest(Dm)
                n_moves, j = n_moves + 1, 0
                trace.append((n_evals, float(d1.sum())))
            else:
                j += 1
        local_costs.append(float(d1.sum()))
        if best is None or local_costs[-1] < best[0]:
            best = (local_costs[-1], med.copy(), near.copy())
    out = {"medoids": best[1], "labels": best[2], "cost": best[0], "local_costs": local_costs, "n_evals": n_evals,
           "n_moves": n_moves, "n_dist": n_dist, "maxneighbor": maxneighbor, "trace": trace}
    if log:
        out["log"] = book
    return out


def medoid_assign(X_new, X, medoids, chunk: int = 20000) -> np.ndarray:
    """Each new patient → the position (0..k−1) of their nearest medoid.

    🗣️ Plain: a new patient joins the group of the medoid patient most like them: k distances, one per medoid.
    💻 Developer: cdist(X_new, X[medoids]).argmin(1), in chunks. O(m·k·p).
    🔬 Technical: the nearest-medoid (Voronoi) rule: the groups' boundaries are the perpendicular bisectors between
    medoids, so every group is a convex polygon in the markers' plane, whatever the shape of the patients it was
    fitted to.

    Hand-derived: X = [[0], [1], [3], [10], [12]], medoids rows 1 and 3 (values 1 and 10): a new patient at 4 → 0 (3
    against 6); at 6 → 1 (5 against 4).
    """
    Xn, X = _2d(X_new), _2d(X)
    C = X[np.asarray(medoids, int)]
    out = np.empty(len(Xn), int)
    for s0 in range(0, len(Xn), chunk):
        out[s0:s0 + chunk] = cdist(Xn[s0:s0 + chunk], C).argmin(1)
    return out
