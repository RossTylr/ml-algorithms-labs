"""shared.methods.density — density-based clustering from scratch (module 07, Clustering, 03): DBSCAN's core, border
and noise points and its rule for placing new patients, the k-distance curve and its knee as a starting radius,
OPTICS's ordering and reachability distances (every radius at once) and the DBSCAN cut read off them, HDBSCAN's
mutual-reachability tree, condensed by a minimum cluster size and cut by cluster stability, with a placement rule for
new patients, and flat-kernel mean shift.

Distances are Euclidean on whatever columns are passed: nothing here rescales, so the caller decides what one unit of
each column is worth. A neighbourhood of radius eps is closed (distance ≤ eps) and counts the patient itself, as in
Ester et al. (1996) and scikit-learn; min_pts therefore includes the patient. Label −1 means noise: a patient the
method puts in no group. The fitting functions take an optional precomputed n × n distance table D, so a sweep computes
it once; their memory is O(n²) (8·n² bytes: 8 MB at 1,000 patients)."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

__all__ = ["k_distance", "core_points", "dbscan", "dbscan_predict", "knee", "optics", "optics_cut", "hdbscan",
           "hdbscan_predict", "mean_shift", "mean_shift_predict"]


def _dist(A, B) -> np.ndarray:
    """(len(A), len(B)) Euclidean distances, computed from differences (not the expanded square) so ties stay ties."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    A, B = (A[:, None] if A.ndim == 1 else A), (B[:, None] if B.ndim == 1 else B)
    return cdist(A, B)


def _table(X, D):
    if D is not None:
        return np.asarray(D, float)
    D = _dist(X, X)
    np.fill_diagonal(D, 0.0)
    return D


def k_distance(X, k: int, D=None) -> np.ndarray:
    """Each row's distance to its k-th nearest other row (the row itself not counted).

    🗣️ Plain: for every patient, measure how far you must reach to touch k other patients. In a crowded part of the
    chart the reach is short; out among the stragglers it is long. Sorted from shortest to longest, the reaches make
    the *k-distance curve*: flat while patients sit in crowds, then rising steeply for the stragglers.
    💻 Developer: D = n × n distances; return np.partition(D, k, axis=1)[:, k] (column 0 is the row itself, at 0).
    O(n²·p) time, O(n²) memory.
    🔬 Technical: d_k(x) = the k-th order statistic of {‖x − y‖ : y ≠ x}. With k = min_pts − 1, x is a DBSCAN core
    point at radius eps iff d_k(x) ≤ eps, so the sorted curve gives, at each eps, the share of rows that are core
    (Ester et al. 1996 plot it in descending order). Ties among distances do not change the value.

    Hand-derived: X = [[0], [1], [3], [7]]: k = 1 gives 1, 1, 2, 4; k = 2 gives 3, 2, 3, 6.
    """
    D = _table(X, D)
    return np.partition(D, k, axis=1)[:, k]


def core_points(X, eps: float, min_pts: int = 5, D=None) -> tuple[np.ndarray, np.ndarray]:
    """→ (core mask, neighbourhood counts): a row is a core point when at least min_pts rows, itself included, lie
    within eps of it.

    🗣️ Plain: draw a circle of radius eps round each patient and count the patients inside, the patient included.
    A patient whose circle holds at least min_pts is a *core* patient: they sit in a crowd.
    💻 Developer: counts = (D ≤ eps).sum(1); return counts ≥ min_pts, counts. O(n²) time and memory.
    🔬 Technical: N_eps(x) = {y : ‖x − y‖ ≤ eps}, a closed ball containing x; x is core iff |N_eps(x)| ≥ min_pts,
    equivalently d_{min_pts − 1}(x) ≤ eps (see k_distance). The count is a box-kernel density estimate times
    n·(area of the ball): core means estimated density at least min_pts/(n·area).

    Hand-derived: X = [[0], [1], [2], [10]], eps 1, min_pts 3: counts 2, 3, 2, 1, so only row 1 is core.
    """
    D = _table(X, D)
    counts = (D <= eps).sum(1)
    return counts >= min_pts, counts


def dbscan(X, eps: float, min_pts: int = 5, D=None) -> dict:
    """DBSCAN → dict(labels, core, counts): groups are chains of core points within eps of each other, with the
    non-core rows within eps of a core point attached (border points); every other row is noise, −1.

    🗣️ Plain: a group is a crowd that you can walk through in steps no longer than eps, stepping only on core
    patients (those with at least min_pts patients within eps). A patient who is not core but stands within eps of a
    core patient joins that crowd at its edge (a *border* patient). Anyone else belongs to no group: *noise*. The
    number of groups is not chosen in advance; eps and min_pts decide it.
    💻 Developer: core = counts ≥ min_pts; for i in row order: if i is core and unlabelled, give it a new label and
    push its neighbours on a stack; pop: label it; if it is core, push its unlabelled neighbours. A border point
    takes the label of the first group to reach it (scikit-learn's order, so labels match its DBSCAN exactly).
    O(n²) time with the full table (O(n log n) average with a spatial index), O(n²) memory here.
    🔬 Technical: Ester, Kriegel, Sander and Xu (1996). Clusters are the maximal sets of rows density-connected
    through core points: the connected components of the graph on core points with edges ‖x − y‖ ≤ eps, plus border
    points. Core points and noise are determined by (eps, min_pts) alone; a border point within eps of two clusters
    goes to one of them by processing order. Equivalently, the clusters are the connected components of the level set
    {box-kernel density ≥ min_pts/(n·area)} at bandwidth eps (Hartigan's density-level clusters).

    Hand-derived: X = [[0], [1], [2], [10]], eps 1, min_pts 3: row 1 is core, rows 0 and 2 are border, row 3 is
    noise: labels 0, 0, 0, −1. X = [[0], [0.5], [1], [5], [5.5], [6], [20]], eps 0.6, min_pts 3: labels 0, 0, 0, 1,
    1, 1, −1.
    """
    D = _table(X, D)
    core, counts = core_points(None, eps, min_pts, D)
    nbrs = [np.flatnonzero(row <= eps) for row in D]
    labels = np.full(len(D), -1)
    g = 0
    for i in range(len(D)):
        if labels[i] != -1 or not core[i]:
            continue
        stack = [i]
        while stack:
            j = stack.pop()
            if labels[j] != -1:
                continue
            labels[j] = g
            if core[j]:
                stack.extend(int(v) for v in nbrs[j][::-1] if labels[v] == -1)
        g += 1
    return {"labels": labels, "core": core, "counts": counts}


def dbscan_predict(X_new, X, labels, core, eps: float) -> np.ndarray:
    """Place new rows into a fitted DBSCAN's groups: the label of the nearest core point if it lies within eps, else
    noise (−1). The fitted groups are not changed.

    🗣️ Plain: a new patient joins a group only if they stand within eps of one of its core patients, the same test
    a border patient passed; the nearest such core patient decides which group. A new patient out of reach of every
    core patient is called noise.
    💻 Developer: d = distances from each new row to the core rows; j = argmin; return labels[core][j] where d[j] ≤
    eps, else −1. O(m·c·p) time for m new rows and c core points.
    🔬 Technical: the border-point rule applied out of sample, with the core set and eps frozen; it is the label a
    new row would get as a border point of the fitted clusters, ties between clusters going to the nearer core point.
    It never makes a new row core, so new rows cannot merge clusters or create one.

    Hand-derived: past X = [[0], [1], [2], [10]] fitted at eps 1, min_pts 3 (row 1 core, labels 0, 0, 0, −1): new
    1.5 is 0.5 from the core point → 0; new 2.5 is 1.5 away → −1; new 10 → −1.
    """
    labels, core = np.asarray(labels), np.asarray(core, bool)
    X_new = np.asarray(X_new, float)
    X_new = X_new[:, None] if X_new.ndim == 1 else X_new
    if not core.any():
        return np.full(len(X_new), -1)
    X = np.asarray(X, float)
    d = _dist(X_new, (X[:, None] if X.ndim == 1 else X)[core])
    j = d.argmin(1)
    out = labels[core][j].copy()
    out[d[np.arange(len(d)), j] > eps] = -1
    return out


def knee(values) -> tuple[int, float]:
    """The knee of a curve of values sorted from smallest to largest → (position in the sorted order, value): the
    point farthest below the straight line from the first point to the last, both axes scaled to 0–1.

    🗣️ Plain: sort the values and draw them as a curve that is flat and then shoots up. Join its two ends with a
    straight line; the *knee* is where the curve sags furthest below that line, the bend between flat and steep.
    Read off a k-distance curve, it is a common starting radius for DBSCAN.
    💻 Developer: y = sorted values; x = (0 … m − 1)/(m − 1); ys = (y − y₀)/(y_last − y₀); i = argmax(x − ys);
    return i, y[i]. O(m log m) for the sort.
    🔬 Technical: a chord (Kneedle-style, Satopää et al. 2011) reading of the bend in the sorted k-distance graph of
    Ester et al. (1996), who leave the bend to the eye. On a convex increasing curve it is the point of greatest
    vertical distance below the chord in the scaled axes. It depends on the extremes (the largest value sets the
    scale) and assumes one bend; it is a heuristic, not an estimator of any population quantity.

    Hand-derived: values 1, 1, 1, 2, 10: scaled y 0, 0, 0, 0.1111, 1 against x 0, 0.25, 0.5, 0.75, 1; x − y is
    largest (0.6389) at position 3, value 2.
    """
    y = np.sort(np.asarray(values, float))
    x = np.linspace(0, 1, len(y))
    ys = (y - y[0]) / (y[-1] - y[0]) if y[-1] > y[0] else np.zeros_like(y)
    i = int(np.argmax(x - ys))
    return i, float(y[i])


def optics(X, min_pts: int = 5, D=None) -> dict:
    """OPTICS with no radius limit → dict(order, reachability, core_distance, predecessor), each indexed by row
    except order (rows in processing order). The first row of each connected run has reachability inf.

    🗣️ Plain: instead of fixing one radius, walk through the patients always stepping next to the patient easiest to
    reach from those already visited, and write down how far that step was (its *reachability*), never less than the
    radius the patient you came from needs to touch min_pts patients (its *core distance*). Drawn in walking order,
    the steps make the *reachability plot*: each group is a valley, its depth showing how crowded it is, and the walls
    between valleys show how sparse the gap is. Every DBSCAN radius can be read off the one plot.
    💻 Developer: core = k_distance(X, min_pts − 1); reach = inf; repeat n times: p = the unprocessed row of least
    reach (lowest index on ties, as scikit-learn); mark p processed; for unprocessed q: reach[q] = min(reach[q],
    max(core[p], ‖p − q‖)), recording p as q's predecessor when it improves. O(n²) time and memory here.
    🔬 Technical: Ankerst, Breunig, Kriegel and Sander (1999). core(p) = d_{min_pts − 1}(p); reach(q | p) =
    max(core(p), ‖p − q‖); the order is a Prim-like traversal of the mutual-reachability graph seen from processed
    points. For any eps, cutting the plot at eps gives DBSCAN(eps, min_pts)'s core points and clusters, border points
    aside (see optics_cut). No radius limit is used (max_eps = inf), so every row's core distance is finite.

    Hand-derived: X = [[0], [1], [3], [7]], min_pts 2: core distances 1, 1, 2, 4; order 0, 1, 2, 3; reachability
    inf, 1, 2, 4; predecessors −1, 0, 1, 2.
    """
    D = _table(X, D)
    n = len(D)
    core = np.around(np.partition(D, min_pts - 1, axis=1)[:, min_pts - 1], 15)   # scikit-learn's rounding, for ties
    reach = np.full(n, np.inf)
    pred = np.full(n, -1)
    done = np.zeros(n, bool)
    order = np.empty(n, int)
    for t in range(n):
        open_ = np.flatnonzero(~done)
        p = int(open_[np.argmin(reach[open_])])
        done[p] = True
        order[t] = p
        q = np.flatnonzero(~done)
        if q.size:
            r = np.around(np.maximum(D[p, q], core[p]), 15)
            better = r < reach[q]
            reach[q[better]] = r[better]
            pred[q[better]] = p
    return {"order": order, "reachability": reach, "core_distance": core, "predecessor": pred}


def optics_cut(order, reachability, core_distance, eps: float) -> np.ndarray:
    """The DBSCAN-like clustering read off an OPTICS ordering at radius eps (ExtractDBSCAN-Clustering) → labels by
    row, −1 for noise.

    🗣️ Plain: draw a horizontal line across the reachability plot at height eps. Walking along the plot, a patient
    whose step is above the line starts a new group if they themselves are core at that radius, and is noise if not;
    a patient whose step is below the line joins the group in progress. Each valley under the line is one group.
    💻 Developer: far = reach > eps; near = core ≤ eps; labels[order] = cumsum(far & near in order) − 1; labels[far
    & ~near] = −1. O(n). The same as scikit-learn's cluster_optics_dbscan.
    🔬 Technical: Ankerst et al. (1999), section 4.1: for eps no larger than the OPTICS generating distance (inf
    here) it gives the same core points and the same clusters of core points as DBSCAN(eps, min_pts); a border point
    may go to a different cluster, or be called noise when its own reachability came from a non-core neighbour.

    Hand-derived: order 0, 1, 2, 3, reachability inf, 1, 2, 4, core distances 1, 1, 2, 4 (the optics example): eps
    2.5 gives 0, 0, 0, −1; eps 1.5 gives 0, 0, −1, −1, as DBSCAN(1.5, 2) does.
    """
    order = np.asarray(order)
    reach, core = np.asarray(reachability, float), np.asarray(core_distance, float)
    far, near = reach > eps, core <= eps
    labels = np.zeros(len(order), int)
    labels[order] = np.cumsum(far[order] & near[order]) - 1
    labels[far & ~near] = -1
    return labels


def _mst_prim(M) -> np.ndarray:
    """Minimum spanning tree of a dense symmetric weight table → (n − 1, 3) rows (a, b, weight) in Prim's order."""
    n = len(M)
    in_tree = np.zeros(n, bool)
    in_tree[0] = True
    best, src = M[0].copy(), np.zeros(n, int)
    best[0] = np.inf
    edges = []
    for _ in range(n - 1):
        cand = np.where(in_tree, np.inf, best)
        b = int(np.argmin(cand))
        edges.append((src[b], b, cand[b]))
        in_tree[b] = True
        upd = (~in_tree) & (M[b] < best)
        best[upd], src[upd] = M[b][upd], b
    return np.array(edges, float)


def hdbscan(X, min_cluster_size: int = 5, min_samples: int | None = None, D=None) -> dict:
    """HDBSCAN (excess-of-mass selection, no single-cluster answer) → dict(labels, core_distance, mst, condensed,
    stability, selected, birth, lam_point, min_samples).

    condensed is a list of (parent, child, lambda, size): child < n is a patient leaving parent at lambda = 1/distance;
    child ≥ n is a cluster born at lambda. birth maps each selected cluster to its birth lambda; lam_point is each
    patient's lambda of leaving its last cluster.

    🗣️ Plain: run DBSCAN at every radius at once and keep, for each part of the chart, the radius at which its groups
    last longest. First every patient's distance is "inflated" to at least the radius their circle needs to hold
    min_samples patients, themselves included (so a straggler is far from everyone). Then patients are joined, closest first, into one family tree.
    Reading the tree from one big group down, a split counts only if both sides hold at least min_cluster_size
    patients; smaller pieces just drop out as noise. Each surviving group scores its *stability*: how long its patients
    stay in it as the radius shrinks. The groups kept are the most stable set, so a sparse group and a dense group can
    both be found, each at its own radius.
    💻 Developer: core = k_distance(X, min_samples − 1); M = max(core_a, core_b, d(a, b)) (mutual reachability); T =
    minimum spanning tree of M (Prim, O(n²)); sort its edges, union–find → single-linkage merges; walk the merges from
    the top: a split where both sides have ≥ min_cluster_size makes two clusters born at λ = 1/distance, otherwise the
    small side's patients leave at λ; stability(C) = Σ_{patients in C} (λ_leave − λ_birth(C)); bottom-up keep C if
    stability(C) ≥ Σ its children's best, else pass the children's sum up; the root is never kept. O(n²) time and
    memory here.
    🔬 Technical: Campello, Moulavi and Sander (2013); McInnes, Healy and Astels (2017). d_mreach(a, b) = max(core(a),
    core(b), d(a, b)), core = d_{min_samples − 1}; the single-linkage hierarchy of d_mreach (its MST) is the DBSCAN*
    hierarchy over all radii. Condensing by min_cluster_size and maximising Σ stability over antichains of the
    condensed tree (excess of mass, solved exactly by the bottom-up pass) selects flat clusters at varying density
    levels. A patient gets the label of the selected cluster it falls out of (or of one above that), else −1. Labels
    match scikit-learn's HDBSCAN when no two mutual-reachability distances tie (min_samples 1); with min_samples > 1
    many tie at a core distance, equal-height merges can be ordered differently, and agreement was ARI > 0.98 in the
    tests.

    Hand-derived: X = [[0], [1], [2], [10], [11], [12], [30]], min_cluster_size 3, min_samples 2: core distances 1, 1,
    1, 1, 1, 1, 18; the root loses patient 6 at λ = 1/18, then splits at distance 8 into {0, 1, 2} and {3, 4, 5}, born
    at λ = 0.125, whose patients leave at λ = 1: stability 3 × 0.875 = 2.625 each, against the root's 1/18 + 6 × 0.125
    = 0.8056; labels 0, 0, 0, 1, 1, 1, −1.
    """
    D = _table(X, D)
    n = len(D)
    ms = min_cluster_size if min_samples is None else min_samples
    core = np.partition(D, ms - 1, axis=1)[:, ms - 1]
    M = np.maximum(D, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(M, np.inf)
    mst = _mst_prim(M)
    mst = mst[np.argsort(mst[:, 2], kind="stable")]
    # single-linkage merges by union–find: node n + t is made by merge t
    parent_uf = np.arange(2 * n - 1)
    def find(a):
        while parent_uf[a] != a:
            parent_uf[a] = parent_uf[parent_uf[a]]
            a = parent_uf[a]
        return a
    left, right, height, size = [], [], [], np.ones(2 * n - 1, int)
    for t, (a, b, w) in enumerate(mst):
        ra, rb = find(int(a)), find(int(b))
        parent_uf[ra] = parent_uf[rb] = n + t
        left.append(ra); right.append(rb); height.append(w); size[n + t] = size[ra] + size[rb]
    def leaves(node):
        out, stack = [], [node]
        while stack:
            v = stack.pop()
            if v < n:
                out.append(v)
            else:
                stack += [left[v - n], right[v - n]]
        return out
    lam = lambda d: np.inf if d <= 0 else 1.0 / d  # noqa: E731
    root, next_id = 2 * n - 2, n
    condensed, label_of = [], {root: n}
    stack = [root]
    while stack:
        node = stack.pop()
        if node < n:
            continue
        c, l_ = label_of[node], lam(height[node - n])
        kids = [left[node - n], right[node - n]]
        big = [k for k in kids if size[k] >= min_cluster_size]
        if len(big) == 2:
            for k in kids:
                next_id += 1
                label_of[k] = next_id
                condensed.append((c, next_id, l_, int(size[k])))
                stack.append(k)
        else:
            for k in kids:
                if size[k] >= min_cluster_size:
                    label_of[k] = c
                    stack.append(k)
                else:
                    condensed += [(c, p, l_, 1) for p in leaves(k)]
    # cluster ids: n is the root, then n + 1, … ; stability and excess-of-mass selection
    cond = np.array(condensed, dtype=float)
    par, chi, lv, sz = cond[:, 0].astype(int), cond[:, 1].astype(int), cond[:, 2], cond[:, 3]
    clusters = sorted(set(par.tolist()) | set(chi[chi >= n].tolist()))
    birth = {n: 0.0}
    birth.update({int(c): float(l_) for c, l_ in zip(chi[chi >= n], lv[chi >= n])})
    lv_fin = np.where(np.isinf(lv), np.finfo(float).max, lv)
    stab = {c: 0.0 for c in clusters}
    for p, l_, s in zip(par, lv_fin, sz):
        stab[int(p)] += s * (l_ - birth[int(p)])
    children = {c: chi[(par == c) & (chi >= n)].tolist() for c in clusters}
    best, selected = dict(stab), {c: False for c in clusters}
    for c in sorted(clusters, reverse=True):          # children always have larger ids than their parent
        kids = children[c]
        if not kids:
            selected[c] = True
            continue
        s_kids = sum(best[k] for k in kids)
        if c == n or s_kids > stab[c]:
            best[c] = s_kids
        else:
            selected[c] = True
            stack = list(kids)
            while stack:
                k = stack.pop()
                selected[k] = False
                stack += children[k]
    selected[n] = False
    chosen = [c for c in clusters if selected[c]]
    up = {int(k): int(p) for p, k in zip(par, chi) if k >= n}
    lab_of_cluster = {c: i for i, c in enumerate(chosen)}
    labels, lam_point = np.full(n, -1), np.zeros(n)
    for p, k, l_ in zip(par, chi, lv):
        if k < n:
            lam_point[k] = l_
            c = int(p)
            while c not in lab_of_cluster and c in up:
                c = up[c]
            labels[k] = lab_of_cluster.get(c, -1)
    return {"labels": labels, "core_distance": core, "mst": mst, "condensed": condensed, "stability": stab,
            "selected": chosen, "birth": {lab_of_cluster[c]: birth[c] for c in chosen}, "lam_point": lam_point,
            "min_samples": ms}


def hdbscan_predict(X_new, X, model: dict) -> np.ndarray:
    """Place new rows into a fitted HDBSCAN's groups: the group of the nearest past row in mutual-reachability
    distance, if the new row would have joined it while that group existed; else noise (−1).

    🗣️ Plain: inflate the new patient's distances as the method inflated everyone's (to at least the radius they need
    to touch min_samples − 1 past patients), find the past patient nearest on those inflated distances, and join their
    group, but only if that distance is shorter than the radius at which the group was born. A new patient too far
    out to have been in the group at any radius it existed is noise.
    💻 Developer: d = distances to past rows; core_new = (min_samples − 1)-th smallest d; m = max(core_new,
    core_past, d); j = argmin m; label = labels[j] if labels[j] ≥ 0 and m_j < 1/birth[labels[j]] else −1. O(m·n·p).
    🔬 Technical: in the spirit of McInnes's approximate_predict (hdbscan library): the new point's λ = 1/m_j is
    compared with the birth λ of its neighbour's selected cluster; the tree is not refitted. min_samples − 1 past
    neighbours stand in for min_samples including the point itself.

    Hand-derived: fitted on [[0], [1], [2], [10], [11], [12], [30]] (min_cluster_size 3, min_samples 2; groups born at
    distance 8): new 1.5 → core 0.5, nearest past row 1 at max(0.5, 1, 0.5) = 1 < 8 → 0; new 19 → 7 < 8 → 1; new 20 →
    8, not < 8 → −1.
    """
    X = np.asarray(X, float)
    d = _dist(X_new, X)
    k = model["min_samples"] - 1
    core_new = np.partition(d, k - 1, axis=1)[:, k - 1] if k >= 1 else np.zeros(len(d))
    m = np.maximum(d, np.maximum(core_new[:, None], np.asarray(model["core_distance"])[None, :]))
    j = m.argmin(1)
    lab = np.asarray(model["labels"])[j]
    out = np.full(len(d), -1)
    for i, (g, mj) in enumerate(zip(lab, m[np.arange(len(d)), j])):
        if g >= 0 and mj < 1.0 / model["birth"][int(g)]:
            out[i] = g
    return out


def mean_shift(X, bandwidth: float, max_iter: int = 300, cluster_all: bool = True) -> dict:
    """Flat-kernel mean shift with every row as a seed → dict(labels, modes, intensity, n_iter).

    🗣️ Plain: put a circle of radius *bandwidth* on each patient and move it to the average position of the
    patients inside it; repeat until it stops moving. Each circle climbs to a local crowd's centre, a *mode* of the
    density. Circles that finish within one bandwidth of each other are one mode; each patient joins the nearest
    mode. Unlike DBSCAN it gives a group to every patient unless told not to (cluster_all False: patients farther than
    one bandwidth from every mode become noise).
    💻 Developer: C = X (all seeds); loop: W = (dist(C, X) ≤ h); C_new = W @ X / W.sum(1); stop a seed when it moves ≤
    10⁻³·h or after max_iter; modes sorted by count inside the final circle (then by coordinates), each removing those
    within h; labels = nearest mode. O(n²·iterations) time here, O(n²) memory. Matches scikit-learn's MeanShift.
    🔬 Technical: Fukunaga and Hostetler (1975); Comaniciu and Meer (2002). With the flat kernel the update is the
    sample mean over the ball, a gradient-ascent step on the Epanechnikov kernel density estimate (the flat kernel's
    shadow), so seeds converge to its stationary points (Cheng 1995). Groups are basins of attraction of modes: one
    group per peak, so a long ridge of even density can split into several and two peaks joined by a saddle cannot
    merge.

    Hand-derived: X = [[0], [1], [2], [10], [11]], bandwidth 1.5: seeds 0, 1, 2 climb to 1 (three inside), seeds 10,
    11 to 10.5 (two inside); labels 0, 0, 0, 1, 1.
    """
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    C = X.copy()
    active, n_iter, count = np.ones(len(X), bool), np.zeros(len(X), int), np.zeros(len(X), int)
    while active.any():
        idx = np.flatnonzero(active)
        W = _dist(C[idx], X) <= bandwidth
        k = W.sum(1)
        new = np.where(k[:, None] > 0, (W.astype(float) @ X) / np.maximum(k, 1)[:, None], C[idx])
        stop = (k == 0) | (np.linalg.norm(new - C[idx], axis=1) <= 1e-3 * bandwidth) | (n_iter[idx] == max_iter)
        C[idx], count[idx] = new, k                     # the count is taken around the mean before the last step
        n_iter[idx[~stop]] += 1
        active[idx[stop]] = False
    uniq = {tuple(c): int(k) for c, k in zip(C, count) if k > 0}
    cand = sorted(uniq.items(), key=lambda t: (t[1], t[0]), reverse=True)
    centres, inten = np.array([c for c, _ in cand]), np.array([k for _, k in cand])
    keep = np.ones(len(centres), bool)
    for i in range(len(centres)):
        if keep[i]:
            near = _dist(centres[i:i + 1], centres)[0] <= bandwidth
            near[i] = False
            keep[near] = False
    modes, inten = centres[keep], inten[keep]
    d = _dist(X, modes)
    labels = d.argmin(1)
    if not cluster_all:
        labels[d.min(1) > bandwidth] = -1
    return {"labels": labels, "modes": modes, "intensity": inten, "n_iter": n_iter, "bandwidth": bandwidth,
            "cluster_all": cluster_all}


def mean_shift_predict(X_new, model: dict) -> np.ndarray:
    """Place new rows by a fitted mean shift: the nearest mode, or noise (−1) when the model was fitted with
    cluster_all False and the nearest mode is farther than one bandwidth.

    🗣️ Plain: a new patient joins the group of the nearest crowd centre found on the past patients. With every
    patient given a group (the default) no one is ever called noise, however far out.
    💻 Developer: d = distances to model['modes']; labels = argmin; −1 where min d > bandwidth if not cluster_all.
    O(m·k·p) for m rows and k modes. scikit-learn's MeanShift.predict, plus the noise rule.
    🔬 Technical: the nearest-mode (Voronoi) rule, not the basin of attraction: a new point is not itself shifted, so
    on a curved density it can be given the mode its own climb would not reach. The modes are not refitted.

    Hand-derived: modes 1 and 10.5 (the mean_shift example, bandwidth 1.5): new 4 → 0 (3 < 6.5); new 7 → 1 (3.5 <
    6); with cluster_all False, new 4 → −1 (3 > 1.5).
    """
    d = _dist(X_new, model["modes"])
    labels = d.argmin(1)
    if not model.get("cluster_all", True):
        labels[d.min(1) > model["bandwidth"]] = -1
    return labels
