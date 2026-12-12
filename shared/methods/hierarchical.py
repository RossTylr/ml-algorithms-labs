"""shared.methods.hierarchical — agglomerative clustering from scratch (module 07, Clustering, 02): the four linkages
(single, complete, average, Ward) through the Lance–Williams update and the nearest-neighbour chain, the cophenetic
distance and correlation, four ways of cutting the tree (into k groups, at a height, at the largest jump in merge
height, by the inconsistency coefficient), placing new patients into the groups of a cut tree by the linkage's own
rule, and BIRCH's clustering-feature tree for when the full distance table does not fit.

Distances are Euclidean on whatever columns are passed: nothing here rescales. A tree is returned as a SciPy-style
linkage matrix Z, (n − 1) × 4: row t merges clusters Z[t, 0] < Z[t, 1] at height Z[t, 2] into a cluster of Z[t, 3]
patients, which takes the id n + t (patients are 0 … n − 1). Heights follow SciPy, so Ward's height is
√(2·n_a·n_b/(n_a + n_b))·‖mean_a − mean_b‖, the square root of twice the rise in within-group sum of squares."""
from __future__ import annotations

import numpy as np

__all__ = ["lance_williams", "agglomerate", "cophenetic_matrix", "cophenetic_correlation", "cut_k", "cut_height",
           "jump_cut", "inconsistency", "cut_inconsistent", "assign_linkage", "cf_summary", "birch", "birch_predict"]

METHODS = ("single", "complete", "average", "ward")


def _dist(A, B) -> np.ndarray:
    """(len(A), len(B)) Euclidean distances, squared terms clipped at 0 against rounding."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    D = (A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None, :]
    return np.sqrt(np.maximum(D, 0.0))


def _2d(X) -> np.ndarray:
    X = np.asarray(X, float)
    return X[:, None] if X.ndim == 1 else X


def lance_williams(d_ki, d_kj, d_ij, n_i, n_j, n_k, method: str = "ward"):
    """The distance from cluster k to the cluster made by merging i and j, from the three old distances and sizes.

    🗣️ Plain: once two groups join, nobody re-measures every patient: the distance from each other group to the new,
    bigger group is worked out from the two distances it had to the old groups. *Single* linkage keeps the nearer of
    the two (groups are as close as their closest pair of patients); *complete* keeps the farther (as close as their
    farthest pair); *average* takes the size-weighted mean (the average over all pairs); *Ward* charges how much the
    total spread of patients around their group centres would rise if k joined too.
    💻 Developer: single min(d_ki, d_kj); complete max(d_ki, d_kj); average (n_i·d_ki + n_j·d_kj)/(n_i + n_j); Ward
    √(((n_i + n_k)·d_ki² + (n_j + n_k)·d_kj² − n_k·d_ij²)/(n_i + n_j + n_k)). Vectorised over k. O(1) per k.
    🔬 Technical: Lance and Williams (1967): d(k, i∪j) = α_i d_ki + α_j d_kj + β d_ij + γ|d_ki − d_kj|, with
    (½, ½, 0, −½) single, (½, ½, 0, ½) complete, (n_i/(n_i+n_j), n_j/(n_i+n_j), 0, 0) average, and Ward in squared
    distances with α_i = (n_i+n_k)/N, α_j = (n_j+n_k)/N, β = −n_k/N, γ = 0, N = n_i+n_j+n_k. All four are reducible:
    if d_ij ≤ min(d_ki, d_kj), then d(k, i∪j) ≥ min(d_ki, d_kj). The premise is needed (Ward on singletons at −1, 0, 1:
    merging −1 and 1 puts 0 at distance 0); it holds whenever i and j are the closest pair or reciprocal nearest
    neighbours, so merge heights never fall and the nearest-neighbour chain is exact.

    Hand-derived: points 0, 1 merge (d_ij = 1); k = 3 sits at d_ki = 3, d_kj = 2: single 2, complete 3, average 2.5,
    Ward √((2·9 + 2·4 − 1)/3) = √(25/3) = 2.886751.
    """
    d_ki, d_kj = np.asarray(d_ki, float), np.asarray(d_kj, float)
    n_k = np.asarray(n_k, float)
    if method == "single":
        return np.minimum(d_ki, d_kj)
    if method == "complete":
        return np.maximum(d_ki, d_kj)
    if method == "average":
        return (n_i * d_ki + n_j * d_kj) / (n_i + n_j)
    if method == "ward":
        with np.errstate(invalid="ignore"):
            v = ((n_i + n_k) * d_ki ** 2 + (n_j + n_k) * d_kj ** 2 - n_k * d_ij ** 2) / (n_i + n_j + n_k)
        return np.sqrt(np.maximum(v, 0.0))
    raise ValueError(f"method must be one of {METHODS}")


def agglomerate(X, method: str = "ward", sizes=None) -> np.ndarray:
    """Agglomerative (bottom-up) clustering → the linkage matrix Z, SciPy's layout and heights.

    🗣️ Plain: start with every patient as a group of one. Find the two groups closest together and join them; write
    down how far apart they were (the merge *height*). Repeat until one group holds everyone. The record of joins,
    drawn as a tree (a *dendrogram*), holds every grouping from n groups down to one; the *linkage* (see
    lance_williams) says what "closest" means between groups.
    💻 Developer: D = n × n distances (Ward with sizes: scaled by √(2·s_i·s_j/(s_i + s_j))); nearest-neighbour chain:
    grow a chain a → nearest(a) → … until two clusters are each other's nearest, merge them, update one row and
    column of D by lance_williams, keep the rest of the chain; finally sort the n − 1 merges by height and relabel.
    O(n²) time, O(n²) memory (the full table: 8·n² bytes, 80 MB at 3,200 patients, 80 GB at 100,000).
    🔬 Technical: for a reducible linkage, reciprocal nearest neighbours can be merged in any order and give the same
    tree as the greedy closest-pair algorithm (Murtagh 1983; Müllner 2011), with ties aside. With sizes, row i is
    a cluster of s_i patients summarised by its mean; this is exact for Ward only (Ward's distance depends on the
    clusters only through sizes and means), and Z[:, 3] then sums the sizes.

    Hand-derived: X = [[0], [1], [3], [7]]: single merges heights 1, 2, 4; complete 1, 3, 7; average 1, 2.5,
    5.666667; Ward 1, 2.886751 ({0, 1} with 3), 6.940221 (√(2·3/4)·(7 − 4/3)).
    """
    X = _2d(X)
    n = len(X)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if sizes is not None and method != "ward":
        raise ValueError("sizes are exact for Ward only")
    s = np.ones(n) if sizes is None else np.asarray(sizes, float).copy()
    D = _dist(X, X)
    if sizes is not None:
        D *= np.sqrt(2 * s[:, None] * s[None, :] / (s[:, None] + s[None, :]))
    np.fill_diagonal(D, np.inf)
    active = np.ones(n, bool)
    merges, chain = [], []
    while len(merges) < n - 1:
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        a = chain[-1]
        b = int(np.argmin(D[a]))
        if len(chain) > 1 and D[a, chain[-2]] <= D[a, b]:
            b = chain[-2]
        if len(chain) > 1 and b == chain[-2]:
            chain.pop()
            chain.pop()
            i, j = min(a, b), max(a, b)
            h = D[i, j]
            new = lance_williams(D[i], D[j], h, s[i], s[j], s, method)
            new[~active] = np.inf
            new[[i, j]] = np.inf
            D[i, :] = new
            D[:, i] = new
            D[j, :] = np.inf
            D[:, j] = np.inf
            active[j] = False
            merges.append((i, j, h, s[i] + s[j]))
            s[i] += s[j]
        else:
            chain.append(b)
    order = np.argsort([m[2] for m in merges], kind="stable")
    parent, cid = np.arange(n), np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    Z = np.empty((n - 1, 4))
    for t, m in enumerate(order):
        i, j, h, size = merges[m]
        ri, rj = find(i), find(j)
        Z[t] = (*sorted((cid[ri], cid[rj])), h, size)
        parent[rj] = ri
        cid[ri] = n + t
    return Z


def _members(Z, n=None):
    """Yield (row t, members of left child, members of right child) in merge order; n patients (default len(Z) + 1)."""
    n = len(Z) + 1 if n is None else n
    mem = {i: [i] for i in range(n)}
    for t, (a, b, _, _) in enumerate(Z):
        ma, mb = mem.pop(int(a)), mem.pop(int(b))
        yield t, ma, mb
        mem[n + t] = ma + mb


def cophenetic_matrix(Z) -> np.ndarray:
    """The n × n cophenetic distances: for each pair of patients, the height at which the tree first puts them in
    the same group.

    🗣️ Plain: read two patients' distance off the tree instead of off their markers: follow both up the dendrogram
    until their branches meet, and take the height of that join. Patients joined early are close in the tree; any two
    patients from groups that only join at the top are as far apart as the tree allows.
    💻 Developer: for each merge t, C[members(left), members(right)] = Z[t, 2]. O(n²) time and memory.
    🔬 Technical: the cophenetic distance is an ultrametric, c(x, z) ≤ max(c(x, y), c(y, z)), when heights never fall
    (true of the four reducible linkages). It is the distance the tree implies; the tree is a faithful summary only
    insofar as it tracks the original distances.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage: c(0, 1) = 1; c(0, 3) = c(1, 3) = 2; every pair with
    7 is 4.
    """
    n = len(Z) + 1
    C = np.zeros((n, n))
    for t, ma, mb in _members(Z):
        C[np.ix_(ma, mb)] = Z[t, 2]
        C[np.ix_(mb, ma)] = Z[t, 2]
    return C


def cophenetic_correlation(X, Z) -> float:
    """Pearson correlation, over all pairs of patients, between their distance on the markers and their cophenetic
    distance in the tree.

    🗣️ Plain: how faithfully the tree keeps the original distances: 1 if pairs far apart on the markers are always
    far apart in the tree, and in proportion; lower when the tree squashes or stretches distances. It says how good
    the drawing is, not whether the groups are right.
    💻 Developer: d = upper triangle of the distance table; c = upper triangle of cophenetic_matrix(Z); return
    corrcoef(d, c). O(n²) time and memory.
    🔬 Technical: Sokal and Rohlf (1962), r(d, c) over the n(n − 1)/2 pairs. Average linkage (UPGMA) tends to give
    the highest value because each merge height is the mean of the distances it summarises; no linkage maximises r
    exactly, and r does not measure agreement with any generating grouping.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage: d = 1, 3, 7, 2, 6, 4 and c = 1, 2, 4, 2, 4, 4 over
    the pairs (0,1), (0,3), (0,7), (1,3), (1,7), (3,7): r = 13.8333/√(26.8333·8.8333) = 0.898519.
    """
    X = _2d(X)
    iu = np.triu_indices(len(X), 1)
    return float(np.corrcoef(_dist(X, X)[iu], cophenetic_matrix(Z)[iu])[0, 1])


def _labels_from(Z, n_apply: int) -> np.ndarray:
    """Labels after applying the first n_apply merges, numbered 0, 1, … in order of first appearance."""
    n = len(Z) + 1
    lab = np.arange(n)
    for t, ma, mb in _members(Z[:n_apply], n):
        lab[mb] = lab[ma[0]]
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    rank = np.argsort(np.argsort(first))
    return rank[inv]


def cut_k(Z, k: int) -> np.ndarray:
    """Cut the tree into k groups: undo its last k − 1 merges → one label per patient, 0 … k − 1.

    🗣️ Plain: slide a ruler down the dendrogram until it crosses exactly k branches; the patients hanging below each
    branch are one group.
    💻 Developer: apply the first n − k merges (union of members); number groups by first appearance. O(n²) worst
    case here (member lists), O(n·α(n)) with union-find.
    🔬 Technical: the k-group partition of the nested sequence the tree encodes; with monotone heights it is the cut
    at any height in [Z[n − k − 1, 2], Z[n − k, 2]). Every k from 1 to n gives a partition, and each refines the next.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage: k = 2 gives 0, 0, 0, 1; k = 3 gives 0, 0, 1, 2.
    """
    n = len(Z) + 1
    if not 1 <= k <= n:
        raise ValueError("k must be between 1 and n")
    return _labels_from(Z, n - k)


def cut_height(Z, h: float) -> np.ndarray:
    """Cut the tree at height h: keep every merge at or below h → one label per patient.

    🗣️ Plain: draw a horizontal line across the dendrogram at a chosen height; every branch it crosses is a group.
    Patients whose groups joined below the line are together.
    💻 Developer: apply merges with Z[t, 2] ≤ h. O(n²) worst case here.
    🔬 Technical: the partition {x ~ y iff c(x, y) ≤ h}, an equivalence relation because c is an ultrametric
    (SciPy's fcluster criterion 'distance'). The number of groups is set by h, not chosen.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage: h = 1.5 gives 0, 0, 1, 2; h = 3 gives 0, 0, 0, 1.
    """
    return _labels_from(Z, int((np.asarray(Z)[:, 2] <= h).sum()))


def jump_cut(Z, kmax: int = 10) -> tuple[int, float, np.ndarray]:
    """The number of groups at the largest jump in merge height → (k, cut height midway across the jump, jumps for
    k = 2 … kmax).

    🗣️ Plain: on a dendrogram, long bare branches mean groups that stayed apart for a long way before joining. Cut
    across the longest such stretch: the k where the next merge would have to bridge the biggest rise in height.
    💻 Developer: h = Z[:, 2] (ascending); jump(k) = h[n − k] − h[n − k − 1] for k = 2 … kmax; k̂ = argmax; cut at the
    midpoint. O(n).
    🔬 Technical: a heuristic with no model behind it; it compares raw height differences, so it favours the top of
    the tree, where heights are largest (most of all under Ward, whose heights grow with group size). It answers
    "where is the clearest level", not "how many groups are there"; in nested data both a coarse and a fine level
    can be real.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage, heights 1, 2, 4, kmax = 3: jump(2) = 4 − 2 = 2,
    jump(3) = 2 − 1 = 1, so k = 2, cut at 3.
    """
    h = np.asarray(Z)[:, 2]
    n = len(h) + 1
    ks = np.arange(2, min(kmax, n - 1) + 1)
    jumps = np.array([h[n - k] - h[n - k - 1] for k in ks])
    k = int(ks[np.argmax(jumps)])
    return k, float((h[n - k] + h[n - k - 1]) / 2), jumps


def inconsistency(Z, depth: int = 2) -> np.ndarray:
    """SciPy's inconsistency table → (n − 1) × 4: for each merge, the mean and standard deviation of the heights of
    the merges within `depth` levels below it (itself included), how many there were, and its coefficient.

    🗣️ Plain: a join is *inconsistent* when it is much higher than the joins just beneath it: two tight groups
    bridged by a long stretch. The coefficient says how many standard deviations (a measure of spread) its height
    sits above the average of the heights near it.
    💻 Developer: for row t, gather heights of row t and its non-singleton descendants up to depth − 1 levels down;
    R[t] = (mean, sd with n − 1, count, (h − mean)/sd or 0 when sd = 0). O(n·2^depth).
    🔬 Technical: Jain and Dubes (1988), as in SciPy's `inconsistent`. With depth 2 at most three heights enter, so
    the coefficient cannot exceed 2/√3 = 1.1547; a cut threshold above that keeps every patient together.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage, depth 2: the top merge (4) and its child (2) give mean
    3, sd 1.414214, count 2, coefficient 0.707107; the first merge has count 1 and coefficient 0.
    """
    Z = np.asarray(Z)
    n = len(Z) + 1
    R = np.zeros((n - 1, 4))
    for t in range(n - 1):
        hs, frontier = [], [t]
        for _ in range(depth):
            nxt = []
            for u in frontier:
                hs.append(Z[u, 2])
                nxt += [int(c) - n for c in Z[u, :2] if c >= n]
            frontier = nxt
        hs = np.array(hs)
        sd = hs.std(ddof=1) if len(hs) > 1 else 0.0
        R[t] = hs.mean(), sd, len(hs), ((Z[t, 2] - hs.mean()) / sd if sd > 0 else 0.0)
    return R


def cut_inconsistent(Z, t: float = 1.0, depth: int = 2) -> np.ndarray:
    """Cut the tree wherever a merge, or any merge beneath it, is more inconsistent than t → one label per patient.

    🗣️ Plain: walk down from the top of the tree; keep a branch whole only if no join inside it is more inconsistent
    (see inconsistency) than the threshold; otherwise split it and look at its two halves.
    💻 Developer: M[u] = max coefficient over merge u and every merge below it; from the root, a node with M ≤ t is
    one group, else recurse into its children; a lone patient is a group. O(n·2^depth) for the table, O(n) after.
    🔬 Technical: SciPy's fcluster criterion 'inconsistent' (via maxinconsts); the number of groups is an output of t
    and depth, and t has no scale-free default.

    Hand-derived: X = [[0], [1], [3], [7]] under single linkage, depth 2: coefficients 0, 0.707107, 0.707107, so
    t = 0.8 keeps one group and t = 0.5 splits into 0, 0, 1, 2.
    """
    Z = np.asarray(Z)
    n = len(Z) + 1
    coef = inconsistency(Z, depth)[:, 3]
    M = coef.copy()
    for u in range(n - 1):
        for c in Z[u, :2]:
            if c >= n:
                M[u] = max(M[u], M[int(c) - n])
    lab, g, stack = np.empty(n, int), 0, [2 * n - 2]
    leaves = {}
    for u, ma, mb in _members(Z):
        leaves[n + u] = ma + mb
    while stack:
        node = stack.pop()
        if node < n:
            lab[node], g = g, g + 1
        elif M[node - n] <= t:
            lab[leaves[node]], g = g, g + 1
        else:
            stack += [int(Z[node - n, 1]), int(Z[node - n, 0])]
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inv]


def assign_linkage(X_new, X_past, labels, method: str = "ward", chunk: int = 2000) -> np.ndarray:
    """Place new patients into the groups of a cut tree by the linkage's own rule: each joins the group it would
    merge with first if it were one more patient in the tree.

    🗣️ Plain: a tree has no rule for patients it has not seen, so ask the linkage: under single linkage a new patient
    joins the group of their nearest past patient; under complete, the group whose farthest member is nearest; under
    average, the group nearest on average; under Ward, the group whose spread would rise least if they joined.
    💻 Developer: D = distances new × past (in chunks); per group g: single min, complete max, average mean of D over
    g's columns; Ward n_g/(n_g + 1)·‖x − mean_g‖²; label = argmin over g. O(m·n·p) time, O(chunk·n) memory.
    🔬 Technical: the Lance–Williams distance from the singleton {x} to each group of the cut, minimised. It is a
    nearest-neighbour rule for single, a nearest-centroid rule weighted by n_g/(n_g + 1) for Ward; it does not refit
    the tree, and every new patient gets a group, however far from all of them.

    Hand-derived: past [[0], [1], [10]] in groups 0, 0, 1; new patient at 6: single → group 1 (4 < 5), complete →
    group 1 (4 < 6), average → group 1 (4 < 5.5), Ward → group 1 (½·4² = 8 < ⅔·5.5² = 20.17). At 5.2 they split:
    single 0 (4.2 < 4.8), complete 1 (4.8 < 5.2), average 0 (4.7 < 4.8), Ward 1 (½·4.8² = 11.52 < ⅔·4.7² = 14.73).
    """
    Xn, Xp = _2d(X_new), _2d(X_past)
    labels = np.asarray(labels)
    groups = np.unique(labels)
    out = np.empty(len(Xn), dtype=labels.dtype)
    for s0 in range(0, len(Xn), chunk):
        A = Xn[s0:s0 + chunk]
        if method == "ward":
            S = np.column_stack([(labels == g).sum() / ((labels == g).sum() + 1)
                                 * _dist(A, Xp[labels == g].mean(0, keepdims=True))[:, 0] ** 2 for g in groups])
        else:
            D = _dist(A, Xp)
            f = {"single": np.min, "complete": np.max, "average": np.mean}[method]
            S = np.column_stack([f(D[:, labels == g], axis=1) for g in groups])
        out[s0:s0 + chunk] = groups[S.argmin(1)]
    return out


def cf_summary(X) -> tuple[float, np.ndarray, float, np.ndarray, float]:
    """BIRCH's clustering feature of a set of patients → (N, LS, SS, centroid, radius).

    🗣️ Plain: instead of keeping every patient, keep three running totals for a tight bunch of them: how many (N),
    the sum of their marker values (LS), and the sum of their squared values (SS). From these alone you get the
    bunch's centre and how spread out it is (its *radius*), and two bunches merge by adding their totals.
    💻 Developer: N = len(X); LS = X.sum(0); SS = (X²).sum(); centroid = LS/N; radius = √(max(SS/N − ‖centroid‖², 0)).
    O(n·p); the summary itself is O(p) memory however many patients it holds.
    🔬 Technical: Zhang, Ramakrishnan and Livny (1996): CF = (N, LS, SS) is additive, CF(A ∪ B) = CF(A) + CF(B); the
    radius R = √(Σ‖x − x̄‖²/N) is the root-mean-square distance to the centroid, as in scikit-learn's Birch.

    Hand-derived: X = [[0], [0.2]]: N = 2, LS = 0.2, SS = 0.04, centroid 0.1, radius √(0.02 − 0.01) = 0.1.
    """
    X = _2d(X)
    N, LS, SS = float(len(X)), X.sum(0), float((X * X).sum())
    c = LS / N
    return N, LS, SS, c, float(np.sqrt(max(SS / N - c @ c, 0.0)))


class _Node:
    def __init__(self, leaf: bool, p: int):
        self.leaf, self.N, self.LS, self.SS, self.kids = leaf, np.zeros(0), np.zeros((0, p)), np.zeros(0), []

    def add(self, N, LS, SS, kid=None):
        self.N, self.LS, self.SS = np.append(self.N, N), np.vstack([self.LS, LS]), np.append(self.SS, SS)
        if not self.leaf:
            self.kids.append(kid)

    def take(self, idx, other):
        for i in idx:
            other.add(self.N[i], self.LS[i], self.SS[i], None if self.leaf else self.kids[i])


def _split(node, p):
    C = node.LS / node.N[:, None]
    D = _dist(C, C)
    i, j = np.unravel_index(np.argmax(D), D.shape)
    near_i = D[i] <= D[j]
    near_i[i], near_i[j] = True, False
    a, b = _Node(node.leaf, p), _Node(node.leaf, p)
    node.take(np.flatnonzero(near_i), a)
    node.take(np.flatnonzero(~near_i), b)
    return a, b


def _insert(node, x, xx, T, B, p):
    if node.leaf:
        if len(node.N):
            j = int(np.argmin(_dist(x[None], node.LS / node.N[:, None])[0]))
            N, LS, SS = node.N[j] + 1, node.LS[j] + x, node.SS[j] + xx
            if np.sqrt(max(SS / N - (LS / N) @ (LS / N), 0.0)) <= T:
                node.N[j], node.LS[j], node.SS[j] = N, LS, SS
                return None
        node.add(1.0, x, xx)
    else:
        j = int(np.argmin(_dist(x[None], node.LS / node.N[:, None])[0]))
        node.N[j] += 1
        node.LS[j] += x
        node.SS[j] += xx
        res = _insert(node.kids[j], x, xx, T, B, p)
        if res is not None:
            keep = [i for i in range(len(node.N)) if i != j]
            old = _Node(False, p)
            node.take(keep, old)
            node.N, node.LS, node.SS, node.kids = old.N, old.LS, old.SS, old.kids
            for half in res:
                node.add(half.N.sum(), half.LS.sum(0), half.SS.sum(), half)
    return _split(node, p) if len(node.N) > B else None


def _leaves(node):
    if node.leaf:
        return [node]
    return [lf for k in node.kids for lf in _leaves(k)]


def birch(X, threshold: float = 0.5, branching: int = 50, n_clusters: int | None = None) -> dict:
    """BIRCH: one pass through the patients builds a tree of clustering features; its leaf entries (subclusters)
    are then grouped by Ward agglomeration → dict(centroids, N, radius, sub_labels, n_sub, sub, labels): sub is each
    patient's nearest subcluster, labels its group.

    🗣️ Plain: read the patients one at a time. Each joins the nearest existing bunch if the bunch stays tight enough
    (its radius at most the *threshold*); otherwise it starts a new bunch. Bunches are kept only as running totals
    (see cf_summary) and filed in a tree so the nearest one is quick to find. At the end the full hierarchical
    method runs on the bunches, not the patients, so memory no longer grows with the square of the patient count.
    💻 Developer: for x in X: descend to the child with the nearest centroid; at a leaf, absorb into the nearest
    entry if the merged radius ≤ threshold, else add an entry; a node with more than `branching` entries splits
    around its two farthest entries, upward to the root. Then Z = agglomerate(centroids, 'ward', sizes=N);
    sub_labels = cut_k(Z, n_clusters); each patient takes its nearest subcluster's label. O(n·branching·depth) time
    for the pass, memory O(number of subclusters), not O(n²).
    🔬 Technical: Zhang, Ramakrishnan and Livny (1996), phases 1 and 3, without the rebuilding of phase 2 or the
    refinement of phase 4. The subclusters depend on the order the patients arrive and on the threshold: a subcluster
    wider than the gap between two true groups can hold patients of both, and no later step can separate them. Ward
    on (centroid, N) is exact Ward on the subclusters (scikit-learn's Birch ignores N in its global step).

    Hand-derived: X = [[0], [0.2], [5], [5.2]], threshold 0.5: two subclusters, N = 2 and 2, centroids 0.1 and 5.1,
    radius 0.1 each; sub is 0, 0, 1, 1, and with n_clusters = 2 the labels are 0, 0, 1, 1.
    """
    X = _2d(X)
    p = X.shape[1]
    root = _Node(True, p)
    for x in X:
        res = _insert(root, x, float(x @ x), threshold, branching, p)
        if res is not None:
            root = _Node(False, p)
            for half in res:
                root.add(half.N.sum(), half.LS.sum(0), half.SS.sum(), half)
    lv = _leaves(root)
    N = np.concatenate([lf.N for lf in lv])
    LS = np.vstack([lf.LS for lf in lv])
    SS = np.concatenate([lf.SS for lf in lv])
    C = LS / N[:, None]
    rad = np.sqrt(np.maximum(SS / N - (C * C).sum(1), 0.0))
    if n_clusters is None:
        sub = np.arange(len(N))
    else:
        sub = cut_k(agglomerate(C, "ward", sizes=N), n_clusters) if len(N) > n_clusters else np.arange(len(N))
    model = {"centroids": C, "N": N, "radius": rad, "sub_labels": sub, "n_sub": len(N)}
    model["sub"] = birch_predict({"centroids": C, "sub_labels": np.arange(len(N))}, X)
    model["labels"] = np.asarray(sub)[model["sub"]]
    return model


def birch_predict(model, X_new, chunk: int = 20000) -> np.ndarray:
    """Labels for patients from a fitted birch() model: each takes the label of its nearest subcluster centroid.

    🗣️ Plain: a new patient is matched to the closest bunch from the one pass, and gets that bunch's group.
    💻 Developer: argmin over centroids of the distance, in chunks; return sub_labels[nearest]. O(m·s·p) for s
    subclusters.
    🔬 Technical: a nearest-centroid rule over the subclusters, as scikit-learn's Birch.predict; patients far from
    every subcluster still get a label.

    Hand-derived: the model of birch([[0], [0.2], [5], [5.2]], 0.5, n_clusters=2) puts 1 in group 0 and 4 in group 1.
    """
    Xn = _2d(X_new)
    out = np.empty(len(Xn), int)
    for s0 in range(0, len(Xn), chunk):
        out[s0:s0 + chunk] = _dist(Xn[s0:s0 + chunk], model["centroids"]).argmin(1)
    return np.asarray(model["sub_labels"])[out]
