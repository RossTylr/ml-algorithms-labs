"""shared.methods.vectorsearch — nearest-neighbour search over an index of vectors, exact and approximate, from scratch
(module 32, Clinical Language Models, 32.04.01): exact search by brute force, the hierarchical navigable small world
graph (HNSW; Malkov and Yashunin 2020), recall against exact search with ties, and which entries a graph can reach.

Conventions. An index is X (N, d), one row per passage, in the order the rows were added; queries are Q (n, d).
Distance is squared Euclidean, d(q, x) = ‖q − x‖²; on rows of length 1 it is 2 − 2·cos(q, x), so the nearest by
distance are the nearest by cosine. A distance computation is one evaluation of d for one pair of vectors: the unit
both searches are costed in. Exact search makes N per query; an HNSW search makes as many as it counts. Where two
candidates are equally far, the lower row number comes first.

The graph. Each entry has a top layer ℓ, drawn once as ⌊−ln(1 − U)·m_L⌋ with U uniform on [0, 1) and m_L = 1/ln M, so
a share of about 1/M of entries reach layer 1, 1/M² layer 2, and so on. Layer 0 holds every entry, with up to 2M links
each; a layer above holds only the entries whose top is at or above it, with up to M links each. A link runs one way,
from an entry to a neighbour. A new entry links to up to M earlier ones on each of its layers and each of those links
back; a list that would overflow is cut back by the same heuristic that chose the links. The details follow hnswlib,
the authors' library: the search on each lower layer starts from the nearest entry found on the layer above, and a
candidate list shorter than the number of links wanted is kept whole.

Randomness. hnsw_levels draws the top layers from one numpy Generator(seed) in row order; nothing else is random, so
a seed and the row order fix the graph. The build and search loops are compiled with numba when it is installed
(nogil, so builds run side by side in threads); otherwise the same Python runs, hundreds of times slower, with the
same numbers."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order

__all__ = ["exact_search", "knn_recall", "hnsw_levels", "hnsw_build", "hnsw_search", "hnsw_edges", "hnsw_reachable"]

SEED = 42


def _make(jit):
    """The build and search loops, written once; jit is numba's njit, or the identity for plain Python."""

    @jit
    def sqd(X, i, q):
        s = 0.0
        for t in range(X.shape[1]):
            u = X[i, t] - q[t]
            s += u * u
        return s

    @jit
    def record(tr, tl, layer, src, e, d):
        if tl[0] < tr.shape[0]:
            tr[tl[0], 0] = layer
            tr[tl[0], 1] = src
            tr[tl[0], 2] = e
            tr[tl[0], 3] = d
            tl[0] += 1

    @jit
    def push(hk, hv, n, key, val):                       # min-heap on hk[:n]
        i = n
        while i > 0:
            p = (i - 1) // 2
            if hk[p] <= key:
                break
            hk[i] = hk[p]
            hv[i] = hv[p]
            i = p
        hk[i] = key
        hv[i] = val
        return n + 1

    @jit
    def pop(hk, hv, n):                                  # drop the smallest key; read hk[0], hv[0] first
        n -= 1
        key, val = hk[n], hv[n]
        i = 0
        while True:
            c = 2 * i + 1
            if c >= n:
                break
            if c + 1 < n and hk[c + 1] < hk[c]:
                c += 1
            if hk[c] >= key:
                break
            hk[i] = hk[c]
            hv[i] = hv[c]
            i = c
        if n > 0:
            hk[i] = key
            hv[i] = val
        return n

    @jit
    def links_of(node, layer, L0, n0, LU, nU, up):
        if layer == 0:
            return L0[node], n0[node]
        return LU[up[node], layer - 1], nU[up[node], layer - 1]

    @jit
    def set_count(node, layer, m, n0, nU, up):
        if layer == 0:
            n0[node] = m
        else:
            nU[up[node], layer - 1] = m

    @jit
    def by_distance(d, ids, n):                          # sort the first n by distance, then row number
        dd, ii = d[:n].copy(), ids[:n].copy()
        o = np.argsort(ii, kind="mergesort")
        dd, ii = dd[o], ii[o]
        o = np.argsort(dd, kind="mergesort")
        return dd[o], ii[o]

    @jit
    def greedy(X, q, cur, curd, layer, L0, n0, LU, nU, up, cnt, tr, tl):
        changed = True
        while changed:
            changed = False
            row, m = links_of(cur, layer, L0, n0, LU, nU, up)
            src = cur
            for j in range(m):
                e = row[j]
                d = sqd(X, e, q)
                cnt[0] += 1
                record(tr, tl, layer, src, e, d)
                if d < curd:
                    curd = d
                    cur = e
                    changed = True
        return cur, curd

    @jit
    def search_layer(X, q, ep, epd, ef, layer, L0, n0, LU, nU, up, vis, tag, ck, cv, wk, wv, cnt, tr, tl):
        vis[ep] = tag
        nc = push(ck, cv, 0, epd, ep)                    # candidates to expand, nearest first
        nw = push(wk, wv, 0, -epd, ep)                   # the ef nearest found, farthest on top (keys negated)
        while nc > 0:
            if ck[0] > -wk[0]:
                break
            c = cv[0]
            nc = pop(ck, cv, nc)
            row, m = links_of(c, layer, L0, n0, LU, nU, up)
            for j in range(m):
                e = row[j]
                if vis[e] == tag:
                    continue
                vis[e] = tag
                d = sqd(X, e, q)
                cnt[0] += 1
                record(tr, tl, layer, c, e, d)
                if nw < ef or d < -wk[0]:
                    nc = push(ck, cv, nc, d, e)
                    nw = push(wk, wv, nw, -d, e)
                    if nw > ef:
                        nw = pop(wk, wv, nw)
        return nw

    @jit
    def select(X, cd, ci, n, M, out, cnt):
        if n < M:                                        # hnswlib: a short list is kept whole
            for a in range(n):
                out[a] = ci[a]
            return n
        m = 0
        for a in range(n):
            if m >= M:
                break
            good = True
            for b in range(m):
                d = sqd(X, out[b], X[ci[a]])
                cnt[0] += 1
                if d < cd[a]:                            # nearer a chosen neighbour than the base: dropped
                    good = False
                    break
            if good:
                out[m] = ci[a]
                m += 1
        return m

    @jit
    def add_link(X, e, c, layer, cap, L0, n0, LU, nU, up, bd, bi, out, cnt):
        row, m = links_of(e, layer, L0, n0, LU, nU, up)
        if m < cap:
            row[m] = c
            set_count(e, layer, m + 1, n0, nU, up)
            return
        bd[0] = sqd(X, c, X[e])
        bi[0] = c
        cnt[0] += 1
        for j in range(m):
            bd[j + 1] = sqd(X, row[j], X[e])
            bi[j + 1] = row[j]
            cnt[0] += 1
        sd, si = by_distance(bd, bi, m + 1)
        k = select(X, sd, si, m + 1, cap, out, cnt)
        for j in range(cap):
            row[j] = out[j] if j < k else -1
        set_count(e, layer, k, n0, nU, up)

    @jit
    def build(X, levels, M, M0, efc, L0, n0, LU, nU, up, per):
        N = X.shape[0]
        vis = np.zeros(N, np.int64)
        ck, cv = np.empty(N + 1), np.empty(N + 1, np.int64)
        wk, wv = np.empty(efc + 2), np.empty(efc + 2, np.int64)
        sel, out = np.empty(M0 + 2, np.int64), np.empty(M0 + 2, np.int64)
        bd, bi = np.empty(M0 + 2), np.empty(M0 + 2, np.int64)
        cnt, tr, tl = np.zeros(1, np.int64), np.zeros((0, 4)), np.zeros(1, np.int64)
        entry, top, tag = 0, levels[0], 0
        for c in range(1, N):
            before = cnt[0]
            q = X[c]
            cur, curd = entry, sqd(X, entry, q)
            cnt[0] += 1
            for layer in range(top, levels[c], -1):
                cur, curd = greedy(X, q, cur, curd, layer, L0, n0, LU, nU, up, cnt, tr, tl)
            for layer in range(min(top, levels[c]), -1, -1):
                tag += 1
                nw = search_layer(X, q, cur, curd, efc, layer, L0, n0, LU, nU, up, vis, tag, ck, cv, wk, wv, cnt, tr, tl)
                sd, si = by_distance(-wk, wv, nw)
                m = select(X, sd, si, nw, M, sel, cnt)
                row, _ = links_of(c, layer, L0, n0, LU, nU, up)
                for j in range(m):
                    row[j] = sel[j]
                set_count(c, layer, m, n0, nU, up)
                cap = M0 if layer == 0 else M
                for j in range(m):
                    add_link(X, sel[j], c, layer, cap, L0, n0, LU, nU, up, bd, bi, out, cnt)
                cur, curd = si[0], sd[0]
            if levels[c] > top:
                entry, top = c, levels[c]
            per[c] = cnt[0] - before
        return entry, top

    @jit
    def knn(X, Q, k, ef, entry, top, L0, n0, LU, nU, up, outD, outI, outC, tr, tl):
        N = X.shape[0]
        vis = np.zeros(N, np.int64)
        ef2 = max(ef, k)
        ck, cv = np.empty(N + 1), np.empty(N + 1, np.int64)
        wk, wv = np.empty(ef2 + 2), np.empty(ef2 + 2, np.int64)
        cnt = np.zeros(1, np.int64)
        for i in range(Q.shape[0]):
            q = Q[i]
            cnt[0] = 0
            cur, curd = entry, sqd(X, entry, q)
            cnt[0] += 1
            record(tr, tl, top, -1, cur, curd)
            for layer in range(top, 0, -1):
                cur, curd = greedy(X, q, cur, curd, layer, L0, n0, LU, nU, up, cnt, tr, tl)
            nw = search_layer(X, q, cur, curd, ef2, 0, L0, n0, LU, nU, up, vis, i + 1, ck, cv, wk, wv, cnt, tr, tl)
            sd, si = by_distance(-wk, wv, nw)
            for j in range(k):
                outD[i, j] = sd[j] if j < nw else np.inf
                outI[i, j] = si[j] if j < nw else -1
            outC[i] = cnt[0]
        return 0

    return build, knn


@lru_cache(maxsize=2)
def _kernels(compiled: bool):
    """(build, knn) as machine code if compiled and numba is installed; otherwise the same Python."""
    if compiled:
        try:
            from numba import njit
            return _make(njit(nogil=True))
        except ImportError:
            pass
    return _make(lambda f: f)


def _rows(X) -> np.ndarray:
    X = np.ascontiguousarray(np.asarray(X, dtype=float))
    if X.ndim != 2:
        raise ValueError("pass a 2-D array, one row per vector")
    return X


def exact_search(X, Q, k: int = 10, batch: int = 512) -> dict:
    """The k rows of X nearest each query, by checking every row: the yardstick an approximate search is scored against.

    🗣️ Plain: to find the guideline passages that read most like a note, compare the note with every passage in the
    index and keep the k closest. Nothing is missed, but the work grows with the index: twice the passages, twice the
    comparisons.
    💻 Developer: per batch of queries, G = Q @ X.T and ‖q‖² + ‖x‖² − 2G (one dense product); np.argpartition keeps
    the k smallest; their distances are recomputed directly as ((q − x)²).sum() and sorted (ties by row number).
    Returns {'D' (n, k) squared distances, nearest first, 'I' (n, k) rows, 'computed' (n,) = N each}. O(n·N·d) time,
    O(batch·N) memory.
    🔬 Technical: the exact k-nearest-neighbour set under squared Euclidean distance; on unit rows, the k largest
    cosines. The expansion picks the candidates and the direct difference gives the distances, so they match the ones an
    HNSW search computes for the same pairs.

    Hand-derived: X = [[0, 0], [1, 0], [0, 2]], q = [0.9, 0.1]: distances 0.82, 0.02, 4.42, so k = 2 gives rows [1, 0]
    at [0.02, 0.82], each after 3 distance computations.
    """
    X, Q = _rows(X), _rows(Q)
    N = len(X)
    k = int(min(k, N))
    xx = (X ** 2).sum(1)
    D, I = np.empty((len(Q), k)), np.empty((len(Q), k), np.int64)
    for a in range(0, len(Q), batch):
        q = Q[a:a + batch]
        G = (q ** 2).sum(1)[:, None] + xx[None, :] - 2.0 * q @ X.T
        part = np.argpartition(G, k - 1, axis=1)[:, :k] if k < N else np.tile(np.arange(N), (len(q), 1))
        d = ((q[:, None, :] - X[part]) ** 2).sum(-1)
        for r in range(len(q)):
            o = np.lexsort((part[r], d[r]))
            D[a + r], I[a + r] = d[r][o], part[r][o]
    return {"D": D, "I": I, "computed": np.full(len(Q), N, np.int64)}


def knn_recall(D_found, D_exact, tol: float = 1e-9) -> np.ndarray:
    """Recall at k against exact search, with ties: the share of the k returned rows that are as near as the exact k-th.

    🗣️ Plain: exact search names the k passages nearest a note. Recall is the share of those k places the fast search
    filled with a passage at least as near as exact search's k-th. A passage exactly as near as the k-th counts, since
    exact search could have listed either.
    💻 Developer: D_found (n, k) the distances of the rows returned (np.inf where fewer than k came back); D_exact (n, k)
    exact_search's, nearest first. Returns (n,) mean over j of [D_found[:, j] ≤ D_exact[:, k − 1] + tol]. O(n·k).
    🔬 Technical: recall@k = |{returned r : d(q, r) ≤ d_k(q) + tol}| / k, the distance-based recall of approximate
    nearest-neighbour benchmarks; it equals |returned ∩ true top-k| / k when no distance ties the k-th, and returned rows
    are distinct, so it is at most 1.

    Hand-derived: exact distances [0.1, 0.2] (k = 2): returned [0.1, 0.3] → 0.5; returned [0.2, 0.2] (a row level with
    the 2nd) → 1.0; returned [0.1, inf] → 0.5.
    """
    F, E = np.atleast_2d(np.asarray(D_found, float)), np.atleast_2d(np.asarray(D_exact, float))
    return (F <= E[:, -1:] + tol).mean(1)


def hnsw_levels(N: int, M: int = 16, seed: int = SEED, u=None) -> np.ndarray:
    """Each entry's top layer in an HNSW graph: most stay on the bottom layer, a few climb, fewer still climb higher.

    🗣️ Plain: like a road map with motorways, A-roads and lanes. Every passage sits on the lanes (layer 0); by a coin
    toss weighted by M, about one in M also sits on the A-roads (layer 1), about one in M² on the motorways (layer 2), and
    so on. A search starts on the fastest road and comes down.
    💻 Developer: U = default_rng(seed).random(N) (or u, if given); ℓ = floor(−ln(1 − U)/ln M). Returns int64 (N,).
    O(N).
    🔬 Technical: ℓ is geometric: P(ℓ ≥ l) = M^(−l), with m_L = 1/ln M the normalisation Malkov and Yashunin (2020)
    recommend, so the expected number of layers grows as log_M N and each layer above holds about 1/M of the one below.

    Hand-derived: M = 16 (ln 16 = 2.772589): U = 0.5 → 0.693147/2.772589 = 0.25 → layer 0; U = 0.95 → 2.995732/2.772589 =
    1.080 → layer 1; U = 0.999 → 6.907755/2.772589 = 2.491 → layer 2.
    """
    if M < 2:
        raise ValueError("M must be at least 2")
    U = np.random.default_rng(seed).random(int(N)) if u is None else np.asarray(u, float)
    return np.floor(-np.log1p(-U) / np.log(M)).astype(np.int64)


def hnsw_build(X, M: int = 16, ef_construction: int = 100, seed: int = SEED, levels=None, compiled: bool = True) -> dict:
    """Build an HNSW graph over the rows of X, adding them one at a time in row order.

    🗣️ Plain: passages join the map one by one. Each new passage is placed by searching the map built so far for its
    nearest passages (keeping a short list of `ef_construction` candidates), then linked to up to M of them, on every
    layer it sits on. The links are chosen to point different ways: a candidate already nearer one of the chosen
    neighbours than the new passage is skipped, since the chosen neighbour will lead to it. Each chosen neighbour links
    back; if that overfills its list, it keeps the best spread of links by the same rule.
    💻 Developer: levels = hnsw_levels(N, M, seed) unless given; for c = 1 … N − 1: greedy descent from the entry point
    to layer ℓ_c + 1; on each layer l ≤ min(ℓ_c, top): W = beam search with width ef_construction; links(c, l) =
    heuristic(W, M); each chosen e gets c appended, or, if full (2M on layer 0, M above), its list re-chosen by the
    heuristic from list ∪ {c}; the next layer starts at W's nearest. The entry point is the first entry on the highest
    layer. Returns {'X', 'M', 'M0' = 2M, 'ef_construction', 'levels', 'entry', 'top', 'links0' (N, 2M), 'deg0' (N,),
    'linksU' (n_up, top, M), 'degU', 'up' (N,) row of an entry in linksU (−1 if on layer 0 only), 'computed' (total
    distance computations), 'per_insert' (N,)}; −1 pads a short list. Memory O(N·M) links. Time as published about
    O(N·log N) for data of low intrinsic dimension; per_insert counts it as run. compiled=False runs plain Python.
    🔬 Technical: Malkov and Yashunin (2020), Algorithms 1, 2 and 4 (heuristic selection, without extending the
    candidates or keeping pruned links), with M_max = M above layer 0 and M_max0 = 2M. Among candidates sorted by
    distance to the base b, e is kept if d(e, r) ≥ d(e, b) for every r already kept; on points of a line this keeps only
    the nearest neighbour on each side. The result depends on the order of insertion and on the levels drawn.

    Hand-derived: rows 0–3 hold the points 0, 1, 3, 6, all on layer 0, M = 2, ef_construction 4. Row 1 links to row 0;
    row 2 finds rows 1 (distance 4) and 0 (9) and drops row 0, since d(row 0, row 1) = 1 < 9; row 3 finds rows 2 (9),
    1 (25) and 0 (36) and keeps only row 2. The graph is the chain 0–1–2–3, built with 0 + 1 + 3 + 5 = 9 distance
    computations.
    """
    X = _rows(X)
    N, M = len(X), int(M)
    lv = hnsw_levels(N, M, seed) if levels is None else np.asarray(levels, np.int64)
    if len(lv) != N or (lv < 0).any():
        raise ValueError("levels must give one non-negative layer per row")
    top = int(lv.max())
    up = np.full(N, -1, np.int64)
    high = np.where(lv > 0)[0]
    up[high] = np.arange(len(high))
    L0, n0 = np.full((N, 2 * M), -1, np.int64), np.zeros(N, np.int64)
    LU, nU = np.full((len(high), max(top, 1), M), -1, np.int64), np.zeros((len(high), max(top, 1)), np.int64)
    per = np.zeros(N, np.int64)
    entry, top_reached = _kernels(compiled)[0](X, lv, M, 2 * M, int(ef_construction), L0, n0, LU, nU, up, per)
    return {"X": X, "M": M, "M0": 2 * M, "ef_construction": int(ef_construction), "levels": lv, "entry": int(entry),
            "top": int(top_reached), "links0": L0, "deg0": n0, "linksU": LU, "degU": nU, "up": up,
            "computed": int(per.sum()), "per_insert": per}


def hnsw_search(index: dict, Q, k: int = 10, ef: int = 10, trace: bool = False, compiled: bool = True) -> dict:
    """The k passages an HNSW graph returns for each query, and how many distance computations each search made.

    🗣️ Plain: start at the top-layer passage, step to whichever linked passage is nearer the note, and keep stepping
    until no link gets nearer; drop a layer and repeat. On the bottom layer keep a shortlist of the `ef` nearest seen so
    far, and keep opening the links of the nearest unopened one until none could improve the shortlist. Return the best
    k. A longer shortlist means more comparisons and fewer passages missed.
    💻 Developer: per query: d(q, entry); greedy descent on layers top … 1 (move to the nearest linked entry while one
    is nearer); beam search on layer 0 with width max(ef, k): a min-heap of candidates and a max-heap of the best found,
    a visited mark per entry, stop when the nearest candidate is farther than the worst kept. Returns {'D' (n, k), 'I'
    (n, k) (inf and −1 where fewer than k were found), 'computed' (n,) distance computations, including the entry
    point's}; trace=True adds 'trace', one array per query of rows (layer, entry whose links were read (−1 for the
    start), entry measured, distance), in the order measured. O(ef·M·d·hops) per query, O(N) for the visited marks.
    🔬 Technical: Algorithm 5 of Malkov and Yashunin (2020) with Algorithm 2 on layer 0. The beam search stops at a
    local criterion, so it carries no guarantee of finding the true nearest: recall depends on ef, M, the data and the
    graph. With ef ≥ N on a graph whose layer 0 reaches every entry from the start, it is exact.

    Hand-derived: on hnsw_build's chain of rows 0–1–2–3 (the points 0, 1, 3, 6), q = 5.2, k = 1, ef = 1: distances 27.04
    at row 0, then 17.64 at row 1, 4.84 at row 2 and 0.64 at row 3, each nearer than the last; it returns row 3 at 0.64
    after 4 distance computations.
    """
    X, Q = index["X"], _rows(Q)
    k, ef = int(k), int(ef)
    knn = _kernels(compiled)[1]
    args = (index["entry"], index["top"], index["links0"], index["deg0"], index["linksU"], index["degU"], index["up"])
    n = len(Q)
    D, I, C = np.empty((n, k)), np.empty((n, k), np.int64), np.empty(n, np.int64)
    knn(X, Q, k, ef, *args, D, I, C, np.zeros((0, 4)), np.zeros(1, np.int64))
    if not trace:
        return {"D": D, "I": I, "computed": C}
    traces = []
    for i in range(n):                                   # the same search again, one query at a time, with a buffer of its size
        tr, tl = np.zeros((C[i], 4)), np.zeros(1, np.int64)
        knn(X, Q[i:i + 1], k, ef, *args, D[i:i + 1].copy(), I[i:i + 1].copy(), C[i:i + 1].copy(), tr, tl)
        traces.append(tr[:tl[0]])
    return {"D": D, "I": I, "computed": C, "trace": traces}


def hnsw_edges(index: dict, layer: int = 0) -> np.ndarray:
    """Every link on one layer of an HNSW graph, as (from, to) pairs of row numbers.

    🗣️ Plain: list the roads on one level of the map: each line is "this passage has a link to that one". A link runs
    one way; two passages that link to each other give two lines.
    💻 Developer: layer 0 reads links0[:, :deg0]; a layer above reads linksU for the entries on it. Returns int64 (E, 2),
    sorted by 'from' then list order. O(E).
    🔬 Technical: the directed graph G_l = (V_l, E_l) of layer l; out-degree ≤ 2M on layer 0 and ≤ M above. Search
    follows out-links only, so reachability is taken along these directed edges.

    Hand-derived: hnsw_build's chain (rows 0–3 holding the points 0, 1, 3, 6) gives, on layer 0, (0, 1), (1, 0), (1, 2),
    (2, 1), (2, 3), (3, 2): each neighbour links back, so the chain runs both ways.
    """
    if layer == 0:
        rows = [(a, b) for a in range(len(index["X"])) for b in index["links0"][a, :index["deg0"][a]]]
    else:
        on = np.where(index["levels"] >= layer)[0]
        rows = [(a, b) for a in on for b in index["linksU"][index["up"][a], layer - 1, :index["degU"][index["up"][a], layer - 1]]]
    return np.array(rows, np.int64).reshape(-1, 2)


def hnsw_reachable(index: dict) -> np.ndarray:
    """Which entries a search can reach on layer 0 by following links from the entry point.

    🗣️ Plain: walk the bottom layer of the map from the starting passage, following every link. A passage no walk
    reaches can never be returned by any search that starts there, however long its shortlist.
    💻 Developer: breadth-first search over the directed layer-0 links (scipy.sparse.csgraph.breadth_first_order) from
    index['entry']. Returns bool (N,). O(N·M).
    🔬 Technical: R = the set of v with a directed path entry ⇝ v in G_0. The layer-0 search of hnsw_search starts at
    the entry its greedy descent ends on; every entry on an upper layer also sits on layer 0, and in a graph whose layer
    0 is strongly connected R is every entry.

    Hand-derived: hnsw_build's chain of rows 0–1–2–3 reaches all four from the entry point, row 0; with the link 1 → 2
    removed (and 2 → 1 kept) rows 2 and 3 are cut off, so the mask is [True, True, False, False].
    """
    N = len(index["X"])
    E = hnsw_edges(index, 0)
    G = sparse.csr_array((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(N, N))
    out = np.zeros(N, bool)
    out[breadth_first_order(G, index["entry"], directed=True, return_predecessors=False)] = True
    return out
